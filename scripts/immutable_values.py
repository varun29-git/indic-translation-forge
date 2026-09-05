"""Deterministic preservation of numeric facts in translated text.

Translation may change surrounding language, never the numeric payload. Values
are aligned in source order and restored after decoding. A changed value is
repaired; a missing or additional value is ambiguous and fails publication.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict, deque
from dataclasses import dataclass

from literal_protection import find_literal_spans


class ImmutableValueError(RuntimeError):
    """The target cannot be reconciled with the source numeric-value stream."""


_VULGAR_FRACTIONS = "¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞"
_ASCII_SCALAR_TEXT = (
    # Decoder detokenisation can introduce a space after a thousands comma
    # (``58,759`` -> ``58, 759``). Treat that as one scalar so it can be
    # restored byte-exactly rather than mistaken for two independent values.
    rf"[$€£₹]?[+-]?(?:\d{{1,3}}(?:,\s*\d{{3}})+(?!\d)|\d+)(?:\.\d+)?(?:[{_VULGAR_FRACTIONS}])?"
    r"(?:[eE][+-]?\d+)?%?"
)
_UNICODE_SCALAR_TEXT = (
    rf"(?:[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|[₊₋]?[₀₁₂₃₄₅₆₇₈₉]+|[{_VULGAR_FRACTIONS}])"
)
_SCALAR_TEXT = rf"(?:{_ASCII_SCALAR_TEXT}|{_UNICODE_SCALAR_TEXT})"
NUMERIC_SCALAR_PATTERN = re.compile(_SCALAR_TEXT)
NUMERIC_COMPOUND_PATTERN = re.compile(
    rf"(?<!\w){_SCALAR_TEXT}(?:\s*[-–—/:]\s*{_SCALAR_TEXT})+(?!\w)"
)
ENGLISH_ORDINAL_PATTERN = re.compile(r"(?<!\w)\d+(?:st|nd|rd|th)(?!\w)", re.IGNORECASE)
_COMPOUND_REGION_PATTERN = re.compile(
    rf"[\d⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻₀₁₂₃₄₅₆₇₈₉₊₋{_VULGAR_FRACTIONS}\s.,%$€£₹eE+\-–—/:]*"
)


@dataclass(frozen=True)
class ValueRepair:
    start: int
    end: int
    source: str


@dataclass(frozen=True)
class ImmutableValueSpan:
    start: int
    end: int
    kind: str = "value"


@dataclass(frozen=True)
class NumericCluster:
    start: int
    end: int
    text: str
    semantic_key: tuple[str, ...]


_NUMERIC_GLUE_PATTERN = re.compile(
    rf"[\s.%$€£₹eE+\-–—/:×·⋅⁺⁻₊₋{_VULGAR_FRACTIONS}]*"
)


def _numeric_semantic_key(value: str) -> tuple[str, ...]:
    """Normalize glyph variants while retaining each numeric component."""
    components: list[str] = []
    buffered_digits: list[str] = []

    def flush() -> None:
        if buffered_digits:
            normalized = "".join(buffered_digits).lstrip("0") or "0"
            components.append(normalized)
            buffered_digits.clear()

    for character in value:
        try:
            digit = unicodedata.digit(character)
        except (TypeError, ValueError):
            flush()
            if character.isnumeric():
                components.append(f"numeric:{unicodedata.numeric(character):g}")
        else:
            buffered_digits.append(str(digit))
    flush()
    return tuple(components)


def _numeric_clusters(text: str) -> list[NumericCluster]:
    """Group numeric pieces separated only by numeric punctuation.

    This treats model variants such as ``98. 5%`` and ``4.30`` as one value,
    while words between values form a hard cluster boundary.
    """
    scalars = list(NUMERIC_SCALAR_PATTERN.finditer(text))
    if not scalars:
        return []
    bounds: list[tuple[int, int]] = []
    start = scalars[0].start()
    end = scalars[0].end()
    for scalar in scalars[1:]:
        bridge = text[end:scalar.start()]
        if _NUMERIC_GLUE_PATTERN.fullmatch(bridge) and (
            not bridge or any(not character.isspace() for character in bridge)
        ):
            end = scalar.end()
        else:
            bounds.append((start, end))
            start, end = scalar.start(), scalar.end()
    bounds.append((start, end))
    clusters: list[NumericCluster] = []
    for start, end in bounds:
        value = text[start:end]
        clusters.append(NumericCluster(start, end, value, _numeric_semantic_key(value)))
    return clusters


def _immutable_numeric_clusters(text: str) -> list[NumericCluster]:
    """Return factual numeric values, excluding ordinal morphology.

    An English source ordinal can correctly become a lexical or script-specific
    ordinal in translation (``36th`` -> ``छत्तीसवें``).  It is not an immutable
    numeric fact.  Keep dates, scores, quantities, percentages, and cardinal
    counts under the strict preservation contract.
    """
    source_ordinals = [
        (match.start(), match.end()) for match in ENGLISH_ORDINAL_PATTERN.finditer(text)
    ]
    clusters: list[NumericCluster] = []
    for cluster in _numeric_clusters(text):
        if any(start < cluster.end and cluster.start < end for start, end in source_ordinals):
            continue
        clusters.append(cluster)
    return clusters


def find_immutable_numeric_spans(text: str) -> list[ImmutableValueSpan]:
    """Return only values covered by the strict factual-value contract.

    English digit ordinals intentionally remain model input: they are
    linguistic content, not byte-identical facts. Dates, scores, quantities,
    ratios, and cardinal counts remain protected.
    """
    return [
        ImmutableValueSpan(cluster.start, cluster.end)
        for cluster in _immutable_numeric_clusters(text)
    ]


def find_complex_numeric_spans(text: str) -> list[ImmutableValueSpan]:
    """Find scores, dates, ratios, currency, decimals, and scientific values.

    These forms are removed from model input entirely. Plain integers and
    ordinals remain in context and are handled by ordered post-decode repair.
    """
    spans = [
        ImmutableValueSpan(match.start(), match.end())
        for match in NUMERIC_COMPOUND_PATTERN.finditer(text)
    ]
    for match in NUMERIC_SCALAR_PATTERN.finditer(text):
        value = match.group(0)
        if not (
            any(symbol in value for symbol in "$€£₹,.%")
            or "e" in value.casefold()
            or value.startswith(("+", "-"))
        ):
            continue
        candidate = ImmutableValueSpan(match.start(), match.end())
        if not any(candidate.start < span.end and span.start < candidate.end for span in spans):
            spans.append(candidate)
    return sorted(spans, key=lambda span: (span.start, span.end))


def find_all_numeric_spans(text: str) -> list[ImmutableValueSpan]:
    """Find every digit-bearing value, keeping English ordinals whole."""
    unicode_numeric_spans: list[ImmutableValueSpan] = []
    cursor = 0
    while cursor < len(text):
        if not text[cursor].isnumeric():
            cursor += 1
            continue
        start = cursor
        cursor += 1
        while cursor < len(text) and text[cursor].isnumeric():
            cursor += 1
        # Include typographic exponent/subscript signs only when directly
        # attached to a numeric character; ordinary prose hyphens stay prose.
        if start > 0 and text[start - 1] in "⁺⁻₊₋":
            start -= 1
        unicode_numeric_spans.append(ImmutableValueSpan(start, cursor))
    candidates = [
        *find_complex_numeric_spans(text),
        *(ImmutableValueSpan(match.start(), match.end()) for match in ENGLISH_ORDINAL_PATTERN.finditer(text)),
        *(ImmutableValueSpan(match.start(), match.end()) for match in NUMERIC_SCALAR_PATTERN.finditer(text)),
        *unicode_numeric_spans,
    ]
    selected: list[ImmutableValueSpan] = []
    for span in sorted(candidates, key=lambda item: (item.start, -(item.end - item.start))):
        if not any(span.start < kept.end and kept.start < span.end for kept in selected):
            selected.append(span)
    return sorted(selected, key=lambda span: span.start)


def find_english_ordinal_spans(text: str) -> list[ImmutableValueSpan]:
    """Return digit-bearing English ordinals (used only by legacy callers)."""
    return [
        ImmutableValueSpan(match.start(), match.end())
        for match in ENGLISH_ORDINAL_PATTERN.finditer(text)
    ]


_CARDINAL_UNDER_TWENTY = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_ORDINAL_UNDER_TWENTY = (
    "zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
    "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth",
    "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth",
)
_TENS_CARDINAL = {
    20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty",
    70: "seventy", 80: "eighty", 90: "ninety",
}
_TENS_ORDINAL = {
    20: "twentieth", 30: "thirtieth", 40: "fortieth", 50: "fiftieth",
    60: "sixtieth", 70: "seventieth", 80: "eightieth", 90: "ninetieth",
}
_SCALES = ((1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand"))


def _english_cardinal(value: int) -> str:
    if value < 20:
        return _CARDINAL_UNDER_TWENTY[value]
    if value < 100:
        tens, remainder = divmod(value, 10)
        return _TENS_CARDINAL[tens * 10] + (f"-{_english_cardinal(remainder)}" if remainder else "")
    if value < 1_000:
        hundreds, remainder = divmod(value, 100)
        return _english_cardinal(hundreds) + " hundred" + (f" {_english_cardinal(remainder)}" if remainder else "")
    for scale, label in _SCALES:
        if value >= scale:
            leading, remainder = divmod(value, scale)
            return _english_cardinal(leading) + f" {label}" + (f" {_english_cardinal(remainder)}" if remainder else "")
    raise ValueError(f"unsupported cardinal value: {value}")


def _english_ordinal(value: int) -> str:
    if value < 20:
        return _ORDINAL_UNDER_TWENTY[value]
    if value < 100:
        tens, remainder = divmod(value, 10)
        return _TENS_ORDINAL[tens * 10] if not remainder else f"{_TENS_CARDINAL[tens * 10]}-{_english_ordinal(remainder)}"
    if value < 1_000:
        hundreds, remainder = divmod(value, 100)
        return _english_cardinal(hundreds) + " hundred" + (f" {_english_ordinal(remainder)}" if remainder else "th")
    for scale, label in _SCALES:
        if value >= scale:
            leading, remainder = divmod(value, scale)
            return _english_cardinal(leading) + f" {label}" + (f" {_english_ordinal(remainder)}" if remainder else "th")
    raise ValueError(f"unsupported ordinal value: {value}")


def rewrite_english_digit_ordinals(text: str) -> str:
    """Make digit ordinals natural MT input while preserving their meaning.

    IndicTrans2 treats bare English suffixes such as ``107th`` unreliably.
    Rewriting them as ordinary English ordinal words lets the target language
    select its own grammatical form in context.  This function is called only
    on prose after literal regions (math, code, identifiers) are excluded.
    """
    def replacement(match: re.Match[str]) -> str:
        raw = match.group(0)
        number_text, suffix = raw[:-2], raw[-2:].casefold()
        value = int(number_text)
        expected = "th"
        if value % 100 not in (11, 12, 13):
            expected = {1: "st", 2: "nd", 3: "rd"}.get(value % 10, "th")
        # Do not silently reinterpret a malformed source token such as 11st.
        return _english_ordinal(value) if suffix == expected and value <= 999_999_999 else raw

    return ENGLISH_ORDINAL_PATTERN.sub(replacement, text)


def numeric_value_signature(text: str) -> tuple[str, ...]:
    """Return exact top-level numeric payloads; target order may differ."""
    return tuple(cluster.text for cluster in _immutable_numeric_clusters(text))


def enforce_numeric_value_integrity(source: str, translation: str) -> tuple[str, int]:
    """Restore source numeric values into corresponding target positions.

    Scalars are paired strictly by order. Scores, ratios, dates, and similar
    compounds are restored as a whole, including their original separators.
    Cardinality changes are ambiguous and therefore fail closed.
    """
    source_values = _immutable_numeric_clusters(source)
    target_values = _immutable_numeric_clusters(translation)
    if not source_values:
        # A digit in a source-free target has no factual support.  It is safe
        # to remove it deterministically rather than translate the same unit a
        # second time and risk retaining a fabricated date/count.  This does
        # not apply to source units that contain any numeric payload; those
        # continue through the strict alignment paths below.
        if not target_values:
            return translation, 0
        repaired = translation
        for value in reversed(target_values):
            repaired = repaired[:value.start] + repaired[value.end:]
        repaired = re.sub(r"[ \t]{2,}", " ", repaired)
        if numeric_value_signature(repaired):
            raise ImmutableValueError("Could not remove unsupported target numeric value")
        return repaired, len(target_values)
    if len(source_values) != len(target_values):
        # The reverse of the common ``15–17`` -> ``15 से 17`` case is also
        # possible: the decoder can collapse adjacent source clusters into one
        # compact date, for example ``15–17, 1864`` -> ``15-17,1864``.  It is
        # safe to restore the exact source rendering when (and only when) the
        # source clusters are separated exclusively by numeric punctuation and
        # their complete numeric component stream exactly matches one target
        # cluster.  Never bridge source prose such as ``1 of 2`` here.
        reverse_repairs: list[ValueRepair] = []
        used_source: set[int] = set()
        for target_value in target_values:
            match_bounds: tuple[int, int] | None = None
            for start in range(len(source_values)):
                if start in used_source:
                    continue
                components: list[str] = []
                source_end = start
                for end in range(start, len(source_values)):
                    if end in used_source:
                        break
                    if end > start:
                        bridge = source[source_values[end - 1].end:source_values[end].start]
                        # A comma is normally deliberately *not* numeric glue:
                        # ``September 1, 1862`` contains independently movable
                        # calendar components.  It is safe after an already
                        # compound range, however: ``15–17, 1864`` is one
                        # compact date expression and CT2 may remove its space.
                        comma_after_compound = (
                            len(source_values[end - 1].semantic_key) > 1
                            and re.fullmatch(r"[,\s]+", bridge) is not None
                        )
                        if not (_NUMERIC_GLUE_PATTERN.fullmatch(bridge) or comma_after_compound):
                            break
                    components.extend(source_values[end].semantic_key)
                    source_end = end
                    if tuple(components) == target_value.semantic_key:
                        match_bounds = (start, source_end)
                        break
                    if len(components) >= len(target_value.semantic_key):
                        break
                if match_bounds is not None:
                    break
            if match_bounds is None:
                reverse_repairs = []
                break
            start, end = match_bounds
            used_source.update(range(start, end + 1))
            reverse_repairs.append(ValueRepair(
                target_value.start,
                target_value.end,
                source[source_values[start].start:source_values[end].end],
            ))
        if reverse_repairs and len(used_source) == len(source_values):
            repaired = translation
            changed = 0
            for repair in sorted(reverse_repairs, key=lambda item: item.start, reverse=True):
                if repaired[repair.start:repair.end] != repair.source:
                    changed += 1
                repaired = repaired[:repair.start] + repair.source + repaired[repair.end:]
            if Counter(numeric_value_signature(repaired)) == Counter(
                numeric_value_signature(source)
            ):
                return repaired, changed

        # A compact source value can become several target numeric islands
        # (Bengali ``5টা 45`` for ``05:45``; Hindi ``15 से 17`` for
        # ``15–17``). If the entire numeric component stream is identical in
        # source order, collapse each corresponding target region back to the
        # exact source payload. This is deliberately rejected on any inserted,
        # removed, or reordered number.
        repairs: list[ValueRepair] = []
        used_target: set[int] = set()
        # Match compound source values first, allowing a target language to
        # move an entire date/range elsewhere in the sentence. Each target
        # numeric island may participate once only.
        for source_value in sorted(
            source_values, key=lambda value: len(value.semantic_key), reverse=True
        ):
            match_bounds: tuple[int, int] | None = None
            for start in range(len(target_values)):
                if start in used_target:
                    continue
                components: list[str] = []
                for end in range(start, len(target_values)):
                    if end in used_target:
                        break
                    components.extend(target_values[end].semantic_key)
                    if tuple(components) == source_value.semantic_key:
                        match_bounds = (start, end)
                        break
                    if len(components) >= len(source_value.semantic_key):
                        break
                if match_bounds is not None:
                    break
            if match_bounds is None:
                repairs = []
                break
            start, end = match_bounds
            used_target.update(range(start, end + 1))
            repairs.append(ValueRepair(
                target_values[start].start,
                target_values[end].end,
                source_value.text,
            ))
        if repairs and len(used_target) == len(target_values):
            repaired = translation
            changed = 0
            for repair in sorted(repairs, key=lambda item: item.start, reverse=True):
                if repaired[repair.start:repair.end] != repair.source:
                    changed += 1
                repaired = repaired[:repair.start] + repair.source + repaired[repair.end:]
            if Counter(numeric_value_signature(repaired)) == Counter(
                numeric_value_signature(source)
            ):
                return repaired, changed
        raise ImmutableValueError(
            "numeric value cardinality changed: "
            f"source={len(source_values)} target={len(target_values)}"
        )
    target_indexes_by_key: dict[tuple[str, ...], deque[int]] = defaultdict(deque)
    for index, value in enumerate(target_values):
        target_indexes_by_key[value.semantic_key].append(index)
    assignments: dict[int, int] = {}
    unmatched_source: list[int] = []
    used_target: set[int] = set()
    for source_index, value in enumerate(source_values):
        candidates = target_indexes_by_key[value.semantic_key]
        while candidates and candidates[0] in used_target:
            candidates.popleft()
        if candidates:
            target_index = candidates.popleft()
            assignments[source_index] = target_index
            used_target.add(target_index)
        else:
            unmatched_source.append(source_index)
    unmatched_target = [
        index for index in range(len(target_values)) if index not in used_target
    ]
    if len(unmatched_source) != len(unmatched_target):
        raise ImmutableValueError("numeric value alignment is ambiguous")
    for source_index, target_index in zip(unmatched_source, unmatched_target):
        assignments[source_index] = target_index

    repairs = [
        ValueRepair(
            target_values[target_index].start,
            target_values[target_index].end,
            source_values[source_index].text,
        )
        for source_index, target_index in assignments.items()
    ]

    repaired = translation
    changed = 0
    for repair in sorted(repairs, key=lambda item: item.start, reverse=True):
        if repaired[repair.start:repair.end] != repair.source:
            changed += 1
        repaired = repaired[:repair.start] + repair.source + repaired[repair.end:]

    # Individual restoration above fixes range glyphs and the year but cannot
    # own punctuation between adjacent values. For a source range followed by
    # a year, restore its comma-space boundary without conflating it with a
    # freely reorderable ordinary date.
    for match in re.finditer(r"(\d+(?:[-–—/:]\d+)+),\s+(\d+)", source):
        compact = f"{match.group(1)},{match.group(2)}"
        exact = match.group(0)
        if compact in repaired:
            repaired = repaired.replace(compact, exact)

    expected = Counter(numeric_value_signature(source))
    observed = Counter(numeric_value_signature(repaired))
    if expected != observed:
        raise ImmutableValueError(
            f"numeric signature mismatch after repair: expected={expected} observed={observed}"
        )
    return repaired, changed


def numeric_value_integrity_errors(source: str, translation: str) -> list[str]:
    """Describe numeric invariants that differ without mutating either text."""
    expected = Counter(numeric_value_signature(source))
    observed = Counter(numeric_value_signature(translation))
    errors: list[str] = []
    if expected != observed:
        errors.append(
            f"numeric value multiset differs: source={dict(expected)} target={dict(observed)}"
        )
    return errors


def separate_numeric_values_for_retry(text: str) -> str:
    """Expose prose numbers as standalone tokens for a targeted MT retry.

    Code, math, URLs, and technical identifiers are left byte-identical. The
    rewrite is inference-only; the original source remains the audit authority.
    """
    spans = find_literal_spans(text, protect_foreign_scripts=True)
    parts: list[str] = []
    cursor = 0
    for span in spans:
        prose = text[cursor:span.start]
        parts.append(NUMERIC_SCALAR_PATTERN.sub(lambda match: f" {match.group(0)} ", prose))
        parts.append(text[span.start:span.end])
        cursor = span.end
    parts.append(NUMERIC_SCALAR_PATTERN.sub(
        lambda match: f" {match.group(0)} ", text[cursor:]
    ))
    return re.sub(r"[ \t]{2,}", " ", "".join(parts)).strip()
