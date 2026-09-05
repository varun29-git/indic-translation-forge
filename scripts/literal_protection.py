"""Lossless protection of code and mathematical literals during translation.

The translation model should receive natural-language context, not source code
or mathematical notation.  Protected spans are represented by URL-shaped
proxies because IndicTrans preserves URLs through its normalizer.  Recovery is
strict: every issued proxy must occur exactly once in the translated text.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass


class LiteralIntegrityError(RuntimeError):
    """A protected literal was lost, copied, or an unknown proxy was emitted."""


@dataclass(frozen=True)
class LiteralSpan:
    """An immutable source interval that must not be sent to MT."""

    start: int
    end: int
    kind: str


# Use hexadecimal escapes for grave accents so this module remains easy to embed
# in shell- and template-based build tooling.
FENCED_CODE_PATTERN = re.compile(r"(?s)\x60\x60\x60[^\n]*\n.*?\x60\x60\x60")
INLINE_CODE_PATTERN = re.compile(r"\x60[^\x60\n]{1,2048}\x60")
MATH_ENVIRONMENT_PATTERN = re.compile(
    r"(?s)\\begin\{"
    r"(equation\*?|align\*?|alignat\*?|aligned|gather\*?|multline\*?|"
    r"cases|matrix|pmatrix|bmatrix|Bmatrix|vmatrix|Vmatrix|smallmatrix|"
    r"array|split)"
    r"\}.*?\\end\{\1\}"
)
DISPLAY_BRACKET_PATTERN = re.compile(r"(?s)\\\[.*?\\\]")
DISPLAY_DOLLAR_PATTERN = re.compile(r"(?s)(?<!\\)\$\$(?!\$).*?(?<!\\)\$\$")
INLINE_PAREN_PATTERN = re.compile(r"(?s)\\\((?:(?!\\\)).)*\\\)")
BARE_TEX_PATTERN = re.compile(
    r"\\(?:frac|dfrac|tfrac|sqrt|sum|prod|int|iint|iiint|lim|log|ln|"
    r"sin|cos|tan|alpha|beta|gamma|delta|theta|lambda|mu|pi|sigma|"
    r"omega|partial|nabla|infty|times|cdot|pm|leq|geq|neq)"
    # A bare TeX argument may be a braced group, an optional argument, or one
    # standalone variable.  Do not let ``\\frac{a}{b} for`` consume the ``f``
    # from ordinary prose after the formula.
    r"(?:\s*(?:\[[^\]\n]{1,80}\]|\{[^\}\n]{1,240}\}|[A-Za-z0-9](?![A-Za-z0-9]))){0,3}"
)
_MATH_ATOM = r"(?:[A-Za-z]{1,3}(?:_[A-Za-z0-9]+)?|\d+(?:\.\d+)?[A-Za-z]?)(?:[⁰¹²³⁴⁵⁶⁷⁸⁹]+)?"
BARE_OPERATOR_EXPRESSION_PATTERN = re.compile(
    rf"(?<!\w){_MATH_ATOM}\s*"
    rf"(?:==|!=|<=|>=|\+=|-=|\*=|/=|[=<>±×÷+*/^-])\s*"
    rf"{_MATH_ATOM}(?:\s*(?:==|!=|<=|>=|\+=|-=|\*=|/=|[=<>±×÷+*/^-])\s*{_MATH_ATOM})*"
    rf"(?!\w)"
)
# Scientific measurements using a Unicode multiplication sign and superscript
# exponent are common in Fact-Seeking answer options.  They are mathematical
# payload, not prose; preserving the whole expression also avoids creating
# useless MT units such as isolated "±", ") ×", or "⁻⁴ T" fragments.
SCIENTIFIC_MEASUREMENT_PATTERN = re.compile(
    r"\(\s*[$€£₹]?[+-]?\d+(?:[.,]\d+)*\s*±\s*"
    r"[$€£₹]?[+-]?\d+(?:[.,]\d+)*\s*\)\s*[×x]\s*"
    r"10[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+(?:\s*[A-Za-zµμΩ°][A-Za-z0-9µμΩ°·⋅/^⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻-]*)?"
)
LITERAL_PROXY_PATTERN = re.compile(
    r"https://ct2-literal\.invalid/(?:code|math|equation|entity|url|symbol|value|mixed)/\d+-\d+"
)
SHA_LIKE_PATTERN = re.compile(r"(?i)(?<![0-9a-f])[0-9a-f]{40,128}(?![0-9a-f])")
UUID_PATTERN = re.compile(
    r"(?i)(?<![0-9a-f])[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}(?![0-9a-f])"
)
URL_PATTERN = re.compile(r"https?://[^\s<>()\[\]{}\"']+")
# Inline images in educational Markdown are often embedded as data URIs.  The
# payload is opaque binary text and must never enter MT.  Consume an immediate
# closing parenthesis as Markdown-owned syntax; the parser separately protects
# the opening ``![`` and ``](`` delimiters while translating only alt text.
DATA_URI_PATTERN = re.compile(
    r"data:[A-Za-z0-9][A-Za-z0-9.+-]*/[A-Za-z0-9][A-Za-z0-9.+-]*"
    r"(?:;[^,\s<>()\[\]{}\"']*)?,[^\s<>()\[\]{}\"']+(?:\))?",
    re.IGNORECASE,
)
EMAIL_PATTERN = re.compile(r"(?i)(?<![A-Z0-9._%+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}(?![A-Z0-9._%+-])")
TECHNICAL_IDENTIFIER_PATTERN = re.compile(
    r"(?<![\w])"
    r"(?=[A-Za-z0-9α-ωΑ-Ω_+/:.-]{2,128}(?:\s|$|[,;!?()\[\]{}]))"
    r"(?=[A-Za-z0-9α-ωΑ-Ω_+/:.-]*\d)"
    r"(?=[A-Za-z0-9α-ωΑ-Ω_+/:.-]*[A-Za-zα-ωΑ-Ω])"
    r"[A-Za-z0-9α-ωΑ-Ω]+(?:[-_/:+.][A-Za-z0-9α-ωΑ-Ω]+)+"
    r"(?![\w])"
)
# IndicTrans's English source vocabulary cannot represent arbitrary non-Latin
# scripts (for example, a Chinese quotation embedded in an English document).
# Such runs are source-owned literals, just like a URL or opaque identifier:
# translating them is neither safe nor possible when a source token is absent
# from the exported CT2 vocabulary.  Latin letters with diacritics are
# deliberately left as prose, because they are normal English-language text.
FOREIGN_SCRIPT_PATTERN = re.compile(
    r"[\u0370-\u052F\u0530-\u058F\u0590-\u08FF\u0900-\u0D7F"
    r"\u0E00-\u1FFF\u2E80-\uA4CF\uAC00-\uD7AF\uF900-\uFAFF]+"
)
MATH_SIGNAL_PATTERN = re.compile(
    r"(?:\\[A-Za-z]+|[=<>±×÷∑∏∫√∞≈≠≤≥^_{}]|\d\s*[+\-*/]\s*\d|"
    r"[A-Za-z]\s*[+\-*/]\s*(?:[A-Za-z]|\d))"
)
WORD_PATTERN = re.compile(r"[A-Za-z]+")
# A display-like equation can be retained as one immutable line only when it
# starts as notation.  Do not use the presence of a TeX command somewhere in a
# short English sentence as evidence that the *whole sentence* is math.
EQUATION_LINE_LEAD_PATTERN = re.compile(
    r"(?:"
    r"\\(?:begin|\[|frac|dfrac|tfrac|sqrt|sum|prod|int|iint|iiint|lim)"
    r"|\$"
    r"|(?:[A-Za-z]{1,3}(?:\([^\n)]{0,120}\))?|\d+(?:\.\d+)?)\s*(?:==|!=|<=|>=|=|<|>|±|×|÷|\+|-|\*|/)"
    r")"
)


def _opaque_symbol_spans(text: str) -> list[tuple[int, int]]:
    """Return indivisible emoji/pictograph sequences that must survive MT.

    SentencePiece can expose a Unicode symbol as a piece that is not present in
    the exported CT2 vocabulary.  Treating it as ordinary language would make
    the CT2 path fail before decoding, or tempt a lossy unknown-token mapping.
    Keep only pictographic/emoji-style symbols (and their joiners, variation
    selectors, and skin-tone modifiers) source-owned through the existing
    URL-proxy contract.  Mathematical and currency symbols are intentionally
    excluded and remain covered by their dedicated handlers.
    """
    spans: list[tuple[int, int]] = []
    index = 0
    while index < len(text):
        category = unicodedata.category(text[index])
        if category != "So":
            index += 1
            continue
        start = index
        index += 1
        while index < len(text):
            codepoint = ord(text[index])
            category = unicodedata.category(text[index])
            if (
                category in {"So", "Mn"}
                or 0x1F3FB <= codepoint <= 0x1F3FF
                or codepoint == 0x200D
                or 0xFE00 <= codepoint <= 0xFE0F
            ):
                index += 1
            else:
                break
        spans.append((start, index))
    return spans


def _is_plain_range_or_hyphenated_word(candidate: str) -> bool:
    """Avoid classifying prose ranges and ordinary compounds as mathematics."""
    numeric_range = r"\d+(?:[.,]\d+)?(?:\s*(?:-|/)\s*\d+(?:[.,]\d+)?)+"
    if bool(
        re.fullmatch(numeric_range, candidate)
        or re.fullmatch(r"[A-Za-z]+(?:-[A-Za-z]+)+", candidate)
        or re.fullmatch(r"\d[\w.,]*(?:[-/+]\s*[\w.,]+)+", candidate)
    ):
        return True
    # The broad operator detector also sees ordinary clauses such as
    # ``it - a brand-new ...``.  A bare operator expression with a multi-letter
    # word and no equality-style operator is prose, not a recoverable formula.
    # Keep compact variable arithmetic (x-y, a + bc) eligible for protection.
    has_equality = any(operator in candidate for operator in ("=", "<", ">", "±", "×", "÷"))
    words = WORD_PATTERN.findall(candidate)
    return not has_equality and any(len(word) > 1 for word in words)


def _is_escaped(text: str, index: int) -> bool:
    backslashes = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        backslashes += 1
        index -= 1
    return bool(backslashes % 2)


def _looks_like_inline_math(body: str) -> bool:
    stripped = body.strip()
    if not stripped or len(stripped) > 1_024:
        return False
    if MATH_SIGNAL_PATTERN.search(stripped):
        return True
    # A variable convention such as $x$ is math; ordinary currency such as
    # $5 and $10 has neither a signal nor this single-letter form.
    return bool(re.fullmatch(r"[A-Za-zα-ωΑ-Ω]", stripped))


def _dollar_math_spans(text: str) -> list[tuple[int, int]]:
    """Find conservative single-dollar math spans, excluding escaped dollars."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    while cursor < len(text):
        opening = text.find("$", cursor)
        if opening < 0:
            break
        if _is_escaped(text, opening) or text.startswith("$$", opening):
            cursor = opening + (2 if text.startswith("$$", opening) else 1)
            continue
        # A currency amount is not TeX math. A later dollar sign in noisy web
        # text must never cause the intervening paragraph to become opaque.
        if opening + 1 < len(text) and text[opening + 1].isdigit():
            cursor = opening + 1
            continue
        closing = opening + 1
        while closing < len(text):
            closing = text.find("$", closing)
            if closing < 0:
                break
            if _is_escaped(text, closing) or text.startswith("$$", closing):
                closing += 1
                continue
            break
        if closing < 0:
            break
        if _looks_like_inline_math(text[opening + 1 : closing]):
            spans.append((opening, closing + 1))
            cursor = closing + 1
        else:
            cursor = opening + 1
    return spans


def _looks_like_equation_line(line: str) -> bool:
    candidate = line.strip()
    if not candidate or len(candidate) > 1_500:
        return False
    # Earlier passes may have already replaced a delimited formula on this
    # line. Never wrap a proxy inside another proxy: restoration order must
    # remain flat and independently verifiable.
    if LITERAL_PROXY_PATTERN.search(candidate):
        return False
    if not MATH_SIGNAL_PATTERN.search(candidate):
        return False
    if not EQUATION_LINE_LEAD_PATTERN.match(candidate):
        return False
    # Natural prose containing an equals sign should remain translatable.  A
    # compact expression may have words such as "where", but not a sentence.
    if len(WORD_PATTERN.findall(candidate)) > 12:
        return False
    return any(symbol in candidate for symbol in ("=", "^", "_", "\\", "∑", "∫", "√"))


def is_equation_line(line: str) -> bool:
    """Public predicate for preserving standalone equations during chunking."""
    return _looks_like_equation_line(line)


def _equation_line_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for line in text.splitlines(keepends=True):
        body_end = start + len(line.rstrip("\r\n"))
        if _looks_like_equation_line(line):
            spans.append((start, body_end))
        start += len(line)
    if start < len(text) and _looks_like_equation_line(text[start:]):
        spans.append((start, len(text)))
    return spans


def find_literal_spans(
    text: str, *, protect_foreign_scripts: bool = False
) -> list[LiteralSpan]:
    """Return priority-ordered, non-overlapping literals that MT must not alter.

    This is the common parser primitive for both MT proxy protection and the
    document manifest. It never normalizes or alters the input.  Set
    ``protect_foreign_scripts`` only for English source text before tokenizing;
    target-language audit code must leave it false so Indic text is not
    misclassified as an opaque foreign literal.
    """
    spans: list[LiteralSpan] = []

    def add_matches(pattern: re.Pattern[str], kind: str) -> None:
        for match in pattern.finditer(text):
            candidate = LiteralSpan(match.start(), match.end(), kind)
            if not any(
                candidate.start < span.end and span.start < candidate.end for span in spans
            ):
                spans.append(candidate)

    # First-match priority resolves nesting: code always wins over formulas or
    # technical entities inside it, and explicit TeX delimiters win over
    # heuristic equation lines.  Opaque network/identifier forms must win over
    # heuristic math: without this ordering, ``?id=42`` in a URL is detected
    # as a bare equation before the full URL can be preserved.
    add_matches(FENCED_CODE_PATTERN, "code")
    add_matches(INLINE_CODE_PATTERN, "code")
    add_matches(MATH_ENVIRONMENT_PATTERN, "math")
    add_matches(DISPLAY_BRACKET_PATTERN, "math")
    add_matches(DISPLAY_DOLLAR_PATTERN, "math")
    add_matches(INLINE_PAREN_PATTERN, "math")
    add_matches(SCIENTIFIC_MEASUREMENT_PATTERN, "math")
    add_matches(SHA_LIKE_PATTERN, "entity")
    add_matches(UUID_PATTERN, "entity")
    add_matches(DATA_URI_PATTERN, "url")
    add_matches(URL_PATTERN, "url")
    add_matches(EMAIL_PATTERN, "url")
    add_matches(TECHNICAL_IDENTIFIER_PATTERN, "entity")
    if protect_foreign_scripts:
        add_matches(FOREIGN_SCRIPT_PATTERN, "entity")
    for start, end in _opaque_symbol_spans(text):
        candidate = LiteralSpan(start, end, "symbol")
        if not any(candidate.start < span.end and span.start < candidate.end for span in spans):
            spans.append(candidate)
    for start, end in _dollar_math_spans(text):
        candidate = LiteralSpan(start, end, "math")
        if not any(candidate.start < span.end and span.start < candidate.end for span in spans):
            spans.append(candidate)
    for start, end in _equation_line_spans(text):
        candidate = LiteralSpan(start, end, "equation")
        if not any(candidate.start < span.end and span.start < candidate.end for span in spans):
            spans.append(candidate)
    add_matches(BARE_TEX_PATTERN, "math")
    for match in BARE_OPERATOR_EXPRESSION_PATTERN.finditer(text):
        if not _is_plain_range_or_hyphenated_word(match.group(0)):
            candidate = LiteralSpan(match.start(), match.end(), "math")
            if not any(candidate.start < span.end and span.start < candidate.end for span in spans):
                spans.append(candidate)
    return sorted(spans, key=lambda span: (span.start, span.end))


def protect_literals(text: str, source_index: int) -> tuple[str, dict[str, str]]:
    """Replace code, math, and technical entities with recoverable URL proxies.

    The ordering matters: code is protected first, then explicit LaTex and
    MathJax forms, then conservative bare equations.  Thus a formula inside a
    code block remains one byte-identical code literal.
    """
    replacements: dict[str, str] = {}
    if LITERAL_PROXY_PATTERN.search(text):
        raise LiteralIntegrityError("Source already contains a reserved literal proxy")

    def replacement(kind: str, original: str) -> str:
        proxy = f"https://ct2-literal.invalid/{kind}/{source_index}-{len(replacements)}"
        replacements[proxy] = original
        return proxy

    protected = text
    for span in reversed(find_literal_spans(text, protect_foreign_scripts=True)):
        protected = (
            protected[: span.start]
            + replacement(span.kind, text[span.start : span.end])
            + protected[span.end :]
        )
    return protected, replacements


def restore_literals(text: str, replacements: dict[str, str]) -> str:
    """Restore literals only when every issued proxy has one valid restoration.

    IndicTransToolkit may restore its model-facing ``<IDn>`` entity back to
    the original URL-shaped proxy *before* this function runs.  Accept that
    already-restored form only when the original literal appears enough times
    to account for every missing proxy; a dropped proxy still fails closed.
    """
    already_restored: Counter[str] = Counter()
    for proxy, original in replacements.items():
        occurrences = text.count(proxy)
        if occurrences == 1:
            text = text.replace(proxy, original, 1)
            continue
        if occurrences == 0:
            already_restored[original] += 1
            continue
        raise LiteralIntegrityError(
            f"Literal proxy integrity failure for {proxy}: expected 1 occurrence, "
            f"found {occurrences}"
        )
    for original, required in already_restored.items():
        if text.count(original) < required:
            raise LiteralIntegrityError(
                f"Literal proxy integrity failure: expected at least {required} restored "
                f"occurrence(s) of {original!r}, found {text.count(original)}"
            )
    unexpected = LITERAL_PROXY_PATTERN.search(text)
    if unexpected:
        raise LiteralIntegrityError(f"Unknown literal proxy in model output: {unexpected.group(0)}")
    return text


def literal_kind_counts(replacements: dict[str, str]) -> Counter[str]:
    """Return count by protected literal type for manifest/reporting."""
    counts: Counter[str] = Counter()
    for proxy in replacements:
        match = re.search(r"/(code|math|equation|entity|url|symbol|value|mixed)/", proxy)
        if match:
            counts[match.group(1)] += 1
    return counts
