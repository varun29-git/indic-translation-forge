#!/usr/bin/env python3
"""Audit complete Indic translation documents without mutating their text.

This is intentionally an audit, not a normalizer.  It catches corruption that
must not reach a training corpus while preserving the model's original output
for review and reproducibility.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable

import pyarrow as pa
import pyarrow.parquet as pq

from glossary_constraints import GlossaryMatcher
from indic_runtime import load_indic_nlp
from immutable_values import ENGLISH_ORDINAL_PATTERN, find_all_numeric_spans, numeric_value_integrity_errors
from literal_protection import find_literal_spans


LANGUAGE_INFO = {
    "hin_Deva": ("hi", (0x0900, 0x097F)),
    "mar_Deva": ("mr", (0x0900, 0x097F)),
    "san_Deva": ("sa", (0x0900, 0x097F)),
    "ben_Beng": ("bn", (0x0980, 0x09FF)),
    "asm_Beng": ("as", (0x0980, 0x09FF)),
    "guj_Gujr": ("gu", (0x0A80, 0x0AFF)),
    "pan_Guru": ("pa", (0x0A00, 0x0A7F)),
    "kan_Knda": ("kn", (0x0C80, 0x0CFF)),
    "mal_Mlym": ("ml", (0x0D00, 0x0D7F)),
    "tam_Taml": ("ta", (0x0B80, 0x0BFF)),
    "tel_Telu": ("te", (0x0C00, 0x0C7F)),
    "ory_Orya": ("or", (0x0B00, 0x0B7F)),
}
UNRESTORED_MARKER = re.compile(r"https?://ct2-(?:term|code|list)\.invalid/|https?://ct2-literal\.invalid/|<\s*(?:ID|आईडी)\s*\d+\s*>")
ASCII_WORD = re.compile(r"[A-Za-z]{3,}")
ASCII_COPY_RUN = re.compile(r"\b(?:[A-Za-z]{3,}\s+){3,}[A-Za-z]{3,}\b")
MARKDOWN_STRUCTURE = re.compile(
    r"(?m)(?:^[ \t]*(?:#{1,6}|>{1,3}|[-*+]|\d+[.)])(?=\s)|={2,6}|\[\[|\]\]|\{\{|\}\}|'''|''|\*\*|__|~~|[-=]{5,})"
)
SOURCE_ANSWER_PREFIX = re.compile(r"(?im)^(?:answer|solution|explanation)\s*:\s*")
ANSWER_HEADERS = {
    "hin_Deva": "उत्तरः", "ben_Beng": "উত্তর:", "tam_Taml": "பதில்:",
    "guj_Gujr": "જવાબ:", "mal_Mlym": "ഉത്തരം:", "tel_Telu": "సమాధానం:",
    "mar_Deva": "उत्तर:", "kan_Knda": "ಉತ್ತರ:", "ory_Orya": "ଉତ୍ତର:",
    "pan_Guru": "ਉੱਤਰ:",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    parser.add_argument("--examples-path", type=Path)
    parser.add_argument(
        "--quarantine-output-path",
        type=Path,
        help="Write a schema-identical Parquet containing only documents that pass fatal integrity checks.",
    )
    parser.add_argument(
        "--quarantine-manifest-path",
        type=Path,
        help="Append one JSONL record per document withheld by this audit.",
    )
    parser.add_argument(
        "--glossary",
        type=Path,
        help="Approved target terms to audit for coverage; never used to rewrite output.",
    )
    parser.add_argument("--target-language", default="hin_Deva", choices=sorted(LANGUAGE_INFO))
    parser.add_argument("--min-target-script-ratio", type=float, default=0.60)
    parser.add_argument("--max-examples", type=int, default=200)
    parser.add_argument(
        "--numeric-policy",
        choices=("strict", "protected_nonordinal"),
        default="strict",
        help="Use protected_nonordinal when per-unit numeric preservation is enforced but answer reconstruction may repeat a selected value.",
    )
    parser.add_argument("--fail-on-script-anomaly", action="store_true")
    return parser.parse_args()


def load_approved_glossary(path: Path | None, target_language: str) -> list[dict[str, str]]:
    if path is None:
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    terms = payload.get(target_language, [])
    if not isinstance(terms, list):
        raise ValueError(f"Glossary entry for {target_language} must be a list")
    approved: list[dict[str, str]] = []
    seen: set[str] = set()
    for term in terms:
        if not isinstance(term, dict) or term.get("approved") is not True:
            continue
        source, target = str(term.get("source", "")).strip(), str(term.get("target", "")).strip()
        key = source.casefold()
        if not source or not target or key in seen:
            continue
        seen.add(key)
        approved.append({"source": source, "target": target})
    return approved


def _remove_once(text: str, literal: str) -> str:
    return text.replace(literal, "", 1)


def _strip_fact_seeking_answer_headers(source: str, translation: str, target_language: str) -> tuple[str, str]:
    """Remove only deliberately localized answer headers for literal matching."""
    source_without_header = SOURCE_ANSWER_PREFIX.sub("", source)
    target_without_header = re.sub(
        rf"(?m)^{re.escape(ANSWER_HEADERS[target_language])}\s*", "", translation
    )
    return source_without_header, target_without_header


def _script_ratio(text: str, interval: tuple[int, int]) -> tuple[float, int, int]:
    letters = [character for character in text if unicodedata.category(character).startswith("L")]
    target_letters = sum(interval[0] <= ord(character) <= interval[1] for character in letters)
    return (target_letters / len(letters) if letters else 1.0), target_letters, len(letters)


def _remove_source_owned_foreign_runs(source: str, translation: str, interval: tuple[int, int]) -> str:
    """Leave source-owned foreign quotations/literals out of target-script QA.

    The source corpus can legitimately contain a quoted non-Latin string. It
    is immutable source material, so an exact copy in the target is permitted.
    Everything else in an unexpected alphabet is a model-output leak.
    """
    runs: list[str] = []
    begin: int | None = None
    for index, character in enumerate(source + " "):
        name = unicodedata.name(character, "")
        foreign_letter = (
            unicodedata.category(character).startswith("L")
            and not (interval[0] <= ord(character) <= interval[1])
            and "LATIN" not in name
        )
        if foreign_letter and begin is None:
            begin = index
        elif not foreign_letter and begin is not None:
            runs.append(source[begin:index])
            begin = None
    result = translation
    for run in sorted(runs, key=len, reverse=True):
        result = _remove_once(result, run)
    return result


def _unexpected_foreign_letters(source: str, translation: str, interval: tuple[int, int]) -> list[str]:
    examined = _remove_source_owned_foreign_runs(source, translation, interval)
    found: list[str] = []
    for character in examined:
        if not unicodedata.category(character).startswith("L"):
            continue
        name = unicodedata.name(character, "")
        if interval[0] <= ord(character) <= interval[1] or "LATIN" in name:
            continue
        label = f"U+{ord(character):04X} {name or 'UNNAMED'}"
        if label not in found:
            found.append(label)
    return found


def _structure_failures(source: str, translation: str) -> list[str]:
    """Verify parser-owned Markdown delimiters survived final reassembly."""
    expected = Counter(MARKDOWN_STRUCTURE.findall(source))
    observed = Counter(MARKDOWN_STRUCTURE.findall(translation))
    return [
        f"missing structural delimiter: expected {count}, found {observed[token]}: {token!r}"
        for token, count in sorted(expected.items())
        if observed[token] < count
    ]


def protected_nonordinal_numeric_errors(source: str, translation: str) -> list[str]:
    """Confirm source-owned non-ordinal numeric spans survived reassembly.

    This policy is for a pipeline with per-unit value preservation and
    intentionally translated digit ordinals. It requires every source factual
    value to occur in the final text; it permits a repeated target value because
    Fact-Seeking answer reconstruction may append the selected option body.
    """
    expected = Counter(
        source[span.start:span.end]
        for span in find_all_numeric_spans(source)
        if not ENGLISH_ORDINAL_PATTERN.fullmatch(source[span.start:span.end])
    )
    errors: list[str] = []
    for value, required in sorted(expected.items()):
        # Digit boundaries avoid treating ``1`` in ``10`` as preservation.
        left_boundary = "" if value.startswith(("+", "-", "−")) else r"(?<!\d)"
        pattern = re.compile(rf"{left_boundary}{re.escape(value)}(?!\d)")
        observed = len(pattern.findall(translation))
        if observed < required:
            errors.append(f"protected numeric value missing: expected {required}, found {observed}: {value}")
    return errors


def audit_document(
    source: str,
    translation: str,
    interval: tuple[int, int],
    sentence_splitter: Callable[[str], list[str]],
    tokenizer: Callable[[str], list[str]],
    min_script_ratio: float,
    glossary_matcher: GlossaryMatcher,
    target_language: str,
    numeric_policy: str,
) -> dict[str, object]:
    source_for_literal_audit, translation_for_literal_audit = _strip_fact_seeking_answer_headers(
        source, translation, target_language
    )
    source_literals = [
        source_for_literal_audit[span.start : span.end]
        for span in find_literal_spans(source_for_literal_audit)
    ]
    restored_translation = translation_for_literal_audit
    literal_failures: list[str] = []
    unexpected_literal_like: list[str] = []
    source_literal_counts = Counter(source_literals)
    for literal in sorted(source_literal_counts):
        expected_count = source_literal_counts[literal]
        # The source literal is required to survive verbatim. Do not rediscover
        # it with a target-side regex: reassembly can legitimately place an
        # immutable value beside Indic prose, where Python's Unicode ``\\w``
        # boundary would hide an otherwise intact literal such as ``mid-1800s``.
        observed_count = translation_for_literal_audit.count(literal)
        if observed_count < expected_count:
            literal_failures.append(f"expected {expected_count}, found {observed_count}: {literal[:100]}")
    # Strip only source-confirmed literals before script/punctuation diagnostics.
    # Target-derived "literal-like" forms are no longer a useful signal here:
    # valid Indic prose can occur immediately next to an immutable source span.
    for literal in sorted(source_literals, key=len, reverse=True):
        restored_translation = _remove_once(restored_translation, literal)
    source_prose = source
    for literal in sorted(source_literals, key=len, reverse=True):
        source_prose = _remove_once(source_prose, literal)
    source_terminal = source_prose.rstrip()
    target_terminal = restored_translation.rstrip()
    terminal_punctuation_anomaly = bool(
        source_terminal.endswith((".", "!", "?", "…"))
        and target_terminal
        and not target_terminal.endswith((".", "!", "?", "…", "।"))
    )
    ratio, target_letters, all_letters = _script_ratio(restored_translation, interval)
    wrong_script = all_letters >= 20 and ratio < min_script_ratio
    untranslated = len(ASCII_WORD.findall(source_prose)) >= 10 and source_prose.strip() == restored_translation.strip()
    copied_english_runs = ASCII_COPY_RUN.findall(restored_translation)
    unexpected_foreign_letters = _unexpected_foreign_letters(
        source_for_literal_audit, translation_for_literal_audit, interval
    )
    structure_failures = _structure_failures(source_for_literal_audit, translation_for_literal_audit)
    controls = [f"U+{ord(character):04X}" for character in translation if unicodedata.category(character) == "Cc" and character not in "\n\t\r"]
    try:
        sentence_count = len(sentence_splitter(restored_translation)) if restored_translation.strip() else 0
    except Exception as error:  # Diagnostics must not mask translation integrity checks.
        sentence_count = None
        sentence_error = str(error)
    else:
        sentence_error = None
    try:
        token_count = len(tokenizer(restored_translation)) if restored_translation.strip() else 0
    except Exception as error:  # This remains diagnostic, not a text rewrite path.
        token_count = None
        token_error = str(error)
    else:
        token_error = None
    glossary_occurrences = 0
    glossary_missing: list[str] = []
    for term in glossary_matcher.find(source_prose):
        glossary_occurrences += 1
        # This is a review signal, not a failure: Hindi inflection or a valid
        # contextual paraphrase need not contain the bare canonical form.
        if term["target"] not in restored_translation:
            glossary_missing.append(term["source"])
    return {
        "unrestored_marker": bool(UNRESTORED_MARKER.search(translation)),
        "literal_failures": literal_failures,
        "unexpected_literal_like": unexpected_literal_like,
        "non_nfc": translation != unicodedata.normalize("NFC", translation),
        "unexpected_control_characters": controls,
        "target_script_ratio": ratio,
        "target_script_letters": target_letters,
        "alphabetic_letters": all_letters,
        "script_anomaly": wrong_script,
        "unexpected_foreign_script_letters": unexpected_foreign_letters,
        "untranslated_prose": untranslated,
        "untranslated_english_runs": copied_english_runs,
        "structure_failures": structure_failures,
        "terminal_punctuation_anomaly": terminal_punctuation_anomaly,
        "indicnlp_sentence_count": sentence_count,
        "indicnlp_sentence_error": sentence_error,
        "indicnlp_token_count": token_count,
        "indicnlp_token_error": token_error,
        "glossary_source_occurrences": glossary_occurrences,
        "glossary_canonical_target_missing": glossary_missing,
        "numeric_value_integrity_errors": (
            numeric_value_integrity_errors(source, translation)
            if numeric_policy == "strict"
            else protected_nonordinal_numeric_errors(source, translation)
        ),
    }


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.min_target_script_ratio <= 1.0:
        raise ValueError("--min-target-script-ratio must be in [0, 1]")
    sentence_tokenize, indic_tokenize = load_indic_nlp()
    language, interval = LANGUAGE_INFO[args.target_language]
    glossary = load_approved_glossary(args.glossary, args.target_language)
    glossary_matcher = GlossaryMatcher(glossary)
    table = pq.read_table(args.input_path)
    required = {"source_text", "translation"}
    if missing := required - set(table.column_names):
        raise ValueError(f"Input is missing columns: {sorted(missing)}")
    failures: Counter[str] = Counter()
    examples: list[dict[str, object]] = []
    passed_rows: list[dict[str, object]] = []
    quarantined_rows: list[dict[str, object]] = []
    documents = 0
    # Keep complete rows so quarantine output preserves the original schema and
    # every non-translation field byte-for-byte.
    for row in table.to_pylist():
        source, translation = str(row["source_text"]), str(row["translation"])
        audit = audit_document(
            source,
            translation,
            interval,
            lambda text: sentence_tokenize.sentence_split(text, lang=language),
            lambda text: indic_tokenize.trivial_tokenize(text, lang=language),
            args.min_target_script_ratio,
            glossary_matcher,
            args.target_language,
            args.numeric_policy,
        )
        documents += 1
        fatal = (
            audit["unrestored_marker"]
            or bool(audit["literal_failures"])
            or bool(audit["numeric_value_integrity_errors"])
            or bool(audit["unexpected_control_characters"])
            or audit["untranslated_prose"]
            or audit["script_anomaly"]
            or bool(audit["unexpected_foreign_script_letters"])
            or bool(audit["untranslated_english_runs"])
            or bool(audit["structure_failures"])
        )
        suspicious = bool(
            audit["script_anomaly"]
            or audit["non_nfc"]
            or audit["unexpected_literal_like"]
        )
        if fatal:
            failures["fatal_documents"] += 1
            quarantined_rows.append({
                "document_id": row.get("document_id"),
                "phase": "post_reassembly_integrity_audit",
                "reasons": {
                    "unrestored_marker": bool(audit["unrestored_marker"]),
                    "literal_failures": audit["literal_failures"],
                    "numeric_value_integrity_errors": audit["numeric_value_integrity_errors"],
                    "unexpected_control_characters": audit["unexpected_control_characters"],
                    "untranslated_prose": bool(audit["untranslated_prose"]),
                    "unexpected_foreign_script_letters": audit["unexpected_foreign_script_letters"],
                    "untranslated_english_runs": audit["untranslated_english_runs"],
                    "structure_failures": audit["structure_failures"],
                },
            })
        else:
            passed_rows.append(row)
        if suspicious:
            failures["suspicious_documents"] += 1
        for key in ("unrestored_marker", "script_anomaly", "non_nfc", "untranslated_prose", "terminal_punctuation_anomaly"):
            failures[key] += int(bool(audit[key]))
        failures["unexpected_foreign_script_letters"] += len(audit["unexpected_foreign_script_letters"])
        failures["untranslated_english_runs"] += len(audit["untranslated_english_runs"])
        failures["structure_failures"] += len(audit["structure_failures"])
        failures["literal_failures"] += len(audit["literal_failures"])
        failures["unexpected_literal_like"] += len(audit["unexpected_literal_like"])
        failures["unexpected_control_characters"] += len(audit["unexpected_control_characters"])
        failures["glossary_source_occurrences"] += int(audit["glossary_source_occurrences"])
        failures["glossary_canonical_target_missing"] += len(audit["glossary_canonical_target_missing"])
        failures["numeric_value_integrity_errors"] += len(audit["numeric_value_integrity_errors"])
        if (fatal or suspicious) and len(examples) < args.max_examples:
            examples.append({"document_id": row.get("document_id"), "audit": audit, "source": source[:500], "translation": translation[:500]})
    if args.quarantine_output_path is not None and args.quarantine_manifest_path is None:
        raise ValueError("--quarantine-output-path requires --quarantine-manifest-path")
    if args.quarantine_output_path is not None:
        output_path = args.quarantine_output_path.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(passed_rows, schema=table.schema), output_path, compression="zstd")
        manifest_path = args.quarantine_manifest_path.resolve()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("a", encoding="utf-8") as handle:
            for item in quarantined_rows:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    status = "failed" if ((failures["fatal_documents"] and args.quarantine_output_path is None) or (args.fail_on_script_anomaly and failures["script_anomaly"])) else "passed"
    report = {
        "status": status,
        "input": str(args.input_path.resolve()),
        "documents": documents,
        "target_language": args.target_language,
        "min_target_script_ratio": args.min_target_script_ratio,
        "approved_glossary_terms": len(glossary),
        "numeric_policy": args.numeric_policy,
        "failure_counts": dict(failures),
        "published_documents": len(passed_rows) if args.quarantine_output_path is not None else documents,
        "quarantined_documents": len(quarantined_rows),
        "remaining_fatal_documents": 0 if args.quarantine_output_path is not None else failures["fatal_documents"],
        "policy": "audit-only: no text normalization or rewriting; unresolved proxies, literal loss, numeric-value changes, control characters, foreign-script leaks, copied English runs, broken Markdown delimiters, and untranslated prose are fatal",
    }
    report_path = args.report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.examples_path:
        examples_path = args.examples_path.resolve()
        examples_path.parent.mkdir(parents=True, exist_ok=True)
        examples_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in examples), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    if status != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
