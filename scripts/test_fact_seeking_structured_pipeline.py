#!/usr/bin/env python3
"""CPU-only integrity test for the Fact-Seeking keyed reconstruction path."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from immutable_values import (
    ImmutableValueError,
    enforce_numeric_value_integrity,
    find_all_numeric_spans,
    find_complex_numeric_spans,
    find_immutable_numeric_spans,
    numeric_value_signature,
    numeric_value_integrity_errors,
    rewrite_english_digit_ordinals,
    separate_numeric_values_for_retry,
)
from literal_protection import find_literal_spans, protect_literals, restore_literals
from indictrans2_ct2_pipeline import (
    _raw_batches,
    _replace_all_immutable_spans,
    _replace_code_spans,
    _split_numeric_fallback_segments,
)
from reassemble_fact_seeking_ct2 import ANSWER_WORDS


SCRIPT_DIR = Path(__file__).resolve().parent


def run(command: list[str]) -> None:
    subprocess.run(command, check=True, cwd=SCRIPT_DIR.parent)


def main() -> None:
    source_values = "The score was 0–0 in 1938; accuracy was 98.5%."
    repaired, repairs = enforce_numeric_value_integrity(
        source_values, "स्कोर 0-1 था 1939 में; सटीकता 97.2% थी।"
    )
    assert repaired == "स्कोर 0–0 था 1938 में; सटीकता 98.5% थी।"
    assert repairs == 3
    assert not numeric_value_integrity_errors(source_values, repaired)
    reordered, reordered_repairs = enforce_numeric_value_integrity(
        "Use 2/2/2 on 2024-05-01.", "2024-05-01 पर 2/2/2 का उपयोग करें।"
    )
    assert reordered == "2024-05-01 पर 2/2/2 का उपयोग करें।"
    assert reordered_repairs == 0
    reformatted, reformatted_repairs = enforce_numeric_value_integrity(
        "Accuracy was 98.5% at 04:30.", "सटीकता 98. 5% थी और समय 4.30 था।"
    )
    assert reformatted == "सटीकता 98.5% थी और समय 04:30 था।"
    assert reformatted_repairs == 2
    verbalized_time, verbalized_repairs = enforce_numeric_value_integrity(
        "The flight moved at 05:45.", "ফ্লাইটটি 5টা 45 মিনিটে চলে।"
    )
    assert verbalized_time == "ফ্লাইটটি 05:45 মিনিটে চলে।"
    assert verbalized_repairs == 1
    verbalized_range, range_repairs = enforce_numeric_value_integrity(
        "June 15–17, 1864", "1864 সালে 15 থেকে 17 জুন"
    )
    assert verbalized_range == "1864 সালে 15–17 জুন"
    assert range_repairs == 1
    compact_range, compact_range_repairs = enforce_numeric_value_integrity(
        "June 15–17, 1864", "जून 15-17,1864"
    )
    assert compact_range == "जून 15–17, 1864"
    assert compact_range_repairs == 1
    no_number_source, unsupported_number_repairs = enforce_numeric_value_integrity(
        "Which river is longest?", "कौन सी नदी 7 सबसे लंबी है?"
    )
    assert no_number_source == "कौन सी नदी सबसे लंबी है?"
    assert unsupported_number_repairs == 1
    assert rewrite_english_digit_ordinals("The 10th, 107th and 108th units.") == (
        "The tenth, one hundred seventh and one hundred eighth units."
    )
    assert rewrite_english_digit_ordinals("Keep malformed 11st unchanged.") == (
        "Keep malformed 11st unchanged."
    )
    calendar_source = "August 31 - September 1, 1862"
    assert numeric_value_signature(calendar_source) == ("31", "1", "1862")
    try:
        enforce_numeric_value_integrity("The score was 0–0.", "स्कोर अज्ञात था।")
    except ImmutableValueError:
        pass
    else:
        raise AssertionError("Missing numeric values must fail closed")
    retry_source = separate_numeric_values_for_retry(
        "The 10th value is `x2=7`, while $y=3$ and score 0–0 remain exact."
    )
    assert " 10 th" in retry_source
    assert "`x2=7`" in retry_source and "$y=3$" in retry_source
    literal_source = "Use `x += 1`, $E=mc^2$, and 15α-OH-DHEA-S."
    protected, literal_map = protect_literals(literal_source, 3)
    assert restore_literals(protected, literal_map) == literal_source
    kinds = [span.kind for span in find_literal_spans(literal_source)]
    assert kinds.count("code") == 1 and kinds.count("math") == 1 and kinds.count("entity") == 1
    complex_values = " ".join(
        "98.5% $1,250.75 0–0 2024-05-01 04:30 -3.5e-4 1938 10th"[
            span.start:span.end
        ]
        for span in find_complex_numeric_spans(
            "98.5% $1,250.75 0–0 2024-05-01 04:30 -3.5e-4 1938 10th"
        )
    )
    assert complex_values == "98.5% $1,250.75 0–0 2024-05-01 04:30 -3.5e-4"
    numeric_source = "The 10th unit arrived in 1938 with 98.5%."
    assert [
        numeric_source[span.start:span.end] for span in find_all_numeric_spans(numeric_source)
    ] == ["10th", "1938", "98.5%"]
    assert [
        numeric_source[span.start:span.end]
        for span in find_immutable_numeric_spans(numeric_source)
    ] == ["1938", "98.5%"]
    fallback_layout, fallback_prose = _split_numeric_fallback_segments(
        "The 10th unit scored 98.5% in 1938."
    )
    assert fallback_prose == ["The 10th unit scored", "in", "."]
    assert [value for kind, value in fallback_layout if kind == "static"] == [" ", "98.5%", " ", " ", "1938"]
    with tempfile.TemporaryDirectory(prefix="fact-seeking-keyed-reader-") as temporary:
        keyed_path = Path(temporary) / "keyed.parquet"
        pq.write_table(pa.Table.from_pylist([{
            "record_id": "whitespace-id", "text": "  Preserve exact boundary spaces.  "
        }]), keyed_path)
        keyed_raw, keyed_ids = next(_raw_batches(keyed_path, 320, 8, "record_id"))
        assert keyed_raw == ["  Preserve exact boundary spaces.  "]
        assert keyed_ids == ["whitespace-id"]
    scientific_source = "A. (3,100.7 ± 1,850.4) × 10⁻⁴ T"
    scientific_literals = [
        scientific_source[span.start:span.end] for span in find_literal_spans(scientific_source)
    ]
    assert scientific_literals == ["(3,100.7 ± 1,850.4) × 10⁻⁴ T"]
    assert "⁻⁴" in [
        scientific_source[span.start:span.end]
        for span in find_all_numeric_spans(scientific_source)
    ]
    fractional_source = "The score was 26½ to 13½ with x₁ and 10⁻⁴."
    assert [
        fractional_source[span.start:span.end]
        for span in find_all_numeric_spans(fractional_source)
    ] == ["26½", "13½", "₁", "10", "⁻⁴"]
    with tempfile.TemporaryDirectory(prefix="fact-seeking-integrity-") as temporary:
        root = Path(temporary)
        input_path = root / "source.parquet"
        worklist = root / "worklist.parquet"
        documents = root / "documents.parquet"
        report = root / "build.json"
        results = root / "results.jsonl.gz"
        source_text = (
            "Question: Which choice is correct?\n"
            "In May-June 1938, which unit changed?\n"
            "For $E=mc^2$, evaluate the relation.\n"
            "A technical value is C-130H2.5.\n"
            "The 10th squadron used F-16 C/D Block 52+ aircraft.\n"
            "Example code: ```python\n"
            "print(2 + 2)\n"
            "``` then explain the result.\n"
            "```python\n"
            "x = 2/2/2\n"
            "```\n"
            "- Preserve this bullet\n"
            "A. Alpha\n"
            "B. Beta\n"
            "Answer: B\n"
        )
        pq.write_table(pa.Table.from_pylist([{
            "sequence_id": 17,
            "text": source_text,
            "source_uuid": "unit-test-uuid",
            "source_metadata": "{\"preserve\":true}",
        }]), input_path)
        run([
            sys.executable, str(SCRIPT_DIR / "build_fact_seeking_structured_worklist.py"),
            "--input-path", str(input_path), "--worklist-output", str(worklist),
            "--documents-output", str(documents), "--report-output", str(report),
            "--source-shard-id", "s3://bucket/fact-seeking/part_000017.parquet",
        ])
        build = json.loads(report.read_text(encoding="utf-8"))
        assert build["source_roundtrip_documents"] == 1
        document = pq.read_table(documents).to_pylist()[0]
        assert document["text"] == source_text
        assert document["sequence_id"] == 17
        assert document["source_metadata"] == "{\"preserve\":true}"
        assert document["source_record_id"].endswith(":0")
        worklist_rows = pq.read_table(worklist).to_pylist()
        worklist_texts = [row["text"] for row in worklist_rows]
        assert "In May-June 1938, which unit changed?" in worklist_texts
        assert "The 10th squadron used" in worklist_texts
        assert all("$E=mc^2$" not in value for value in worklist_texts)
        assert all("C-130H2.5" not in value for value in worklist_texts)
        layout = json.loads(document["layout_json"])
        static_texts = [str(part.get("text", "")) for part in layout if part["type"] == "static"]
        assert "$E=mc^2$, " in static_texts
        assert any(value.startswith("C-130H2.5") for value in static_texts)
        assert all("$E=mc^2$" not in value for value in worklist_texts)
        assert all("x = 2/2/2" not in row["text"] for row in worklist_rows)
        assert any("Example code" in row["text"] for row in worklist_rows)
        primary_unit, primary_map = _replace_code_spans(
            "In 1938, use $E=mc^2$ and C-130H2.5.", 9
        )
        assert "1938" in primary_unit and "$E=mc^2$" not in primary_unit
        assert restore_literals(primary_unit, primary_map) == (
            "In 1938, use $E=mc^2$ and C-130H2.5."
        )
        protected_unit, protected_map = _replace_all_immutable_spans(
            "In 1938, use $E=mc^2$ and C-130H2.5.", 9
        )
        assert "1938" not in protected_unit and "$E=mc^2$" not in protected_unit
        assert restore_literals(protected_unit, protected_map) == (
            "In 1938, use $E=mc^2$ and C-130H2.5."
        )
        with gzip.open(results, "wt", encoding="utf-8") as handle:
            for row in pq.read_table(worklist).to_pylist():
                handle.write(json.dumps({
                    "record_id": row["record_id"], "source": row["text"],
                    "translation": f"translated::{row['text']}",
                    "immutable_value_repairs": 0,
                }) + "\n")
        for language, answer_header in ANSWER_WORDS.items():
            output = root / f"output-{language}.parquet"
            reassembly = root / f"reassembly-{language}.json"
            run([
                sys.executable, str(SCRIPT_DIR / "reassemble_fact_seeking_ct2.py"),
                "--documents-path", str(documents), "--worklist-path", str(worklist),
                "--results-path", str(results), "--target-language", language,
                "--output-path", str(output), "--report-path", str(reassembly),
            ])
            rendered = pq.read_table(output).to_pylist()[0]
            assert rendered["text"] == source_text
            assert rendered["sequence_id"] == 17
            assert rendered["source_metadata"] == "{\"preserve\":true}"
            assert "A." in rendered["translation"] and "B." in rendered["translation"]
            assert "- translated::Preserve this bullet" in rendered["translation"]
            assert f"{answer_header} B translated::Beta" in rendered["translation"]
            assert "```python\nx = 2/2/2\n```" in rendered["translation"]
            assert "```python\nprint(2 + 2)\n```" in rendered["translation"]
        print("Fact-Seeking structured integrity test passed")


if __name__ == "__main__":
    main()
