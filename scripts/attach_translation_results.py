#!/usr/bin/env python3
"""Attach ordered RoPE JSONL results to a lossless MT worklist.

The source string in every model result must exactly equal its assigned worklist
row. This catches reordering, accidental re-chunking, and partial output before
any translated text can enter a document reassembly.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worklist-path", type=Path, required=True)
    parser.add_argument("--results-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    return parser.parse_args()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    args = parse_args()
    worklist = pq.read_table(args.worklist_path).to_pylist()
    worklist_columns = set(pq.ParquetFile(args.worklist_path).schema_arrow.names)
    if "unit_id" in worklist_columns:
        key_column = "unit_id"
    elif "span_id" in worklist_columns:
        key_column = "span_id"
    else:
        raise ValueError("Worklist must contain either unit_id or span_id")
    required = {"document_id", key_column, "text", "source_sha256"}
    if missing := required - worklist_columns:
        raise ValueError(f"Worklist missing columns: {sorted(missing)}")
    schema = pa.schema(
        [
            ("document_id", pa.int64()),
            (key_column, pa.int32()),
            ("source_sha256", pa.string()),
            ("translation", pa.string()),
            ("translation_sha256", pa.string()),
            ("fallback_reason", pa.string()),
        ]
    )
    output = args.output_path.resolve()
    report = args.report_path.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    with gzip.open(args.results_path, "rt", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= len(worklist):
                raise RuntimeError("Model emitted more rows than the worklist")
            result = json.loads(line)
            assignment = worklist[index]
            source = result.get("source")
            translation = result.get("translation")
            if source != assignment["text"]:
                raise RuntimeError(f"Source mismatch at worklist row {index}")
            if not isinstance(translation, str):
                raise RuntimeError(f"Missing string translation at worklist row {index}")
            rows.append(
                {
                    "document_id": assignment["document_id"],
                    key_column: assignment[key_column],
                    "source_sha256": assignment["source_sha256"],
                    "translation": translation,
                    "translation_sha256": sha256_text(translation),
                    "fallback_reason": result.get("fallback_reason"),
                }
            )
    if len(rows) != len(worklist):
        raise RuntimeError(f"Model emitted {len(rows)} rows; expected {len(worklist)}")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), output, compression="zstd")
    result = {
        "status": "completed",
        "worklist_rows": len(worklist),
        "key_column": key_column,
        "results_path": str(args.results_path.resolve()),
        "output": str(output),
    }
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
