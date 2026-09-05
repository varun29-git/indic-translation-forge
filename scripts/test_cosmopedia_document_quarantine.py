#!/usr/bin/env python3
"""CPU-only regression test for complete-document translation quarantine."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from run_cosmopedia_v2_l4_assignment import clear_verified_failed_staging


ROOT = Path(__file__).resolve().parent


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="cosmopedia-quarantine-") as temporary:
        root = Path(temporary)
        documents = [
            {"document_id": 1, "source_text": "Clean source.", "source_sha256": digest("Clean source."), "parser_version": "test"},
            {"document_id": 2, "source_text": "Failed source.", "source_sha256": digest("Failed source."), "parser_version": "test"},
        ]
        spans = [
            {"document_id": 1, "span_id": 0, "kind": "prose", "source_text": "Clean source.", "source_sha256": digest("Clean source.")},
            {"document_id": 2, "span_id": 0, "kind": "prose", "source_text": "Failed source.", "source_sha256": digest("Failed source.")},
        ]
        translations = [
            {"document_id": 1, "span_id": 0, "source_sha256": digest("Clean source."), "translation": "साफ़ स्रोत।", "fallback_reason": None},
            {"document_id": 2, "span_id": 0, "source_sha256": digest("Failed source."), "translation": "", "fallback_reason": "literal_restore_failure"},
        ]
        pq.write_table(pa.Table.from_pylist(documents), root / "documents.parquet")
        pq.write_table(pa.Table.from_pylist(spans), root / "spans.parquet")
        pq.write_table(pa.Table.from_pylist(translations), root / "translations.parquet")
        output, report, manifest = root / "translated.parquet", root / "report.json", root / "quarantine.jsonl"
        subprocess.run([
            sys.executable, str(ROOT / "reassemble_translation_spans.py"),
            "--documents-path", str(root / "documents.parquet"), "--spans-path", str(root / "spans.parquet"),
            "--translations-path", str(root / "translations.parquet"), "--output-path", str(output),
            "--report-path", str(report), "--quarantine-manifest-path", str(manifest),
        ], check=True)
        published = pq.read_table(output).to_pylist()
        assert [row["document_id"] for row in published] == [1]
        assert published[0]["translation"] == "साफ़ स्रोत।"
        result = json.loads(report.read_text(encoding="utf-8"))
        assert result["source_documents"] == 2
        assert result["published_documents"] == 1
        assert result["quarantined_documents"] == 1
        assert result["source_fallbacks"] == 1
        record = json.loads(manifest.read_text(encoding="utf-8"))
        assert record["document_id"] == 2
        assert record["reasons"] == [{"span_id": 0, "reason": "literal_restore_failure"}]

        # A retry can remove only local worker staging that failed before its
        # atomic per-shard commit.  The language parent itself is intentional:
        # it mirrors the production output layout.
        outputs = root / "outputs"
        failed = outputs / "language=hin_Deva" / ".shard=test.partial"
        failed.mkdir(parents=True)
        (failed / "_FAILURE.json").write_text(
            json.dumps({"status": "failed", "recoverable": True}), encoding="utf-8"
        )
        (failed / "uncommitted.parquet").write_bytes(b"not published")
        clear_verified_failed_staging(outputs)
        assert not failed.exists()
        assert outputs.exists()
    print("cosmopedia document quarantine checks passed")


if __name__ == "__main__":
    main()
