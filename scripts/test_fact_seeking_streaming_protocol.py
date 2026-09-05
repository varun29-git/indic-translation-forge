#!/usr/bin/env python3
"""CPU-only transactional test for the streaming build/commit hand-off."""

from __future__ import annotations

import gzip
import json
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import run_fact_seeking_single_target_corpus as legacy
from run_fact_seeking_streaming_worker import _build_checkpoint, _commit_checkpoint


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="fact-seeking-streaming-") as temporary:
        root = Path(temporary)
        input_path = root / "input.parquet"
        pq.write_table(pa.Table.from_pylist([{"text": "What is the capital of France?"}]), input_path)
        model = root / "model"
        model.mkdir()
        (model / "model.bin").write_bytes(b"test-model")
        task: dict[str, object] = {
            "root": str(root / "checkpoint"), "staging": str(root / "checkpoint" / ".output.partial"),
            "output": str(root / "checkpoint" / "output"), "input_path": str(input_path),
            "source_shard_id": "s3://unit-test/source.parquet#rows=0:1",
            "source_identity": {"uri": "s3://unit-test/source.parquet", "etag": "test", "bytes": 1, "row_start": 0, "row_end": 1, "target_language": "hin_Deva"},
            "remote_prefix": "unit-test", "language": "hin_Deva", "max_unit_chars": 320,
            "run_id": "unit-test", "destination_s3_uri": "s3://unit-test/output", "started_at": time.time(),
        }
        Path(str(task["root"])).mkdir()
        _build_checkpoint(task)
        staging = Path(str(task["staging"]))
        language_dir = staging / "hin_Deva"
        language_dir.mkdir()
        rows = pq.read_table(staging / "worklist.parquet").to_pylist()
        with gzip.open(language_dir / "unit_translations.jsonl.gz", "wt", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps({"record_id": row["record_id"], "source": row["text"], "translation": "फ्रांस की राजधानी क्या है?", "immutable_value_repairs": 0}) + "\n")
        (language_dir / "ct2_report.json").write_text(json.dumps({
            "ct2_model_dir": str(model), "source_tokens_per_second_wall": 1.0,
        }), encoding="utf-8")
        old_publish, old_put_json = legacy.publish, legacy.put_json
        try:
            legacy.publish = lambda *args, **kwargs: []
            legacy.put_json = lambda *args, **kwargs: None
            result = _commit_checkpoint(task)
        finally:
            legacy.publish, legacy.put_json = old_publish, old_put_json
        assert result["published_documents"] == 1
        assert (Path(str(task["output"])) / "hin_Deva" / "translated_documents.parquet").is_file()
    print("Fact-Seeking streaming protocol test passed")


if __name__ == "__main__":
    main()
