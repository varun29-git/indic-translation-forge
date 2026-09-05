#!/usr/bin/env python3
"""Prepare lossless Cosmopedia checkpoints on CPU and publish immutable worklists."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import time
import traceback
import uuid
from pathlib import Path

import boto3
import pyarrow as pa
import pyarrow.parquet as pq

from cosmopedia_decoupled_common import (
    FINAL_MARKER, LANGUAGES, PREPARED_MARKER, TRANSLATED_MARKER, artifact_manifest,
    checkpoint_identity, final_prefix, get_json, list_marker_keys, marker_matches,
    marker_task_root, parse_s3_uri, put_json, sha256, task_prefix, upload_artifacts,
)


PREPARED_FILES = (
    "documents.parquet", "source_spans.parquet", "sentence_worklist.parquet",
    "parse_report.json", "worklist_report.json", "quarantine_manifest.jsonl",
)


def run_module(name: str, argv: list[str]) -> None:
    module = importlib.import_module(name)
    old = sys.argv[:]
    try:
        sys.argv = [name, *argv]
        module.main()
    finally:
        sys.argv = old


def backlog(client, bucket: str, language_prefix: str) -> int:
    ready = {marker_task_root(key, PREPARED_MARKER) for key in list_marker_keys(client, bucket, language_prefix, PREPARED_MARKER)}
    done = {marker_task_root(key, TRANSLATED_MARKER) for key in list_marker_keys(client, bucket, language_prefix, TRANSLATED_MARKER)}
    return len(ready - done)


def ensure_source(client, bucket: str, item: dict[str, object], inputs: Path) -> Path:
    local = inputs / Path(str(item["path"])).name
    expected_bytes, expected_hash = int(item["bytes"]), str(item["sha256"])
    if local.is_file() and local.stat().st_size == expected_bytes and sha256(local) == expected_hash:
        return local
    local.unlink(missing_ok=True)
    partial = local.with_suffix(local.suffix + f".{uuid.uuid4().hex}.partial")
    client.download_file(bucket, str(item["s3_key"]), str(partial))
    if partial.stat().st_size != expected_bytes or sha256(partial) != expected_hash:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"source identity mismatch: s3://{bucket}/{item['s3_key']}")
    os.replace(partial, local)
    return local


def prepare_checkpoint(
    client, stage_bucket: str, stage_base: str, destination_bucket: str,
    destination_prefix: str, run_id: str, identity: dict[str, object], checkpoint: str,
    batch: pa.RecordBatch, work_root: Path, max_prose_chars: int,
) -> str:
    remote_task = task_prefix(stage_base, identity, checkpoint)
    final_task = final_prefix(destination_prefix, run_id, identity, checkpoint)
    final = get_json(client, destination_bucket, f"{final_task}/{FINAL_MARKER}")
    if final is not None:
        if not marker_matches(final, "completed", identity):
            raise RuntimeError(f"conflicting final marker: s3://{destination_bucket}/{final_task}/{FINAL_MARKER}")
        return "skipped_final"
    ready = get_json(client, stage_bucket, f"{remote_task}/{PREPARED_MARKER}")
    if ready is not None:
        if not marker_matches(ready, "prepared", identity):
            raise RuntimeError(f"conflicting prepared marker: s3://{stage_bucket}/{remote_task}/{PREPARED_MARKER}")
        return "skipped_prepared"

    attempt = work_root / f".{checkpoint}.{uuid.uuid4().hex}.partial"
    attempt.mkdir(parents=True, exist_ok=False)
    try:
        source = attempt / "checkpoint.parquet"
        pq.write_table(pa.Table.from_batches([batch]), source, compression="zstd")
        run_module("parse_cosmopedia_sentence_documents", [
            "--input-path", str(source), "--documents-output", str(attempt / "documents.parquet"),
            "--spans-output", str(attempt / "source_spans.parquet"),
            "--report-output", str(attempt / "parse_report.json"),
            "--quarantine-manifest-path", str(attempt / "quarantine_manifest.jsonl"),
            "--max-prose-chars", str(max_prose_chars),
        ])
        run_module("build_cosmopedia_sentence_worklist", [
            "--spans-path", str(attempt / "source_spans.parquet"),
            "--output-path", str(attempt / "sentence_worklist.parquet"),
            "--report-path", str(attempt / "worklist_report.json"),
        ])
        (attempt / "quarantine_manifest.jsonl").touch(exist_ok=True)
        artifacts = artifact_manifest(attempt, PREPARED_FILES)
        upload_artifacts(client, stage_bucket, f"{remote_task}/prepared/files", attempt, artifacts)
        marker: dict[str, object] = {
            "status": "prepared", "source_identity": identity, "checkpoint": checkpoint,
            "artifacts": artifacts, "parser_version": "cosmopedia-pysbd-sentence-first-v9",
            "max_prose_chars": max_prose_chars,
        }
        put_json(client, stage_bucket, f"{remote_task}/{PREPARED_MARKER}", marker)
        return "prepared"
    finally:
        shutil.rmtree(attempt, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--language", choices=LANGUAGES, required=True)
    parser.add_argument("--source-bucket", required=True)
    parser.add_argument("--stage-s3-uri", required=True)
    parser.add_argument("--destination-s3-uri", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--rows-per-checkpoint", type=int, default=25000)
    parser.add_argument("--max-prose-chars", type=int, default=480)
    parser.add_argument("--max-ahead", type=int, default=4)
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    if min(args.rows_per_checkpoint, args.max_prose_chars, args.max_ahead, args.poll_seconds) < 1:
        raise ValueError("checkpoint, prose, ahead, and polling values must be positive")
    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assignment = next((item for item in plan["assignments"] if item["language"] == args.language), None)
    if plan.get("status") != "planned_not_launched" or not assignment or len(assignment["parquets"]) != 17:
        raise ValueError("expected the immutable 17-Parquet assignment")
    stage_bucket, stage_prefix = parse_s3_uri(args.stage_s3_uri)
    destination_bucket, destination_prefix = parse_s3_uri(args.destination_s3_uri)
    stage_base = f"{stage_prefix}/{args.run_id}"
    language_prefix = f"{stage_base}/language={args.language}/"
    client = boto3.client("s3", region_name=args.region)
    root = args.work_root.resolve() / f"language={args.language}"
    inputs, attempts = root / "inputs", root / "attempts"
    inputs.mkdir(parents=True, exist_ok=True); attempts.mkdir(parents=True, exist_ok=True)
    plan_hash = sha256(plan_path)

    while True:
        prepared = skipped = failures = task_count = 0
        for source_index, item in enumerate(sorted(assignment["parquets"], key=lambda value: str(value["path"]))):
            local = ensure_source(client, args.source_bucket, item, inputs)
            source_uri = f"s3://{args.source_bucket}/{item['s3_key']}"
            parquet = pq.ParquetFile(local)
            for chunk_index, batch in enumerate(parquet.iter_batches(batch_size=args.rows_per_checkpoint)):
                task_count += 1
                row_start = chunk_index * args.rows_per_checkpoint
                identity, checkpoint = checkpoint_identity(
                    source_uri, str(item["sha256"]), int(item["bytes"]), row_start,
                    row_start + batch.num_rows, args.language, source_index, chunk_index,
                )
                remote_task = task_prefix(stage_base, identity, checkpoint)
                already_ready = get_json(client, stage_bucket, f"{remote_task}/{PREPARED_MARKER}") is not None
                final_task = final_prefix(destination_prefix, args.run_id, identity, checkpoint)
                already_final = get_json(client, destination_bucket, f"{final_task}/{FINAL_MARKER}") is not None
                while not already_ready and not already_final and backlog(client, stage_bucket, language_prefix) >= args.max_ahead:
                    time.sleep(args.poll_seconds)
                try:
                    status = prepare_checkpoint(
                        client, stage_bucket, stage_base, destination_bucket, destination_prefix,
                        args.run_id, identity, checkpoint, batch, attempts, args.max_prose_chars,
                    )
                    prepared += status == "prepared"
                    skipped += status.startswith("skipped")
                except Exception as error:
                    failures += 1
                    client.put_object(
                        Bucket=stage_bucket, Key=f"{remote_task}/prepared/_FAILURE.json",
                        Body=(json.dumps({"status": "failed", "source_identity": identity,
                              "error": repr(error), "traceback": traceback.format_exc(),
                              "recoverable": True}, indent=2) + "\n").encode(),
                        ContentType="application/json",
                    )
                    continue
        report = {
            "status": "completed" if not failures else "retrying_failures",
            "language": args.language, "run_id": args.run_id, "plan_sha256": plan_hash,
            "tasks": task_count, "prepared_this_pass": prepared,
            "skipped_this_pass": skipped, "failed_this_pass": failures,
        }
        client.put_object(
            Bucket=stage_bucket, Key=f"{language_prefix}_PREPROCESS_STATUS.json",
            Body=(json.dumps(report, indent=2) + "\n").encode(), ContentType="application/json",
        )
        print(json.dumps(report), flush=True)
        if not failures:
            put_json(client, stage_bucket, f"{language_prefix}_PREPROCESS_COMPLETE.json", report)
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
