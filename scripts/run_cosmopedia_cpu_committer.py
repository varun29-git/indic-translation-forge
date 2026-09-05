#!/usr/bin/env python3
"""Reassemble, audit, and atomically publish GPU-translated Cosmopedia checkpoints on CPU."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import importlib
import json
import shutil
import sys
import time
import traceback
import uuid
from pathlib import Path

import boto3

from cosmopedia_decoupled_common import (
    FINAL_MARKER, LANGUAGES, PREPARED_MARKER, TRANSLATED_MARKER, artifact_manifest,
    download_artifacts, final_prefix, get_json, list_marker_keys, marker_matches,
    marker_task_root, parse_s3_uri, put_json, upload_artifacts,
)


FINAL_FILES = (
    "translated_documents.parquet", "quarantine_manifest.jsonl", "parse_report.json",
    "worklist_report.json", "model_report.json", "attach_report.json",
    "reassembly_report.json", "quality_audit_report.json",
    "quality_audit_examples.jsonl", "pipeline_manifest.json",
)


@contextlib.contextmanager
def commit_slot(work_root: Path, slots: int, poll_seconds: int):
    """Bound concurrent high-memory reassembly/audit work on one CPU host."""
    slot_root = work_root / ".commit-slots"
    slot_root.mkdir(parents=True, exist_ok=True)
    handles = [
        (slot_root / f"slot-{index}.lock").open("a+", encoding="utf-8")
        for index in range(slots)
    ]
    acquired = None
    try:
        while acquired is None:
            for handle in handles:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                acquired = handle
                break
            if acquired is None:
                time.sleep(poll_seconds)
        yield
    finally:
        if acquired is not None:
            fcntl.flock(acquired.fileno(), fcntl.LOCK_UN)
        for handle in handles:
            handle.close()


def run_module(name: str, argv: list[str]) -> None:
    module = importlib.import_module(name)
    old = sys.argv[:]
    try:
        sys.argv = [name, *argv]
        module.main()
    finally:
        sys.argv = old


def commit_task(
    client, stage_bucket: str, task_root: str, translated: dict[str, object],
    destination_bucket: str, destination_prefix: str, run_id: str, work_root: Path,
) -> str:
    identity = dict(translated["source_identity"])
    checkpoint = str(translated["checkpoint"])
    target = final_prefix(destination_prefix, run_id, identity, checkpoint)
    existing = get_json(client, destination_bucket, f"{target}/{FINAL_MARKER}")
    if existing is not None:
        if not marker_matches(existing, "completed", identity):
            raise RuntimeError(f"conflicting final marker: s3://{destination_bucket}/{target}/{FINAL_MARKER}")
        return "skipped_final"
    prepared = get_json(client, stage_bucket, f"{task_root}/{PREPARED_MARKER}")
    if prepared is None or not marker_matches(prepared, "prepared", identity):
        raise RuntimeError(f"missing/conflicting prepared marker for {task_root}")
    attempt = work_root / f".{checkpoint}.{uuid.uuid4().hex}.partial"
    attempt.mkdir(parents=True, exist_ok=False)
    try:
        download_artifacts(client, stage_bucket, f"{task_root}/prepared/files", attempt, dict(prepared["artifacts"]))
        download_artifacts(client, stage_bucket, f"{task_root}/translated/files", attempt, dict(translated["artifacts"]))
        run_module("attach_translation_results", [
            "--worklist-path", str(attempt / "sentence_worklist.parquet"),
            "--results-path", str(attempt / "krutrim_results.jsonl.gz"),
            "--output-path", str(attempt / "attached.parquet"),
            "--report-path", str(attempt / "attach_report.json"),
        ])
        run_module("reassemble_translation_spans", [
            "--documents-path", str(attempt / "documents.parquet"),
            "--spans-path", str(attempt / "source_spans.parquet"),
            "--translations-path", str(attempt / "attached.parquet"),
            "--output-path", str(attempt / "pre_audit_documents.parquet"),
            "--report-path", str(attempt / "reassembly_report.json"),
            "--quarantine-manifest-path", str(attempt / "quarantine_manifest.jsonl"),
        ])
        run_module("audit_indic_translation_quality", [
            "--input-path", str(attempt / "pre_audit_documents.parquet"),
            "--target-language", str(identity["target_language"]),
            "--report-path", str(attempt / "quality_audit_report.json"),
            "--examples-path", str(attempt / "quality_audit_examples.jsonl"),
            "--numeric-policy", "protected_nonordinal",
            "--quarantine-output-path", str(attempt / "translated_documents.parquet"),
            "--quarantine-manifest-path", str(attempt / "quarantine_manifest.jsonl"),
        ])
        parse_report = json.loads((attempt / "parse_report.json").read_text(encoding="utf-8"))
        reassembly = json.loads((attempt / "reassembly_report.json").read_text(encoding="utf-8"))
        quality = json.loads((attempt / "quality_audit_report.json").read_text(encoding="utf-8"))
        source_documents = int(parse_report["source_documents"])
        quarantined = (
            int(parse_report.get("quarantined_documents", 0))
            + int(reassembly["quarantined_documents"])
            + int(quality["quarantined_documents"])
        )
        if int(quality["published_documents"]) == 0:
            raise RuntimeError(f"checkpoint produced no publishable documents: {task_root}")
        manifest = {
            "status": "completed", "architecture": "decoupled-cpu-gpu-cpu-v1",
            "source_identity": identity, "checkpoint": checkpoint,
            "prepared_marker": f"s3://{stage_bucket}/{task_root}/{PREPARED_MARKER}",
            "translated_marker": f"s3://{stage_bucket}/{task_root}/{TRANSLATED_MARKER}",
            "model": translated["model"], "model_revision": translated["model_revision"],
            "model_bin_sha256": translated["model_bin_sha256"],
            "compute_type": translated["compute_type"],
            "max_batch_tokens": translated["max_batch_tokens"],
            "quarantine": {"source_documents": source_documents,
                           "published_documents": int(quality["published_documents"]),
                           "quarantined_documents": quarantined,
                           "policy": "document-scoped; never a fleet stop condition"},
        }
        (attempt / "pipeline_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        artifacts = artifact_manifest(attempt, FINAL_FILES)
        upload_artifacts(client, destination_bucket, target, attempt, artifacts)
        marker: dict[str, object] = {
            "status": "completed", "source_identity": identity, "checkpoint": checkpoint,
            "target_language": identity["target_language"], "architecture": "decoupled-cpu-gpu-cpu-v1",
            "published_documents": int(quality["published_documents"]),
            "quarantined_documents": quarantined, "artifacts": artifacts,
            "compute_type": translated["compute_type"],
            "max_batch_tokens": translated["max_batch_tokens"],
        }
        put_json(client, destination_bucket, f"{target}/{FINAL_MARKER}", marker)
        return "committed"
    finally:
        shutil.rmtree(attempt, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-s3-uri", required=True)
    parser.add_argument("--destination-s3-uri", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--language", choices=LANGUAGES, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--commit-slots", type=int, default=2)
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    if args.commit_slots < 1:
        raise ValueError("commit slots must be positive")
    stage_bucket, stage_prefix = parse_s3_uri(args.stage_s3_uri)
    destination_bucket, destination_prefix = parse_s3_uri(args.destination_s3_uri)
    language_prefix = f"{stage_prefix}/{args.run_id}/language={args.language}/"
    client = boto3.client("s3", region_name=args.region)
    root = args.work_root.resolve() / f"language={args.language}"
    root.mkdir(parents=True, exist_ok=True)
    completed_roots: set[str] = set()

    while True:
        translated_keys = list_marker_keys(client, stage_bucket, language_prefix, TRANSLATED_MARKER)
        committed = skipped = failures = 0
        for translated_key in translated_keys:
            task_root = marker_task_root(translated_key, TRANSLATED_MARKER)
            if task_root in completed_roots:
                skipped += 1
                continue
            translated = get_json(client, stage_bucket, translated_key)
            if translated is None or translated.get("status") != "translated":
                continue
            try:
                with commit_slot(args.work_root.resolve(), args.commit_slots, args.poll_seconds):
                    status = commit_task(
                        client, stage_bucket, task_root, translated, destination_bucket,
                        destination_prefix, args.run_id, root,
                    )
                committed += status == "committed"
                skipped += status == "skipped_final"
                if status in {"committed", "skipped_final"}:
                    completed_roots.add(task_root)
                if status == "committed":
                    print(json.dumps({"status": status, "task": task_root}), flush=True)
            except Exception as error:
                failures += 1
                client.put_object(
                    Bucket=stage_bucket, Key=f"{task_root}/commit/_FAILURE.json",
                    Body=(json.dumps({"status": "failed", "source_identity": translated.get("source_identity"),
                          "error": repr(error), "traceback": traceback.format_exc(),
                          "recoverable": True}, indent=2) + "\n").encode(), ContentType="application/json",
                )
                print(json.dumps({"status": "commit_failed", "task": task_root, "error": repr(error)}), flush=True)
        gpu_complete = get_json(client, stage_bucket, f"{language_prefix}_GPU_COMPLETE.json")
        if gpu_complete is not None and translated_keys and failures == 0 and committed == 0 and skipped == len(translated_keys):
            complete = {
                "status": "completed", "language": args.language, "run_id": args.run_id,
                "translated_tasks": len(translated_keys), "committed_tasks": skipped,
            }
            put_json(client, stage_bucket, f"{language_prefix}_COMMIT_COMPLETE.json", complete)
            print(json.dumps(complete), flush=True)
            return
        if committed == 0:
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
