#!/usr/bin/env python3
"""Continuously translate prepared Cosmopedia worklists; perform no document parsing or auditing."""

from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
import uuid
from pathlib import Path

import boto3

from cosmopedia_decoupled_common import (
    LANGUAGES, PREPARED_MARKER, TRANSLATED_MARKER, artifact_manifest,
    download_artifacts, get_json, list_marker_keys, marker_matches,
    marker_task_root, parse_s3_uri, put_json, sha256, upload_artifacts,
)
from run_krutrim_cosmopedia_worker import MODEL_ID, KrutrimDecoder, decode_worklist


TRANSLATED_FILES = ("krutrim_results.jsonl.gz", "model_report.json")


def decoder_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        compute_type=args.compute_type, spm_threads=args.spm_threads,
        max_batch_tokens=args.max_batch_tokens, preprocess_batch_size=args.preprocess_batch_size,
        max_input_length=args.max_input_length, max_decoding_length=args.max_decoding_length,
        beam_size=1, max_quarantine_rate=0.99, max_prose_chars=480,
        model_revision=args.model_revision,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-s3-uri", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--target-language", choices=LANGUAGES, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--compute-type", choices=("float16", "int8_float16"), required=True)
    parser.add_argument("--max-batch-tokens", type=int, required=True)
    parser.add_argument("--preprocess-batch-size", type=int, default=8192)
    parser.add_argument("--spm-threads", type=int, default=3)
    parser.add_argument("--max-input-length", type=int, default=4096)
    parser.add_argument("--max-decoding-length", type=int, default=256)
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    if min(args.max_batch_tokens, args.preprocess_batch_size, args.spm_threads, args.poll_seconds) < 1:
        raise ValueError("batching and polling values must be positive")
    model_dir = args.model_dir.resolve()
    if not (model_dir / "model.bin").is_file():
        raise FileNotFoundError(model_dir / "model.bin")
    bucket, prefix = parse_s3_uri(args.stage_s3_uri)
    language_prefix = f"{prefix}/{args.run_id}/language={args.target_language}/"
    client = boto3.client("s3", region_name=args.region)
    root = args.work_root.resolve() / f"language={args.target_language}"
    root.mkdir(parents=True, exist_ok=True)
    runtime_args = decoder_args(args)
    decoder = KrutrimDecoder(model_dir, args.target_language, runtime_args)
    model_hash = sha256(model_dir / "model.bin")

    while True:
        ready_keys = list_marker_keys(client, bucket, language_prefix, PREPARED_MARKER)
        progress = False
        pending = 0
        for ready_key in ready_keys:
            task_root = marker_task_root(ready_key, PREPARED_MARKER)
            translated_key = f"{task_root}/{TRANSLATED_MARKER}"
            ready = get_json(client, bucket, ready_key)
            if ready is None or ready.get("status") != "prepared":
                continue
            identity = dict(ready["source_identity"])
            existing = get_json(client, bucket, translated_key)
            if existing is not None:
                if not marker_matches(existing, "translated", identity):
                    raise RuntimeError(f"conflicting translated marker: s3://{bucket}/{translated_key}")
                continue
            pending += 1
            attempt = root / f".{ready['checkpoint']}.{uuid.uuid4().hex}.partial"
            attempt.mkdir(parents=True, exist_ok=False)
            try:
                worklist_meta = {"sentence_worklist.parquet": ready["artifacts"]["sentence_worklist.parquet"]}
                download_artifacts(client, bucket, f"{task_root}/prepared/files", attempt, worklist_meta)
                report = decode_worklist(decoder, attempt / "sentence_worklist.parquet", attempt / "krutrim_results.jsonl.gz")
                report.update({
                    "status": "completed", "model": MODEL_ID, "model_bin_sha256": model_hash,
                    "target_language": args.target_language, "compute_type": decoder.model.translator.compute_type,
                    "decoding": {"beam_size": 1, "max_input_length": args.max_input_length,
                                 "max_decoding_length": args.max_decoding_length, "no_repeat_ngram_size": 3},
                    "batching": {"type": "tokens", "max_batch_tokens": runtime_args.max_batch_tokens,
                                 "preprocess_batch_size": args.preprocess_batch_size,
                                 "spm_threads": args.spm_threads},
                })
                (attempt / "model_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                artifacts = artifact_manifest(attempt, TRANSLATED_FILES)
                upload_artifacts(client, bucket, f"{task_root}/translated/files", attempt, artifacts)
                marker: dict[str, object] = {
                    "status": "translated", "source_identity": identity,
                    "checkpoint": ready["checkpoint"], "prepared_marker": ready_key,
                    "artifacts": artifacts, "model": MODEL_ID, "model_revision": args.model_revision,
                    "model_bin_sha256": model_hash, "compute_type": decoder.model.translator.compute_type,
                    "max_batch_tokens": runtime_args.max_batch_tokens,
                }
                put_json(client, bucket, translated_key, marker)
                progress = True
                print(json.dumps({"status": "translated", "task": task_root,
                                  "source_tokens_per_second": report["source_tokens_per_second_wall"]}), flush=True)
            except Exception as error:
                client.put_object(
                    Bucket=bucket, Key=f"{task_root}/translated/_FAILURE.json",
                    Body=(json.dumps({"status": "failed", "source_identity": identity,
                          "error": repr(error), "traceback": traceback.format_exc(),
                          "recoverable": True}, indent=2) + "\n").encode(), ContentType="application/json",
                )
                print(json.dumps({"status": "task_failed", "task": task_root, "error": repr(error)}), flush=True)
            finally:
                shutil.rmtree(attempt, ignore_errors=True)

        preprocess_complete = get_json(client, bucket, f"{language_prefix}_PREPROCESS_COMPLETE.json")
        translated_roots = {
            marker_task_root(key, TRANSLATED_MARKER)
            for key in list_marker_keys(client, bucket, language_prefix, TRANSLATED_MARKER)
        }
        ready_roots = {marker_task_root(key, PREPARED_MARKER) for key in ready_keys}
        if preprocess_complete is not None and ready_roots <= translated_roots:
            complete = {
                "status": "completed", "language": args.target_language, "run_id": args.run_id,
                "prepared_tasks": len(ready_roots), "translated_tasks": len(translated_roots),
                "compute_type": decoder.model.translator.compute_type,
                "max_batch_tokens": runtime_args.max_batch_tokens,
            }
            put_json(client, bucket, f"{language_prefix}_GPU_COMPLETE.json", complete)
            print(json.dumps(complete), flush=True)
            return
        if not progress or pending == 0:
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
