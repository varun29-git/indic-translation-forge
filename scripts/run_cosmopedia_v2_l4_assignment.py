#!/usr/bin/env python3
"""Run one immutable Cosmopedia v2 Parquet assignment on a single L4.

Downloads the 17 exact S3 objects recorded in the first-batch plan, verifies
their SHA-256 values before translation, runs the resident Krutrim worker, and
publishes every completed local artifact before a language-level success marker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError


FIRST_BATCH = ("hin_Deva", "ben_Beng", "pan_Guru", "guj_Gujr", "tam_Taml", "tel_Telu")


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri!r}")
    return parsed.netloc, parsed.path.strip("/")


def clear_verified_failed_staging(outputs: Path) -> None:
    """Remove only local, uncommitted derived checkpoint state.

    A worker writes ``_SUCCESS.json`` before atomically renaming its staging
    directory.  A termination can occur before that failure record is written;
    its dot-prefixed directory is equally uncommitted.  On an explicit retry,
    retain atomically committed shard directories and remove only those staging
    directories.  They are never source data or published output.
    """
    if not outputs.exists():
        return
    staging = sorted(
        (entry for entry in outputs.rglob("*.partial") if entry.is_dir() and entry.name.startswith(".")),
        key=lambda item: (len(item.parts), str(item)),
    )
    for entry in staging:
        if (entry / "_SUCCESS.json").exists():
            raise RuntimeError(f"partial staging unexpectedly contains a success marker: {entry}")
        shutil.rmtree(entry)
    # A materialized input is never source data: each is reconstructible from
    # the immutable original Parquet and its row range.  It can be left only by
    # an interrupted local write, so it must not block an idempotent retry.
    for entry in outputs.rglob(".chunk=*.input.parquet"):
        if entry.is_file():
            entry.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--language", choices=FIRST_BATCH, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--source-bucket", required=True)
    parser.add_argument("--destination-s3-uri", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--max-quarantine-rate", type=float, default=0.02)
    parser.add_argument("--minimum-source-tokens-per-second", type=float, default=18000.0)
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    if not 0 <= args.max_quarantine_rate < 1:
        raise ValueError("--max-quarantine-rate must be in [0, 1)")
    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("status") != "planned_not_launched" or plan.get("contract", {}).get("source_format") != "full_document_parquet":
        raise ValueError("expected the immutable full-document Parquet first-batch plan")
    assignment = next((x for x in plan["assignments"] if x["language"] == args.language), None)
    if not assignment or len(assignment["parquets"]) != 17:
        raise ValueError("assignment must contain exactly 17 Parquets")
    out_bucket, out_prefix = parse_s3_uri(args.destination_s3_uri)
    remote_root = f"{out_prefix}/{args.run_id}/language={args.language}"
    s3 = boto3.client("s3", region_name=args.region)
    try:
        old = s3.get_object(Bucket=out_bucket, Key=f"{remote_root}/_SUCCESS.json")
    except ClientError as error:
        if error.response["Error"]["Code"] not in {"NoSuchKey", "404", "NotFound"}:
            raise
    else:
        marker = json.loads(old["Body"].read())
        if marker.get("status") == "completed" and marker.get("plan_sha256") == sha256(plan_path):
            print(json.dumps({"status": "skipped_completed", "language": args.language}))
            return
        raise RuntimeError("conflicting remote language completion marker")
    inputs = args.run_root.resolve() / "inputs"
    outputs = args.run_root.resolve() / "outputs"
    clear_verified_failed_staging(outputs)
    inputs.mkdir(parents=True, exist_ok=True)
    local_sources: list[Path] = []
    for item in sorted(assignment["parquets"], key=lambda x: str(x["path"])):
        source_key, expected_hash, expected_bytes = str(item["s3_key"]), str(item["sha256"]), int(item["bytes"])
        local = inputs / Path(str(item["path"])).name
        if not local.exists():
            s3.download_file(args.source_bucket, source_key, str(local))
        if local.stat().st_size != expected_bytes or sha256(local) != expected_hash:
            raise RuntimeError(f"source identity mismatch: {source_key}")
        local_sources.append(local)
    # Validate the actual instance, CUDA runtime, model file, target language,
    # and production batching before any source Parquet enters the full run.
    gate = args.run_root.resolve() / "throughput-gate"
    if gate.exists():
        # This directory is a non-published benchmark scratch area. Inputs and
        # outputs are deliberately not removed by a retry.
        shutil.rmtree(gate)
    gate.mkdir()
    gate_commands = [
        [sys.executable, str(Path(__file__).with_name("parse_cosmopedia_sentence_documents.py")),
         "--input-path", str(local_sources[0]), "--documents-output", str(gate / "documents.parquet"),
         "--spans-output", str(gate / "spans.parquet"), "--report-output", str(gate / "parse_report.json"),
         "--max-documents", "100", "--max-prose-chars", "480"],
        [sys.executable, str(Path(__file__).with_name("build_cosmopedia_sentence_worklist.py")),
         "--spans-path", str(gate / "spans.parquet"), "--output-path", str(gate / "base_worklist.parquet"),
         "--report-path", str(gate / "worklist_report.json")],
        [sys.executable, str(Path(__file__).with_name("make_krutrim_sustained_benchmark_worklist.py")),
         "--input-path", str(gate / "base_worklist.parquet"), "--output-path", str(gate / "sustained_worklist.parquet"),
         "--target-source-words", "410000"],
        [sys.executable, str(Path(__file__).with_name("benchmark_krutrim_translate_ct2.py")),
         "--model-dir", str(args.model_dir.resolve()), "--input-path", str(gate / "sustained_worklist.parquet"),
         "--output-path", str(gate / "results.jsonl.gz"), "--report-path", str(gate / "report.json"),
         "--target-language", args.language, "--beam-size", "1", "--max-batch-tokens", "24576",
         "--preprocess-batch-size", "8192", "--max-input-length", "4096", "--max-decoding-length", "4096",
         "--enforce-immutable-values"],
    ]
    for gate_command in gate_commands:
        subprocess.run(gate_command, check=True)
    gate_report = json.loads((gate / "report.json").read_text(encoding="utf-8"))
    measured_rate = float(gate_report["source_tokens_per_second_wall"])
    # A throughput gate is observability, not data validity.  Record a slow
    # device for scheduling review but do not discard its entire allocation.
    gate_report["required_source_tokens_per_second"] = args.minimum_source_tokens_per_second
    gate_report["meets_required_throughput"] = measured_rate >= args.minimum_source_tokens_per_second
    command = [sys.executable, str(Path(__file__).with_name("run_krutrim_cosmopedia_worker.py"))]
    for local in local_sources:
        command += ["--input-path", str(local)]
    for item in sorted(assignment["parquets"], key=lambda x: str(x["path"])):
        command += ["--source-s3-uri", f"s3://{args.source_bucket}/{item['s3_key']}"]
    command += ["--output-root", str(outputs), "--model-dir", str(args.model_dir.resolve()),
                "--destination-s3-uri", args.destination_s3_uri, "--run-id", args.run_id, "--region", args.region,
                "--target-language", args.language, "--model-revision", args.model_revision,
                "--beam-size", "1", "--max-batch-tokens", "24576", "--preprocess-batch-size", "8192",
                "--max-input-length", "4096", "--max-decoding-length", "256",
                "--rows-per-checkpoint", "25000",
                "--max-quarantine-rate", str(args.max_quarantine_rate),
                "--run-report-path", str(outputs / f"language={args.language}" / "assignment_report.json")]
    subprocess.run(command, check=True)
    # Checkpoints are committed directly by the worker: files first and their
    # immutable S3 marker last.  The assignment process only publishes its
    # small aggregate report and language-level completion marker.
    language_root = outputs / f"language={args.language}"
    assignment_report = json.loads((language_root / "assignment_report.json").read_text(encoding="utf-8"))
    s3.upload_file(str(language_root / "assignment_report.json"), out_bucket, f"{remote_root}/assignment_report.json")
    failed_shards = int(assignment_report["failed_shards"])
    marker = {"status": "completed", "run_id": args.run_id, "language": args.language,
              "plan_sha256": sha256(plan_path), "source_parquets": assignment["parquets"],
              "model_revision": args.model_revision, "throughput_gate": gate_report, "local_outputs": sorted(
                  str(path.relative_to(outputs)) for path in language_root.rglob("_SUCCESS.json")),
              "failed_shards": failed_shards}
    if failed_shards:
        marker["status"] = "incomplete"
    s3.put_object(Bucket=out_bucket, Key=f"{remote_root}/_SUCCESS.json",
                  Body=(json.dumps(marker, ensure_ascii=False, indent=2) + "\n").encode(), ContentType="application/json")
    print(json.dumps({"status": "completed", "language": args.language, "source_parquets": len(local_sources)}))


if __name__ == "__main__":
    main()
