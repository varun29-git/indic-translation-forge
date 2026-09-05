#!/usr/bin/env python3
"""Streaming, resumable Fact-Seeking worker with one resident CT2 model.

CPU worklist construction for checkpoint N+1 and keyed audit/publication for
checkpoint N-1 run in spawned CPU workers while the A10G translates checkpoint
N.  Only the CT2 stage owns the CUDA process.  Every hand-off is keyed by an
immutable source identity, checkpoint range, and record ID.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections import deque
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import run_fact_seeking_single_target_corpus as legacy


SCRIPT_DIR = Path(__file__).resolve().parent


def _run_module(module_name: str, argv: list[str]) -> None:
    """Invoke a CLI module inside one isolated spawned CPU process."""
    module = importlib.import_module(module_name)
    old_argv = sys.argv[:]
    try:
        sys.argv = [module_name, *argv]
        module.main()
    finally:
        sys.argv = old_argv


def _cpu_worker_ready() -> int:
    """Force a spawned CPU worker to exist before the CUDA context exists."""
    return os.getpid()


def _build_checkpoint(task: dict[str, object]) -> dict[str, object]:
    if task.get("commit_only"):
        return task
    staging = Path(str(task["staging"]))
    staging.mkdir(parents=True, exist_ok=False)
    _run_module("build_fact_seeking_structured_worklist", [
        "--input-path", str(task["input_path"]),
        "--worklist-output", str(staging / "worklist.parquet"),
        "--documents-output", str(staging / "documents.parquet"),
        "--report-output", str(staging / "worklist_report.json"),
        "--max-unit-chars", str(task["max_unit_chars"]),
        "--source-shard-id", str(task["source_shard_id"]),
    ])
    if task.get("entity_transliteration") == "indicxlit":
        base_worklist = staging / "worklist.pre_entity.parquet"
        os.replace(staging / "worklist.parquet", base_worklist)
        entity_arguments = [
            "--input-path", str(base_worklist),
            "--output-path", str(staging / "worklist.parquet"),
            "--replacements-path", str(staging / "entity_replacements.json"),
            "--report-path", str(staging / "entity_build_report.json"),
            "--target-language", str(task["language"]),
            "--spacy-model", str(task["spacy_model"]),
            "--ner-processes", str(task["ner_processes"]),
            "--ner-batch-size", str(task["ner_batch_size"]),
            "--xlit-device", "cpu",
            "--xlit-batch-size", str(task["xlit_batch_size"]),
        ]
        entity_python = str(task.get("entity_python") or sys.executable)
        if Path(entity_python).resolve() == Path(sys.executable).resolve():
            _run_module("build_fact_seeking_entity_worklist", entity_arguments)
        else:
            subprocess.run(
                [entity_python, str(SCRIPT_DIR / "build_fact_seeking_entity_worklist.py"), *entity_arguments],
                check=True,
            )
    return task


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _discard_prior_failed_attempts(scratch: Path, stem: str) -> int:
    """Free only locally recorded failed derived attempts for this checkpoint.

    A directory is eligible only when this worker's failure marker exists and
    there is no atomically committed local ``output`` directory.  Source
    Parquets live directly under ``scratch`` and are never matched by the
    ``stream-*`` stem.  Remote success is checked before this function is
    called, so a committed checkpoint is never regenerated.
    """
    removed = 0
    for attempt_root in scratch.glob(f"{stem}*"):
        if not attempt_root.is_dir():
            continue
        has_failure = any(attempt_root.glob("marker-*.json"))
        if has_failure and not (attempt_root / "output").exists():
            shutil.rmtree(attempt_root)
            removed += 1
    return removed


def _audited_staging_complete(staging: Path, language: str) -> bool:
    language_dir = staging / language
    required = (
        staging / "documents.parquet",
        staging / "worklist.parquet",
        language_dir / "unit_translations.jsonl.gz",
        language_dir / "translated_documents.pre_audit.parquet",
        language_dir / "translated_documents.parquet",
        language_dir / "reassembly_report.json",
        language_dir / "quality_audit.json",
        language_dir / "ct2_report.json",
    )
    return all(path.is_file() for path in required)


def _recoverable_commit_attempt(
    scratch: Path, stem: str, identity: dict[str, object], language: str,
) -> Path | None:
    """Reuse a fully audited checkpoint whose final metadata/upload failed."""
    candidates: list[Path] = []
    for attempt_root in scratch.glob(f"{stem}*"):
        if not attempt_root.is_dir() or (attempt_root / "output").exists():
            continue
        markers = sorted(attempt_root.glob("marker-*.json"))
        if not markers:
            continue
        marker = json.loads(markers[-1].read_text(encoding="utf-8"))
        staging = attempt_root / ".output.partial"
        if marker.get("source_identity") == identity and _audited_staging_complete(staging, language):
            candidates.append(attempt_root)
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def _commit_checkpoint(task: dict[str, object]) -> dict[str, object]:
    """Reassemble, audit, and atomically publish one fully decoded checkpoint."""
    staging = Path(str(task["staging"]))
    output = Path(str(task["output"]))
    language = str(task["language"])
    language_dir = staging / language
    unit_results = language_dir / "unit_translations.jsonl.gz"
    translated_pre_audit = language_dir / "translated_documents.pre_audit.parquet"
    translated = language_dir / "translated_documents.parquet"
    reassembly = language_dir / "reassembly_report.json"
    quarantine = language_dir / "quarantine_manifest.jsonl"
    quality = language_dir / "quality_audit.json"
    examples = language_dir / "quality_audit_examples.jsonl"
    if not _audited_staging_complete(staging, language):
        _run_module("reassemble_fact_seeking_ct2", [
            "--documents-path", str(staging / "documents.parquet"),
            "--worklist-path", str(staging / "worklist.parquet"),
            "--results-path", str(unit_results), "--target-language", language,
            "--output-path", str(translated_pre_audit), "--report-path", str(reassembly),
            "--quarantine-manifest-path", str(quarantine),
        ])
        _run_module("audit_indic_translation_quality", [
            "--input-path", str(translated_pre_audit), "--target-language", language,
            "--report-path", str(quality), "--examples-path", str(examples),
            "--numeric-policy", "protected_nonordinal", "--quarantine-output-path", str(translated),
            "--quarantine-manifest-path", str(quarantine),
        ])
    reassembly_report = json.loads(reassembly.read_text(encoding="utf-8"))
    source_documents = int(reassembly_report["source_documents"])
    quarantined_documents = int(reassembly_report["quarantined_documents"])
    quality_report = json.loads(quality.read_text(encoding="utf-8"))
    entity_restore_path = language_dir / "entity_restore_report.json"
    entity_restore_report = (
        json.loads(entity_restore_path.read_text(encoding="utf-8"))
        if entity_restore_path.is_file() else {"enabled": False}
    )
    total_quarantined = quarantined_documents + int(quality_report["quarantined_documents"])
    # Quarantine is document-scoped by construction: translated_documents.parquet
    # contains only documents which passed the structural and quality audits.
    # A rate threshold must be recorded for review, but it must never discard a
    # complete checkpoint full of otherwise valid documents or cause an endless
    # retry loop.  A completely empty checkpoint remains a real failure.
    if int(quality_report["published_documents"]) == 0:
        raise RuntimeError(f"No publishable documents after audit: {total_quarantined}/{source_documents}")
    ct2_report = json.loads((language_dir / "ct2_report.json").read_text(encoding="utf-8"))
    model_bin = Path(str(ct2_report["ct2_model_dir"])) / "model.bin"
    if not model_bin.is_file():
        raise FileNotFoundError(model_bin)
    manifest = {
        "status": "completed",
        "model": "ai4bharat/indictrans2-en-indic-dist-200M converted locally to CTranslate2 from a pinned Hugging Face checkpoint",
        "model_bin_sha256": _sha256_file(model_bin),
        "input": str(task["input_path"]), "input_sha256": _sha256_file(Path(str(task["input_path"]))),
        "source_shard_id": str(task["source_shard_id"]), "languages": [language],
        "decoding": {"beam_size": 1, "compute_type": "int8_float16", "flash_attention": False, "max_decoding_length": 256},
        "streaming": {"checkpoint_prefetch": 2, "committer": "spawned_cpu_process", "keyed_batch_handoff": True},
        "entity_transliteration": json.loads((staging / "entity_build_report.json").read_text(encoding="utf-8")) if (staging / "entity_build_report.json").is_file() else {"enabled": False},
        "entity_restoration": entity_restore_report,
        "throughput": {language: ct2_report["source_tokens_per_second_wall"]},
        "quarantine": {language: {"source_documents": source_documents, "published_documents": quality_report["published_documents"], "quarantined_documents": total_quarantined,
                                   "policy": "document_scoped; rate is reported, never retried as a checkpoint failure"}},
        "pipeline_code_sha256": {name: _sha256_file(SCRIPT_DIR / name) for name in (
            "build_fact_seeking_structured_worklist.py", "indictrans2_ct2_pipeline.py", "immutable_values.py",
            "literal_protection.py", "reassemble_fact_seeking_ct2.py", "audit_indic_translation_quality.py",
        )},
        "elapsed_seconds": time.time() - float(task["started_at"]),
    }
    (staging / "pipeline_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(staging, output)
    bucket, prefix = legacy.parse_s3_uri(str(task["destination_s3_uri"]))
    remote_prefix = str(task["remote_prefix"])
    files = legacy.publish(output, bucket, remote_prefix, language)
    marker = {
        "status": "completed", "run_id": task["run_id"], "source_identity": task["source_identity"],
        "source_shard_id": task["source_shard_id"], "language": language, "model": manifest["model"],
        "model_bin_sha256": manifest["model_bin_sha256"], "pipeline_code_sha256": manifest["pipeline_code_sha256"],
        "decoding": manifest["decoding"],
        "worker_session": {"ct2_model_loads": 1, "policy": "one resident CT2 model; worklist and commit stages overlap decoding"},
        "objects": files,
    }
    legacy.put_json(bucket, f"{remote_prefix}/_SUCCESS.json", marker, output)
    return {"task": task, "published_documents": quality_report["published_documents"], "ct2_wall_tps": ct2_report["source_tokens_per_second_wall"]}


def _ct2_command(task: dict[str, object], args: argparse.Namespace) -> list[str]:
    staging = Path(str(task["staging"]))
    language_dir = staging / args.target_language
    language_dir.mkdir(exist_ok=True)
    output_name = "unit_translations.masked.jsonl.gz" if args.entity_transliteration == "indicxlit" else "unit_translations.jsonl.gz"
    return [sys.executable, str(SCRIPT_DIR / "indictrans2_ct2_pipeline.py"),
        "--input-path", str(staging / "worklist.parquet"), "--record-id-column", "record_id",
        "--model-root", str(args.model_root.resolve()), "--indictrans-repo", str(args.indictrans_repo.resolve()),
        "--workdir", str(Path(str(task["root"])) / "runtime"), "--output-path", str(language_dir / output_name),
        "--report-path", str(language_dir / "ct2_report.json"), "--target-language", args.target_language,
        "--chunk-chars", str(args.max_unit_chars), "--preprocess-batch-size", str(args.preprocess_batch_size),
        "--preprocess-workers", str(args.preprocess_workers), "--prefetch-batches", "2",
        "--max-batch-tokens", str(args.max_batch_tokens), "--max-input-length", "256", "--max-decoding-length", "256",
        "--beam-size", "1", "--compute-type", "int8_float16", "--no-repeat-ngram-size", "3", "--retry-degenerate",
        "--retry-repetition-penalty", "1.2", "--retry-no-repeat-ngram-size", "3", "--fail-on-overlong-input", "--enforce-immutable-values",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-s3-uri", required=True, action="append")
    parser.add_argument("--destination-s3-uri", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--target-language", required=True, choices=sorted(legacy.LANGUAGES))
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--indictrans-repo", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--rows-per-chunk", type=int, default=200_000)
    parser.add_argument("--max-unit-chars", type=int, default=320)
    parser.add_argument("--max-batch-tokens", type=int, default=163_840)
    parser.add_argument("--preprocess-batch-size", type=int, default=12_288)
    parser.add_argument("--preprocess-workers", type=int, default=4)
    parser.add_argument("--max-chunks-per-source", type=int)
    parser.add_argument("--entity-transliteration", choices=("none", "indicxlit"), default="none")
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--ner-processes", type=int, default=1)
    parser.add_argument("--ner-batch-size", type=int, default=512)
    parser.add_argument("--xlit-batch-size", type=int, default=1024)
    parser.add_argument("--entity-python", help="Optional isolated Python interpreter containing spaCy and IndicXlit")
    args = parser.parse_args()
    if len(args.source_s3_uri) != len(set(args.source_s3_uri)):
        raise ValueError("Duplicate source shard is unsafe")
    destination_bucket, destination_prefix = legacy.parse_s3_uri(args.destination_s3_uri)
    context = mp.get_context("spawn")
    # Both CPU pools are born before CUDA is touched.  They never inherit a
    # CUDA context, avoiding the fork/device invalidation seen in earlier runs.
    build_pool = concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=context)
    commit_pool = concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=context)
    # ProcessPoolExecutor starts workers lazily.  Explicitly materialize both
    # pools now; spawning a process after CT2 has initialized CUDA caused an
    # invalid-device failure on the A10G image.
    build_pool.submit(_cpu_worker_ready).result()
    commit_pool.submit(_cpu_worker_ready).result()
    session = legacy.PersistentCT2Session()
    build_queue: deque[tuple[concurrent.futures.Future[dict[str, object]], dict[str, object]]] = deque()
    commit_queue: deque[tuple[concurrent.futures.Future[dict[str, object]], dict[str, object]]] = deque()
    completed = skipped = failed = 0

    def checkpoint_tasks():
        nonlocal skipped
        for source_uri in args.source_s3_uri:
            source_bucket, source_key = legacy.parse_source_uri(source_uri)
            source_hash = hashlib.sha256(source_uri.encode()).hexdigest()[:20]
            scratch = args.scratch_root.resolve() / args.run_id / args.target_language / source_hash
            scratch.mkdir(parents=True, exist_ok=True)
            head = legacy.head_object(source_bucket, source_key)
            identity_base = {"uri": source_uri, "etag": str(head["ETag"]).strip('"'), "bytes": int(head["ContentLength"])}
            local_source = scratch / "source.parquet"
            legacy.download_object(source_bucket, source_key, local_source)
            if local_source.stat().st_size != identity_base["bytes"]:
                raise RuntimeError("source download size does not match immutable S3 identity")
            parquet = pq.ParquetFile(local_source)
            for index, batch in enumerate(parquet.iter_batches(batch_size=args.rows_per_chunk)):
                if args.max_chunks_per_source is not None and index >= args.max_chunks_per_source:
                    break
                row_start, row_end = index * args.rows_per_chunk, index * args.rows_per_chunk + batch.num_rows
                identity = dict(identity_base, row_start=row_start, row_end=row_end, target_language=args.target_language)
                chunk_id = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                remote_prefix = f"{destination_prefix}/{args.run_id}/language={args.target_language}/source={source_hash}/chunk={chunk_id}"
                existing = legacy.read_success(destination_bucket, f"{remote_prefix}/_SUCCESS.json")
                if existing is not None:
                    if existing.get("status") == "completed" and existing.get("source_identity") == identity:
                        skipped += 1
                        continue
                    raise RuntimeError(f"conflicting success marker: {remote_prefix}")
                stem = f"stream-{index:06d}-{chunk_id[:12]}"
                recovered_root = _recoverable_commit_attempt(
                    scratch, stem, identity, args.target_language,
                )
                if recovered_root is not None:
                    root = recovered_root
                    input_path = root / "input.parquet"
                    yield {
                        "root": str(root), "staging": str(root / ".output.partial"),
                        "output": str(root / "output"), "input_path": str(input_path),
                        "source_shard_id": f"{source_uri}#rows={row_start}:{row_end}",
                        "source_identity": identity, "remote_prefix": remote_prefix,
                        "language": args.target_language, "max_unit_chars": args.max_unit_chars,
                        "run_id": args.run_id, "destination_s3_uri": args.destination_s3_uri,
                        "started_at": time.time(), "entity_transliteration": args.entity_transliteration,
                        "spacy_model": args.spacy_model, "ner_processes": args.ner_processes,
                        "ner_batch_size": args.ner_batch_size, "xlit_batch_size": args.xlit_batch_size,
                        "entity_python": args.entity_python, "commit_only": True,
                    }
                    continue
                # Explicitly recorded local failures are reconstructible from
                # the immutable S3 source range and their remote failure
                # marker.  Retaining them across retries fills the small root
                # volume and eventually converts a recoverable document-level
                # quarantine into an instance failure.  Do not delete an
                # atomically committed local output, even if its remote marker
                # was interrupted; that requires operator diagnosis.
                _discard_prior_failed_attempts(scratch, stem)
                root = scratch / stem
                if root.exists():
                    raise FileExistsError(f"Unclassified local checkpoint state requires diagnosis: {root}")
                root.mkdir()
                input_path = root / "input.parquet"
                pq.write_table(pa.Table.from_batches([batch]), input_path, compression="zstd")
                yield {
                    "root": str(root), "staging": str(root / ".output.partial"), "output": str(root / "output"),
                    "input_path": str(input_path), "source_shard_id": f"{source_uri}#rows={row_start}:{row_end}",
                    "source_identity": identity, "remote_prefix": remote_prefix, "language": args.target_language,
                    "max_unit_chars": args.max_unit_chars, "run_id": args.run_id,
                    "destination_s3_uri": args.destination_s3_uri, "started_at": time.time(),
                    "entity_transliteration": args.entity_transliteration,
                    "spacy_model": args.spacy_model, "ner_processes": args.ner_processes,
                    "ner_batch_size": args.ner_batch_size, "xlit_batch_size": args.xlit_batch_size,
                    "entity_python": args.entity_python,
                }

    tasks = checkpoint_tasks()

    def fill_build_queue() -> None:
        while len(build_queue) < 2:
            try:
                task = next(tasks)
            except StopIteration:
                return
            build_queue.append((build_pool.submit(_build_checkpoint, task), task))

    def record_failure(task: dict[str, object], error: BaseException) -> None:
        nonlocal failed
        failed += 1
        bucket, _ = legacy.parse_s3_uri(args.destination_s3_uri)
        legacy.put_json(bucket, f"{task['remote_prefix']}/_FAILURE.json", {
            "status": "failed", "source_identity": task["source_identity"], "language": args.target_language,
            "error": repr(error), "traceback": traceback.format_exc(), "recoverable": True,
        }, Path(str(task["root"])))

    def drain_commits(block: bool = False) -> None:
        nonlocal completed
        while commit_queue and (block or commit_queue[0][0].done()):
            future, task = commit_queue.popleft()
            try:
                future.result()
                completed += 1
                shutil.rmtree(Path(str(task["root"])), ignore_errors=True)
            except BaseException as error:
                record_failure(task, error)
            block = False

    try:
        fill_build_queue()
        while build_queue:
            build_future, task = build_queue.popleft()
            try:
                build_future.result()
                fill_build_queue()
                if not task.get("commit_only"):
                    session.run_ct2_stage(_ct2_command(task, args))
                if args.entity_transliteration == "indicxlit" and not task.get("commit_only"):
                    staging = Path(str(task["staging"]))
                    language_dir = staging / args.target_language
                    _run_module("restore_fact_seeking_entities", [
                        "--input-path", str(language_dir / "unit_translations.masked.jsonl.gz"),
                        "--output-path", str(language_dir / "unit_translations.jsonl.gz"),
                        "--replacements-path", str(staging / "entity_replacements.json"),
                        "--report-path", str(language_dir / "entity_restore_report.json"),
                    ])
                commit_queue.append((commit_pool.submit(_commit_checkpoint, task), task))
            except BaseException as error:
                record_failure(task, error)
            fill_build_queue()
            drain_commits()
            if len(commit_queue) >= 2:
                drain_commits(block=True)
        while commit_queue:
            drain_commits(block=True)
    finally:
        session.close()
        build_pool.shutdown(wait=True, cancel_futures=False)
        commit_pool.shutdown(wait=True, cancel_futures=False)
    print(json.dumps({"status": "completed", "processed_chunks": completed, "skipped_completed_chunks": skipped, "failed_chunks": failed, "ct2_model_loads": session.model_loads, "streaming": True}), flush=True)


if __name__ == "__main__":
    main()
