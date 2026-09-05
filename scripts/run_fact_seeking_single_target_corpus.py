#!/usr/bin/env python3
"""Safely translate assigned Fact-Seeking shards into exactly one language.

This is the production executor for a static shard-to-language allocation.
It never changes a source object, writes every chunk to a unique S3 prefix,
and writes ``_SUCCESS.json`` only after all structural and quality gates pass.
An existing, matching success marker makes a chunk idempotently resumable.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError
import pyarrow as pa
import pyarrow.parquet as pq


SCRIPT_DIR = Path(__file__).resolve().parent
LANGUAGES = {
    "hin_Deva", "ben_Beng", "tam_Taml", "guj_Gujr", "mal_Mlym",
    "tel_Telu", "mar_Deva", "kan_Knda", "ory_Orya", "pan_Guru",
}
_S3_CLIENT = None


def s3_client():
    """Construct one in-process S3 client; never fork the AWS CLI after CUDA."""
    global _S3_CLIENT
    if _S3_CLIENT is None:
        _S3_CLIENT = boto3.client("s3")
    return _S3_CLIENT


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError(f"Expected a non-empty s3://bucket/prefix URI, received {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_source_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/").endswith(".parquet"):
        raise ValueError(f"--source-s3-uri must name one Parquet object, received {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")


def aws(*arguments: str, text: bool = True) -> subprocess.CompletedProcess[str]:
    """Run the EC2 image's AWS CLI, keeping credential resolution in IAM."""
    return subprocess.run(["aws", *arguments], check=True, text=text, capture_output=True)


def head_object(bucket: str, key: str) -> dict[str, object]:
    return s3_client().head_object(Bucket=bucket, Key=key)


def download_object(bucket: str, key: str, destination: Path) -> None:
    s3_client().download_file(bucket, key, str(destination))


def put_file(bucket: str, key: str, source: Path, *, content_type: str | None = None, metadata: str | None = None) -> None:
    extra: dict[str, object] = {}
    if content_type:
        extra["ContentType"] = content_type
    if metadata:
        name, value = metadata.split("=", 1)
        extra["Metadata"] = {name: value}
    s3_client().upload_file(str(source), bucket, key, ExtraArgs=extra or None)


def put_json(bucket: str, key: str, payload: dict[str, object], scratch: Path) -> None:
    path = scratch / f"marker-{hashlib.sha256(key.encode()).hexdigest()}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    put_file(bucket, key, path, content_type="application/json")


def read_success(bucket: str, key: str) -> dict[str, object] | None:
    try:
        head_object(bucket, key)
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code")
        if str(code) in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    response = s3_client().get_object(Bucket=bucket, Key=key)
    return json.loads(response["Body"].read().decode("utf-8"))


def validate_output(output: Path, language: str, source_identity: dict[str, object]) -> dict[str, object]:
    manifest = json.loads((output / "pipeline_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "completed" or manifest.get("languages") != [language]:
        raise RuntimeError("pipeline manifest does not satisfy the one-language contract")
    decoding = manifest.get("decoding", {})
    if decoding.get("beam_size") != 1:
        raise RuntimeError("pipeline did not use beam 1")
    for required in ("model_bin_sha256", "pipeline_code_sha256", "input_sha256"):
        if not manifest.get(required):
            raise RuntimeError(f"pipeline manifest lacks {required}")
    language_dir = output / language
    audit = json.loads((language_dir / "quality_audit.json").read_text(encoding="utf-8"))
    reassembly = json.loads((language_dir / "reassembly_report.json").read_text(encoding="utf-8"))
    if audit.get("status") != "passed":
        raise RuntimeError(f"quality audit failed: {audit.get('failure_counts')}")
    if audit.get("remaining_fatal_documents"):
        raise RuntimeError(f"post-reassembly integrity failures remain: {audit.get('remaining_fatal_documents')}")
    for field in ("option_label_mismatches", "answer_label_mismatches", "line_count_mismatches"):
        if reassembly.get(field) != 0:
            raise RuntimeError(f"structural audit failed: {field}={reassembly.get(field)}")
    return manifest


def publish(output: Path, bucket: str, prefix: str, language: str) -> list[dict[str, object]]:
    required = [
        output / "pipeline_manifest.json", output / "worklist_report.json",
        output / language / "translated_documents.parquet",
        output / language / "ct2_report.json",
        output / language / "reassembly_report.json",
        output / language / "quarantine_manifest.jsonl",
        output / language / "quality_audit.json",
        output / language / "quality_audit_examples.jsonl",
    ]
    required.extend(path for path in (
        output / "entity_build_report.json",
        output / "entity_replacements.json",
        output / language / "entity_restore_report.json",
    ) if path.is_file())
    uploaded: list[dict[str, object]] = []
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256_file(path)
        key = f"{prefix}/files/{path.relative_to(output).as_posix()}"
        put_file(bucket, key, path, metadata=f"sha256={digest}")
        uploaded.append({"key": key, "bytes": path.stat().st_size, "sha256": digest})
    return uploaded


class PersistentCT2Session:
    """Run checkpoint pipelines without repeatedly loading the GPU model.

    The base pipeline is intentionally still invoked once per checkpoint: it
    owns the transactional worklist, keyed reassembly, quality audit, and S3
    publication boundary.  Its CT2 stage is intercepted and run in this
    process, however, so every checkpoint of every assigned source shard
    reuses one compatible CTranslate2 ``Translator`` instance.
    """

    def __init__(self) -> None:
        self._original_translator = None
        self._translator = None
        self._translator_signature: tuple[object, ...] | None = None
        self._original_executor_factory = None
        self._executor = None
        self._executor_signature: tuple[object, ...] | None = None
        self.model_loads = 0

    def _translator_factory(self, *arguments: object, **keywords: object):
        signature = (
            str(arguments[0]) if arguments else str(keywords.get("model_path", "")),
            keywords.get("device"),
            keywords.get("compute_type"),
            keywords.get("flash_attention"),
            keywords.get("max_queued_batches"),
        )
        if self._translator is None:
            if self._original_translator is None:
                raise RuntimeError("CTranslate2 factory was called before initialization")
            self._translator = self._original_translator(*arguments, **keywords)
            self._translator_signature = signature
            self.model_loads += 1
        elif signature != self._translator_signature:
            raise RuntimeError(
                "Refusing to reuse a CT2 model across incompatible runtime settings: "
                f"{signature!r} != {self._translator_signature!r}"
            )
        return self._translator

    def _executor_factory(self, *arguments: object, **keywords: object):
        """Keep IndicTrans preprocessing workers alive with the CT2 model.

        Recreating a spawned process pool after CT2 is initialized invalidated
        the CUDA device on the tested A10G runtime.  The exact same processor
        configuration is therefore retained for this one-language session.
        ``indictrans2_ct2_pipeline.main`` calls ``shutdown`` after each
        checkpoint; the lease deliberately makes that a checkpoint no-op and
        ``close`` performs the one real shutdown at worker completion.
        """
        signature = (
            keywords.get("max_workers"),
            keywords.get("initializer"),
            tuple(keywords.get("initargs", ())),
        )
        if self._executor is None:
            if self._original_executor_factory is None:
                raise RuntimeError("ProcessPoolExecutor factory called before initialization")
            self._executor = self._original_executor_factory(*arguments, **keywords)
            self._executor_signature = signature
        elif signature != self._executor_signature:
            raise RuntimeError("Refusing to reuse preprocessing workers across incompatible settings")
        return _PersistentExecutorLease(self._executor)

    def run_base_pipeline(self, command: list[str]) -> None:
        """Execute the base pipeline in-process while preserving its gates."""
        import ctranslate2

        if self._original_translator is None:
            self._original_translator = ctranslate2.Translator
            ctranslate2.Translator = self._translator_factory
        base = importlib.import_module("run_fact_seeking_base_multilingual_pipeline")
        ct2 = importlib.import_module("indictrans2_ct2_pipeline")
        if self._original_executor_factory is None:
            self._original_executor_factory = ct2.concurrent.futures.ProcessPoolExecutor
            ct2.concurrent.futures.ProcessPoolExecutor = self._executor_factory
        original_run = base.run
        original_argv = sys.argv[:]

        in_process_stages = {
            "build_fact_seeking_structured_worklist.py": "build_fact_seeking_structured_worklist",
            "indictrans2_ct2_pipeline.py": "indictrans2_ct2_pipeline",
            "reassemble_fact_seeking_ct2.py": "reassemble_fact_seeking_ct2",
            "audit_indic_translation_quality.py": "audit_indic_translation_quality",
        }

        def dispatch(stage_command: list[str], environment: dict[str, str]) -> None:
            script_name = Path(stage_command[1]).name if len(stage_command) >= 2 else ""
            module_name = in_process_stages.get(script_name)
            if module_name is not None:
                stage_argv = sys.argv[:]
                try:
                    sys.argv = [stage_command[1], *stage_command[2:]]
                    # A subprocess fork after CUDA is initialized can poison
                    # CTranslate2's device state. All checkpoint stages are
                    # plain CLI modules, so invoke them directly and retain
                    # the exact argument contracts without forking.
                    (ct2 if module_name == "indictrans2_ct2_pipeline"
                     else importlib.import_module(module_name)).main()
                finally:
                    sys.argv = stage_argv
                return
            original_run(stage_command, environment)

        base.run = dispatch
        try:
            # ``command`` is the old subprocess argv: interpreter, script,
            # then the base-pipeline CLI arguments.
            sys.argv = [command[1], *command[2:]]
            base.main()
        finally:
            sys.argv = original_argv
            base.run = original_run

    def run_ct2_stage(self, command: list[str]) -> None:
        """Run only a CT2 CLI stage in this persistent GPU process.

        The streaming executor builds worklists and commits audited outputs in
        separate spawned CPU workers.  It calls this method for the one stage
        that must own the resident CUDA context.
        """
        import ctranslate2

        if self._original_translator is None:
            self._original_translator = ctranslate2.Translator
            ctranslate2.Translator = self._translator_factory
        ct2 = importlib.import_module("indictrans2_ct2_pipeline")
        if self._original_executor_factory is None:
            self._original_executor_factory = ct2.concurrent.futures.ProcessPoolExecutor
            ct2.concurrent.futures.ProcessPoolExecutor = self._executor_factory
        original_argv = sys.argv[:]
        try:
            sys.argv = [command[1], *command[2:]]
            ct2.main()
        finally:
            sys.argv = original_argv

    def close(self) -> None:
        if self._original_translator is None:
            return
        import ctranslate2

        ctranslate2.Translator = self._original_translator
        self._translator = None
        if self._original_executor_factory is not None:
            ct2 = importlib.import_module("indictrans2_ct2_pipeline")
            ct2.concurrent.futures.ProcessPoolExecutor = self._original_executor_factory
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None


class _PersistentExecutorLease:
    """Expose a persistent process pool without allowing checkpoint shutdown."""

    def __init__(self, executor: object) -> None:
        self._executor = executor

    def submit(self, *arguments: object, **keywords: object):
        return self._executor.submit(*arguments, **keywords)

    def shutdown(self, *arguments: object, **keywords: object) -> None:
        # The enclosing PersistentCT2Session owns the actual shutdown.
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-s3-uri", required=True, action="append",
        help="One assigned source shard; repeat this argument to stream all seven shards through one resident CT2 model.",
    )
    parser.add_argument("--destination-s3-uri", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--target-language", required=True, choices=sorted(LANGUAGES))
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--indictrans-repo", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument(
        "--rows-per-chunk", type=int, default=200_000,
        help="Checkpoint size. CT2 stays resident for this complete group; 200k amortizes model startup while retaining bounded recovery.",
    )
    parser.add_argument("--max-unit-chars", type=int, default=320)
    parser.add_argument("--max-batch-tokens", type=int, default=163_840)
    parser.add_argument("--preprocess-batch-size", type=int, default=12_288)
    parser.add_argument("--preprocess-workers", type=int, default=4)
    parser.add_argument(
        "--max-chunks-per-source", type=int,
        help="Testing only: stop after this many checkpoint groups per source. Never use for a production fleet.",
    )
    parser.add_argument("--keep-successful-local", action="store_true")
    args = parser.parse_args()
    if not args.run_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in args.run_id):
        raise ValueError("--run-id may contain only letters, numbers, dot, underscore, and hyphen")
    if (args.rows_per_chunk < 1 or args.max_unit_chars < 128 or args.max_batch_tokens < 256
            or args.preprocess_batch_size < 1):
        raise ValueError("invalid chunking or batching settings")
    if args.max_chunks_per_source is not None and args.max_chunks_per_source < 1:
        raise ValueError("--max-chunks-per-source must be positive")

    destination_bucket, destination_prefix = parse_s3_uri(args.destination_s3_uri)
    source_uris = list(args.source_s3_uri)
    if len(source_uris) != len(set(source_uris)):
        raise ValueError("Duplicate --source-s3-uri is unsafe")
    completed = skipped = 0
    completed_by_source: dict[str, int] = {}
    session = PersistentCT2Session()
    try:
        for source_uri in source_uris:
            source_bucket, source_key = parse_source_uri(source_uri)
            source_hash = hashlib.sha256(source_uri.encode()).hexdigest()[:20]
            scratch = args.scratch_root.resolve() / args.run_id / args.target_language / source_hash
            scratch.mkdir(parents=True, exist_ok=True)
            head = head_object(source_bucket, source_key)
            source_identity = {
                "uri": source_uri,
                "etag": str(head["ETag"]).strip('"'),
                "bytes": int(head["ContentLength"]),
            }
            local_source = scratch / "source.parquet"
            download_object(source_bucket, source_key, local_source)
            if local_source.stat().st_size != source_identity["bytes"]:
                raise RuntimeError("source download size does not match immutable S3 identity")
            reread = head_object(source_bucket, source_key)
            if str(reread["ETag"]).strip('"') != source_identity["etag"] or int(reread["ContentLength"]) != source_identity["bytes"]:
                raise RuntimeError("source object changed while it was being downloaded")

            parquet = pq.ParquetFile(local_source)
            source_completed = 0
            for chunk_index, batch in enumerate(parquet.iter_batches(batch_size=args.rows_per_chunk)):
                if (args.max_chunks_per_source is not None
                        and chunk_index >= args.max_chunks_per_source):
                    break
                row_start = chunk_index * args.rows_per_chunk
                row_end = row_start + batch.num_rows
                identity = dict(source_identity, row_start=row_start, row_end=row_end, target_language=args.target_language)
                content_key = json.dumps(identity, sort_keys=True, separators=(",", ":"))
                chunk_id = hashlib.sha256(content_key.encode("utf-8")).hexdigest()
                remote_prefix = f"{destination_prefix}/{args.run_id}/language={args.target_language}/source={source_hash}/chunk={chunk_id}"
                success_key = f"{remote_prefix}/_SUCCESS.json"
                existing = read_success(destination_bucket, success_key)
                if existing is not None:
                    if existing.get("status") == "completed" and existing.get("source_identity") == identity:
                        skipped += 1
                        continue
                    raise RuntimeError(f"conflicting success marker exists: s3://{destination_bucket}/{success_key}")
                root = scratch / f"chunk-{chunk_index:06d}-{chunk_id[:12]}"
                root.mkdir()
                input_path = root / "input.parquet"
                pq.write_table(pa.Table.from_batches([batch]), input_path, compression="zstd")
                output = root / "output"
                command = [
                    sys.executable, str(SCRIPT_DIR / "run_fact_seeking_base_multilingual_pipeline.py"),
                    "--input-path", str(input_path), "--source-shard-id", f"{source_uri}#rows={row_start}:{row_end}",
                    "--output-dir", str(output), "--model-root", str(args.model_root.resolve()),
                    "--indictrans-repo", str(args.indictrans_repo.resolve()), "--workdir", str(root / "runtime"),
                    "--languages", args.target_language, "--beam-size", "1", "--compute-type", "int8_float16",
                    "--max-unit-chars", str(args.max_unit_chars), "--max-batch-tokens", str(args.max_batch_tokens),
                    "--preprocess-batch-size", str(args.preprocess_batch_size),
                    "--preprocess-workers", str(args.preprocess_workers),
                ]
                try:
                    session.run_base_pipeline(command)
                    manifest = validate_output(output, args.target_language, identity)
                    files = publish(output, destination_bucket, remote_prefix, args.target_language)
                    marker = {
                        "status": "completed", "run_id": args.run_id, "source_identity": identity,
                        "source_shard_id": manifest["source_shard_id"], "language": args.target_language,
                        "model": manifest["model"], "model_bin_sha256": manifest["model_bin_sha256"],
                        "pipeline_code_sha256": manifest["pipeline_code_sha256"], "decoding": manifest["decoding"],
                        "worker_session": {
                            "ct2_model_loads": session.model_loads,
                            "policy": "one resident CT2 model is reused across every checkpoint and assigned source shard",
                        },
                        "objects": files,
                    }
                    put_json(destination_bucket, success_key, marker, root)
                except Exception as error:
                    failure = {"status": "failed", "source_identity": identity, "language": args.target_language, "error": repr(error), "traceback": traceback.format_exc()}
                    put_json(destination_bucket, f"{remote_prefix}/_FAILURE.json", failure, root)
                    raise
                completed += 1
                source_completed += 1
                if not args.keep_successful_local:
                    shutil.rmtree(root)
            completed_by_source[source_uri] = source_completed
    finally:
        session.close()
    print(json.dumps({
        "status": "completed", "sources": source_uris, "language": args.target_language,
        "processed_chunks": completed, "skipped_completed_chunks": skipped,
        "processed_chunks_by_source": completed_by_source,
        "ct2_model_loads": session.model_loads,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
