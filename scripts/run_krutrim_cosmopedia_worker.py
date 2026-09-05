#!/usr/bin/env python3
"""Publish-safe, one-GPU Krutrim Translate worker for Cosmopedia Parquet shards.

Each source input must contain complete documents.  The worker writes a keyed
sentence worklist, uses one resident official Krutrim CTranslate2 model for all
assigned shards, and publishes only documents that survive reassembly and the
hard quality audit.  A completed source identity is immutable and skipped on
retry; incomplete work is deliberately retained for diagnosis rather than
overwritten.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import boto3
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.exceptions import ClientError

import attach_translation_results


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_ID = "krutrim-ai-labs/Krutrim-Translate"
SUPPORTED_TARGETS = (
    "hin_Deva", "ben_Beng", "tam_Taml", "guj_Gujr", "mal_Mlym",
    "tel_Telu", "mar_Deva", "kan_Knda", "pan_Guru",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in {"_SUCCESS.json", "_FAILURE.json"}
    }


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri!r}")
    return parsed.netloc, parsed.path.strip("/")


def remote_completion(s3, bucket: str, key: str, identity: dict[str, object]) -> bool:
    """Return true only for an immutable, fully published checkpoint."""
    try:
        response = s3.get_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response["Error"]["Code"] in {"NoSuchKey", "404", "NotFound"}:
            return False
        raise
    marker = json.loads(response["Body"].read())
    if marker.get("status") == "completed" and marker.get("source_identity") == identity:
        return True
    raise RuntimeError(f"Conflicting remote completion marker: s3://{bucket}/{key}")


def publish_checkpoint(s3, bucket: str, prefix: str, output: Path, identity: dict[str, object]) -> None:
    """Upload all checkpoint files, then make the completion marker visible last."""
    marker = output / "_SUCCESS.json"
    if not marker.is_file():
        raise FileNotFoundError(marker)
    local_marker = json.loads(marker.read_text(encoding="utf-8"))
    if local_marker.get("status") != "completed" or local_marker.get("source_identity") != identity:
        raise RuntimeError(f"local checkpoint marker does not match immutable identity: {marker}")
    for path in sorted(output.rglob("*")):
        if path.is_file() and path != marker:
            s3.upload_file(str(path), bucket, f"{prefix}/{path.relative_to(output)}")
    # A marker is both the idempotency record and the commit point, therefore
    # it is uploaded only after every referenced object.
    s3.put_object(
        Bucket=bucket, Key=f"{prefix}/_SUCCESS.json",
        Body=(json.dumps(local_marker, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        ContentType="application/json",
    )


def run_module(module_name: str, argv: list[str]) -> None:
    module = importlib.import_module(module_name)
    old_argv = sys.argv[:]
    try:
        sys.argv = [module_name, *argv]
        module.main()
    finally:
        sys.argv = old_argv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, action="append", required=True)
    parser.add_argument("--source-s3-uri", action="append", help="Immutable original source URI; repeated in input order.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--destination-s3-uri", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--target-language", required=True, choices=SUPPORTED_TARGETS)
    parser.add_argument("--model-revision", required=True, help="Pinned Hugging Face revision recorded in every manifest")
    parser.add_argument("--max-prose-chars", type=int, default=480)
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--max-batch-tokens", type=int, default=24576)
    parser.add_argument("--preprocess-batch-size", type=int, default=8192)
    parser.add_argument(
        "--spm-threads", type=int, default=3,
        help="CPU threads for deterministic batched SentencePiece encoding. One vCPU remains available to the GPU/runtime.",
    )
    parser.add_argument("--max-input-length", type=int, default=4096)
    parser.add_argument("--max-decoding-length", type=int, default=256)
    parser.add_argument("--compute-type", choices=("float16", "int8_float16"), default="float16")
    parser.add_argument(
        "--rows-per-checkpoint", type=int, default=25000,
        help="Maximum number of complete documents materialized and processed at once. "
             "This is a memory-safety boundary, never a sentence or document split.",
    )
    parser.add_argument("--run-report-path", type=Path, help="Write one durable status record for this assignment.")
    parser.add_argument(
        "--max-quarantine-rate", type=float, required=True,
        help="Hard per-source-shard limit. Set only after the production gate measures a representative shard.",
    )
    return parser.parse_args()


class KrutrimDecoder:
    """Official Krutrim preprocessing/postprocessing with a resident FP16 CT2 model."""

    def __init__(self, model_dir: Path, target_language: str, args: argparse.Namespace):
        import ctranslate2
        from inference.engine import Model

        self.args = args
        self.target_language = target_language
        self.model_dir = model_dir
        self.model = Model(str(model_dir), device="cuda", model_type="ctranslate2")
        if self.args.compute_type != self.model.translator.compute_type:
            self.model.translator = ctranslate2.Translator(
                str(model_dir), device="cuda", compute_type=self.args.compute_type,
            )
        if self.model.translator.compute_type != self.args.compute_type:
            raise RuntimeError(
                f"Requested Krutrim compute type {self.args.compute_type}, "
                f"got {self.model.translator.compute_type}"
            )
        self.cuda_devices = ctranslate2.get_cuda_device_count()
        if self.cuda_devices != 1:
            raise RuntimeError(f"Worker requires exactly one visible CUDA device, got {self.cuda_devices}")

        # Krutrim's reference wrapper calls SentencePiece once per sentence.
        # SentencePiece's list API produces identical pieces while using its
        # native thread pool, eliminating hundreds of thousands of Python
        # crossings per checkpoint without changing model input.
        def batched_apply_spm(sentences: list[str]) -> list[str]:
            encoded = self.model.sp_src.encode(
                sentences, out_type=str, num_threads=self.args.spm_threads
            )
            return [" ".join(pieces) for pieces in encoded]

        self.model.apply_spm = batched_apply_spm

    def warmup(self, source: str) -> None:
        result = self.model.batch_translate([source], "eng_Latn", self.target_language, self.args.beam_size)
        if len(result) != 1:
            raise RuntimeError("Krutrim warmup changed batch cardinality")

    def prepare(self, source: list[str]) -> tuple[list[str], list[object], int]:
        prepared, maps = self.model.preprocess_batch(source, "eng_Latn", self.target_language)
        if len(prepared) != len(source) or len(maps) != len(source):
            raise RuntimeError("Krutrim preprocessing changed batch cardinality")
        return prepared, list(maps), sum(len(item.split()) for item in prepared)

    def decode(self, prepared: list[str], maps: list[object]) -> tuple[list[str], list[object], int]:
        decoded = self.model.translator.translate_batch(
            [line.strip().split(" ") for line in prepared],
            max_batch_size=self.args.max_batch_tokens,
            batch_type="tokens",
            max_input_length=self.args.max_input_length,
            max_decoding_length=self.args.max_decoding_length,
            beam_size=self.args.beam_size,
            no_repeat_ngram_size=3,
            return_scores=False,
        )
        if len(decoded) != len(prepared):
            raise RuntimeError("Krutrim decoding changed batch cardinality")
        rendered = self.model.postprocess(
            [" ".join(item.hypotheses[0]) for item in decoded], maps, self.target_language
        )
        if len(rendered) != len(prepared):
            raise RuntimeError("Krutrim postprocessing changed batch cardinality")
        return rendered, list(decoded), sum(len(item.hypotheses[0]) for item in decoded)

    def translate(self, source: list[str]) -> tuple[list[str], list[object], int, int]:
        prepared, maps, input_tokens = self.prepare(source)
        rendered, decoded, output_tokens = self.decode(prepared, maps)
        return rendered, decoded, input_tokens, output_tokens


def _retry_numeric_fragments(
    decoder: KrutrimDecoder, failures: list[dict[str, object]]
) -> tuple[dict[str, str], dict[str, int]]:
    """Salvage rare numeric failures by translating only prose around values.

    The normal path keeps complete sentences for quality.  Only when the model
    drops or invents an immutable number do we take this deterministic fallback:
    numeric spans never enter MT, surrounding fragments are translated in one
    batched retry, and exact source values are reinserted in source order.
    """
    from immutable_values import ImmutableValueError, enforce_numeric_value_integrity, find_immutable_numeric_spans

    plans: list[tuple[str, str, list[object], list[tuple[str, int | None]]]] = []
    fragments: list[str] = []
    for record in failures:
        source = str(record["source"])
        spans = find_immutable_numeric_spans(source)
        if not spans:
            continue
        pieces: list[tuple[str, int | None]] = []
        cursor = 0
        for span in spans:
            raw = source[cursor:span.start]
            if raw.strip():
                pieces.append((raw, len(fragments)))
                fragments.append(raw)
            elif raw:
                pieces.append((raw, None))
            pieces.append((source[span.start:span.end], None))
            cursor = span.end
        raw = source[cursor:]
        if raw.strip():
            pieces.append((raw, len(fragments)))
            fragments.append(raw)
        elif raw:
            pieces.append((raw, None))
        plans.append((str(record["record_id"]), source, list(spans), pieces))

    translated_fragments: list[str] = []
    retry_source_tokens = retry_generated_tokens = 0
    for offset in range(0, len(fragments), decoder.args.preprocess_batch_size):
        rendered, _decoded, source_tokens, generated_tokens = decoder.translate(
            fragments[offset:offset + decoder.args.preprocess_batch_size]
        )
        translated_fragments.extend(rendered)
        retry_source_tokens += source_tokens
        retry_generated_tokens += generated_tokens

    recovered: dict[str, str] = {}
    for record_id, source, _spans, pieces in plans:
        rendered_pieces: list[str] = []
        for raw, translated_index in pieces:
            if translated_index is None:
                rendered_pieces.append(raw)
                continue
            target = translated_fragments[translated_index]
            leading = raw[: len(raw) - len(raw.lstrip())]
            trailing = raw[len(raw.rstrip()):]
            rendered_pieces.append(leading + target.strip() + trailing)
        candidate = "".join(rendered_pieces)
        try:
            candidate, _ = enforce_numeric_value_integrity(source, candidate)
        except ImmutableValueError:
            continue
        recovered[record_id] = candidate
    return recovered, {
        "attempted_units": len(plans), "recovered_units": len(recovered),
        "retry_source_tokens": retry_source_tokens,
        "retry_generated_tokens": retry_generated_tokens,
    }


def retry_numeric_failures(
    decoder: KrutrimDecoder, failures: list[dict[str, object]]
) -> tuple[dict[str, str], dict[str, int]]:
    """Retry numeric failures with full context, then a narrow last resort."""
    from immutable_values import ImmutableValueError, enforce_numeric_value_integrity, find_immutable_numeric_spans

    eligible: list[dict[str, object]] = []
    masked_sources: list[str] = []
    replacement_maps: list[dict[str, str]] = []
    for record_index, record in enumerate(failures):
        source = str(record["source"])
        # A data URI is parser-owned in the corrected pipeline. Do not try to
        # salvage an old parser leak by translating binary payload fragments.
        if "data:" in source.casefold():
            continue
        spans = find_immutable_numeric_spans(source)
        if not spans:
            continue
        # Krutrim's reference preprocessor splits a sequence after 1,024 SPM
        # pieces, which would change retry cardinality. Number-dense tables or
        # lists can expand dramatically when every value becomes a URL proxy;
        # send those rare units directly to the fragment fallback instead.
        if len(spans) > 8:
            continue
        masked = source
        replacements: dict[str, str] = {}
        for span_index, span in reversed(list(enumerate(spans))):
            proxy = f"https://ct2-value.invalid/{record_index}-{span_index}"
            if proxy in source:
                raise RuntimeError("Source contains reserved numeric retry proxy")
            replacements[proxy] = source[span.start:span.end]
            masked = masked[:span.start] + proxy + masked[span.end:]
        if len(masked) > 800:
            continue
        eligible.append(record)
        masked_sources.append(masked)
        replacement_maps.append(replacements)

    masked_outputs: list[str] = []
    retry_source_tokens = retry_generated_tokens = 0
    for offset in range(0, len(masked_sources), decoder.args.preprocess_batch_size):
        rendered, _decoded, source_tokens, generated_tokens = decoder.translate(
            masked_sources[offset:offset + decoder.args.preprocess_batch_size]
        )
        masked_outputs.extend(rendered)
        retry_source_tokens += source_tokens
        retry_generated_tokens += generated_tokens

    recovered: dict[str, str] = {}
    for record, target, replacements in zip(eligible, masked_outputs, replacement_maps):
        try:
            for proxy, value in replacements.items():
                if target.count(proxy) != 1:
                    raise ImmutableValueError("numeric retry proxy cardinality changed")
                target = target.replace(proxy, value, 1)
            target, _ = enforce_numeric_value_integrity(str(record["source"]), target)
        except ImmutableValueError:
            continue
        recovered[str(record["record_id"])] = target

    unresolved = [record for record in failures if str(record["record_id"]) not in recovered]
    fragment_candidates = [
        record for record in unresolved if "data:" not in str(record["source"]).casefold()
    ]
    fragment_recovered, fragment_report = _retry_numeric_fragments(decoder, fragment_candidates)
    recovered.update(fragment_recovered)
    return recovered, {
        "initial_failure_units": len(failures),
        "masked_attempted_units": len(eligible),
        "masked_recovered_units": len(recovered) - len(fragment_recovered),
        "fragment_attempted_units": fragment_report["attempted_units"],
        "fragment_recovered_units": fragment_report["recovered_units"],
        "recovered_units": len(recovered),
        "final_failure_units": len(failures) - len(recovered),
        "retry_source_tokens": retry_source_tokens + fragment_report["retry_source_tokens"],
        "retry_generated_tokens": retry_generated_tokens + fragment_report["retry_generated_tokens"],
    }


def decode_worklist(decoder: KrutrimDecoder, worklist: Path, results: Path) -> dict[str, object]:
    from immutable_values import ImmutableValueError, enforce_numeric_value_integrity

    rows = pq.read_table(worklist, columns=["record_id", "text"]).to_pylist()
    if not rows:
        raise RuntimeError("Translation worklist is empty")
    if results.exists():
        raise FileExistsError(f"Refusing to overwrite existing result: {results}")
    decoder.warmup(str(rows[0]["text"]))
    partial = results.with_suffix(results.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"Refusing to overwrite unfinished result: {partial}")
    started = time.perf_counter()
    source_tokens = generated_tokens = repairs = failures = 0
    failed_records: list[dict[str, object]] = []
    try:
        with gzip.open(partial, "wt", encoding="utf-8", compresslevel=1) as handle:
            for offset in range(0, len(rows), decoder.args.preprocess_batch_size):
                batch = rows[offset:offset + decoder.args.preprocess_batch_size]
                source = [str(item["text"]) for item in batch]
                translated, decoded, input_tokens, output_tokens = decoder.translate(source)
                source_tokens += input_tokens
                generated_tokens += output_tokens
                for item, decoded_item, target in zip(batch, decoded, translated):
                    fallback_reason = None
                    if len(decoded_item.hypotheses[0]) >= decoder.args.max_decoding_length - 1:
                        # A sentence-level target reaching this cap is a
                        # degenerate decode, not a publishable truncation.
                        fallback_reason = "decode_length_cap"
                        failures += 1
                    try:
                        target, repaired = enforce_numeric_value_integrity(str(item["text"]), target)
                        repairs += repaired
                    except ImmutableValueError:
                        # Preserve raw model output for review, but reassembly
                        # will omit the whole owning document from publication.
                        fallback_reason = "immutable_value_integrity_failure"
                        failures += 1
                    record: dict[str, object] = {
                        "record_id": str(item["record_id"]), "source": str(item["text"]), "translation": target,
                    }
                    if fallback_reason:
                        record["fallback_reason"] = fallback_reason
                        failed_records.append(record)
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        numeric_recovered, retry_report = retry_numeric_failures(decoder, failed_records)
        if numeric_recovered:
            rewritten = partial.with_suffix(partial.suffix + ".numeric-retry")
            with gzip.open(partial, "rt", encoding="utf-8") as source_handle, gzip.open(
                rewritten, "wt", encoding="utf-8", compresslevel=1
            ) as target_handle:
                for line in source_handle:
                    record = json.loads(line)
                    recovered = numeric_recovered.get(str(record["record_id"]))
                    if recovered is not None:
                        record["translation"] = recovered
                        record.pop("fallback_reason", None)
                    target_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            os.replace(rewritten, partial)
        source_tokens += retry_report["retry_source_tokens"]
        generated_tokens += retry_report["retry_generated_tokens"]
        failures = len(failed_records) - retry_report["recovered_units"]
        os.replace(partial, results)
    except BaseException:
        # A partial file is forensic state, not a valid resume point.
        raise
    elapsed = time.perf_counter() - started
    return {
        "translation_units": len(rows), "source_tokens": source_tokens, "generated_tokens": generated_tokens,
        "post_warmup_wall_seconds": elapsed,
        "source_tokens_per_second_wall": source_tokens / max(elapsed, 1e-9),
        "immutable_value_repairs": repairs, "immutable_value_failure_units": failures,
        "numeric_fragment_retry": retry_report,
    }


def build_and_publish(source: Path, output: Path, identity: dict[str, object], decoder: KrutrimDecoder) -> dict[str, object]:
    if output.exists():
        marker = output / "_SUCCESS.json"
        if marker.is_file():
            existing = json.loads(marker.read_text(encoding="utf-8"))
            if existing.get("status") == "completed" and existing.get("source_identity") == identity:
                return {"status": "skipped_completed", "output": str(output)}
        raise FileExistsError(f"Refusing to overwrite incomplete/conflicting output: {output}")
    staging = output.parent / f".{output.name}.partial"
    if staging.exists():
        # Staging is derived exclusively from the immutable source identity.
        # Preserve its small failure record, then discard bulky partial
        # products so a restart retries instead of dying on this checkpoint.
        previous_failure = staging / "_FAILURE.json"
        if previous_failure.is_file():
            shutil.copy2(previous_failure, output.parent / f"{output.name}.previous_failure.json")
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=False)
    started = time.time()
    try:
        run_module("parse_cosmopedia_sentence_documents", [
            "--input-path", str(source), "--documents-output", str(staging / "documents.parquet"),
            "--spans-output", str(staging / "source_spans.parquet"),
            "--report-output", str(staging / "parse_report.json"),
            "--quarantine-manifest-path", str(staging / "quarantine_manifest.jsonl"),
            "--max-prose-chars", str(decoder.args.max_prose_chars),
        ])
        run_module("build_cosmopedia_sentence_worklist", [
            "--spans-path", str(staging / "source_spans.parquet"),
            "--output-path", str(staging / "sentence_worklist.parquet"),
            "--report-path", str(staging / "worklist_report.json"),
        ])
        model_report = decode_worklist(decoder, staging / "sentence_worklist.parquet", staging / "krutrim_results.jsonl.gz")
        model_report.update({
            "status": "completed", "model": MODEL_ID, "model_bin_sha256": sha256(decoder.model_dir / "model.bin"),
            "target_language": decoder.target_language,
            "decoding": {"beam_size": decoder.args.beam_size, "max_input_length": decoder.args.max_input_length,
                         "max_decoding_length": decoder.args.max_decoding_length, "no_repeat_ngram_size": 3,
                         "return_scores": False},
            "batching": {"type": "tokens", "max_batch_tokens": decoder.args.max_batch_tokens,
                         "preprocess_batch_size": decoder.args.preprocess_batch_size,
                         "spm_threads": decoder.args.spm_threads,
                         "preprocess_lookahead_batches": 0},
            "compute_type": decoder.model.translator.compute_type,
        })
        (staging / "model_report.json").write_text(json.dumps(model_report, indent=2) + "\n", encoding="utf-8")
        run_module("attach_translation_results", [
            "--worklist-path", str(staging / "sentence_worklist.parquet"), "--results-path", str(staging / "krutrim_results.jsonl.gz"),
            "--output-path", str(staging / "attached.parquet"), "--report-path", str(staging / "attach_report.json"),
        ])
        quarantine = staging / "quarantine_manifest.jsonl"
        run_module("reassemble_translation_spans", [
            "--documents-path", str(staging / "documents.parquet"), "--spans-path", str(staging / "source_spans.parquet"),
            "--translations-path", str(staging / "attached.parquet"), "--output-path", str(staging / "pre_audit_documents.parquet"),
            "--report-path", str(staging / "reassembly_report.json"), "--quarantine-manifest-path", str(quarantine),
        ])
        run_module("audit_indic_translation_quality", [
            "--input-path", str(staging / "pre_audit_documents.parquet"), "--target-language", decoder.target_language,
            "--report-path", str(staging / "quality_audit_report.json"), "--examples-path", str(staging / "quality_audit_examples.jsonl"),
            "--numeric-policy", "protected_nonordinal", "--quarantine-output-path", str(staging / "translated_documents.parquet"),
            "--quarantine-manifest-path", str(quarantine),
        ])
        parser_report = json.loads((staging / "parse_report.json").read_text(encoding="utf-8"))
        reassembly = json.loads((staging / "reassembly_report.json").read_text(encoding="utf-8"))
        quality = json.loads((staging / "quality_audit_report.json").read_text(encoding="utf-8"))
        parser_quarantined = int(parser_report["quarantined_documents"])
        quarantined = parser_quarantined + int(reassembly["quarantined_documents"]) + int(quality["quarantined_documents"])
        source_documents = int(parser_report["source_documents"])
        quarantine_rate_exceeded = quarantined / max(source_documents, 1) > decoder.args.max_quarantine_rate
        manifest = {
            "status": "completed", "source_identity": identity, "target_language": decoder.target_language,
            "model": MODEL_ID, "model_revision": decoder.args.model_revision,
            "model_bin_sha256": model_report["model_bin_sha256"], "parser_version": "cosmopedia-pysbd-sentence-first-v9",
            "literal_policy": "all detected literals are source-owned and never enter Krutrim",
            "numeric_policy": "contextual prose plus exact post-decode repair or complete-document quarantine",
            "quarantine": {"source_documents": source_documents, "published_documents": int(quality["published_documents"]),
                           "quarantined_documents": quarantined, "parser_quarantined_documents": parser_quarantined,
                           "max_rate": decoder.args.max_quarantine_rate, "rate_exceeded": quarantine_rate_exceeded},
            "reports": {name: json.loads((staging / f"{name}.json").read_text(encoding="utf-8")) for name in (
                "parse_report", "worklist_report", "model_report", "attach_report", "reassembly_report", "quality_audit_report")},
            "elapsed_seconds": time.time() - started,
        }
        (staging / "pipeline_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        success = {"status": "completed", "source_identity": identity, "target_language": decoder.target_language,
                   "published_documents": int(quality["published_documents"]), "quarantined_documents": quarantined,
                   "files": file_hashes(staging)}
        (staging / "_SUCCESS.json").write_text(json.dumps(success, indent=2) + "\n", encoding="utf-8")
        output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, output)
        return {"status": "completed", **success}
    except Exception as error:
        failure = {"status": "failed", "source_identity": identity, "error": repr(error), "traceback": traceback.format_exc(),
                   "recoverable": True}
        (staging / "_FAILURE.json").write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
        durable_failure = output.parent / f"{output.name}.last_failure.json"
        durable_failure_partial = output.parent / f".{output.name}.last_failure.json.partial"
        durable_failure_partial.write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
        os.replace(durable_failure_partial, durable_failure)
        # Large staging files are reproducible. The original S3 object, exact
        # row interval, and traceback above are sufficient forensic state.
        shutil.rmtree(staging)
        return failure


def checkpoint_identity(
    source: Path, source_uri: str, source_hash: str, row_start: int, row_end: int
) -> tuple[dict[str, object], str]:
    """Return a stable identity for a whole-document Parquet row interval."""
    identity: dict[str, object] = {
        "uri": source_uri, "sha256": source_hash, "bytes": source.stat().st_size,
        "row_start": row_start, "row_end": row_end,
    }
    checkpoint = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return identity, checkpoint


def existing_completion(output: Path, identity: dict[str, object]) -> bool:
    """Accept only an exact immutable completion; never silently overwrite state."""
    if not output.exists():
        return False
    marker = output / "_SUCCESS.json"
    if not marker.is_file():
        raise FileExistsError(f"Refusing to overwrite incomplete/conflicting output: {output}")
    existing = json.loads(marker.read_text(encoding="utf-8"))
    if existing.get("status") == "completed" and existing.get("source_identity") == identity:
        return True
    raise RuntimeError(f"Conflicting completion marker: {marker}")


def main() -> None:
    args = parse_args()
    if min(args.max_prose_chars, args.beam_size, args.max_batch_tokens, args.preprocess_batch_size, args.spm_threads, args.max_input_length, args.max_decoding_length, args.rows_per_checkpoint) < 1:
        raise ValueError("all batch and length settings must be positive")
    if not 0 <= args.max_quarantine_rate < 1:
        raise ValueError("--max-quarantine-rate must be in [0, 1)")
    source_paths = [path.resolve() for path in args.input_path]
    if len(source_paths) != len(set(source_paths)):
        raise ValueError("duplicate source input is unsafe")
    if any(not path.is_file() for path in source_paths):
        raise FileNotFoundError("all --input-path values must be files")
    source_uris = args.source_s3_uri or [path.as_uri() for path in source_paths]
    if len(source_uris) != len(source_paths) or len(source_uris) != len(set(source_uris)):
        raise ValueError("--source-s3-uri must occur exactly once per distinct input, in input order")
    destination_bucket, destination_prefix = parse_s3_uri(args.destination_s3_uri)
    s3 = boto3.client("s3", region_name=args.region)
    model_dir = args.model_dir.resolve()
    if not (model_dir / "model.bin").is_file():
        raise FileNotFoundError(model_dir / "model.bin")
    decoder = KrutrimDecoder(model_dir, args.target_language, args)
    output_root = args.output_root.resolve()
    completed = skipped = failed = 0
    results: list[dict[str, object]] = []
    for source, source_uri in zip(source_paths, source_uris):
        # A Cosmopedia source is around a gigabyte. Hash it once per source,
        # not once for every 25k-row checkpoint.
        source_hash = sha256(source)
        parquet = pq.ParquetFile(source)
        for index, batch in enumerate(parquet.iter_batches(batch_size=args.rows_per_checkpoint)):
            row_start = index * args.rows_per_checkpoint
            row_end = row_start + batch.num_rows
            identity, checkpoint = checkpoint_identity(source, source_uri, source_hash, row_start, row_end)
            root = output_root / f"language={args.target_language}" / f"source={identity['sha256']}"
            output = root / f"chunk={checkpoint}"
            remote_prefix = (
                f"{destination_prefix}/{args.run_id}/language={args.target_language}/"
                f"source={identity['sha256']}/chunk={checkpoint}"
            )
            input_path = root / f".chunk={checkpoint}.input.parquet"
            try:
                if remote_completion(s3, destination_bucket, f"{remote_prefix}/_SUCCESS.json", identity):
                    result: dict[str, object] = {"status": "skipped_completed_remote", "output": str(output)}
                elif existing_completion(output, identity):
                    publish_checkpoint(s3, destination_bucket, remote_prefix, output, identity)
                    result = {"status": "skipped_completed_local", "output": str(output)}
                else:
                    # The Parquet batch is a contiguous set of whole rows. It
                    # is temporary state derived from the immutable source URI,
                    # checksum, and exact row interval above.
                    input_path.parent.mkdir(parents=True, exist_ok=True)
                    if input_path.exists():
                        input_path.unlink()
                    pq.write_table(pa.Table.from_batches([batch]), input_path, compression="zstd")
                    result = build_and_publish(input_path, output, identity, decoder)
                    if result["status"] == "completed":
                        publish_checkpoint(s3, destination_bucket, remote_prefix, output, identity)
            except Exception as error:
                # S3, materialization, local-resume, and publication failures
                # are checkpoint-scoped. Record them and continue; one bad
                # interval must never kill an otherwise healthy paid worker.
                result = {
                    "status": "failed", "source_identity": identity,
                    "error": repr(error), "traceback": traceback.format_exc(),
                    "recoverable": True, "phase": "checkpoint_controller",
                }
                root.mkdir(parents=True, exist_ok=True)
                failure_path = root / f"chunk={checkpoint}.controller_failure.json"
                failure_partial = root / f".chunk={checkpoint}.controller_failure.json.partial"
                failure_partial.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
                os.replace(failure_partial, failure_path)
            finally:
                # Never retain a checkpoint input after success or failure.
                # The immutable source range is sufficient to retry exactly.
                input_path.unlink(missing_ok=True)
            results.append(result)
            completed += result["status"] == "completed"
            skipped += result["status"].startswith("skipped_completed")
            failed += result["status"] == "failed"
    report = {"status": "completed" if not failed else "completed_with_failed_shards",
              "processed_shards": completed, "skipped_completed_shards": skipped, "failed_shards": failed,
              "checkpoint_rows": args.rows_per_checkpoint,
              "results": results, "model_loads": 1, "model": MODEL_ID, "target_language": args.target_language}
    if args.run_report_path is not None:
        path = args.run_report_path.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
