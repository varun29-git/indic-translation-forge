#!/usr/bin/env python3
"""Run the publishable base-IndicTrans2 Fact-Seeking translation pipeline.

The input has one original document per row. Outputs are transactionally
published only after every requested language has passed keyed attachment,
structural reconstruction, and literal/script integrity checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
LANGUAGES = (
    "hin_Deva", "ben_Beng", "tam_Taml", "guj_Gujr", "mal_Mlym",
    "tel_Telu", "mar_Deva", "kan_Knda", "ory_Orya", "pan_Guru",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command: list[str], environment: dict[str, str]) -> None:
    print(json.dumps({"stage_command": command}), flush=True)
    subprocess.run(command, check=True, env=environment)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument(
        "--source-shard-id", required=True,
        help="Immutable source identity, normally the full S3 object key."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--indictrans-repo", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--languages", nargs="+", default=list(LANGUAGES), choices=LANGUAGES)
    parser.add_argument("--max-documents", type=int)
    parser.add_argument("--max-unit-chars", type=int, default=320)
    parser.add_argument("--max-batch-tokens", type=int, default=163840)
    parser.add_argument("--preprocess-batch-size", type=int, default=12288)
    parser.add_argument("--preprocess-workers", type=int, default=2)
    parser.add_argument("--beam-size", type=int, default=1, choices=(1,))
    parser.add_argument("--compute-type", default="int8_float16", choices=("float16", "int8_float16", "auto"))
    parser.add_argument("--flash-attention", action="store_true", help="Use CT2 FlashAttention when supported by the GPU/runtime.")
    parser.add_argument(
        "--model-provenance",
        default="ai4bharat/indictrans2-en-indic-dist-200M converted locally to CTranslate2 from a pinned Hugging Face checkpoint",
        help="Human-readable provenance recorded in the immutable run manifest.",
    )
    args = parser.parse_args()
    if args.beam_size < 1:
        raise ValueError("--beam-size must be positive")
    source = args.input_path.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    output = args.output_dir.resolve()
    staging = output.parent / f".{output.name}.partial"
    if output.exists() or staging.exists():
        raise FileExistsError(f"Refusing to overwrite output or staging path: {output} / {staging}")
    staging.mkdir(parents=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(SCRIPT_DIR) + os.pathsep + environment.get("PYTHONPATH", "")
    py = sys.executable
    worklist = staging / "worklist.parquet"
    documents = staging / "documents.parquet"
    build_report = staging / "worklist_report.json"
    started = time.perf_counter()
    try:
        build = [py, str(SCRIPT_DIR / "build_fact_seeking_structured_worklist.py"),
                 "--input-path", str(source), "--worklist-output", str(worklist),
                 "--documents-output", str(documents), "--report-output", str(build_report),
                 "--max-unit-chars", str(args.max_unit_chars),
                 "--source-shard-id", args.source_shard_id]
        if args.max_documents is not None:
            build.extend(["--max-documents", str(args.max_documents)])
        run(build, environment)
        language_reports: dict[str, dict[str, object]] = {}
        for language in args.languages:
            language_dir = staging / language
            language_dir.mkdir()
            unit_results = language_dir / "unit_translations.jsonl.gz"
            ct2_report = language_dir / "ct2_report.json"
            ct2_command = [py, str(SCRIPT_DIR / "indictrans2_ct2_pipeline.py"),
                 "--input-path", str(worklist), "--record-id-column", "record_id",
                 "--model-root", str(args.model_root.resolve()), "--indictrans-repo", str(args.indictrans_repo.resolve()),
                 "--workdir", str(args.workdir.resolve()), "--output-path", str(unit_results),
                 "--report-path", str(ct2_report), "--target-language", language,
                 "--chunk-chars", str(args.max_unit_chars), "--preprocess-batch-size", str(args.preprocess_batch_size),
                 "--preprocess-workers", str(args.preprocess_workers), "--prefetch-batches", "2",
                 "--max-batch-tokens", str(args.max_batch_tokens), "--max-input-length", "256",
                 "--max-decoding-length", "256", "--beam-size", str(args.beam_size),
                 "--compute-type", args.compute_type, "--no-repeat-ngram-size", "3", "--retry-degenerate",
                 "--retry-repetition-penalty", "1.2", "--retry-no-repeat-ngram-size", "3",
                 "--fail-on-overlong-input", "--enforce-immutable-values"]
            if args.flash_attention:
                ct2_command.append("--flash-attention")
            run(ct2_command, environment)
            translated_pre_audit = language_dir / "translated_documents.pre_audit.parquet"
            translated = language_dir / "translated_documents.parquet"
            reassembly = language_dir / "reassembly_report.json"
            quarantine = language_dir / "quarantine_manifest.jsonl"
            run([py, str(SCRIPT_DIR / "reassemble_fact_seeking_ct2.py"),
                "--documents-path", str(documents), "--worklist-path", str(worklist),
                "--results-path", str(unit_results), "--target-language", language,
                "--output-path", str(translated_pre_audit), "--report-path", str(reassembly),
                "--quarantine-manifest-path", str(quarantine)], environment)
            reassembly_report = json.loads(reassembly.read_text(encoding="utf-8"))
            source_documents = int(reassembly_report["source_documents"])
            quarantined_documents = int(reassembly_report["quarantined_documents"])
            # A failed document is never emitted.  The ceiling is a fleet
            # health alarm, not a reason to discard a sound shard over an
            # isolated malformed MCQ; every exclusion remains reviewable.
            quarantine_limit = max(20, math.ceil(source_documents * 0.05))
            if quarantined_documents > quarantine_limit:
                raise RuntimeError(
                    f"Quarantine rate exceeds 5% safety limit: {quarantined_documents}/{source_documents}"
                )
            quality = language_dir / "quality_audit.json"
            examples = language_dir / "quality_audit_examples.jsonl"
            run([py, str(SCRIPT_DIR / "audit_indic_translation_quality.py"),
                 "--input-path", str(translated_pre_audit), "--target-language", language,
                 "--report-path", str(quality), "--examples-path", str(examples),
                 "--numeric-policy", "protected_nonordinal",
                 "--quarantine-output-path", str(translated),
                 "--quarantine-manifest-path", str(quarantine)], environment)
            quality_report = json.loads(quality.read_text(encoding="utf-8"))
            total_quarantined = quarantined_documents + int(quality_report["quarantined_documents"])
            if total_quarantined > quarantine_limit:
                raise RuntimeError(
                    f"Combined quarantine rate exceeds 5% safety limit: {total_quarantined}/{source_documents}"
                )
            language_reports[language] = json.loads(ct2_report.read_text(encoding="utf-8"))
        first_report = language_reports[args.languages[0]]
        resolved_model = Path(str(first_report["ct2_model_dir"])) / "model.bin"
        if not resolved_model.is_file():
            raise FileNotFoundError(f"Resolved CT2 model artifact is missing: {resolved_model}")
        manifest = {
            "status": "completed", "model": args.model_provenance,
            "model_bin_sha256": sha256(resolved_model),
            "input": str(source), "input_sha256": sha256(source), "source_shard_id": args.source_shard_id,
            "languages": list(args.languages),
            "decoding": {"beam_size": args.beam_size, "compute_type": args.compute_type,
                         "flash_attention": args.flash_attention, "max_decoding_length": 256},
            "quality_policy": "beam-1 Fact-Seeking translation; exact keyed coverage; numeric facts restored deterministically; code, LaTex, math, hashes, UUIDs, URLs, email, and technical identifiers are immutable; structure and answer pointers are reconstructed deterministically",
            "throughput": {language: report["source_tokens_per_second_wall"] for language, report in language_reports.items()},
            "quarantine": {
                language: {
                    "source_documents": json.loads((staging / language / "reassembly_report.json").read_text(encoding="utf-8"))["source_documents"],
                    "published_documents": json.loads((staging / language / "quality_audit.json").read_text(encoding="utf-8"))["published_documents"],
                    "quarantined_documents": (
                        json.loads((staging / language / "reassembly_report.json").read_text(encoding="utf-8"))["quarantined_documents"]
                        + json.loads((staging / language / "quality_audit.json").read_text(encoding="utf-8"))["quarantined_documents"]
                    ),
                }
                for language in args.languages
            },
            "pipeline_code_sha256": {
                name: sha256(SCRIPT_DIR / name)
                for name in (
                    "build_fact_seeking_structured_worklist.py",
                    "indictrans2_ct2_pipeline.py",
                    "immutable_values.py",
                    "literal_protection.py",
                    "reassemble_fact_seeking_ct2.py",
                    "audit_indic_translation_quality.py",
                )
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        (staging / "pipeline_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(staging, output)
        print(json.dumps({"status": "completed", "output_dir": str(output), "manifest": str(output / "pipeline_manifest.json")}), flush=True)
    except Exception as error:
        (staging / "failure.json").write_text(json.dumps({"status": "failed", "error": repr(error)}, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
