# Indic translation pipeline

Reusable, resumable translation infrastructure for English-to-Indic corpus
translation. It keeps source structure immutable, translates only prose, and
uses independently restartable CPU and GPU stages. It contains two production
engines:

- **Fact-Seeking streaming:** one resident CTranslate2 model per target
  language, with bounded CPU worklist and commit queues.
- **Cosmopedia decoupled:** CPU preprocessing, GPU-only translation, and CPU
  reconstruction/audit communicate through immutable S3 checkpoint markers.

The repository deliberately contains neither data nor credentials.

## What this project contributes

This is a production systems layer around existing IndicTrans2/Krutrim and
CTranslate2 components. It is not a new neural translation model. Its focus is
the failure modes that matter when translating billions of structured records:
exact source identity, lossless literal handling, bounded CPU/GPU pipelines,
document-scoped quarantine, and safe restart after interruption.

Setu-Translate remains an important upstream reference for structure-preserving
Indic translation. This project is specialized for workloads where formulas,
code, values, Markdown, and source whitespace must be auditable and where a
checkpoint must be resumed without duplicating or silently skipping records.

## Architecture

```text
source Parquet
      |
      v
CPU parser ── immutable worklist + source identity ──> S3 staging
                                                          |
                                           +--------------+--------------+
                                           v                             v
                                      resident CT2 GPU             CPU committer
                                      beam 1 / int8                 reassemble + audit
                                           |                             |
                                           +----------- S3 markers ------+
                                                         |
                                                         v
                                               translated Parquet
```

The same protocol works with local files for tests and S3 for production. A
successful checkpoint is identified by its source URI, object identity,
language, and row range. A worker failure produces a recoverable failure marker;
it does not invalidate unrelated checkpoints.

## Guarantees

- Each checkpoint identity includes source URI, ETag, byte size, row range,
  and target language. A matching `_SUCCESS.json` is skipped on resume; a
  conflict stops only that checkpoint identity.
- Markdown structure, code, URLs, UUIDs, hashes, explicit LaTex/math, and
  protected numeric values are restored deterministically.
- Translation uses CTranslate2 `int8_float16`, beam 1, token batching, and
  bounded CPU worker queues. The GPU worker is never responsible for final
  Parquet assembly or S3 commit work.
- A document-level audit quarantines bad documents without terminating other
  checkpoints. Quarantine is an output category, not source fallback.

## Install

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements/gpu.txt
```

Provide the AI4Bharat IndicTrans2 checkout and a pinned CTranslate2 model on
each GPU host. Use an EC2 instance role or an AWS profile; never put tokens in
commands, configs, source, or logs.

## Cosmopedia: three independently restartable services

All services receive the same immutable `--run-id`, stage prefix, and final
destination prefix. Run one CPU preprocessor and one CPU committer per
language, plus one GPU decoder per language.

```bash
# CPU preprocessing service
python scripts/run_cosmopedia_cpu_preprocessor.py \
  --plan PLAN.json --language hin_Deva --source-bucket "$SOURCE_BUCKET" \
  --stage-s3-uri "$STAGE_S3_URI" --destination-s3-uri "$DESTINATION_S3_URI" \
  --run-id "$RUN_ID" --work-root /mnt/translation-cpu

# GPU-only decoder service
python scripts/run_cosmopedia_krutrim_gpu_stage.py \
  --stage-s3-uri "$STAGE_S3_URI" --run-id "$RUN_ID" --target-language hin_Deva \
  --model-dir /opt/models/ct2 --model-revision "$MODEL_REVISION" \
  --work-root /mnt/translation-gpu --compute-type int8_float16 \
  --max-batch-tokens 20480

# CPU reassembly, audit, and commit service
python scripts/run_cosmopedia_cpu_committer.py \
  --stage-s3-uri "$STAGE_S3_URI" --destination-s3-uri "$DESTINATION_S3_URI" \
  --run-id "$RUN_ID" --language hin_Deva --work-root /mnt/translation-commit \
  --commit-slots 2
```

Use systemd, AWS Batch, or an equivalent supervisor to restart a failed
process. Do not add an automatic fleet shutdown on document or checkpoint
failure. Stop cloud capacity explicitly after checking the durable markers.

## Fact-Seeking: one language worker

Repeat `--source-s3-uri` for the assigned source shards. The same worker keeps
CT2 resident while CPU build and commit processes overlap its decode stage.

```bash
python scripts/run_fact_seeking_streaming_worker.py \
  --source-s3-uri "s3://$SOURCE_BUCKET/path/part_000000.parquet" \
  --destination-s3-uri "$DESTINATION_S3_URI" --run-id "$RUN_ID" \
  --target-language hin_Deva --model-root /opt/models/ct2 \
  --indictrans-repo /opt/IndicTrans2 --scratch-root /mnt/translation \
  --rows-per-chunk 200000 --max-unit-chars 320 \
  --max-batch-tokens 163840 --preprocess-workers 4
```

## Before production

```bash
python3 scripts/check_no_secrets.py --tracked
python3 scripts/test_literal_protection.py
python3 scripts/test_fact_seeking_streaming_protocol.py
python3 scripts/test_cosmopedia_decoupled_protocol.py
python3 scripts/test_cosmopedia_document_quarantine.py
```

The repository is configured locally to run this check before commits through
`core.hooksPath=hooks`. On a fresh clone, enable the same guard with:

```bash
git config core.hooksPath hooks
```

Run a dedicated throughput/quality pilot on the exact model, GPU type,
language, and source slice before estimating a fleet ETA. Report both
end-to-end source-token throughput and GPU-only decode throughput.

## Repository boundaries

`scripts/` is the executable implementation. `config/` holds safe examples;
the launcher or scheduler owns live values. `requirements/` separates CPU and
GPU dependencies. No environment-specific service unit, AWS account detail,
instance address, source data, generated output, token, or model is versioned.
