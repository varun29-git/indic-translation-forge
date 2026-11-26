# Indic Translation Forge

Reusable, resumable translation infrastructure for English-to-Indic corpus
translation. It keeps source structure immutable, translates only prose, and
uses independently restartable CPU and GPU stages. It contains two production
engines:

- **Structured-record streaming:** one resident CTranslate2 model per target
  language, with bounded CPU worklist and commit queues.
- **Decoupled document translation:** CPU preprocessing, GPU-only translation, and CPU
  reconstruction/audit communicate through immutable S3 checkpoint markers.

The repository deliberately contains neither data nor credentials.

## Development timeline

| Date | Milestone |
| --- | --- |
| 5 September 2026 | Reusable translation engines, credential controls, operator documentation, and the source-integrity protocol published publicly. |
| **27 November 2026** | **Apache-2.0 license, complete CPU test dependencies, and continuous integrity checks added for the open-source release.** |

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

## CPU verification

The integrity suite needs no model, GPU, credentials, or source corpus:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements/base.txt
python -m py_compile scripts/*.py
python scripts/check_no_secrets.py --tracked
python scripts/test_literal_protection.py
python scripts/test_fact_seeking_streaming_protocol.py
python scripts/test_fact_seeking_structured_pipeline.py
python scripts/test_cosmopedia_decoupled_protocol.py
python scripts/test_cosmopedia_document_quarantine.py
python scripts/test_indic_quality_audit.py
```

These checks also run in [CPU CI](.github/workflows/cpu-tests.yml) on every push and pull request.

## Production install

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements/gpu.txt
```

Provide the AI4Bharat IndicTrans2 checkout and a pinned CTranslate2 model on
each GPU host. Use an EC2 instance role or an AWS profile; never put tokens in
commands, configs, source, or logs.

## Decoupled document translation: three independently restartable services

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

## Streaming structured-record translation: one language worker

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

## Design goals and non-goals

This system is designed for high-volume, offline translation where the output
must remain joinable to the exact input. Its goals are source fidelity,
restartability, GPU utilization, visible corruption, document-scoped
quarantine, and reproducible throughput/cost measurements.

It does not train or improve the underlying translation model, claim that beam
1 is semantically equivalent to beam search, silently replace failed output
with English, normalize text merely to make an audit pass, or guarantee
specialist terminology quality. It is a production data-plane and integrity
layer around an existing MT model.

## End-to-end data contract

```text
source row
  -> source object identity
  -> document identity
  -> immutable source spans
  -> keyed translation units
  -> model result keyed by unit identity
  -> deterministic reassembly
  -> audit result
  -> published row
```

Attachment is keyed, never positional. A result is attached only when its
record ID, source hash, unit ID, target language, and checkpoint identity agree.
Missing, duplicated, or conflicting keys are errors; results are never shifted
into another row to make counts line up.

### Source identity

Each checkpoint records the source URI, object ETag and byte size, source hash
where available, row range, target language, run ID, parser/model revisions,
and code hashes. The object is checked before and after download. A changed
object cannot reuse an old result marker.

### Record and span identity

The structured-record path carries a stable record ID and exact source-text
hash. The document path carries exact character offsets and span hashes.
Reassembly verifies that expected spans exist exactly once and that no
untranslated fallback was inserted.

## Pipeline stages

### 1. Source acquisition

The launcher supplies source Parquet URIs and a unique run ID. The worker
resolves object metadata, downloads to a run-scoped scratch directory, and
verifies the downloaded size against object metadata. Source data is never
mutated in place.

The source listing, object identities, assignment plan, and run configuration
should be recorded separately from translated data. Each source object should
be assigned to exactly one language worker for a given run.

### 2. Structure-aware parsing

The parser separates prose from source-owned structure:

- headings and section separators;
- numbered and bulleted lists;
- Markdown delimiters;
- inline and fenced code;
- URLs, email addresses, hashes, and UUIDs;
- explicit LaTex, MathJax, and equation-like spans;
- selected technical identifiers and foreign-script spans;
- ordinary numeric facts that must remain numerically identical.

Sentence segmentation runs only on prose regions. Exact offsets are recorded.
Parser fallbacks appear in the report; they are not silently treated as normal
sentence splits.

### 3. Literal protection

Literal spans are replaced with reserved proxies before model inference. The
model receives natural-language context without being asked to generate code
or formula syntax. A literal is restored only if every issued proxy occurs
exactly once, no unknown proxy appears, no source literal disappears, and the
reconstructed document still satisfies the source-span contract.

The detector is intentionally conservative. An ambiguous technical fragment
is safer as a source-owned span plus an audit record than as an altered formula
or code token.

### 4. Model preprocessing

Official IndicTrans preprocessing and SentencePiece tokenization run in bounded
CPU workers. Each prepared unit retains its record and unit identity. If
preprocessing changes cardinality, changes a key, or creates an overlong unit,
the checkpoint is rejected rather than attached by position.

The model path is external. This repository expects a pinned CTranslate2 model
directory and a pinned preprocessing checkout; neither is stored in Git.

### 5. GPU translation

The production default is CTranslate2 on CUDA with int8_float16, beam size 1,
token-based batching, bounded prefetch, explicit input/output length limits,
and optional degeneration retry. One resident model is reused across many
checkpoints. The GPU process emits keyed unit results and a report; it does
not reassemble documents or publish final Parquet.

### 6. Deterministic reassembly

The CPU committer joins translated prose spans and source-owned spans by exact
offset or keyed ID. It restores ordering, delimiters, list prefixes, code,
formulas, URLs, identifiers, required whitespace, metadata, and record IDs.

The reassembler never uses the next available translation as a fallback. A
missing or duplicated key withholds the complete affected document and writes
it to quarantine.

### 7. Audit and publication

Before publication, the audit checks source identity, span coverage, target
script, unresolved proxies, numeric values, literals, structural delimiters,
copied English runs, untranslated prose, Unicode policy, control characters,
and domain-specific answer/option structure where applicable.

The audit is read-only. It does not rewrite a translation to pass. Only after
all required artifacts exist and the audit passes is _SUCCESS.json written.

## Checkpoint state machine

Each unit or checkpoint moves through explicit states:

```text
planned
  -> prepared
  -> translated
  -> reassembled
  -> audited
  -> published
```

Any stage can instead write a recoverable failure marker. A retry:

1. reads the expected source identity;
2. looks for a matching success marker;
3. skips only an exact identity match;
4. refuses conflicting markers;
5. rebuilds only the missing or failed checkpoint; and
6. publishes atomically, writing the success marker last.

An interruption therefore does not require reprocessing an entire shard and
does not create a second copy of a completed row range.

## Queue and resource model

The pipeline separates three resource classes.

### CPU preprocessing

CPU workers read Parquet, parse structure, segment sentences, protect literals,
and create model-ready worklists. The queue is bounded by an ahead or prefetch
limit. This prevents a fast parser from filling local storage indefinitely.

### GPU inference

The GPU process owns the resident CTranslate2 model. It consumes prepared
worklists and emits keyed model results. It should not perform S3 uploads,
Parquet reassembly, or expensive document audits in the decode loop.

### CPU commit and audit

Commit workers restore structure, audit, write final Parquet, upload artifacts,
and publish the success marker. A commit-slot limit prevents concurrent large
Parquet writes from exhausting host memory or disk.

The CPU remains necessary after GPU inference: model outputs are unit-level,
while the desired output is a complete document with structure and immutable
spans restored.

## Configuration guidance

The safe files under config/ are templates, not production credentials.
Prefer passing live values through a scheduler, instance role, or secret
manager.

| Parameter | Role | Tuning guidance |
| --- | --- | --- |
| rows-per-chunk | Recovery granularity | Larger values amortize setup; smaller values reduce retry cost |
| max-batch-tokens | GPU token budget | Increase until memory or latency becomes unstable |
| preprocess-workers | CPU parallelism | Increase only while the GPU remains fed and memory is safe |
| prefetch-batches / max-ahead | Queue depth | Keep bounded; measure queue wait |
| max-input-length | Model safety limit | Reject overlong units unless chunking is explicit |
| max-decoding-length | Decoder bound | Keep finite to stop pathological generations |
| commit-slots | Concurrent finalization | Limit by RAM, disk, and Parquet pressure |
| beam-size | Quality/latency tradeoff | Production default is beam 1 for predictable throughput |
| compute-type | Runtime arithmetic | Validate quality and integrity before changing it |

Do not increase several limits simultaneously without a measured pilot. A
larger batch can improve GPU utilization while making CPU tokenization, memory,
or commit latency the new bottleneck.

## Deployment patterns

### Single-host smoke test

Use a local input slice and local output directory. This validates parser,
protection, reassembly, and audit behavior without cloud spend.

### Dedicated GPU and CPU hosts

Use one CPU host for preprocessing/commit and one GPU host for inference when
the source is large enough to keep both busy. Connect them through a staging
bucket and marker protocol. Each host can then be restarted independently.

### One GPU worker per target language

Assign a language and disjoint source plan to each worker. Keep output
prefixes language-specific. Do not mix languages into one output file or rely
on row order to identify them.

### Managed batch scheduler

AWS Batch, Kubernetes Jobs, or another scheduler can supervise the processes.
The scheduler should retry infrastructure failures and preserve the same run
ID and scratch contract. The application decides whether a checkpoint is
complete by checking its marker and audit artifacts.

Do not configure a document-level error to terminate the fleet. A bad document
belongs in quarantine. A corrupt source object, conflicting identity, missing
model artifact, or unsafe schema mismatch is a visible worker/checkpoint error.

## Output layout

A recommended staging layout is:

```text
staging/
  run=<run-id>/
    language=<target>/
      source=<source-hash>/
        checkpoint=<checkpoint-id>/
          prepared/
          translated/
          audit/
          _SUCCESS.json
```

A recommended final layout is:

```text
translations/
  run=<run-id>/
    language=<target>/
      part-*.parquet
      quarantine_manifest.jsonl
      run_manifest.json
      _SUCCESS.json
```

The exact prefixes can follow organizational conventions. The important
properties are immutable run IDs, language separation, and markers containing
source identity.

## Required run manifest

Create one manifest before launching a production run. It should contain:

- run ID and creation time;
- source listing URI and listing hash;
- assigned source objects with ETags and byte sizes;
- target languages;
- model ID, model revision, and converted-model hash;
- tokenizer and preprocessing revision;
- repository commit;
- compute type, beam size, length limits, and batch limits;
- expected output prefix;
- scheduler/operator identity;
- quality and quarantine policy.

The manifest answers “what exactly did this run translate?” It should be
immutable after launch. A material parameter change requires a new run ID.

## Observability and throughput

Report these counters per language and checkpoint:

- source records seen and published;
- documents quarantined;
- source and generated tokens;
- GPU decode seconds;
- end-to-end wall seconds;
- preprocessing, reassembly, audit, and S3 time;
- queue wait time;
- retries and failures;
- model load count;
- current and completed checkpoint IDs.

Use two throughput numbers:

```text
GPU-only throughput     = source tokens / GPU decode seconds
End-to-end throughput   = source tokens / total wall-clock seconds
```

The second number determines completion time and cost. The first diagnoses GPU
utilization. Never promise a full-run ETA from a warm-up benchmark; use
completed checkpoint reports from the exact language, model, GPU, and config.

## Cost accounting

Record compute and storage separately:

```text
GPU cost       = GPU instance hours × hourly GPU price
CPU cost       = CPU instance hours × hourly CPU price
storage cost   = retained GB-months × storage price
request/egress = object-store and network charges
total cost     = GPU + CPU + storage + request/egress
```

Include startup, model download, retries, queue imbalance, final commits, and
the slowest language lane. Aggregate fleet throughput does not determine wall
time when each language has a fixed worker and one lane becomes the tail.

## Quality policy

Mechanical integrity and semantic quality are separate.

Mechanical integrity asks whether output is safe to publish:

- was every source row represented exactly once?
- did protected values survive?
- are formulas and code unchanged?
- is structure intact?
- are unresolved markers absent?

Semantic quality asks whether the translation is good language:

- meaning preservation;
- terminology;
- fluency;
- register;
- idiom handling;
- factual adequacy;
- proper-noun treatment.

The integrity audit cannot prove semantic quality. Use language-specific human
review, reference metrics where references exist, and targeted stress sets.
Preserve source and raw model output for every reviewed example.

## Failure handling

### Safe to retry automatically

- transient object-store or network failure;
- instance interruption;
- process exit before checkpoint commit;
- missing local scratch for an uncommitted checkpoint;
- scheduler timeout before the success marker.

### Requires operator review

- source ETag or byte-size conflict;
- duplicate source assignment;
- duplicate or conflicting success marker;
- model or tokenizer hash mismatch;
- schema or record-ID mismatch;
- all documents in a checkpoint quarantined;
- repeated model degeneration;
- local disk or memory exhaustion;
- output marker present while required artifacts are missing.

Automatic retry must not erase an atomically committed checkpoint. Keep the
failure marker and local evidence until durable state is reconciled.

## Testing strategy

The repository includes CPU-only protocol tests for literal detection and
restoration, keyed attachment, source-span coverage, checkpoint identity,
document-scoped quarantine, numeric integrity, and structural audit behavior.

Run the local gate:

```bash
python3 -m py_compile scripts/*.py
python3 scripts/check_no_secrets.py --tracked
python3 scripts/test_literal_protection.py
python3 scripts/test_fact_seeking_streaming_protocol.py
python3 scripts/test_fact_seeking_structured_pipeline.py
python3 scripts/test_cosmopedia_decoupled_protocol.py
python3 scripts/test_cosmopedia_document_quarantine.py
python3 scripts/test_indic_quality_audit.py
git diff --check
```

Before production, run a hardware pilot that validates model conversion,
vocabulary compatibility, GPU memory, target-script behavior, throughput,
complete-document samples, forced interruption/resume, identity coverage, and
the final object inventory.

## Reproducibility

Pin Python, dependencies or image digest, model revision, CTranslate2 version,
preprocessing revision, sentence segmenter version, source listing/object
identities, repository commit, and runtime configuration.

A throughput result without these pins is not reproducible. A translation
sample without source identity and code/model revisions is not auditable.

## Extending the pipeline

Add a source format by implementing a reader that emits the immutable
document/span contract. Do not bypass the reassembler or write directly to
final output.

Add a target language by:

1. registering its language code and script audit;
2. validating vocabulary and preprocessing support;
3. adding language-specific label rules if required;
4. running literal, numeric, and script pilots;
5. recording throughput and quality baselines;
6. creating a disjoint assignment and output prefix.

Add a protection rule only with a regression fixture containing positive and
negative examples. A false positive reduces translation context; a false
negative can corrupt a literal.

## Operational checklist

Before launch:

- [ ] source listing is immutable and hashed;
- [ ] source assignments are disjoint;
- [ ] run ID and output prefixes are unique;
- [ ] model and tokenizer revisions are pinned;
- [ ] GPU conversion passed parity checks;
- [ ] local integrity tests pass;
- [ ] secret scan passes;
- [ ] scratch disk and RAM are sufficient;
- [ ] retry and quarantine policy is documented;
- [ ] target-language lanes and owners are recorded.

During the run:

- [ ] every lane has a recent heartbeat;
- [ ] source-token throughput is measured end-to-end;
- [ ] queue depth is bounded;
- [ ] failures are isolated to units/checkpoints;
- [ ] no identity conflicts appear;
- [ ] object-store uploads and local disk have headroom;
- [ ] random outputs are reviewed without modifying raw artifacts.

At completion:

- [ ] every assigned source range has a success or reviewed quarantine marker;
- [ ] no unresolved failure markers remain;
- [ ] output row counts and identity hashes reconcile;
- [ ] final audit reports are uploaded;
- [ ] representative samples are archived;
- [ ] GPU and CPU instances are stopped or deallocated intentionally;
- [ ] final run manifest and cost report are retained.

## License and upstream acknowledgements

Original orchestration, integrity, and documentation code is available under [Apache-2.0](LICENSE). This repository is an orchestration and integrity layer. Check the licenses and model terms of CTranslate2, IndicTrans2, converted model artifacts, sentence segmenter, tokenizer, and optional entity tools before redistribution. Those upstream projects and artifacts retain their own terms; this license does not relicense them. Keep upstream notices with deployed artifacts.
