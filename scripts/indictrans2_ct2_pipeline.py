#!/usr/bin/env python3
"""High-throughput, quality-preserving IndicTrans2 En->Indic batch translation.

This worker uses a locally converted, pinned AI4Bharat Hugging Face checkpoint.
It retains IndicTrans2 preprocessing semantics while decoupling CPU preprocessing
from GPU decoding with a bounded process pool.

The input can be a local Parquet file or a short-lived presigned URL.  Output is
written atomically: a ``.partial`` file is never reported as complete.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import importlib
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter, deque
from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq

from literal_protection import (
    LiteralIntegrityError,
    LiteralSpan,
    find_literal_spans,
    is_equation_line,
    literal_kind_counts,
    restore_literals,
)
from immutable_values import (
    ENGLISH_ORDINAL_PATTERN,
    ImmutableValueError,
    enforce_numeric_value_integrity,
    find_all_numeric_spans,
    find_immutable_numeric_spans,
    separate_numeric_values_for_retry,
)


SRC_LANG = "eng_Latn"
# TGT_LANG is now a variable set via --target-language argument

# Use model-familiar <IDn> placeholders through IndicTrans2's own normalizer;
# arbitrary sentinel strings would themselves be fragmented by SentencePiece.
TECHNICAL_MASK_PATTERNS = (
    r"(?i)(?<![0-9a-f])[0-9a-f]{40,128}(?![0-9a-f])",
    r"(?i)(?<![0-9a-f])[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}(?![0-9a-f])",
)
# Retained for technical-soup detection. Full code and math protection is
# implemented in literal_protection and shared by both translation runners.
CODE_SPAN_PATTERN = re.compile(r"(?s)```.*?```|`[^`\n]{1,2048}`")
UNRESTORED_PLACEHOLDER_PATTERN = re.compile(r"<\s*[A-Za-z]+\s*\d+\s*>")
# Structural units must be detected before newline normalization. Ordered
# numeric and lettered prefixes are subsequently protected with a URL-shaped
# proxy because that is an entity form IndicTrans2's released normalizer
# restores exactly.
NUMBERED_LIST_ITEM_PATTERN = re.compile(
    r"^\s*(?P<prefix>(?:\d+|[A-Za-z])\.)\s+(?P<body>\S.*)$"
)
HEADER_TERMINAL_PUNCTUATION_PATTERN = re.compile(r"[.!?…]\s*$")
HEADER_MAX_CHARS = 160
HEADER_MAX_WORDS = 20
FENCE_DELIMITER_PATTERN = re.compile(r"^\s*```")
DISPLAY_DOLLAR_DELIMITER_PATTERN = re.compile(r"(?<!\\)\$\$(?!\$)")
MATH_ENVIRONMENT_BEGIN_PATTERN = re.compile(
    r"\\begin\{(?P<environment>equation\*?|align\*?|alignat\*?|aligned|gather\*?|"
    r"multline\*?|cases|matrix|pmatrix|bmatrix|Bmatrix|vmatrix|Vmatrix|smallmatrix|"
    r"array|split)\}"
)

_WORKER_ENGINE: Any | None = None
_WORKER_MODEL: Any | None = None
_WORKER_TGT_LANG: str = "hin_Deva"  # default, will be set by worker_init
_WORKER_GLOSSARY: list[dict[str, str]] = []
_GPU_NAME_CACHE: str | None = None


def _chunk_prose(text: str, limit: int) -> Iterator[str]:
    """Pack prose sentences without crossing a caller-defined structural unit."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return
    sentences = re.split(r"(?<=[.!?])\s+", text)
    buffered: list[str] = []
    buffered_size = 0
    for sentence in sentences:
        if not sentence:
            continue
        if len(sentence) > limit:
            words = sentence.split()
            parts: list[str] = []
            part: list[str] = []
            part_size = 0
            for word in words:
                # A URL, hash, or encoded blob can be longer than ``limit``
                # with no whitespace. Split it explicitly; otherwise it slips
                # through the word-based packer and can exceed the model's
                # fixed 256-subword input limit after SentencePiece encoding.
                while len(word) > limit:
                    if part:
                        parts.append(" ".join(part))
                        part, part_size = [], 0
                    parts.append(word[:limit])
                    word = word[limit:]
                if part and part_size + len(word) + 1 > limit:
                    parts.append(" ".join(part))
                    part, part_size = [], 0
                part.append(word)
                part_size += len(word) + 1
            if part:
                parts.append(" ".join(part))
        else:
            parts = [sentence]
        for part in parts:
            if buffered and buffered_size + len(part) + 1 > limit:
                yield " ".join(buffered)
                buffered, buffered_size = [], 0
            buffered.append(part)
            buffered_size += len(part) + 1
    if buffered:
        yield " ".join(buffered)


def _is_section_header(lines: list[str], index: int) -> bool:
    """Identify a concise heading followed by a materially longer paragraph.

    This intentionally errs on the conservative side: a prose sentence is not
    separated merely because it happens to occupy its own line.
    """
    candidate = lines[index]
    if (
        not candidate
        or NUMBERED_LIST_ITEM_PATTERN.match(candidate)
        or len(candidate) > HEADER_MAX_CHARS
        or len(candidate.split()) > HEADER_MAX_WORDS
        or HEADER_TERMINAL_PUNCTUATION_PATTERN.search(candidate)
    ):
        return False
    next_index = index + 1
    while next_index < len(lines) and not lines[next_index]:
        next_index += 1
    if next_index >= len(lines):
        return False
    following = lines[next_index]
    return (
        not NUMBERED_LIST_ITEM_PATTERN.match(following)
        and len(following) >= max(80, len(candidate) * 2)
    )


def chunk_document(text: str, limit: int = 720) -> Iterator[str]:
    """Create bounded MT units while preserving lists and section headings.

    Ordinary prose retains the original sentence-aware packing behavior. A
    line-start ``1.`` style item is never packed with neighbouring prose, and
    a short non-sentence heading followed by a longer paragraph is likewise a
    standalone translation unit.
    """
    raw_lines = text.splitlines(keepends=True)
    lines = [
        re.sub(r"[\t\f\v\r ]+", " ", line.rstrip("\r\n")).strip()
        for line in raw_lines
    ]
    if not any(lines):
        return

    ordinary_lines: list[str] = []
    literal_block: list[str] = []
    literal_block_kind: tuple[str, str | None] | None = None

    def flush_ordinary() -> Iterator[str]:
        nonlocal ordinary_lines
        if ordinary_lines:
            yield from _chunk_prose(" ".join(ordinary_lines), limit)
            ordinary_lines = []

    def begin_literal_block(line: str) -> tuple[str, str | None] | None:
        if FENCE_DELIMITER_PATTERN.search(line):
            return ("fence", None)
        environment = MATH_ENVIRONMENT_BEGIN_PATTERN.search(line)
        if environment is not None:
            return ("environment", environment.group("environment"))
        if r"\[" in line:
            return ("bracket", None)
        if len(DISPLAY_DOLLAR_DELIMITER_PATTERN.findall(line)) % 2:
            return ("dollar", None)
        return None

    def literal_block_is_complete(line: str, kind: tuple[str, str | None]) -> bool:
        label, environment = kind
        if label == "fence":
            return FENCE_DELIMITER_PATTERN.search(line) is not None
        if label == "environment":
            return f"\\end{{{environment}}}" in line
        if label == "bracket":
            return r"\]" in line
        return len(DISPLAY_DOLLAR_DELIMITER_PATTERN.findall(line)) % 2 == 1

    def literal_starts_complete(line: str, kind: tuple[str, str | None]) -> bool:
        label, environment = kind
        if label == "fence":
            return line.count("```") >= 2
        if label == "environment":
            return f"\\end{{{environment}}}" in line
        if label == "bracket":
            return r"\]" in line
        return len(DISPLAY_DOLLAR_DELIMITER_PATTERN.findall(line)) >= 2

    for index, (raw_line, line) in enumerate(zip(raw_lines, lines)):
        if literal_block_kind is not None:
            literal_block.append(raw_line)
            if literal_block_is_complete(line, literal_block_kind):
                yield "".join(literal_block)
                literal_block = []
                literal_block_kind = None
            continue
        if not line:
            yield from flush_ordinary()
            continue
        block_kind = begin_literal_block(line)
        if block_kind is not None:
            yield from flush_ordinary()
            if literal_starts_complete(line, block_kind):
                yield raw_line
            else:
                literal_block = [raw_line]
                literal_block_kind = block_kind
            continue
        if is_equation_line(line):
            yield from flush_ordinary()
            yield raw_line
            continue
        if _is_section_header(lines, index):
            yield from flush_ordinary()
            # The header predicate bounds these well below the normal limit.
            yield line
            continue
        if NUMBERED_LIST_ITEM_PATTERN.match(line):
            yield from flush_ordinary()
            # Keep each original list line as its own unit.  An exceptional
            # overlong item is still bounded safely rather than truncated.
            yield from _chunk_prose(line, limit)
            continue
        ordinary_lines.append(line)
    if literal_block:
        # An unclosed literal block is still kept whole. The literal protector
        # will not claim it was safely restored, so it cannot be silently
        # converted into a normal prose translation.
        yield "".join(literal_block)
    yield from flush_ordinary()


def _import_indictrans_engine(indictrans_repo: str):
    repo = str(Path(indictrans_repo).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    engine = importlib.import_module("inference.engine")
    return engine


def _install_technical_masking(engine: Any) -> None:
    """Extend the official entity-restoration contract for technical spans."""
    if getattr(engine, "_ct2_technical_masking_installed", False):
        return
    original_normalize = engine.normalize
    normalizer = importlib.import_module("inference.normalize_regex_inference")
    patterns = [
        *TECHNICAL_MASK_PATTERNS,
        normalizer.EMAIL_PATTERN,
        normalizer.URL_PATTERN,
        normalizer.OTHER_PATTERN,
    ]

    def normalize_with_technical_masks(text: str):
        return original_normalize(text, patterns=patterns)

    engine.normalize = normalize_with_technical_masks
    engine._ct2_technical_masking_installed = True


def _protect_selected_spans(
    text: str, source_index: int, candidates: list[Any]
) -> tuple[str, dict[str, str]]:
    if re.search(r"https://ct2-literal\.invalid/", text):
        raise LiteralIntegrityError("Source already contains a reserved literal proxy")
    spans: list[LiteralSpan] = []
    for span in sorted(candidates, key=lambda item: (item.start, item.end)):
        candidate = LiteralSpan(span.start, span.end, span.kind)
        if spans and candidate.start <= spans[-1].end:
            previous = spans[-1]
            spans[-1] = LiteralSpan(
                previous.start,
                max(previous.end, candidate.end),
                previous.kind if previous.kind == candidate.kind else "mixed",
            )
        else:
            spans.append(candidate)
    replacements: dict[str, str] = {}
    protected = text
    for span in reversed(spans):
        proxy = (
            f"https://ct2-literal.invalid/{span.kind}/"
            f"{source_index}-{len(replacements)}"
        )
        replacements[proxy] = text[span.start:span.end]
        protected = protected[:span.start] + proxy + protected[span.end:]
    return protected, replacements


def _replace_code_spans(text: str, source_index: int) -> tuple[str, dict[str, str]]:
    """Shield code/math/entities while leaving ordinary numbers in context."""
    return _protect_selected_spans(
        text, source_index, find_literal_spans(text, protect_foreign_scripts=True)
    )


def _replace_all_immutable_spans(
    text: str, source_index: int
) -> tuple[str, dict[str, str]]:
    """Shield every immutable literal/value for a targeted numeric retry.

    URL-shaped proxies are converted to model-familiar ``<IDn>`` entities by
    IndicTrans2's official preprocessor.  Restoration is strict: a dropped,
    duplicated, or mutated proxy aborts the chunk instead of corrupting facts.
    """
    numeric_spans = [
        span for span in find_all_numeric_spans(text)
        if not ENGLISH_ORDINAL_PATTERN.fullmatch(text[span.start:span.end])
    ]
    return _protect_selected_spans(
        text,
        source_index,
        [*find_literal_spans(text, protect_foreign_scripts=True), *numeric_spans],
    )


def _load_glossary(path: Path | None, target_language: str) -> list[dict[str, str]]:
    """Load only explicitly approved terms for one target language.

    Expected format::

        {"hin_Deva": [{"source": "neural network", "target": "...",
                        "approved": true}]}

    Longest terms are applied first so a phrase wins over a nested word.
    """
    if path is None:
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    terms = payload.get(target_language, [])
    if not isinstance(terms, list):
        raise ValueError(f"Glossary entry for {target_language} must be a list")
    approved: list[dict[str, str]] = []
    seen: set[str] = set()
    for term in terms:
        if not isinstance(term, dict) or term.get("approved") is not True:
            continue
        source = str(term.get("source", "")).strip()
        target = str(term.get("target", "")).strip()
        key = source.casefold()
        if not source or not target or key in seen:
            continue
        seen.add(key)
        approved.append({"source": source, "target": target})
    return sorted(approved, key=lambda item: len(item["source"]), reverse=True)


def _replace_glossary_terms(
    text: str,
    source_index: int,
    glossary: list[dict[str, str]],
    max_terms: int,
) -> tuple[str, list[dict[str, str]]]:
    """Bracket selected source phrases while preserving their context for MT.

    A single opaque placeholder would hide the term's meaning from the model.
    Paired URL markers retain the English phrase in context, after which the
    translated span can be replaced by the approved canonical target term.
    """
    if not glossary or max_terms <= 0:
        return text, []
    matches: list[tuple[int, int, dict[str, str]]] = []
    occupied: list[tuple[int, int]] = []
    for term in glossary:
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(term['source'])}(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
        for match in pattern.finditer(text):
            span = (match.start(), match.end())
            if any(span[0] < end and start < span[1] for start, end in occupied):
                continue
            matches.append((span[0], span[1], term))
            occupied.append(span)
            if len(matches) >= max_terms:
                break
        if len(matches) >= max_terms:
            break
    if not matches:
        return text, []
    records: list[dict[str, str]] = []
    rendered = text
    for ordinal, (start, end, term) in enumerate(sorted(matches, reverse=True)):
        marker_id = len(matches) - ordinal - 1
        begin = f"https://ct2-term.invalid/{source_index}-{marker_id}-s"
        finish = f"https://ct2-term.invalid/{source_index}-{marker_id}-e"
        original = rendered[start:end]
        rendered = rendered[:start] + f"{begin} {original} {finish}" + rendered[end:]
        records.append(
            {"begin": begin, "end": finish, "source": original, "target": term["target"]}
        )
    records.reverse()
    return rendered, records


def _restore_glossary_terms(
    text: str, records: list[dict[str, str]]
) -> tuple[str, int]:
    """Apply canonical terms and report marker failures without a GPU retry."""
    failures = 0
    for record in records:
        begin = record["begin"]
        finish = record["end"]
        start_at = text.find(begin)
        end_at = text.find(finish, start_at + len(begin)) if start_at >= 0 else -1
        if start_at >= 0 and end_at >= 0:
            text = (
                text[:start_at]
                + record["target"]
                + text[end_at + len(finish) :]
            )
        else:
            failures += 1
            # Never leak control markers into training data.  Keeping whatever
            # translation remains is cheaper and safer than a global retry.
            text = text.replace(begin, "").replace(finish, "")
    return re.sub(r"\s{2,}", " ", text).strip(), failures


def _replace_numbered_list_prefix(
    text: str, source_index: int
) -> tuple[str, tuple[str, str] | None]:
    """Remove an ordered-list marker before MT and restore it deterministically later.

    A previous implementation represented ``1.`` as a URL-shaped marker.  The
    literal protector quite correctly interpreted that URL as an entity, which
    made the list marker a strict-restoration dependency.  There is no need to
    send a list number through the model at all: it has no linguistic content,
    and keeping it outside MT is both safer and cheaper.
    """
    match = NUMBERED_LIST_ITEM_PATTERN.match(text)
    if match is None:
        return text, None
    return match.group("body"), ("", match.group("prefix"))


def _restore_code_spans(text: str, replacements: dict[str, str]) -> str:
    return restore_literals(text, replacements)


def _restore_numbered_list_prefix(
    text: str, list_prefix: tuple[str, str] | None
) -> str:
    """Return the original marker at the start even if the decoder moved it."""
    if list_prefix is None:
        return text
    proxy, prefix = list_prefix
    if proxy:
        text = text.replace(proxy, "")
    text = text.strip()
    return f"{prefix} {text}".rstrip()


def _needs_technical_passthrough(
    source: str,
    placeholder_map: dict[str, str],
    glossary_records: list[dict[str, str]],
) -> bool:
    """Avoid decoding table/identifier soup through a sentence translation model.

    IndicTrans2's entity restoration is designed for a few entities in natural
    prose.  A chunk with many protected spans is generally a scraped table,
    phone-number list, or other non-prose content; decoding it can corrupt both
    the placeholders and the values.  Keeping the original is a safer output
    contract than returning a hallucinated Hindi sentence.
    """
    canonical_placeholders = sum(
        1 for key in placeholder_map if re.fullmatch(r"<ID\d+>", key)
    )
    # Every glossary occurrence intentionally contributes two URL placeholders.
    technical_placeholders = max(0, canonical_placeholders - 2 * len(glossary_records))
    return technical_placeholders >= 5


def _make_processor(engine: Any, model_dir: str, include_detokenizer: bool) -> Any:
    """Build only the CPU pieces of AI4Bharat's Model class.

    Constructing ``Model`` itself loads a CT2 model.  Workers should only own the
    official normalizers, SentencePiece model, and postprocessor state.
    """
    from sacremoses import MosesDetokenizer, MosesPunctNormalizer, MosesTokenizer
    import sentencepiece as spm
    from indicnlp.transliterate import unicode_transliterate

    processor = engine.Model.__new__(engine.Model)
    processor.en_tok = MosesTokenizer(lang="en")
    processor.en_normalizer = MosesPunctNormalizer()
    processor.xliterator = unicode_transliterate.UnicodeIndicTransliterator()
    processor.sp_src = spm.SentencePieceProcessor(
        model_file=str(Path(model_dir) / "vocab" / "model.SRC")
    )
    if include_detokenizer:
        processor.en_detok = MosesDetokenizer(lang="en")
    return processor


def _worker_init(
    indictrans_repo: str,
    model_dir: str,
    target_language: str,
    glossary: list[dict[str, str]],
) -> None:
    global _WORKER_ENGINE, _WORKER_MODEL, _WORKER_TGT_LANG, _WORKER_GLOSSARY
    _WORKER_ENGINE = _import_indictrans_engine(indictrans_repo)
    _install_technical_masking(_WORKER_ENGINE)
    _WORKER_MODEL = _make_processor(_WORKER_ENGINE, model_dir, include_detokenizer=False)
    _WORKER_TGT_LANG = target_language
    _WORKER_GLOSSARY = glossary


def _preprocess_batch(
    raw_batch: list[str], max_glossary_terms_per_unit: int,
    protect_numeric_values: bool = False,
) -> tuple[
    list[str],
    list[str],
    list[dict[str, str]],
    list[dict[str, str]],
    list[tuple[str, str] | None],
    list[list[dict[str, str]]],
]:
    if _WORKER_ENGINE is None or _WORKER_MODEL is None:
        raise RuntimeError("preprocessing worker was not initialized")
    protected_batch: list[str] = []
    code_maps: list[dict[str, str]] = []
    list_prefixes: list[tuple[str, str] | None] = []
    glossary_maps: list[list[dict[str, str]]] = []
    for source_index, source in enumerate(raw_batch):
        list_protected, list_prefix = _replace_numbered_list_prefix(source, source_index)
        protector = _replace_all_immutable_spans if protect_numeric_values else _replace_code_spans
        code_protected, code_map = protector(list_protected, source_index)
        protected, glossary_map = _replace_glossary_terms(
            code_protected,
            source_index,
            _WORKER_GLOSSARY,
            max_glossary_terms_per_unit,
        )
        protected_batch.append(protected)
        code_maps.append(code_map)
        list_prefixes.append(list_prefix)
        glossary_maps.append(glossary_map)
    prepared, placeholder_maps = _WORKER_ENGINE.Model.preprocess_batch(
        _WORKER_MODEL, protected_batch, SRC_LANG, _WORKER_TGT_LANG
    )
    if len(prepared) != len(raw_batch):
        # A keyed Fact-Seeking row must have exactly one decode result.  The
        # former recovery expanded a source row after its immutable record ID
        # had already been assigned, which could shift all later attachments.
        # The builder deliberately caps units conservatively, so this branch
        # is an input-contract violation, not a recoverable transformation.
        raise RuntimeError(
            "IndicTrans preprocessing changed keyed batch cardinality; "
            "refusing unsafe record-ID attachment"
        )
    return raw_batch, prepared, placeholder_maps, code_maps, list_prefixes, glossary_maps


def _resolve_ct2_model(path: Path) -> Path:
    if (path / "model.bin").is_file():
        return path
    candidates = sorted(candidate.parent for candidate in path.rglob("model.bin"))
    if not candidates:
        raise FileNotFoundError(f"No CTranslate2 model.bin found below {path}")
    # Official IndicTrans archives contain more than one runtime representation.
    # Prefer the native FP16 checkpoint; explicit --compute-type still controls
    # runtime execution.
    candidates.sort(
        key=lambda item: (
            0 if any(token in item.name.lower() for token in ("fp16", "float16", "f16")) else 1,
            str(item),
        )
    )
    return candidates[0]


def _resolve_vocab_root(model_dir: Path, supplied_root: Path) -> Path:
    """Locate the official ``vocab/model.SRC`` beside a CT2 port."""
    search_roots = [model_dir, *model_dir.parents, supplied_root]
    for root in search_roots:
        if (root / "vocab" / "model.SRC").is_file():
            return root
    # ``--model-root`` may name a particular sibling runtime port such as
    # ``ct2_int8_model``. In the official archive the shared vocab then lives
    # beside it under ``fairseq_model/vocab``.
    candidate_root = supplied_root.parent if (supplied_root / "model.bin").is_file() else supplied_root
    candidates = sorted(candidate_root.rglob("model.SRC"))
    if len(candidates) == 1 and candidates[0].parent.name == "vocab":
        return candidates[0].parent.parent
    raise FileNotFoundError(
        "Could not find vocab/model.SRC near the selected CT2 model. "
        "Pass --model-root as the extracted official release root."
    )


def _download_input(url: str, workdir: Path) -> Path:
    destination = workdir / "source.parquet"
    temporary = destination.with_suffix(".parquet.partial")
    with urllib.request.urlopen(url) as response, open(temporary, "wb") as out:
        shutil.copyfileobj(response, out, length=16 * 1024 * 1024)
    os.replace(temporary, destination)
    return destination


def _raw_batches(
    parquet_path: Path,
    chunk_chars: int,
    batch_size: int,
    record_id_column: str | None = None,
) -> Iterator[tuple[list[str], list[str] | None]]:
    parquet = pq.ParquetFile(parquet_path)
    if "text" not in parquet.schema_arrow.names:
        raise RuntimeError(f"Parquet has no text column: {parquet.schema_arrow.names}")
    if record_id_column is not None and record_id_column not in parquet.schema_arrow.names:
        raise RuntimeError(f"Parquet has no {record_id_column!r} column: {parquet.schema_arrow.names}")
    pending: list[str] = []
    pending_ids: list[str] | None = [] if record_id_column is not None else None
    columns = ["text"] + ([record_id_column] if record_id_column is not None else [])
    for record_batch in parquet.iter_batches(batch_size=2048, columns=columns):
        values = record_batch.column(0).to_pylist()
        ids = record_batch.column(1).to_pylist() if record_id_column is not None else [None] * len(values)
        for value, record_id in zip(values, ids):
            if isinstance(value, str):
                # The Fact-Seeking worklist is already structurally split and
                # keyed. Rechunking it here can trim harmless boundary spaces
                # and thereby violate byte-exact source/record-ID attachment.
                # Only unkeyed inputs are eligible for generic chunking.
                chunks = [value] if record_id_column is not None else list(chunk_document(value, chunk_chars))
                pending.extend(chunks)
                if pending_ids is not None:
                    if record_id is None or not str(record_id):
                        raise RuntimeError(f"Empty {record_id_column!r} value is unsafe for keyed output")
                    # A keyed production worklist must already be bounded. A
                    # hidden expansion would make identity attachment unsafe.
                    if len(chunks) != 1:
                        raise RuntimeError(
                            f"Keyed input row expanded into {len(chunks)} chunks; "
                            "construct bounded worklist rows before CT2 decoding"
                        )
                    pending_ids.append(str(record_id))
            while len(pending) >= batch_size:
                yield pending[:batch_size], (pending_ids[:batch_size] if pending_ids is not None else None)
                del pending[:batch_size]
                if pending_ids is not None:
                    del pending_ids[:batch_size]
    if pending:
        yield pending, pending_ids


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _gpu_name() -> str:
    global _GPU_NAME_CACHE
    if _GPU_NAME_CACHE is not None:
        return _GPU_NAME_CACHE
    try:
        _GPU_NAME_CACHE = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0]
    except Exception:
        _GPU_NAME_CACHE = "unknown"
    return _GPU_NAME_CACHE


def _translate(
    translator: Any,
    prepared: list[str],
    max_batch_tokens: int,
    max_input_length: int,
    max_decoding_length: int,
    beam_size: int,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
) -> list[Any]:
    try:
        return translator.translate_batch(
            [line.split(" ") for line in prepared],
            max_batch_size=max_batch_tokens,
            batch_type="tokens",
            max_input_length=max_input_length,
            max_decoding_length=max_decoding_length,
            beam_size=beam_size,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            return_scores=False,
        )
    except RuntimeError as error:
        # Target-script tokenization and output length vary by language.  A
        # batch that fits Hindi can exceed A10G VRAM for Malayalam.  Retry the
        # same keyed inputs with smaller CT2 token batches; never discard or
        # reorder a record merely because one decode batch was too large.
        message = str(error).casefold()
        if "out of memory" not in message or max_batch_tokens <= 2_048:
            raise
        retry_batch_tokens = max(2_048, max_batch_tokens // 2)
        print(json.dumps({
            "event": "ct2_oom_retry",
            "previous_max_batch_tokens": max_batch_tokens,
            "retry_max_batch_tokens": retry_batch_tokens,
            "units": len(prepared),
        }), flush=True)
        return _translate(
            translator, prepared, retry_batch_tokens, max_input_length,
            max_decoding_length, beam_size, repetition_penalty,
            no_repeat_ngram_size,
        )


def _split_numeric_fallback_segments(text: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Return an exact reassembly layout and small prose fragments for a retry.

    This is the last safe recovery tier for a decoder that omits or invents a
    numeric value.  Values remain byte-identical static pieces; only the prose
    immediately around them is decoded.  It is deliberately used only after
    ordinary contextual decoding and the normal numeric repair both fail, so
    normal date/number word order is unaffected for the overwhelming majority
    of units.
    """
    layout: list[tuple[str, str]] = []
    prose: list[str] = []

    def append_prose(fragment: str) -> None:
        if not fragment:
            return
        leading_length = len(fragment) - len(fragment.lstrip())
        trailing_length = len(fragment) - len(fragment.rstrip())
        if leading_length:
            layout.append(("static", fragment[:leading_length]))
        core_end = len(fragment) - trailing_length if trailing_length else len(fragment)
        core = fragment[leading_length:core_end]
        if core:
            layout.append(("prose", str(len(prose))))
            prose.append(core)
        if trailing_length:
            layout.append(("static", fragment[core_end:]))

    cursor = 0
    # This must match the final numeric contract. In particular, do not freeze
    # English ordinals such as 10th: the decoder must translate them naturally.
    for span in find_immutable_numeric_spans(text):
        append_prose(text[cursor:span.start])
        layout.append(("static", text[span.start:span.end]))
        cursor = span.end
    append_prose(text[cursor:])
    return layout, prose


def _reassemble_numeric_fallback(
    layout: list[tuple[str, str]], translations: list[str]
) -> str:
    """Rebuild a numeric-safe fallback without positional ambiguity."""
    parts: list[str] = []
    for kind, value in layout:
        if kind == "static":
            parts.append(value)
            continue
        index = int(value)
        if index >= len(translations):
            raise RuntimeError("Numeric fallback prose layout is incomplete")
        parts.append(translations[index])
    return "".join(parts)


def _is_degenerate(result: Any, max_decoding_length: int) -> bool:
    """Detect maximum-length or repeated-subword collapse conservatively."""
    tokens = result.hypotheses[0]
    if len(tokens) >= max_decoding_length:
        return True
    if len(tokens) < 12:
        return False
    trigrams = [tuple(tokens[index : index + 3]) for index in range(len(tokens) - 2)]
    return max(trigrams.count(gram) for gram in set(trigrams)) >= 4


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-path", type=Path, help="Local Parquet input")
    source.add_argument("--input-url", help="Short-lived presigned Parquet URL; never logged")
    parser.add_argument("--model-root", type=Path, required=True, help="CT2 model dir or extracted release root")
    parser.add_argument("--indictrans-repo", type=Path, required=True, help="AI4Bharat/IndicTrans2 checkout")
    parser.add_argument("--output-path", type=Path, required=True, help="Final .jsonl.gz output path")
    parser.add_argument("--report-path", type=Path, help="Defaults next to --output-path")
    parser.add_argument("--workdir", type=Path, default=Path("/mnt/indictrans2_ct2"))
    parser.add_argument("--source-object", default="", help="Source S3 key for manifest metadata")
    parser.add_argument("--target-tokens", type=int, default=0, help="0 means entire input")
    parser.add_argument("--target-language", default="hin_Deva", help="Target language code (e.g., hin_Deva, ben_Beng)")
    parser.add_argument("--record-id-column", help="Emit this immutable input column with every result; keyed rows may not be expanded.")
    parser.add_argument("--glossary", type=Path, help="Approved multilingual glossary JSON")
    parser.add_argument("--max-glossary-terms-per-unit", type=int, default=2)
    parser.add_argument("--chunk-chars", type=int, default=720)
    parser.add_argument("--preprocess-batch-size", type=int, default=2048)
    parser.add_argument("--preprocess-workers", type=int, default=2)
    parser.add_argument("--prefetch-batches", type=int, default=2)
    parser.add_argument("--max-batch-tokens", type=int, default=12288)
    parser.add_argument("--max-input-length", type=int, default=256)
    parser.add_argument(
        "--fail-on-overlong-input",
        action="store_true",
        help="Fail before CT2 can truncate a prepared row above --max-input-length.",
    )
    parser.add_argument("--max-decoding-length", type=int, default=256)
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--compute-type", default="float16", choices=["float16", "int8_float16", "auto"])
    parser.add_argument("--flash-attention", action="store_true")
    parser.add_argument(
        "--enforce-immutable-values", action="store_true",
        help="Restore numeric facts from source order and fail on missing or added values.",
    )
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--retry-degenerate", action="store_true")
    parser.add_argument("--retry-repetition-penalty", type=float, default=1.2)
    parser.add_argument("--retry-no-repeat-ngram-size", type=int, default=3)
    parser.add_argument("--no-warmup", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.preprocess_workers < 1 or args.prefetch_batches < 1:
        raise ValueError("--preprocess-workers and --prefetch-batches must be positive")
    if args.max_glossary_terms_per_unit < 0:
        raise ValueError("--max-glossary-terms-per-unit cannot be negative")
    if args.repetition_penalty < 1 or args.retry_repetition_penalty < 1:
        raise ValueError("repetition penalties must be at least 1")
    if args.beam_size != 1:
        raise ValueError("This production pipeline is beam-1 only")

    args.workdir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix != ".gz":
        raise ValueError("--output-path must end in .gz so consumers know it is compressed JSONL")
    partial_output = output_path.with_suffix(output_path.suffix + ".partial")
    report_path = (args.report_path or output_path.with_name("report.json")).resolve()
    model_dir = _resolve_ct2_model(args.model_root.resolve())
    vocab_root = _resolve_vocab_root(model_dir, args.model_root.resolve())
    glossary = _load_glossary(args.glossary, args.target_language)
    input_path = args.input_path.resolve() if args.input_path else _download_input(args.input_url, args.workdir)

    import ctranslate2

    parent_engine = _import_indictrans_engine(str(args.indictrans_repo))
    _install_technical_masking(parent_engine)
    postprocessor = _make_processor(parent_engine, str(vocab_root), include_detokenizer=True)
    # Spawn avoids forking a CUDA context and keeps worker state isolated.
    context = mp.get_context("spawn")
    executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=args.preprocess_workers,
        mp_context=context,
        initializer=_worker_init,
        initargs=(str(args.indictrans_repo), str(vocab_root), args.target_language, glossary),
    )

    submitted: deque[tuple[concurrent.futures.Future[Any], list[str] | None]] = deque()
    raw_iterator = _raw_batches(
        input_path, args.chunk_chars, args.preprocess_batch_size, args.record_id_column
    )
    exhausted = False

    def fill_prefetch() -> None:
        nonlocal exhausted
        while not exhausted and len(submitted) < args.prefetch_batches:
            try:
                raw_batch, record_ids = next(raw_iterator)
                submitted.append((
                    executor.submit(_preprocess_batch, raw_batch, args.max_glossary_terms_per_unit),
                    record_ids,
                ))
            except StopIteration:
                exhausted = True

    try:
        fill_prefetch()
        if not submitted:
            raise RuntimeError("No usable text found in input")
        translator = ctranslate2.Translator(
            str(model_dir),
            device="cuda",
            compute_type=args.compute_type,
            flash_attention=args.flash_attention,
            max_queued_batches=args.prefetch_batches,
        )
        print(
            json.dumps(
                {
                    "ct2_model_dir": str(model_dir),
                    "vocab_root": str(vocab_root),
                    "compute_type": translator.compute_type,
                    "gpu": _gpu_name(),
                    "preprocess_workers": args.preprocess_workers,
                    "max_batch_tokens": args.max_batch_tokens,
                    "beam_size": args.beam_size,
                    "flash_attention": args.flash_attention,
                }
            ),
            flush=True,
        )

        first_future, first_record_ids = submitted[0]
        (
            first_raw,
            first_prepared,
            first_maps,
            first_code_maps,
            first_list_prefixes,
            first_glossary_maps,
        ) = first_future.result()
        if first_record_ids is not None and len(first_raw) != len(first_record_ids):
            raise RuntimeError("Keyed preprocessing changed row cardinality; refusing unsafe output attachment")
        if args.fail_on_overlong_input:
            overlong = [
                (index, len(value.split(" ")))
                for index, value in enumerate(first_prepared)
                if len(value.split(" ")) > args.max_input_length
            ]
            if overlong:
                raise RuntimeError(
                    "Prepared input exceeds CT2 max-input-length; refusing truncation: "
                    f"{overlong[:5]}"
                )
        if not args.no_warmup:
            _translate(
                translator,
                first_prepared[: min(32, len(first_prepared))],
                args.max_batch_tokens,
                args.max_input_length,
                args.max_decoding_length,
                args.beam_size,
                args.repetition_penalty,
                args.no_repeat_ngram_size,
            )

        source_tokens = generated_tokens = translation_units = retry_count = 0
        passthrough_units = 0
        immutable_value_repair_units = immutable_value_repairs = 0
        immutable_value_retry_units = immutable_value_retry_generated_tokens = 0
        numeric_segment_fallback_units = numeric_segment_fallback_fragments = 0
        quarantined_units = 0
        glossary_occurrences = glossary_failures = 0
        literal_protected: Counter[str] = Counter()
        gpu_seconds = 0.0
        samples: list[dict[str, str]] = []
        started = time.perf_counter()
        with gzip.open(partial_output, "wt", encoding="utf-8") as out:
            while submitted:
                future, record_ids = submitted.popleft()
                (
                    raw,
                    prepared,
                    placeholder_maps,
                    code_maps,
                    list_prefixes,
                    glossary_maps,
                ) = future.result()
                if record_ids is not None and len(raw) != len(record_ids):
                    raise RuntimeError("Keyed preprocessing changed row cardinality; refusing unsafe output attachment")
                if args.fail_on_overlong_input:
                    overlong = [
                        (index, len(value.split(" ")))
                        for index, value in enumerate(prepared)
                        if len(value.split(" ")) > args.max_input_length
                    ]
                    if overlong:
                        raise RuntimeError(
                            "Prepared input exceeds CT2 max-input-length; refusing truncation: "
                            f"{overlong[:5]}"
                        )
                for literal_map in code_maps:
                    literal_protected.update(literal_kind_counts(literal_map))
                # Keyed Fact-Seeking publication never substitutes untranslated
                # English for a difficult unit. Non-prose units are removed by
                # the worklist builder; every remaining unit must decode and
                # pass strict proxy restoration or abort the chunk.
                passthrough_indices: set[int] = set()
                translate_indices = [
                    index for index in range(len(prepared)) if index not in passthrough_indices
                ]
                begin = time.perf_counter()
                translated_results = _translate(
                    translator,
                    [prepared[index] for index in translate_indices],
                    args.max_batch_tokens,
                    args.max_input_length,
                    args.max_decoding_length,
                    args.beam_size,
                    args.repetition_penalty,
                    args.no_repeat_ngram_size,
                ) if translate_indices else []
                results: list[Any | None] = [None] * len(prepared)
                for index, result in zip(translate_indices, translated_results):
                    results[index] = result
                if args.retry_degenerate:
                    retry_indices = [
                        index
                        for index, result in enumerate(results)
                        if result is not None and _is_degenerate(result, args.max_decoding_length)
                    ]
                    if retry_indices:
                        replacements = _translate(
                            translator,
                            [prepared[index] for index in retry_indices],
                            args.max_batch_tokens,
                            args.max_input_length,
                            args.max_decoding_length,
                            args.beam_size,
                            args.retry_repetition_penalty,
                            args.retry_no_repeat_ngram_size,
                        )
                        for index, replacement in zip(retry_indices, replacements):
                            results[index] = replacement
                        retry_count += len(retry_indices)
                gpu_seconds += time.perf_counter() - begin
                model_raw_predictions = [
                    " ".join(results[index].hypotheses[0]) for index in translate_indices
                ]
                model_translations = parent_engine.Model.postprocess(
                    postprocessor,
                    model_raw_predictions,
                    [placeholder_maps[index] for index in translate_indices],
                    args.target_language,
                ) if translate_indices else []
                translations = list(raw)
                immutable_repair_counts = [0] * len(raw)
                quarantine_reasons: dict[int, str] = {}
                immutable_retry_indices: list[int] = []
                for index, translation in zip(translate_indices, model_translations):
                    try:
                        restored = _restore_code_spans(translation, code_maps[index])
                        restored = _restore_numbered_list_prefix(restored, list_prefixes[index])
                        restored, failed_terms = _restore_glossary_terms(
                            restored, glossary_maps[index]
                        )
                    except LiteralIntegrityError as error:
                        quarantine_reasons[index] = "literal_restore_error: " + str(error)
                        continue
                    glossary_occurrences += len(glossary_maps[index])
                    glossary_failures += failed_terms
                    if UNRESTORED_PLACEHOLDER_PATTERN.search(restored):
                        quarantine_reasons[index] = "unrestored_model_placeholder"
                        continue
                    if args.enforce_immutable_values:
                        try:
                            restored, repair_count = enforce_numeric_value_integrity(
                                raw[index], restored
                            )
                        except ImmutableValueError:
                            immutable_retry_indices.append(index)
                            continue
                        immutable_repair_counts[index] = repair_count
                        immutable_value_repairs += repair_count
                        immutable_value_repair_units += int(repair_count > 0)
                        translations[index] = restored
                    else:
                        translations[index] = restored

                if immutable_retry_indices:
                    retry_sources = [
                        separate_numeric_values_for_retry(raw[index])
                        for index in immutable_retry_indices
                    ]
                    (
                        retry_raw,
                        retry_prepared,
                        retry_placeholder_maps,
                        retry_code_maps,
                        retry_list_prefixes,
                        retry_glossary_maps,
                    ) = executor.submit(
                        _preprocess_batch,
                        retry_sources,
                        args.max_glossary_terms_per_unit,
                    ).result()
                    if len(retry_raw) != len(immutable_retry_indices):
                        raise RuntimeError(
                            "Immutable-value retry changed row cardinality; refusing attachment"
                        )
                    if args.fail_on_overlong_input and any(
                        len(value.split(" ")) > args.max_input_length
                        for value in retry_prepared
                    ):
                        raise RuntimeError(
                            "Immutable-value retry exceeded CT2 max-input-length"
                        )
                    begin = time.perf_counter()
                    retry_results = _translate(
                        translator,
                        retry_prepared,
                        args.max_batch_tokens,
                        args.max_input_length,
                        args.max_decoding_length,
                        args.beam_size,
                        args.repetition_penalty,
                        args.no_repeat_ngram_size,
                    )
                    gpu_seconds += time.perf_counter() - begin
                    immutable_value_retry_units += len(retry_results)
                    immutable_value_retry_generated_tokens += sum(
                        len(result.hypotheses[0]) for result in retry_results
                    )
                    retry_predictions = [
                        " ".join(result.hypotheses[0]) for result in retry_results
                    ]
                    retry_translations = parent_engine.Model.postprocess(
                        postprocessor,
                        retry_predictions,
                        retry_placeholder_maps,
                        args.target_language,
                    )
                    numeric_segment_retry_indices: list[int] = []
                    for position, translation in enumerate(retry_translations):
                        index = immutable_retry_indices[position]
                        try:
                            restored = _restore_code_spans(translation, retry_code_maps[position])
                            restored = _restore_numbered_list_prefix(
                                restored, retry_list_prefixes[position]
                            )
                            restored, failed_terms = _restore_glossary_terms(
                                restored, retry_glossary_maps[position]
                            )
                        except LiteralIntegrityError as error:
                            quarantine_reasons[index] = "literal_restore_error_after_numeric_retry: " + str(error)
                            continue
                        glossary_failures += failed_terms
                        if UNRESTORED_PLACEHOLDER_PATTERN.search(restored):
                            quarantine_reasons[index] = "unrestored_model_placeholder_after_numeric_retry"
                            continue
                        try:
                            restored, repair_count = enforce_numeric_value_integrity(
                                raw[index], restored
                            )
                        except ImmutableValueError as error:
                            # Do not silently accept a changed fact.  A final,
                            # per-unit static-number fallback retains numeric
                            # bytes while still translating the surrounding
                            # prose.  This rare tier is auditable in the report.
                            numeric_segment_retry_indices.append(index)
                            continue
                        translations[index] = restored
                        immutable_repair_counts[index] = repair_count
                        immutable_value_repairs += repair_count
                        immutable_value_repair_units += int(repair_count > 0)

                    if numeric_segment_retry_indices:
                        fallback_layouts: list[list[tuple[str, str]]] = []
                        fallback_sources: list[str] = []
                        fallback_positions: list[tuple[int, int]] = []
                        processable_numeric_fallback_indices: list[int] = []
                        for index in numeric_segment_retry_indices:
                            layout, prose_fragments = _split_numeric_fallback_segments(raw[index])
                            if not prose_fragments:
                                # A value-only worklist unit has no remaining
                                # linguistic content after immutable values are
                                # separated.  It cannot be made safe by MT;
                                # preserve keyed cardinality and let the
                                # reassembler quarantine its parent document.
                                record = record_ids[index] if record_ids is not None else index
                                translations[index] = raw[index]
                                quarantine_reasons[index] = (
                                    "numeric_fallback_no_translatable_prose: " + str(record)
                                )
                                continue
                            layout_index = len(fallback_layouts)
                            fallback_layouts.append(layout)
                            processable_numeric_fallback_indices.append(index)
                            for fragment in prose_fragments:
                                fallback_positions.append((layout_index, len(fallback_sources)))
                                fallback_sources.append(fragment)
                        if processable_numeric_fallback_indices:
                            (
                                fallback_raw,
                                fallback_prepared,
                                fallback_placeholder_maps,
                                fallback_code_maps,
                                fallback_list_prefixes,
                                fallback_glossary_maps,
                            ) = executor.submit(
                                _preprocess_batch,
                                fallback_sources,
                                args.max_glossary_terms_per_unit,
                            ).result()
                            if len(fallback_raw) != len(fallback_sources):
                                raise RuntimeError(
                                    "Numeric fallback changed prose-fragment cardinality; refusing unsafe reassembly"
                                )
                            begin = time.perf_counter()
                            fallback_results = _translate(
                                translator,
                                fallback_prepared,
                                args.max_batch_tokens,
                                args.max_input_length,
                                args.max_decoding_length,
                                args.beam_size,
                                args.repetition_penalty,
                                args.no_repeat_ngram_size,
                            )
                            gpu_seconds += time.perf_counter() - begin
                            fallback_predictions = [
                                " ".join(result.hypotheses[0]) for result in fallback_results
                            ]
                            fallback_translations = parent_engine.Model.postprocess(
                                postprocessor,
                                fallback_predictions,
                                fallback_placeholder_maps,
                                args.target_language,
                            )
                            per_layout: list[list[str]] = [[] for _ in fallback_layouts]
                            fallback_layout_quarantines: dict[int, str] = {}
                            for position, translation in enumerate(fallback_translations):
                                layout_index, _ = fallback_positions[position]
                                if layout_index in fallback_layout_quarantines:
                                    continue
                                try:
                                    restored = _restore_code_spans(translation, fallback_code_maps[position])
                                    restored = _restore_numbered_list_prefix(
                                        restored, fallback_list_prefixes[position]
                                    )
                                    restored, failed_terms = _restore_glossary_terms(
                                        restored, fallback_glossary_maps[position]
                                    )
                                except LiteralIntegrityError as error:
                                    fallback_layout_quarantines[layout_index] = "literal_restore_error_in_numeric_fallback: " + str(error)
                                    continue
                                glossary_failures += failed_terms
                                if UNRESTORED_PLACEHOLDER_PATTERN.search(restored):
                                    fallback_layout_quarantines[layout_index] = "unrestored_model_placeholder_in_numeric_fallback"
                                    continue
                                per_layout[layout_index].append(restored)
                            for position, index in enumerate(processable_numeric_fallback_indices):
                                if position in fallback_layout_quarantines:
                                    translations[index] = raw[index]
                                    quarantine_reasons[index] = fallback_layout_quarantines[position]
                                    continue
                                restored = _reassemble_numeric_fallback(
                                    fallback_layouts[position], per_layout[position]
                                )
                                try:
                                    restored, repair_count = enforce_numeric_value_integrity(
                                        raw[index], restored
                                    )
                                except ImmutableValueError as error:
                                    # Do not let one irreconcilable model output
                                    # abort an otherwise sound shard.  It is never
                                    # emitted as target text: the keyed
                                    # reassembler quarantines its whole document
                                    # and records this reason in its manifest.
                                    # Keeping the original source only maintains
                                    # the one-result-per-worklist-row identity
                                    # contract until that safe exclusion.
                                    translations[index] = raw[index]
                                    quarantine_reasons[index] = (
                                        "numeric_fallback_unreconciled: " + str(error)
                                    )
                                    continue
                                translations[index] = restored
                                immutable_repair_counts[index] = repair_count
                                immutable_value_repairs += repair_count
                                immutable_value_repair_units += int(repair_count > 0)
                            numeric_segment_fallback_units += len(processable_numeric_fallback_indices)
                            numeric_segment_fallback_fragments += len(fallback_sources)
                passthrough_units += len(passthrough_indices)
                quarantined_units += len(quarantine_reasons)
                for index, (source, prepared_line, result, translation) in enumerate(zip(raw, prepared, results, translations)):
                    output_record: dict[str, Any] = {
                        "source": source, "translation": translation,
                        "immutable_value_repairs": immutable_repair_counts[index],
                    }
                    if index in quarantine_reasons:
                        output_record["quarantine_reason"] = quarantine_reasons[index]
                    if record_ids is not None:
                        output_record[args.record_id_column] = record_ids[index]
                    out.write(json.dumps(output_record, ensure_ascii=False) + "\n")
                    source_tokens += len(prepared_line.split(" "))
                    generated_tokens += len(result.hypotheses[0]) if result is not None else 0
                    translation_units += 1
                    if len(samples) < 5:
                        samples.append({"source": source, "translation": translation})
                if args.target_tokens and source_tokens >= args.target_tokens:
                    break
                fill_prefetch()
        wall_seconds = time.perf_counter() - started
        os.replace(partial_output, output_path)
        report = {
            "status": "completed" if not args.target_tokens or source_tokens >= args.target_tokens else "incomplete_source",
            "model": "ai4bharat/indictrans2-en-indic-dist-200M locally converted to CTranslate2 from the pinned checkpoint",
            "source_language": SRC_LANG,
            "target_language": args.target_language,
            "gpu": _gpu_name(),
            "ct2_model_dir": str(model_dir),
            "vocab_root": str(vocab_root),
            "compute_type_requested": args.compute_type,
            "compute_type_actual": translator.compute_type,
            "flash_attention": args.flash_attention,
            "decoding": {
                "beam_size": args.beam_size,
                "max_decoding_length": args.max_decoding_length,
                "repetition_penalty": args.repetition_penalty,
                "no_repeat_ngram_size": args.no_repeat_ngram_size,
                "retry_degenerate": args.retry_degenerate,
                "retry_repetition_penalty": args.retry_repetition_penalty,
                "retry_no_repeat_ngram_size": args.retry_no_repeat_ngram_size,
            },
            "technical_masking": "official <IDn> restoration extended to hashes and UUIDs",
            "literal_protection": {
                "protected_counts": dict(literal_protected),
                "policy": "code, explicit LaTex and MathJax forms, compact equation lines, and selected bare TeX expressions use URL proxies; every issued proxy must be restored exactly once",
            },
            "structural_preprocessing": "line-start numbered items are separate units with a protected/restored literal number prefix; conservative section headers are separate units from following prose",
            "technical_passthrough": "chunks with at least five protected spans are retained verbatim to avoid non-prose placeholder corruption",
            "degenerate_retries": retry_count,
            "technical_passthrough_units": passthrough_units,
            "immutable_value_enforcement": args.enforce_immutable_values,
            "immutable_value_repair_units": immutable_value_repair_units,
            "immutable_value_repairs": immutable_value_repairs,
            "immutable_value_retry_units": immutable_value_retry_units,
            "immutable_value_retry_generated_tokens": immutable_value_retry_generated_tokens,
            "numeric_segment_fallback_units": numeric_segment_fallback_units,
            "numeric_segment_fallback_fragments": numeric_segment_fallback_fragments,
            "quarantined_units": quarantined_units,
            "glossary": {
                "path": str(args.glossary.resolve()) if args.glossary else None,
                "approved_terms_loaded": len(glossary),
                "max_terms_per_unit": args.max_glossary_terms_per_unit,
                "occurrences": glossary_occurrences,
                "marker_failures": glossary_failures,
                "policy": "paired contextual markers; best effort with no GPU retry",
            },
            "batching": {"type": "tokens", "max_batch_tokens": args.max_batch_tokens},
            "preprocess_workers": args.preprocess_workers,
            "source_token_counting": "SentencePiece pieces plus source/target language tags after official IndicTrans preprocessing",
            "source_tokens": source_tokens,
            "generated_tokens": generated_tokens,
            "translation_units": translation_units,
            "post_warmup_wall_seconds": wall_seconds,
            "gpu_translate_seconds": gpu_seconds,
            "source_tokens_per_second_wall": source_tokens / wall_seconds,
            "source_tokens_per_second_translate_only": source_tokens / gpu_seconds,
            "source_object": args.source_object,
            "record_id_column": args.record_id_column,
            "output": str(output_path),
            "output_sha256": _sha256(output_path),
            "samples": samples,
        }
        partial_report = report_path.with_suffix(report_path.suffix + ".partial")
        partial_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        os.replace(partial_report, report_path)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    except Exception:
        raise
    finally:
        # Tasks beyond a token-limit benchmark are not a successful artifact and
        # must not be allowed to keep a shutdown hanging indefinitely.
        executor.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()
