#!/usr/bin/env python3
"""Create a lossless, sentence-first translation manifest for Cosmopedia.

This is deliberately separate from the frozen Fact-Seeking path.  Code, math,
URLs, hashes, and other literals are never passed to MT.  Ordinary numeric
facts remain in their complete sentence so the decoder retains grammatical
context; the decoder's numeric-integrity stage restores their exact source
form or quarantines the unit. Every remaining English sentence becomes its
own keyed prose unit before the translation model can tokenize it; source
whitespace and Markdown/list structure remain owned by the manifest and are
copied back verbatim at reassembly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pyarrow as pa
import pyarrow.parquet as pq

from immutable_values import ENGLISH_ORDINAL_PATTERN
from literal_protection import LiteralSpan, find_literal_spans


PARSER_VERSION = "cosmopedia-pysbd-sentence-first-v9"
STRUCTURAL_PREFIX = re.compile(
    r"^(?P<prefix>[ \t]*(?:#{1,6}[ \t]+|>{1,3}[ \t]*|(?:[-*+]|\d+[.)])[ \t]+))"
)
# Nemotron-CC includes MediaWiki dumps as well as Markdown.  A section marker
# is formatting, not natural language: keep its equals delimiters byte-exact
# and send only the heading text to MT.  The current Cosmopedia corpus also
# benefits from this when source documents contain imported wiki fragments.
MEDIAWIKI_HEADING = re.compile(
    r"^(?P<lead>[ \t]*)(?P<marker>={2,6})(?P<title>.*?)(?P=marker)[ \t]*$"
)
TABLE_RULE = re.compile(r"^[ \t]*\|?(?:[ \t]*:?-{3,}:?[ \t]*\|)+[ \t]*$")
# Cosmopedia sometimes flattens a Markdown heading, its underline rule, and
# following prose onto one physical line: ``Introduction ----- Body ...``.
# The rule itself is syntax and must never enter MT.  Do not require a neatly
# punctuated/title-cased left side: imported source frequently puts a unit
# title immediately before ``Introduction -----``.
INLINE_UNDERLINE_RULE = re.compile(r"(?P<rule>[-=]{5,})(?=\s|$)")
# Cosmopedia serializes many Markdown documents as a single physical line.
# Preserve the markup delimiters themselves so they cannot be translated into
# spaced asterisks or joined to the following Hindi word during reassembly.
INLINE_MARKDOWN_TOKEN = re.compile(
    r"!\[|\]\(|\[\[|\]\]|\{\{|\}\}|'''|''|\*\*|__|~~|"
    r"(?<!\S)#{1,6}(?=[ \t])|(?<!\S)(?:\*|\d+[.)])(?=[ \t])"
)


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sentence_fragments(
    start: int, text: str, segmenter: object, max_prose_chars: int, counts: Counter[str]
) -> Iterator[Span]:
    """Emit exact-covering separator/prose spans for one non-literal line.

    ``clean=False`` is essential: output offsets are reconstructed against the
    source string, and any segmenter normalization is a fail-closed error.
    """
    if not text:
        return
    if text.isspace():
        yield Span(start, start + len(text), "separator")
        return
    sentences = segmenter.segment(text)  # type: ignore[attr-defined]
    cursor = 0
    for sentence in sentences:
        if not sentence:
            continue
        position = text.find(sentence, cursor)
        if position < cursor:
            # ``clean=False`` avoids ordinary whitespace normalization, but
            # pySBD can still normalize punctuation in malformed source.  Do
            # not use its altered sentence to recover offsets.  The exact
            # remaining source is available, so retain it verbatim as bounded
            # prose units and make the fallback visible in the parse report.
            counts["pysbd_normalized_text_fallbacks"] += 1
            yield from split_long_sentence(start + cursor, text[cursor:], max_prose_chars, counts)
            return
        if position > cursor:
            gap = text[cursor:position]
            if not gap.isspace():
                # A non-whitespace gap means that the segmenter's output is
                # not an exact partition of the source.  Falling back from
                # the current exact cursor avoids both source loss and
                # duplicate translation of the following segment.
                counts["pysbd_nonwhitespace_gap_fallbacks"] += 1
                yield from split_long_sentence(start + cursor, text[cursor:], max_prose_chars, counts)
                return
            yield Span(start + cursor, start + position, "separator")
        end = position + len(sentence)
        # pySBD commonly leaves a sentence's terminal whitespace attached to
        # its text. The MT model normalizes that whitespace away, which would
        # glue reassembled target sentences together. Give all boundary
        # whitespace immutable ownership instead.
        prose_start, prose_end = position, end
        while prose_start < prose_end and text[prose_start].isspace():
            prose_start += 1
        while prose_end > prose_start and text[prose_end - 1].isspace():
            prose_end -= 1
        if prose_start > position:
            yield Span(start + position, start + prose_start, "separator")
        if prose_start < prose_end:
            yield from split_long_sentence(
                start + prose_start, text[prose_start:prose_end], max_prose_chars, counts
            )
        if prose_end < end:
            yield Span(start + prose_end, start + end, "separator")
        cursor = end
        counts["sentences"] += 1
    if cursor < len(text):
        tail = text[cursor:]
        if tail.isspace():
            yield Span(start + cursor, start + len(text), "separator")
        else:
            # pySBD normally returns a final unterminated sentence, but it
            # occasionally returns no segment for malformed/markup-heavy
            # text.  Refusing the entire Parquet was safe but unnecessary:
            # the exact tail is still known, and ``split_long_sentence``
            # creates a contiguous, bounded translation manifest for it.
            # This is deliberately counted so a run-level audit can expose
            # the rate of this fallback.  It never drops text, replaces it
            # with source fallback, or hides it from the quality report.
            counts["pysbd_tail_fallbacks"] += 1
            yield from split_long_sentence(start + cursor, tail, max_prose_chars, counts)


def split_long_sentence(
    start: int, sentence: str, max_prose_chars: int, counts: Counter[str]
) -> Iterator[Span]:
    """Split only a sentence that cannot fit the bounded CT2 input contract."""
    cursor = 0
    while len(sentence) - cursor > max_prose_chars:
        window = sentence[cursor : cursor + max_prose_chars + 1]
        boundaries = [match.start() for match in re.finditer(r"\s+", window)]
        cut = max((point for point in boundaries if point > 0), default=0)
        if cut == 0:
            # A giant unbroken token is usually malformed markup.  It cannot
            # be faithfully translated sentence-by-sentence, so preserve it.
            next_space = re.search(r"\s+", sentence[cursor:])
            token_end = cursor + (next_space.start() if next_space else len(sentence) - cursor)
            yield Span(start + cursor, start + token_end, "entity")
            cursor = token_end
            counts["oversize_unbroken_entities"] += 1
            continue
        yield Span(start + cursor, start + cursor + cut, "prose")
        whitespace_end = cursor + cut
        while whitespace_end < len(sentence) and sentence[whitespace_end].isspace():
            whitespace_end += 1
        yield Span(start + cursor + cut, start + whitespace_end, "separator")
        cursor = whitespace_end
        counts["hard_sentence_splits"] += 1
    if cursor < len(sentence):
        yield Span(start + cursor, start + len(sentence), "prose")


def plain_region_spans(
    start: int, text: str, segmenter: object, max_prose_chars: int, counts: Counter[str]
) -> Iterator[Span]:
    """Segment prose line-by-line, retaining explicit Markdown structure."""
    def prose_with_inline_markdown(line_start: int, fragment: str) -> Iterator[Span]:
        """Translate text between flattened Markdown tokens, never the tokens."""
        token_cursor = 0
        for token in INLINE_MARKDOWN_TOKEN.finditer(fragment):
            if token.start() > token_cursor:
                yield from sentence_fragments(
                    line_start + token_cursor,
                    fragment[token_cursor:token.start()],
                    segmenter,
                    max_prose_chars,
                    counts,
                )
            yield Span(line_start + token.start(), line_start + token.end(), "structure")
            counts["inline_markdown_tokens"] += 1
            token_cursor = token.end()
        if token_cursor < len(fragment):
            yield from sentence_fragments(
                line_start + token_cursor,
                fragment[token_cursor:],
                segmenter,
                max_prose_chars,
                counts,
            )

    def ordinary_line_spans(line_start: int, body: str) -> Iterator[Span]:
        cursor = 0
        for match in INLINE_UNDERLINE_RULE.finditer(body):
            rule_start, rule_end = match.start("rule"), match.end("rule")
            if cursor < rule_start:
                yield from prose_with_inline_markdown(line_start + cursor, body[cursor:rule_start])
            yield Span(line_start + rule_start, line_start + rule_end, "structure")
            counts["inline_underlined_headers"] += 1
            cursor = rule_end
        if cursor < len(body):
            yield from prose_with_inline_markdown(line_start + cursor, body[cursor:])

    cursor = 0
    for raw_line in text.splitlines(keepends=True):
        body = raw_line.rstrip("\r\n")
        newline = raw_line[len(body) :]
        prefix = STRUCTURAL_PREFIX.match(body)
        mediawiki_heading = MEDIAWIKI_HEADING.fullmatch(body)
        if TABLE_RULE.fullmatch(body):
            if body:
                yield Span(start + cursor, start + cursor + len(body), "structure")
                counts["table_rules"] += 1
        elif mediawiki_heading is not None:
            title_start, title_end = mediawiki_heading.start("title"), mediawiki_heading.end("title")
            if title_start:
                yield Span(start + cursor, start + cursor + title_start, "structure")
            if title_start < title_end:
                yield from prose_with_inline_markdown(
                    start + cursor + title_start, body[title_start:title_end]
                )
            if title_end < len(body):
                yield Span(start + cursor + title_end, start + cursor + len(body), "structure")
            counts["mediawiki_headings"] += 1
        elif prefix is not None:
            prefix_end = prefix.end()
            yield Span(start + cursor, start + cursor + prefix_end, "structure")
            counts["structural_prefixes"] += 1
            yield from prose_with_inline_markdown(start + cursor + prefix_end, body[prefix_end:])
        else:
            yield from ordinary_line_spans(start + cursor, body)
        if newline:
            yield Span(start + cursor + len(body), start + cursor + len(raw_line), "separator")
        cursor += len(raw_line)
    if cursor != len(text):
        raise RuntimeError("Line parsing failed source coverage")


def parse_spans(text: str, segmenter: object, max_prose_chars: int, counts: Counter[str]) -> list[Span]:
    """Create immutable literal spans and sentence-level prose spans.

    Every detector-owned literal is source-owned, including inline code and
    inline TeX.  It therefore never reaches the translation model and is
    reassembled byte-for-byte.  URL-style decoder placeholders are deliberately
    not used: they have proved lossy in CT2.  Digit-bearing facts are not
    literals; they deliberately remain in their complete sentence so that
    ``type 2 diabetes`` is grammatical model input.  The decoder applies the
    exact numeric-integrity check after contextual decoding.
    """
    spans: list[Span] = []
    cursor = 0
    # Do not selectively retain only display blocks here.  That was an
    # accidental hole: inline code and $...$ math then became ordinary prose
    # and were fed directly to Krutrim.  The reassembler can safely own every
    # non-overlapping literal interval.
    candidates = [
        item
        for item in find_literal_spans(text, protect_foreign_scripts=True)
        # A complete MediaWiki heading superficially resembles a compact
        # ``==`` equation.  Its equals delimiters remain parser-owned
        # structure and its title remains translatable prose.
        if not (item.kind == "equation" and MEDIAWIKI_HEADING.fullmatch(text[item.start:item.end]))
    ]
    merged_candidates: list[LiteralSpan] = []
    for literal in sorted(candidates, key=lambda item: (item.start, -(item.end - item.start))):
        if merged_candidates and literal.start < merged_candidates[-1].end:
            previous = merged_candidates[-1]
            merged_candidates[-1] = LiteralSpan(
                previous.start, max(previous.end, literal.end), "mixed"
            )
        else:
            merged_candidates.append(literal)
    for literal in merged_candidates:
        if cursor < literal.start:
            spans.extend(plain_region_spans(cursor, text[cursor:literal.start], segmenter, max_prose_chars, counts))
        spans.append(Span(literal.start, literal.end, literal.kind))
        counts[literal.kind] += 1
        cursor = literal.end
    if cursor < len(text):
        spans.extend(plain_region_spans(cursor, text[cursor:], segmenter, max_prose_chars, counts))
    return spans


def validate_spans(text: str, spans: list[Span], max_prose_chars: int) -> None:
    cursor = 0
    for span in spans:
        if span.start != cursor or span.end <= span.start:
            raise RuntimeError(f"Non-contiguous span {span.start}:{span.end}; expected {cursor}")
        if span.kind == "prose" and len(text[span.start:span.end]) > max_prose_chars:
            raise RuntimeError("A prose sentence unit exceeded the configured hard character cap")
        cursor = span.end
    if cursor != len(text):
        raise RuntimeError(f"Span coverage ended at {cursor}; source length is {len(text)}")
    # This is the production invariant behind the literal policy.  Do not rely
    # only on unit tests: a future parser change must fail the current shard if
    # it allows an executable/notation/identifier literal into an MT unit.
    for literal in find_literal_spans(text, protect_foreign_scripts=True):
        if literal.kind == "equation" and MEDIAWIKI_HEADING.fullmatch(text[literal.start:literal.end]):
            continue
        if any(
            span.kind == "prose" and span.start < literal.end and literal.start < span.end
            for span in spans
        ):
            raise RuntimeError(
                f"Literal leaked into prose span: {literal.kind} at {literal.start}:{literal.end}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--documents-output", type=Path, required=True)
    parser.add_argument("--spans-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    parser.add_argument(
        "--quarantine-manifest-path", type=Path,
        help="Append source identities for individual documents rejected before MT.",
    )
    parser.add_argument("--max-documents", type=int)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-prose-chars", type=int, default=480)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.max_prose_chars < 128:
        raise ValueError("batch-size must be positive and max-prose-chars must be at least 128")
    try:
        import pysbd
    except ModuleNotFoundError as error:
        raise RuntimeError("Install pinned pysbd==0.3.4 before running this parser") from error
    segmenter = pysbd.Segmenter(language="en", clean=False)
    source = args.input_path.resolve()
    parquet = pq.ParquetFile(source)
    if "text" not in parquet.schema_arrow.names:
        raise ValueError("Input Parquet must contain a text column")
    source_columns = set(parquet.schema_arrow.names)
    columns = ["text"] + [name for name in ("sequence_id", "format", "source_dataset", "source_split") if name in source_columns]
    documents_output, spans_output, report_output = (args.documents_output.resolve(), args.spans_output.resolve(), args.report_output.resolve())
    for path in (documents_output, spans_output, report_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    document_schema = pa.schema([
        ("document_id", pa.int64()), ("source_text", pa.string()), ("source_sha256", pa.string()),
        ("format", pa.string()), ("source_dataset", pa.string()), ("source_split", pa.string()),
        ("span_count", pa.int32()), ("parser_version", pa.string()),
    ])
    span_schema = pa.schema([
        ("document_id", pa.int64()), ("span_id", pa.int32()), ("start", pa.int32()), ("end", pa.int32()),
        ("kind", pa.string()), ("source_text", pa.string()), ("source_sha256", pa.string()),
        ("parser_version", pa.string()),
    ])
    documents_seen = spans_seen = source_documents_seen = 0
    seen_ids: set[int] = set()
    counts: Counter[str] = Counter()
    parser_quarantine: list[dict[str, object]] = []
    document_writer = pq.ParquetWriter(documents_output, document_schema, compression="zstd")
    span_writer = pq.ParquetWriter(spans_output, span_schema, compression="zstd")
    try:
        for batch in parquet.iter_batches(batch_size=args.batch_size, columns=columns):
            documents: list[dict[str, object]] = []
            spans_rows: list[dict[str, object]] = []
            for row in batch.to_pylist():
                if args.max_documents is not None and source_documents_seen >= args.max_documents:
                    break
                text = row.get("text")
                if not isinstance(text, str):
                    continue
                document_id = int(row.get("sequence_id", source_documents_seen))
                if document_id in seen_ids:
                    raise RuntimeError(f"Duplicate document identity: {document_id}")
                seen_ids.add(document_id)
                digest = sha256_text(text)
                source_documents_seen += 1
                try:
                    spans = parse_spans(text, segmenter, args.max_prose_chars, counts)
                    validate_spans(text, spans, args.max_prose_chars)
                except Exception as error:
                    # Reject only the malformed document.  It must not stop a
                    # paid language worker or enter translation unprotected.
                    counts["parser_quarantined_documents"] += 1
                    parser_quarantine.append({
                        "document_id": document_id,
                        "source_sha256": digest,
                        "phase": "parser",
                        "reason": type(error).__name__,
                        "detail": str(error),
                    })
                    continue
                documents.append({"document_id": document_id, "source_text": text, "source_sha256": digest,
                                  "format": str(row.get("format", "")), "source_dataset": str(row.get("source_dataset", "")),
                                  "source_split": str(row.get("source_split", "")), "span_count": len(spans), "parser_version": PARSER_VERSION})
                for span_id, span in enumerate(spans):
                    span_text = text[span.start:span.end]
                    spans_rows.append({"document_id": document_id, "span_id": span_id, "start": span.start, "end": span.end,
                                       "kind": span.kind, "source_text": span_text, "source_sha256": sha256_text(span_text),
                                       "parser_version": PARSER_VERSION})
                    counts[f"span_{span.kind}"] += 1
                documents_seen += 1
                spans_seen += len(spans)
            if documents:
                document_writer.write_table(pa.Table.from_pylist(documents, schema=document_schema))
                span_writer.write_table(pa.Table.from_pylist(spans_rows, schema=span_schema))
            if args.max_documents is not None and source_documents_seen >= args.max_documents:
                break
    finally:
        document_writer.close(); span_writer.close()
    if args.quarantine_manifest_path is not None and parser_quarantine:
        manifest_path = args.quarantine_manifest_path.resolve()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("a", encoding="utf-8") as handle:
            for item in parser_quarantine:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    report = {"status": "completed", "parser_version": PARSER_VERSION, "segmenter": "pysbd==0.3.4 clean=False",
              "sentence_first": True, "max_prose_chars": args.max_prose_chars,
              "source_documents": source_documents_seen, "documents": documents_seen,
              "quarantined_documents": len(parser_quarantine),
              "spans": spans_seen, "counts": dict(sorted(counts.items())), "input": str(source),
              "documents_output": str(documents_output), "spans_output": str(spans_output)}
    report_output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
