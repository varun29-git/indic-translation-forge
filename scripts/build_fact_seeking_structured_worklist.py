#!/usr/bin/env python3
"""Build a lossless, keyed MT worklist for Nemotron Fact-Seeking documents.

This corpus is dominated by question/choice/answer records.  Choice labels and
the answer's pointer are structural data, not language: they are never given to
the MT model. Answer lines reuse the selected translated choice whether their
source form contains only a pointer or repeats the choice body, eliminating
within-document terminology inconsistency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from literal_protection import LiteralSpan, find_literal_spans


OPTION = re.compile(r"^(?P<leading>\s*)(?P<label>(?:[A-Za-z]|\d+)\.)(?P<space>\s+)(?P<body>\S.*?)(?P<trailing>\s*)$")
ANSWER = re.compile(r"^(?P<leading>\s*)(?P<head>(?:answer|solution|explanation)\s*:\s*)(?P<label>(?:[A-Za-z]|\d+)(?:\.)?)(?P<space>\s*)(?P<body>.*?)(?P<trailing>\s*)$", re.IGNORECASE)
MARKDOWN_PREFIX = re.compile(
    r"^(?P<leading>\s*)(?P<prefix>(?:#{1,6}|[-*+]|>+))(?P<space>\s+)(?P<body>\S.*?)(?P<trailing>\s*)$"
)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])(?:[\"'\)\]\}]+)?\s+")
LITERAL_TRAILING_BOUNDARY = re.compile(r"[,:;.!?…]+[ \t]*")
WHITESPACE_BOUNDARY = re.compile(r"\s+")

# These fields are owned by the translation pipeline.  Refuse ambiguous source
# schemas rather than silently overwrite a source field during final assembly.
RESERVED_SOURCE_COLUMNS = {
    "document_id", "source_record_id", "source_text", "source_sha256",
    "layout_json", "translation", "translation_sha256", "immutable_value_repairs",
}


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def split_safe(text: str, limit: int) -> list[str]:
    """Split only long unstructured text, retaining every source character."""
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    cursor = 0
    while len(text) - cursor > limit:
        window = text[cursor : cursor + limit + 1]
        boundaries = [match.end() for match in SENTENCE_BOUNDARY.finditer(window)]
        if not boundaries:
            boundaries = [match.start() for match in WHITESPACE_BOUNDARY.finditer(window)]
        cut = max((point for point in boundaries if point > 0), default=0)
        if cut <= 0:
            raise RuntimeError("An unstructured MT unit has no safe whitespace boundary")
        pieces.append(text[cursor : cursor + cut])
        cursor += cut
    pieces.append(text[cursor:])
    if "".join(pieces) != text:
        raise RuntimeError("Safe split failed source reconstruction")
    return pieces


def whitespace_edges(text: str) -> tuple[str, str, str]:
    if not text or text.isspace():
        return text, "", ""
    leading_match = re.match(r"\s*", text)
    trailing_match = re.search(r"\s*$", text)
    assert leading_match is not None and trailing_match is not None
    leading, trailing = leading_match.group(0), trailing_match.group(0)
    core_end = len(text) - len(trailing) if trailing else len(text)
    return leading, text[len(leading):core_end], trailing


def source_round_trip(layout: list[dict[str, object]], units: dict[str, str]) -> str:
    """Reconstruct the exact source document before any MT is attempted."""
    parts: list[str] = []
    for part in layout:
        part_type = str(part["type"])
        if part_type == "static":
            parts.append(str(part["text"]))
        elif part_type == "translate":
            parts.append(str(part["prefix"]) + units[str(part["record_id"])] + str(part["suffix"]))
        elif part_type in {"answer_copy", "answer_translate", "answer_static"}:
            # Answer rendering is localized after MT, but its original raw line
            # must still be exactly recoverable in this preflight.
            parts.append(str(part["source_raw"]))
        else:
            raise RuntimeError(f"Unknown layout part type during source round trip: {part_type}")
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--worklist-output", type=Path, required=True)
    parser.add_argument("--documents-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    parser.add_argument(
        "--source-shard-id", required=True,
        help="Immutable source identity, e.g. the complete S3 object key."
    )
    parser.add_argument("--max-documents", type=int)
    parser.add_argument("--max-unit-chars", type=int, default=720)
    args = parser.parse_args()
    if args.max_unit_chars < 128:
        raise ValueError("--max-unit-chars must be at least 128")

    if not args.source_shard_id.strip():
        raise ValueError("--source-shard-id must be nonempty")
    source = pq.ParquetFile(args.input_path)
    if "text" not in source.schema_arrow.names:
        raise ValueError("Input must contain a text column")
    collisions = RESERVED_SOURCE_COLUMNS.intersection(source.schema_arrow.names)
    if collisions:
        raise ValueError(f"Source schema collides with translation-owned columns: {sorted(collisions)}")
    units: list[dict[str, object]] = []
    documents: list[dict[str, object]] = []
    kinds: Counter[str] = Counter()
    document_count = source_roundtrip_count = source_row_index = 0

    for batch in source.iter_batches(batch_size=2048):
        for row in batch.to_pylist():
            if args.max_documents is not None and document_count >= args.max_documents:
                break
            row_index = source_row_index
            source_row_index += 1
            text = row.get("text")
            if not isinstance(text, str) or not text:
                continue
            document_id = f"{args.source_shard_id}:{row_index}"
            layout: list[dict[str, object]] = []
            option_lookup: dict[str, list[dict[str, object]]] = {}
            option_by_label: dict[str, list[dict[str, object]]] = {}
            original_units: dict[str, str] = {}
            unit_id = 0
            multiline_literals = [
                span for span in find_literal_spans(text, protect_foreign_scripts=True)
                if "\n" in text[span.start:span.end] or "\r" in text[span.start:span.end]
            ]
            line_start = 0

            def new_translation(
                model_text: str, kind: str, source_text: str | None = None
            ) -> str:
                nonlocal unit_id
                record_id = f"{document_id}:{unit_id}"
                units.append({
                    "record_id": record_id,
                    "document_id": document_id,
                    "unit_id": unit_id,
                    "text": model_text,
                    "kind": kind,
                    "source_sha256": sha256(model_text),
                    "source_document_sha256": sha256(text),
                })
                # ``model_text`` may be a safe inference-only rewrite (digit
                # ordinal -> English lexical ordinal).  The layout's source
                # reconstruction must nevertheless remain the byte-exact
                # original document text.
                original_units[record_id] = source_text if source_text is not None else model_text
                kinds[kind] += 1
                unit_id += 1
                return record_id

            def mixed_parts(model_text: str, kind: str) -> list[dict[str, object]]:
                """Translate a complete context unit or retain a non-prose unit.

                Values and inline literals stay in the unit so the target model
                can place them according to target-language word order. The CT2
                stage replaces them with strictly restored entity proxies.
                """
                parts: list[dict[str, object]] = []
                def add_contextual_piece(piece: str) -> None:
                    leading, core, trailing = whitespace_edges(piece)
                    if leading:
                        parts.append({"type": "static", "text": leading})
                    # Every path into ``mixed_parts`` must honor this limit.
                    # In particular, prose alongside multiline literals used
                    # to bypass the line/option splitters.  Letting
                    # IndicTrans split such a row internally changes the
                    # number of prepared items and breaks keyed reassembly.
                    for bounded_core in split_safe(core, args.max_unit_chars) if core else []:
                        mutable_characters = list(bounded_core)
                        for span in find_literal_spans(bounded_core, protect_foreign_scripts=True):
                            mutable_characters[span.start:span.end] = " " * (span.end - span.start)
                        mutable_text = "".join(mutable_characters)
                        has_lexical_word = any(
                            len(run) >= 2
                            for run in re.findall(r"[^\W\d_]+", mutable_text, re.UNICODE)
                        )
                        if has_lexical_word:
                            parts.append({
                                "type": "translate",
                                # English digit ordinals deliberately reach MT
                                # unchanged. Their target form is language and
                                # context dependent, so they are not normalized or
                                # treated as immutable numeric facts.
                                "record_id": new_translation(bounded_core, kind),
                                "prefix": "",
                                "suffix": "",
                            })
                        else:
                            parts.append({"type": "static", "text": bounded_core})
                            kinds["nonprose_static"] += 1
                    if trailing:
                        parts.append({"type": "static", "text": trailing})

                # Opaque literals stay outside MT. Their immediately trailing
                # clause punctuation and whitespace are static too: otherwise
                # a translated right-hand fragment can absorb a comma and glue
                # directly onto ``$E=mc^2$`` or inline code. Ordinary values
                # remain in complete prose islands; digit ordinals are
                # rewritten to English lexical ordinals immediately before MT
                # so each target language can produce natural morphology.
                candidates: list[LiteralSpan] = []
                for literal in find_literal_spans(model_text, protect_foreign_scripts=True):
                    end = literal.end
                    # Do not extend a multiline literal; its complete line or
                    # block is already static.  For inline literals, preserve
                    # the source punctuation boundary byte-for-byte.
                    if "\n" not in model_text[literal.start:literal.end]:
                        boundary = LITERAL_TRAILING_BOUNDARY.match(model_text, end)
                        if boundary is not None:
                            end = boundary.end()
                    candidates.append(LiteralSpan(literal.start, end, literal.kind))
                protected_spans: list[LiteralSpan] = []
                for span in sorted(candidates, key=lambda item: (item.start, item.end)):
                    candidate = LiteralSpan(span.start, span.end, span.kind)
                    if protected_spans and candidate.start <= protected_spans[-1].end:
                        previous = protected_spans[-1]
                        protected_spans[-1] = LiteralSpan(
                            previous.start,
                            max(previous.end, candidate.end),
                            previous.kind if previous.kind == candidate.kind else "mixed",
                        )
                    else:
                        protected_spans.append(candidate)
                cursor = 0
                for span in protected_spans:
                    add_contextual_piece(model_text[cursor:span.start])
                    parts.append({"type": "static", "text": model_text[span.start:span.end]})
                    kinds[f"{span.kind}_static"] += 1
                    cursor = span.end
                add_contextual_piece(model_text[cursor:])
                return parts

            def append_mixed(model_text: str, kind: str, prefix: str = "", suffix: str = "") -> list[dict[str, object]]:
                if prefix:
                    layout.append({"type": "static", "text": prefix})
                parts = mixed_parts(model_text, kind)
                layout.extend(parts)
                if suffix:
                    layout.append({"type": "static", "text": suffix})
                return parts

            for raw_line in text.splitlines(keepends=True):
                line_end = line_start + len(raw_line)
                overlapping_literals = [
                    span for span in multiline_literals
                    if line_start < span.end and span.start < line_end
                ]
                if overlapping_literals:
                    # A fenced block or display-math environment can open or
                    # close after prose on the same physical line. Keeping
                    # the entire line static is safe but discards ordinary
                    # language; rejecting it makes otherwise valid shards
                    # unusable. Split against the full-document literal
                    # spans instead: every literal byte remains static while
                    # only the non-overlapping prose fragments reach MT.
                    cursor = line_start
                    for literal in overlapping_literals:
                        protected_start = max(cursor, literal.start, line_start)
                        protected_end = min(literal.end, line_end)
                        if cursor < protected_start:
                            layout.extend(mixed_parts(text[cursor:protected_start], "prose"))
                        if protected_start < protected_end:
                            layout.append({"type": "static", "text": text[protected_start:protected_end]})
                            kinds["multiline_literal_static"] += 1
                        cursor = max(cursor, protected_end)
                    if cursor < line_end:
                        layout.extend(mixed_parts(text[cursor:line_end], "prose"))
                    line_start = line_end
                    continue
                line_start = line_end
                content = raw_line.rstrip("\r\n")
                newline = raw_line[len(content):]
                answer = ANSWER.match(content)
                option = OPTION.match(content)
                markdown = MARKDOWN_PREFIX.match(content)
                if answer is not None:
                    label = answer.group("label")
                    body = answer.group("body").strip()
                    body_key = body.casefold()
                    if body and body_key in option_lookup:
                        layout.append({
                            "type": "answer_copy", "copy_parts": option_lookup[body_key],
                            "prefix": answer.group("leading"), "answer_label": label,
                            "suffix": newline, "source_raw": raw_line,
                        })
                        kinds["answer_copy"] += 1
                    elif not body and label.rstrip(".") in option_by_label:
                        layout.append({
                            "type": "answer_copy",
                            "copy_parts": option_by_label[label.rstrip(".")],
                            "prefix": answer.group("leading"), "answer_label": label,
                            "suffix": newline, "source_raw": raw_line,
                        })
                        kinds["answer_copy"] += 1
                    elif body:
                        # Answer explanations can contain long enumerations
                        # (for example, a catalogue of people or works).  They
                        # are ordinary translatable prose, but unlike option
                        # bodies this branch previously bypassed ``split_safe``.
                        # IndicTrans then performed its own hidden expansion,
                        # losing the one-worklist-row/one-record-ID contract.
                        # Split here, before assigning IDs, so each fragment is
                        # bounded and every source byte remains represented in
                        # the answer layout in its original order.
                        answer_parts: list[dict[str, object]] = []
                        for piece in split_safe(body, args.max_unit_chars):
                            answer_parts.extend(mixed_parts(piece, "answer_body"))
                        layout.append({
                            "type": "answer_translate", "answer_parts": answer_parts,
                            "prefix": answer.group("leading"), "answer_label": label,
                            "suffix": newline, "source_raw": raw_line,
                        })
                    else:
                        layout.append({"type": "answer_static", "prefix": answer.group("leading"),
                                       "answer_label": label, "suffix": newline, "source_raw": raw_line})
                        kinds["answer_static"] += 1
                    continue
                if option is not None:
                    body = option.group("body")
                    parts = split_safe(body, args.max_unit_chars)
                    body_template: list[dict[str, object]] = []
                    layout.append({
                        "type": "static",
                        "text": option.group("leading") + option.group("label") + option.group("space"),
                    })
                    for part_index, part in enumerate(parts):
                        fragments = mixed_parts(part, "option")
                        body_template.extend(fragments)
                        layout.extend(fragments)
                    if newline:
                        layout.append({"type": "static", "text": newline})
                    option_lookup[body.casefold()] = body_template
                    option_by_label[option.group("label").rstrip(".")] = body_template
                    continue
                if markdown is not None:
                    body = markdown.group("body")
                    parts = split_safe(body, args.max_unit_chars)
                    layout.append({
                        "type": "static",
                        "text": markdown.group("leading") + markdown.group("prefix") + markdown.group("space"),
                    })
                    for part_index, part in enumerate(parts):
                        layout.extend(mixed_parts(part, "markdown_item"))
                    if newline:
                        layout.append({"type": "static", "text": newline})
                    continue
                if not content:
                    layout.append({"type": "static", "text": newline})
                    kinds["static"] += 1
                    continue
                parts = split_safe(content, args.max_unit_chars)
                for part_index, part in enumerate(parts):
                    append_mixed(
                        part,
                        "prose",
                        suffix=newline if part_index == len(parts) - 1 else "",
                    )

            # splitlines() omits no content for normal nonempty documents. If
            # the text is a terminal empty-line-only record it is represented
            # by static layout and remains reconstructible.
            reconstructed = source_round_trip(layout, original_units)
            if reconstructed != text or sha256(reconstructed) != sha256(text):
                raise RuntimeError(f"Source layout round trip failed for {document_id}; refusing MT")
            source_roundtrip_count += 1
            # Preserve every original source field and type in the documents
            # sidecar.  Translation-owned fields are append-only.
            document = dict(row)
            document.update({
                "document_id": document_id,
                "source_record_id": document_id,
                "source_text": text,
                "source_sha256": sha256(text),
                "layout_json": json.dumps(layout, ensure_ascii=False, separators=(",", ":")),
            })
            documents.append(document)
            document_count += 1
        if args.max_documents is not None and document_count >= args.max_documents:
            break

    if not documents or not units:
        raise RuntimeError("No translatable Fact-Seeking records were built")
    for path, table in (
        (args.worklist_output, pa.Table.from_pylist(units)),
        (args.documents_output, pa.Table.from_pylist(documents)),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path, compression="zstd")
    report = {
        "status": "completed", "documents": len(documents), "translation_units": len(units),
        "unit_kinds": dict(kinds), "max_unit_chars": args.max_unit_chars,
        "source_shard_id": args.source_shard_id,
        "source_rows_seen": source_row_index,
        "source_roundtrip_documents": source_roundtrip_count,
        "policy": "MCQ option and answer labels are deterministic structure; identical answer bodies reuse their option translation; every source document must round-trip byte-for-byte before MT",
    }
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
