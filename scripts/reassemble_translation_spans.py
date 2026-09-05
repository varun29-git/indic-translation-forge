#!/usr/bin/env python3
"""Reassemble translated prose and immutable source spans into documents."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents-path", type=Path, required=True)
    parser.add_argument("--spans-path", type=Path, required=True)
    parser.add_argument("--translations-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    parser.add_argument(
        "--allow-fallbacks",
        action="store_true",
        help="Permit source-language fallback rows; disabled by default for publish safety",
    )
    parser.add_argument(
        "--quarantine-manifest-path",
        type=Path,
        help="Withhold complete documents containing failed prose units and append their reasons here.",
    )
    return parser.parse_args()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    args = parse_args()
    documents = pq.read_table(args.documents_path).to_pylist()
    spans = pq.read_table(args.spans_path).to_pylist()
    translations = pq.read_table(args.translations_path).to_pylist()
    translations_by_key: dict[tuple[int, int], dict[str, object]] = {}
    for row in translations:
        key = (int(row["document_id"]), int(row["span_id"]))
        if key in translations_by_key:
            raise RuntimeError(f"Duplicate translation assignment: {key}")
        translations_by_key[key] = row
    fallback_documents: dict[int, list[dict[str, object]]] = defaultdict(list)
    for key, row in translations_by_key.items():
        reason = row.get("fallback_reason")
        if reason and not args.allow_fallbacks:
            fallback_documents[key[0]].append({"span_id": key[1], "reason": str(reason)})
    if fallback_documents and args.quarantine_manifest_path is None:
        first_document = min(fallback_documents)
        raise RuntimeError(
            "Source fallback is not publishable without explicit approval; "
            f"supply --quarantine-manifest-path to withhold complete documents (first: {first_document})"
        )
    spans_by_document: dict[int, list[dict[str, object]]] = defaultdict(list)
    for span in spans:
        spans_by_document[int(span["document_id"])].append(span)

    schema = pa.schema(
        [
            ("document_id", pa.int64()),
            ("source_text", pa.string()),
            ("translation", pa.string()),
            ("source_sha256", pa.string()),
            ("translation_sha256", pa.string()),
            ("span_count", pa.int32()),
            ("translated_prose_spans", pa.int32()),
            ("immutable_span_counts", pa.string()),
            ("parser_version", pa.string()),
        ]
    )
    output_rows: list[dict[str, object]] = []
    used_keys: set[tuple[int, int]] = set()
    total_immutable: Counter[str] = Counter()
    # Count failures independently of publication.  A quarantined document is
    # intentionally never traversed below, but its failed units must remain
    # visible in the report as well as the JSONL manifest.
    fallback_count = sum(len(reasons) for reasons in fallback_documents.values())
    quarantined_documents: list[dict[str, object]] = []
    for document in documents:
        document_id = int(document["document_id"])
        document_spans = sorted(spans_by_document[document_id], key=lambda item: int(item["span_id"]))
        if not document_spans:
            raise RuntimeError(f"Document {document_id} has no spans")
        if document_id in fallback_documents:
            # A translated corpus must not contain mixed-language partial
            # documents. Keep the source identity and every failed span in a
            # manifest, then omit this complete document from publication.
            for span in document_spans:
                if str(span["kind"]) == "prose":
                    key = (document_id, int(span["span_id"]))
                    if key in translations_by_key:
                        used_keys.add(key)
            quarantined_documents.append({
                "document_id": document_id,
                "phase": "pre_reassembly_unit_failure",
                "reasons": fallback_documents[document_id],
            })
            continue
        pieces: list[str] = []
        source_pieces: list[str] = []
        immutable: Counter[str] = Counter()
        translated_prose = 0
        for expected_id, span in enumerate(document_spans):
            if int(span["span_id"]) != expected_id:
                raise RuntimeError(f"Non-contiguous span ids for document {document_id}")
            source = str(span["source_text"])
            source_pieces.append(source)
            kind = str(span["kind"])
            if kind == "prose":
                key = (document_id, expected_id)
                result = translations_by_key.get(key)
                if result is None:
                    raise RuntimeError(f"Missing prose translation for {key}")
                if result["source_sha256"] != span["source_sha256"]:
                    raise RuntimeError(f"Source hash mismatch for {key}")
                pieces.append(str(result["translation"]))
                used_keys.add(key)
                translated_prose += 1
            else:
                pieces.append(source)
                immutable[kind] += 1
                total_immutable[kind] += 1
        source = "".join(source_pieces)
        if source != document["source_text"] or sha256_text(source) != document["source_sha256"]:
            raise RuntimeError(f"Source reconstruction failed for document {document_id}")
        translation = "".join(pieces)
        output_rows.append(
            {
                "document_id": document_id,
                "source_text": source,
                "translation": translation,
                "source_sha256": document["source_sha256"],
                "translation_sha256": sha256_text(translation),
                "span_count": len(document_spans),
                "translated_prose_spans": translated_prose,
                "immutable_span_counts": json.dumps(dict(immutable), sort_keys=True),
                "parser_version": document["parser_version"],
            }
        )
    extra = set(translations_by_key) - used_keys
    if extra:
        raise RuntimeError(f"Translations refer to unknown/non-prose spans: {len(extra)}")

    output = args.output_path.resolve()
    report = args.report_path.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(output_rows, schema=schema), output, compression="zstd")
    if args.quarantine_manifest_path is not None:
        manifest_path = args.quarantine_manifest_path.resolve()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("a", encoding="utf-8") as handle:
            for item in quarantined_documents:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    result = {
        "status": "completed",
        "source_documents": len(documents),
        "documents": len(output_rows),
        "published_documents": len(output_rows),
        "quarantined_documents": len(quarantined_documents),
        "translated_prose_spans": len(used_keys),
        "source_fallbacks": fallback_count,
        "immutable_span_counts": dict(total_immutable),
        "output": str(output),
    }
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
