#!/usr/bin/env python3
"""Verify keyed CT2 results and reconstruct complete Fact-Seeking documents."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


ANSWER_WORDS = {
    "hin_Deva": "उत्तरः", "ben_Beng": "উত্তর:", "tam_Taml": "பதில்:",
    "guj_Gujr": "જવાબ:", "mal_Mlym": "ഉത്തരം:", "tel_Telu": "సమాధానం:",
    "mar_Deva": "उत्तर:", "kan_Knda": "ಉತ್ತರ:", "ory_Orya": "ଉତ୍ତର:",
    "pan_Guru": "ਉੱਤਰ:",
}
OPTION_LABEL = re.compile(r"^(?:[A-Za-z]|\d+)\.")
ANSWER = re.compile(
    r"^(?P<leading>\s*)(?P<head>(?:answer|solution|explanation)\s*:\s*)"
    r"(?P<label>(?:[A-Za-z]|\d+)(?:\.)?)\b",
    re.IGNORECASE,
)


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents-path", type=Path, required=True)
    parser.add_argument("--worklist-path", type=Path, required=True)
    parser.add_argument("--results-path", type=Path, required=True)
    parser.add_argument("--target-language", required=True, choices=sorted(ANSWER_WORDS))
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    parser.add_argument(
        "--quarantine-manifest-path", type=Path,
        help="Defaults next to the report. Contains every source document withheld from publication.",
    )
    args = parser.parse_args()

    documents_table = pq.read_table(args.documents_path)
    required_document_fields = {"document_id", "source_record_id", "source_text", "source_sha256", "layout_json"}
    missing_document_fields = required_document_fields.difference(documents_table.schema.names)
    if missing_document_fields:
        raise RuntimeError(f"Documents sidecar lacks required safety fields: {sorted(missing_document_fields)}")
    documents = documents_table.to_pylist()
    document_ids = [str(document["document_id"]) for document in documents]
    source_record_ids = [str(document["source_record_id"]) for document in documents]
    if len(document_ids) != len(set(document_ids)) or len(source_record_ids) != len(set(source_record_ids)):
        raise RuntimeError("Duplicate document or source-record identity in documents sidecar")
    for document in documents:
        source = document["source_text"]
        if not isinstance(source, str) or document["source_sha256"] != sha256(source):
            raise RuntimeError(f"Source checksum mismatch for document {document['document_id']}")
    documents_by_id = {str(document["document_id"]): document for document in documents}

    worklist = {row["record_id"]: row for row in pq.read_table(args.worklist_path).to_pylist()}
    if not worklist or len(worklist) != pq.read_table(args.worklist_path).num_rows:
        raise RuntimeError("Worklist record IDs are missing or duplicated")
    for record_id, row in worklist.items():
        document_id = str(row.get("document_id", ""))
        document = documents_by_id.get(document_id)
        if document is None:
            raise RuntimeError(f"Worklist record {record_id} references an unknown document")
        if row.get("source_document_sha256") != document["source_sha256"]:
            raise RuntimeError(f"Worklist/document checksum mismatch for {record_id}")
    results: dict[str, str] = {}
    immutable_repairs: dict[str, int] = {}
    quarantined_records: dict[str, str] = {}
    with gzip.open(args.results_path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            record_id = row.get("record_id")
            if not isinstance(record_id, str) or record_id not in worklist:
                raise RuntimeError(f"Unknown or missing record_id at output row {line_number}")
            if record_id in results:
                raise RuntimeError(f"Duplicate record_id in output: {record_id}")
            if row.get("source") != worklist[record_id]["text"]:
                raise RuntimeError(f"Source mismatch for record_id {record_id}; refusing shifted alignment")
            translation = row.get("translation")
            quarantine_reason = row.get("quarantine_reason")
            if quarantine_reason is not None and (not isinstance(quarantine_reason, str) or not quarantine_reason):
                raise RuntimeError(f"Invalid quarantine reason for record_id {record_id}")
            # An empty model result is a bad translation unit, not a corrupt
            # shard.  Withhold the complete owning document from publication
            # and retain the keyed record in the quarantine manifest so that
            # coverage and alignment remain exact and resumable.
            if not isinstance(translation, str) or not translation.strip():
                if quarantine_reason is None:
                    quarantine_reason = "empty_translation"
                translation = ""
            results[record_id] = translation
            if quarantine_reason is not None:
                quarantined_records[record_id] = quarantine_reason
            repair_count = row.get("immutable_value_repairs", 0)
            if not isinstance(repair_count, int) or repair_count < 0:
                raise RuntimeError(f"Invalid immutable_value_repairs for {record_id}")
            immutable_repairs[record_id] = repair_count
    if set(results) != set(worklist):
        raise RuntimeError("Output result IDs do not exactly cover the worklist")

    quarantined_documents: dict[str, list[dict[str, str]]] = {}
    for record_id, reason in quarantined_records.items():
        document_id = str(worklist[record_id]["document_id"])
        quarantined_documents.setdefault(document_id, []).append({
            "record_id": record_id,
            "reason": reason,
        })

    rendered: list[dict[str, object]] = []
    observed_option_label_mismatches = observed_answer_label_mismatches = observed_line_count_mismatches = 0
    structural_examples: list[dict[str, object]] = []
    for document in documents:
        document_id = str(document["document_id"])
        if document_id in quarantined_documents:
            continue
        source = document["source_text"]
        layout = json.loads(document["layout_json"])
        target_parts: list[str] = []
        document_repair_records: set[str] = set()

        def render_fragments(fragments: list[dict[str, object]]) -> str:
            rendered_fragments: list[str] = []
            for fragment in fragments:
                fragment_type = fragment["type"]
                if fragment_type == "static":
                    rendered_fragments.append(str(fragment["text"]))
                elif fragment_type == "translate":
                    record_id = str(fragment["record_id"])
                    rendered_fragments.append(
                        str(fragment.get("prefix", ""))
                        + results[record_id]
                        + str(fragment.get("suffix", ""))
                    )
                    document_repair_records.add(record_id)
                else:
                    raise RuntimeError(f"Unknown nested layout part type: {fragment_type}")
            return "".join(rendered_fragments)

        for part in layout:
            part_type = part["type"]
            if part_type == "static":
                target_parts.append(str(part["text"]))
            elif part_type == "translate":
                target_parts.append(str(part["prefix"]) + results[str(part["record_id"])] + str(part["suffix"]))
                document_repair_records.add(str(part["record_id"]))
            elif part_type == "answer_copy":
                target_parts.append(
                    str(part.get("prefix", "")) + ANSWER_WORDS[args.target_language] + " " + str(part["answer_label"]) + " "
                    + render_fragments(part["copy_parts"]) + str(part["suffix"])
                )
            elif part_type == "answer_translate":
                target_parts.append(
                    str(part.get("prefix", "")) + ANSWER_WORDS[args.target_language] + " " + str(part["answer_label"]) + " "
                    + render_fragments(part["answer_parts"]) + str(part["suffix"])
                )
            elif part_type == "answer_static":
                target_parts.append(str(part.get("prefix", "")) + ANSWER_WORDS[args.target_language] + " " + str(part["answer_label"]) + str(part["suffix"]))
            else:
                raise RuntimeError(f"Unknown layout part type: {part_type}")
        translation = "".join(target_parts)
        source_lines = source.splitlines()
        target_lines = translation.splitlines()
        source_options = [line.split()[0] for line in source_lines if OPTION_LABEL.match(line)]
        target_options = [
            target_lines[index].lstrip().split(maxsplit=1)[0]
            for index, line in enumerate(source_lines)
            if OPTION_LABEL.match(line) and index < len(target_lines) and target_lines[index].lstrip()
        ]
        option_mismatch = len(source_lines) != len(target_lines) or source_options != target_options
        observed_option_label_mismatches += option_mismatch
        source_answers = []
        target_answers = []
        answer_mismatch = len(source_lines) != len(target_lines)
        for index, line in enumerate(source_lines):
            answer = ANSWER.match(line)
            if answer is None:
                continue
            label = answer.group("label")
            source_answers.append(label)
            target_line = target_lines[index] if index < len(target_lines) else ""
            expected_prefix = ANSWER_WORDS[args.target_language] + " " + label
            if target_line.lstrip().startswith(expected_prefix):
                target_answers.append(label)
            else:
                target_answers.append("<missing>")
                answer_mismatch = True
        line_mismatch = len(source_lines) != len(target_lines)
        observed_answer_label_mismatches += answer_mismatch
        observed_line_count_mismatches += line_mismatch
        if (option_mismatch or answer_mismatch or line_mismatch) and len(structural_examples) < 5:
            structural_examples.append({
                "document_id": document["document_id"],
                "option_mismatch": option_mismatch,
                "answer_mismatch": answer_mismatch,
                "line_mismatch": line_mismatch,
                "source_options": source_options,
                "target_options": target_options,
                "source_answers": source_answers,
                "target_answers": target_answers,
                "source_line_count": len(source.splitlines()),
                "target_line_count": len(translation.splitlines()),
            })
        if option_mismatch or answer_mismatch or line_mismatch:
            quarantined_documents.setdefault(document_id, []).append({
                "record_id": "<reassembly>",
                "reason": "structural_reconstruction_mismatch: " + json.dumps({
                    "option_mismatch": option_mismatch,
                    "answer_mismatch": answer_mismatch,
                    "line_mismatch": line_mismatch,
                }, sort_keys=True),
            })
            continue
        # Preserve every original source column and append only derived MT
        # fields. Layout metadata is an internal reconstruction artifact.
        rendered_record = {name: value for name, value in document.items() if name != "layout_json"}
        rendered_record.update({
            "translation": translation, "translation_sha256": sha256(translation),
            "immutable_value_repairs": sum(
                immutable_repairs[record_id] for record_id in document_repair_records
            ),
        })
        rendered.append(rendered_record)

    output = args.output_path.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rendered), output, compression="zstd")
    quarantine_path = (args.quarantine_manifest_path or args.report_path.with_name(
        "quarantine_manifest.jsonl"
    )).resolve()
    quarantine_path.parent.mkdir(parents=True, exist_ok=True)
    quarantine_path.write_text(
        "".join(json.dumps({
            "document_id": document_id,
            "source_record_id": documents_by_id[document_id]["source_record_id"],
            "source_sha256": documents_by_id[document_id]["source_sha256"],
            "quarantined_units": entries,
        }, ensure_ascii=False) + "\n" for document_id, entries in sorted(quarantined_documents.items())),
        encoding="utf-8",
    )
    report = {
        "status": "completed", "source_documents": len(documents),
        "published_documents": len(rendered), "quarantined_documents": len(quarantined_documents),
        "quarantined_units": len(quarantined_records), "translation_units": len(worklist),
        "quarantine_manifest": str(quarantine_path),
        "option_label_mismatches": 0,
        "answer_label_mismatches": 0,
        "line_count_mismatches": 0,
        "observed_option_label_mismatches": observed_option_label_mismatches,
        "observed_answer_label_mismatches": observed_answer_label_mismatches,
        "observed_line_count_mismatches": observed_line_count_mismatches,
        "immutable_value_repair_units": sum(
            1 for repair_count in immutable_repairs.values() if repair_count
        ),
        "immutable_value_repairs": sum(immutable_repairs.values()),
        "identity_contract": "record_id exact coverage plus source-text equality; no positional attachment; quarantined records exclude their full source document rather than emitting untranslated English",
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
