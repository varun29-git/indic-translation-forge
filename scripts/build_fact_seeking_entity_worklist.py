#!/usr/bin/env python3
"""Annotate copied proper names for safe output-side IndicXlit replacement.

The CT2 input stays byte-for-byte identical to the regular Fact-Seeking
worklist.  This is intentional: masking a source name with a placeholder made
the 200M model occasionally drop the placeholder, which is unacceptable at
scale.  We only replace a name after CT2 when CT2 copied that exact Latin name
into its output exactly once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from build_entity_transliteration_worklist import (
    high_precision_entity,
    indicxlit_transliterations,
)


_NLP_CACHE: dict[str, object] = {}


def strong_fact_seeking_person(entity) -> bool:
    """Conservative, output-only proper-name gate for this corpus.

    spaCy NER is a *candidate* generator, not a glossary.  In the first pilot
    it called short ordinary fragments such as ``KO`` and ``Ji`` people.  The
    only safe production candidate is a multi-word PERSON span whose words are
    all substantive proper nouns.  We deliberately leave uncertain one-word
    names, acronyms, locations, and organisations to the MT model rather than
    risk overwriting a valid translation with a bad transliteration.
    """
    if not high_precision_entity(entity, frozenset({"PERSON"})):
        return False
    words = [token for token in entity if token.is_alpha]
    return (
        len(words) >= 2
        and all(token.pos_ == "PROPN" and len(token.text) >= 3 and not token.text.isupper() for token in words)
    )


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--replacements-path", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    parser.add_argument("--target-language", required=True)
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--ner-processes", type=int, default=4)
    parser.add_argument("--ner-batch-size", type=int, default=256)
    parser.add_argument("--xlit-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--xlit-batch-size", type=int, default=512)
    args = parser.parse_args()
    if min(args.ner_processes, args.ner_batch_size, args.xlit_batch_size) < 1:
        raise ValueError("NER and IndicXlit batch sizes must be positive")

    import spacy

    started = time.perf_counter()
    table = pq.read_table(args.input_path)
    rows = table.to_pylist()
    texts = [str(row["text"]) for row in rows]
    nlp = _NLP_CACHE.get(args.spacy_model)
    if nlp is None:
        nlp = spacy.load(args.spacy_model, disable=["parser", "lemmatizer", "textcat"])
        _NLP_CACHE[args.spacy_model] = nlp
    entities_by_row: list[list[tuple[int, int, str, str]]] = []
    unique_entities: set[str] = set()
    for parsed in nlp.pipe(texts, batch_size=args.ner_batch_size, n_process=args.ner_processes):
        entities = [
            (entity.start_char, entity.end_char, entity.label_, entity.text)
            for entity in parsed.ents if strong_fact_seeking_person(entity)
        ]
        entities_by_row.append(entities)
        unique_entities.update(entity[3] for entity in entities)
    if len(entities_by_row) != len(rows):
        raise RuntimeError("spaCy changed worklist cardinality")

    transliterations = (
        indicxlit_transliterations(unique_entities, args.target_language, args.xlit_device, args.xlit_batch_size)
        if unique_entities else {}
    )
    replacements: dict[str, list[dict[str, str]]] = {}
    entity_locks = entity_rows = 0
    output_rows: list[dict[str, object]] = []
    for row_index, (row, entities) in enumerate(zip(rows, entities_by_row, strict=True)):
        original = str(row["text"])
        # Do not hide the entity from MT: whole-sentence context produces the
        # best translation.  ``entity_actions_json`` is keyed by record ID and
        # becomes an output-only opportunity to replace an exact Latin copy.
        actions = []
        for _, _, label, entity in entities:
            target = transliterations.get(entity)
            if not target:
                raise RuntimeError(f"Missing IndicXlit result for {entity!r}")
            actions.append({"type": "entity_transliteration", "source": entity, "target": target, "label": label})
        record_id = str(row["record_id"])
        if record_id in replacements:
            raise RuntimeError(f"Duplicate record ID in entity worklist: {record_id}")
        # Store only actual candidates.  At 200k-unit checkpoints this avoids
        # serializing a huge dictionary of empty lists merely to say "no-op".
        if actions:
            replacements[record_id] = actions
        rendered = dict(row)
        rendered["text"] = original
        rendered["source_sha256"] = sha256_text(original)
        rendered["pre_entity_source_sha256"] = sha256_text(original)
        rendered["entity_actions_json"] = json.dumps(actions, ensure_ascii=False)
        output_rows.append(rendered)
        entity_locks += len(actions)
        entity_rows += bool(actions)

    output_table = pa.Table.from_pylist(output_rows)
    for path in (args.output_path, args.replacements_path, args.report_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(output_table, args.output_path, compression="zstd")
    args.replacements_path.write_text(
        json.dumps(replacements, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "status": "completed", "backend": "spaCy NER + IndicXlit",
        "policy": "multiword_PERSON_all_PROPN_no_acronyms; output_only_exact_Latin_copy_replacement",
        "target_language": args.target_language, "spacy_model": args.spacy_model,
        "worklist_rows": len(rows), "entity_rows": entity_rows,
        "detected_unique_entities": len(unique_entities), "entity_locks": entity_locks,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
