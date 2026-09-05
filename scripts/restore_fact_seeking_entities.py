#!/usr/bin/env python3
"""Apply safe, output-side IndicXlit normalization to keyed CT2 output.

Only an exact, single Latin-script copy of a high-confidence source entity is
replaced. A model translation/transliteration that does not contain that
source string is left untouched; there is no source fallback, positional join,
or speculative string matching.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--replacements-path", type=Path, required=True)
    parser.add_argument("--report-path", type=Path, required=True)
    args = parser.parse_args()
    replacements = json.loads(args.replacements_path.read_text(encoding="utf-8"))
    if not isinstance(replacements, dict):
        raise ValueError("Entity replacement map must be keyed by record ID")
    if any(
        not isinstance(record_id, str)
        or not isinstance(actions, list)
        or any(
            not isinstance(action, dict)
            or not isinstance(action.get("source"), str)
            or not action["source"].strip()
            or not isinstance(action.get("target"), str)
            or not action["target"].strip()
            for action in actions
        )
        for record_id, actions in replacements.items()
    ):
        raise ValueError("Invalid entity replacement map")

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = entity_rows = applied = unmodified = ambiguous = 0
    applied_by_label: Counter[str] = Counter()
    with gzip.open(args.input_path, "rt", encoding="utf-8") as source, gzip.open(
        args.output_path, "wt", encoding="utf-8"
    ) as target:
        for line in source:
            row = json.loads(line)
            rows += 1
            record_id = str(row.get("record_id", ""))
            actions = replacements.get(record_id, [])
            if actions:
                entity_rows += 1
            translation = row.get("translation")
            if actions and isinstance(translation, str) and translation:
                applied_this_row = 0
                for action in actions:
                    original = str(action["source"])
                    count = translation.count(original)
                    if count == 1:
                        translation = translation.replace(original, str(action["target"]), 1)
                        applied += 1
                        applied_this_row += 1
                        applied_by_label[str(action.get("label", "unknown"))] += 1
                    elif count == 0:
                        # CT2 translated or independently transliterated it.
                        # Never guess an alignment or overwrite model output.
                        unmodified += 1
                    else:
                        # A duplicated source name is a model artifact. Do not
                        # replace either occurrence without an unambiguous map.
                        ambiguous += 1
                row["translation"] = translation
                if applied_this_row:
                    row["entity_replacements"] = applied_this_row
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "status": "completed",
        "policy": "output_only_exact_single_Latin_copy",
        "rows": rows,
        "entity_rows": entity_rows,
        "applied_entities": applied,
        "unmodified_entities": unmodified,
        "ambiguous_entities": ambiguous,
        "applied_by_label": dict(applied_by_label),
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
