#!/usr/bin/env python3
"""CPU-only regression checks for audit rules; no Indic-NLP installation needed."""

from __future__ import annotations

from audit_indic_translation_quality import audit_document
from glossary_constraints import GlossaryMatcher


def split_sentences(text: str) -> list[str]:
    return [sentence for sentence in text.split("।") if sentence.strip()]


def tokenize(text: str) -> list[str]:
    return text.split()


def main() -> None:
    empty_glossary = GlossaryMatcher([])
    source = "Solve $x^2 = 4$ before running `train.py` today."
    good = "आज `train.py` चलाने से पहले $x^2 = 4$ हल करें।"
    audit = audit_document(source, good, (0x0900, 0x097F), split_sentences, tokenize, 0.60, empty_glossary, "hin_Deva", "strict")
    assert not audit["literal_failures"]
    assert not audit["unrestored_marker"]
    assert not audit["script_anomaly"]
    assert not audit["untranslated_prose"]
    assert not audit["unexpected_foreign_script_letters"]
    assert not audit["untranslated_english_runs"]
    assert not audit["structure_failures"]
    assert not audit["terminal_punctuation_anomaly"]

    lost_literal = audit_document(source, "आज समीकरण हल करें।", (0x0900, 0x097F), split_sentences, tokenize, 0.60, empty_glossary, "hin_Deva", "strict")
    assert len(lost_literal["literal_failures"]) == 2
    raw_english = "This English source has enough ordinary words to be unsafe for a training corpus."
    untranslated = audit_document(raw_english, raw_english, (0x0900, 0x097F), split_sentences, tokenize, 0.60, empty_glossary, "hin_Deva", "strict")
    assert untranslated["untranslated_prose"]
    assert untranslated["script_anomaly"]
    foreign_script = audit_document(
        "Educational norms matter.", "கல்வி تعلیمی நெறிமுறைகள் முக்கியம்.",
        (0x0B80, 0x0BFF), split_sentences, tokenize, 0.60, empty_glossary, "tam_Taml", "strict"
    )
    assert foreign_script["unexpected_foreign_script_letters"]
    assert foreign_script["script_anomaly"] is False
    copied_heading = audit_document(
        "Metaethics Revisited examines moral claims.",
        "மெட்டாஎதிக்ஸ் Metaethics Revisited examines moral claims.",
        (0x0B80, 0x0BFF), split_sentences, tokenize, 0.60, empty_glossary, "tam_Taml", "strict"
    )
    assert copied_heading["untranslated_english_runs"]
    broken_structure = audit_document(
        "Introduction -----\nBody text.", "அறிமுகம் ---...--,--\nஉரை.",
        (0x0B80, 0x0BFF), split_sentences, tokenize, 0.60, empty_glossary, "tam_Taml", "strict"
    )
    assert broken_structure["structure_failures"]
    punctuation = audit_document("This source sentence ends properly.", "यह वाक्य समाप्त होता है", (0x0900, 0x097F), split_sentences, tokenize, 0.60, empty_glossary, "hin_Deva", "strict")
    assert punctuation["terminal_punctuation_anomaly"]
    print("Indic quality-audit checks passed")


if __name__ == "__main__":
    main()
