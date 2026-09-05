"""Source-aware, exact-target glossary constraints for sequence generation.

The matcher does not edit the source or target text. It compiles the complete
IndoWordNet vocabulary into a character trie once, so a document is not scanned
once per glossary term.
"""

from __future__ import annotations

from typing import Any


def _is_word_character(character: str) -> bool:
    return character.isascii() and (character.isalnum() or character == "_")


class GlossaryMatcher:
    """Case-insensitive left-to-right, longest-match glossary lookup."""

    def __init__(self, glossary: list[dict[str, str]]) -> None:
        self.root: dict[str, Any] = {}
        for term in glossary:
            node = self.root
            for character in term["source"].casefold():
                node = node.setdefault(character, {})
            node.setdefault("\0", term)

    def find(self, text: str, max_terms: int | None = None) -> list[dict[str, str]]:
        return [term for _, _, term in self.find_spans(text, max_terms)]

    def find_spans(
        self, text: str, max_terms: int | None = None
    ) -> list[tuple[int, int, dict[str, str]]]:
        """Return non-overlapping leftmost-longest source intervals and their terms."""
        if max_terms is not None and max_terms <= 0:
            return []
        folded = text.casefold()
        selected: list[tuple[int, int, dict[str, str]]] = []
        position = 0
        while position < len(folded):
            if position and _is_word_character(folded[position - 1]):
                position += 1
                continue
            node = self.root
            cursor = position
            longest: tuple[int, dict[str, str]] | None = None
            while cursor < len(folded) and folded[cursor] in node:
                node = node[folded[cursor]]
                cursor += 1
                term = node.get("\0")
                if term is not None and (cursor == len(folded) or not _is_word_character(folded[cursor])):
                    longest = (cursor, term)
            if longest is None:
                position += 1
                continue
            end, term = longest
            selected.append((position, end, term))
            position = end
            if max_terms is not None and len(selected) >= max_terms:
                break
        return selected


def find_glossary_matches(
    text: str, glossary: list[dict[str, str]], max_terms: int
) -> list[dict[str, str]]:
    """Compatibility helper for callers that do not retain a compiled matcher."""
    return GlossaryMatcher(glossary).find(text, max_terms)
