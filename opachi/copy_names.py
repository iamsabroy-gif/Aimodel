"""Reversible, per-request labels for names. Never infer a label from a target answer."""
from __future__ import annotations

import re

from .text import STOPWORDS

_WORD = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")
_SKIP = STOPWORDS | {"yes", "also", "first", "then", "finally", "next", "probably", "name",
                     "give", "list", "tell", "please", "where", "whom", "during", "after", "before"}


def aliases(question: str, evidence: list[str]) -> dict[str, str]:
    """Map source words to short labels. Prioritize names shared with the question."""
    words = _WORD.findall(" ".join(evidence))
    asked = _WORD.findall(question)
    present = set(words)
    used = {w.casefold() for w in words + asked}
    labels = iter(c for c in "XYZQKJVW" if c.lower() not in used)
    mapping = {}
    for word in asked + words:
        if word in mapping or word not in present or word.casefold() in _SKIP or len(word) < 2:
            continue
        if not (word[0].isupper() or not word.isascii() or (word in asked and len(word) >= 5)):
            continue
        label = next(labels, None)
        if not label:
            break
        mapping[word] = label
    return mapping


def replace_words(text: str, mapping: dict[str, str]) -> str:
    return _WORD.sub(lambda m: mapping.get(m[0], m[0]), text) if mapping else text


def label_inputs(question: str, evidence: list[str]):
    """Use the same slots for training, evaluation and inference."""
    mapping = aliases(question, evidence)
    return replace_words(question, mapping), [replace_words(line, mapping) for line in evidence], mapping
