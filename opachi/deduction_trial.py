"""Score deduction on small sets of notes: `python -m opachi.deduction_trial tests/fixtures/deduction.json [--misses]`.

Each case gives some notes, a question and what follows from them: yes, no, words the answer must hold, or
nothing at all (want=null), when a confident answer would be a mistake.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter

from .model import LearningModel

_HEDGE = re.compile(r"^(I can't|It depends|I'm not|I don't|No, not as far|My sources disagree|Your notes disagree)", re.I)


def verdict(reply: str | None, case: dict) -> str:
    """'right', 'wrong' (a confident mistake) or 'none' (said it can't tell, though it could have)."""
    want = case["want"]
    unsure = reply is None or bool(_HEDGE.match(reply))
    if want is None:
        return "right" if unsure or "your notes don't say" in reply else "wrong"
    if unsure:
        return "none"
    low = reply.lower()
    if want in ("yes", "no"):
        said = re.match(r"(?:probably )?(yes|no)\b", low)
        return "none" if not said else "right" if said.group(1) == want else "wrong"
    lead = re.split(r"(?<=[.!?])\s", low)[0]  # what it answers; the sentences after it are the reasons
    return "right" if all(w in low for w in want) and not any(w in lead for w in case.get("not", ())) else "wrong"


def run(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    rows, models = [], {}
    for case in cases:
        if case["notes"] not in models:
            model = LearningModel(seed=0)
            model.add_document(case["notes"], "notes.txt")
            models[case["notes"]] = model
        reply, _ = models[case["notes"]].respond(case["q"], learn=False)
        rows.append({**case, "reply": reply, "verdict": verdict(reply, case)})
    return rows


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    rows = run(argv[0])
    total = Counter(r["verdict"] for r in rows)
    print(f"right {total['right']}/{len(rows)}; wrong {total['wrong']}; no answer {total['none']}")
    if "--misses" in argv:
        for r in rows:
            if r["verdict"] != "right":
                print(f"{r['verdict'].upper():5s} {r['skill']} | {r['q']} -> {(r['reply'] or 'None')[:150]} (want {r['want']})")


if __name__ == "__main__":
    main()
