"""Compare a lexical evidence selector and a saved writer on supplied facts."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .text import STOPWORDS
from .transformer import TinyTransformer
from .writer import check_draft


def words(text):
    return set(re.findall(r"\w+", text.casefold())) - STOPWORDS


def select(question, evidence):
    """Return a unique highest-overlap sentence, abstaining on ties or no overlap."""
    query = words(question)
    scored = [(len(query & words(line)), line) for line in dict.fromkeys(evidence)]
    best = max((score for score, _ in scored), default=0)
    winners = [line for score, line in scored if score == best]
    return winners[0] if best and len(winners) == 1 else ""


def run(model, external, extra):
    rows = []
    diagnostic = []
    normalize = lambda s: " ".join(re.findall(r"\w+", s.lower()))
    for category, question, evidence, reference in external + extra:
        draft = model.write(question, evidence, max_new=200)
        selected = select(question, evidence)
        rows.append(dict(category=category, question=question, reference=reference,
                         writer=draft, selector=selected, writer_exact=normalize(draft)==normalize(reference),
                         selector_exact=normalize(selected)==normalize(reference)))
        if category == "chemistry":
            entry = dict(question=question, reference_ok=check_draft(reference, evidence, question, reference)[0])
            if len(diagnostic) < 20:
                for label, facts in [('original', evidence), ('reversed', evidence[::-1]), ('single', [reference])]:
                    answer = draft if label == 'original' else model.write(question, facts, max_new=200)
                    entry[label] = [answer, check_draft(answer, facts, question, reference)[0]]
            diagnostic.append(entry)
    totals = {}
    for row in rows:
        count = totals.setdefault(row['category'], Counter())
        for key in ('writer_exact','selector_exact'):
            count[key] += row[key]
        count['questions'] += 1
    return dict(totals=totals, rows=rows, diagnostics=diagnostic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model","external","extra","output"):
        parser.add_argument(name)
    args = parser.parse_args()
    external = json.loads(Path(args.external).read_text())
    assert len(external) == 500, "expected the Phase 6 evaluation"
    external = [(("mixed" if i < 20 else "geography" if i < 300 else "chemistry"), *r)
                for i,r in enumerate(external)]
    report = run(TinyTransformer.load(args.model), external, json.loads(Path(args.extra).read_text()))
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report['totals']))
