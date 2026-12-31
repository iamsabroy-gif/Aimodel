"""Run paired offline chats on a frozen fixture and save answers and provenance."""
import argparse
import json
import re
from pathlib import Path

from .model import LearningModel
from .transformer import TinyTransformer


def measured_answer(question, sentences):
    patterns = [
        (r"(?:how tall is|what is the height of) (.+)", r" is (\d+(?:\.\d+)? (?:metres|meters|feet)) tall"),
        (r"how much does (.+) weigh", r" weighs (\d+(?:\.\d+)? (?:kilograms|grams|pounds))"),
    ]
    for query, predicate in patterns:
        subject = re.fullmatch(query, question.rstrip("?").strip(), re.I)
        if subject:
            matches = {}
            for sentence in sentences:
                m = re.fullmatch(re.escape(subject[1]) + predicate + r"\.", sentence, re.I)
                if m:
                    matches[m[1].lower()] = sentence
            return next(iter(matches.values())) if len(matches) == 1 else ""
    return None


DISAGREE = "My sources disagree"


def correct(case, reply):
    """Right if it gives the expected words, or, when nothing should be given, declines or says its sources disagree."""
    if case["expected"] is None:
        return reply is None or reply.startswith(DISAGREE)
    return bool(reply) and not reply.startswith(DISAGREE) and case["expected"].lower() in reply.lower()


def score(rows):
    """{mode: {category: [right, of]}} plus each mode's total."""
    out = {}
    for row in rows:
        for mode, output in row["outputs"].items():
            tally = out.setdefault(mode, {"total": [0, 0]})
            for key in (row["case"]["category"], "total"):
                cell = tally.setdefault(key, [0, 0])
                cell[0] += correct(row["case"], output["reply"])
                cell[1] += 1
    return out


def run(cases, checkpoint=None, modes=None):
    """Each case in a fresh brain. Without a checkpoint the 'phase6' (writer) mode is skipped."""
    writer = TinyTransformer.load(checkpoint) if checkpoint else None
    modes = modes or (("default", "phase6", "property") if writer else ("default", "property"))
    rows = []
    for case in cases:
        outputs = {}
        for mode in modes:
            model = LearningModel(seed=0)
            if mode == "phase6":
                model.writer = writer
            for i, doc in enumerate(case["documents"]):
                model.add_document(doc, f"note_{i}.txt")
            if case["setup"]:
                model.respond(case["setup"])
            reply, _ = model.respond(case["question"])
            trace = model.last_trace
            route = "default"
            for step in trace:
                if step["kind"] == "writer":
                    route = "fallback" if "rejected" in step["text"] else "writer"
            if mode == "property":
                chosen = measured_answer(model.last_query, [e.get("original",e["text"]) for e in model.knowledge])
                if chosen is not None:
                    reply, route = chosen or None, "property"
            outputs[mode] = dict(reply=reply, route=route, resolved=model.last_query,
                                 trace=[{k: step[k] for k in ("kind","text","sentence","source") if k in step} for step in trace])
        rows.append(dict(case=case, outputs=outputs))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture")
    parser.add_argument("checkpoint", nargs="?", help="a writer .npz; leave out to test without a writer")
    parser.add_argument("output", nargs="?", help="where to save every answer as JSON")
    args = parser.parse_args()
    rows = run(json.loads(Path(args.fixture).read_text()), args.checkpoint)
    if args.output:
        Path(args.output).write_text(json.dumps(rows, indent=2))
    print(json.dumps(score(rows), indent=2))
