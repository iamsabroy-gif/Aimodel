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


def run(cases, checkpoint):
    writer = TinyTransformer.load(checkpoint)
    rows = []
    for case in cases:
        outputs = {}
        for mode in ("default", "phase6", "property"):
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
    for arg in ("fixture","checkpoint","output"):
        parser.add_argument(arg)
    args = parser.parse_args()
    Path(args.output).write_text(json.dumps(run(json.loads(Path(args.fixture).read_text()),args.checkpoint),indent=2))
