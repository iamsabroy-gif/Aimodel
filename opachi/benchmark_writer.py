"""Compare saved writers on the same question split using only NumPy.

Use the same data folder and seed as training. Questions are held out, but
facts may occur in the corpus. Passing the draft check is not proof of truth.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
from collections import Counter

import numpy as np

from .copy_names import label_inputs, replace_words
from .train_writer import load_data, name_stats, split_examples, swap_names
from .transformer import TinyTransformer
from .writer import check_draft


def answer_loss(net, rows):
    """Mean negative log likelihood per reference answer token, including END."""
    total, count = 0.0, 0
    for q, evidence, answer in rows:
        if getattr(net, "cfg", {}).get("copy_names"):
            q, evidence, mapping = label_inputs(q, evidence)
            answer = replace_words(answer, mapping)
        ids, start = net.tokenizer.example(q, evidence, answer, net.block)
        logits = net.forward(ids[:-1])[start - 1:].astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        targets = ids[start:]
        total += (np.log(np.exp(logits).sum(axis=1)) - logits[np.arange(len(targets)), targets]).sum()
        count += len(targets)
    return float(total / count)


def score(net, rows, details=False):
    drafts = []
    passed = exact = accepted_exact = 0
    failures = Counter()
    elapsed = []
    for q, evidence, reference in rows:
        start = time.perf_counter()
        draft = net.write(q, evidence, max_new=200)
        ok, problems = check_draft(draft, evidence, q, reference=reference)
        elapsed.append(1000 * (time.perf_counter() - start))
        same = re.sub(r"\W+", " ", draft.lower()).strip() == re.sub(r"\W+", " ", reference.lower()).strip()
        if details:
            drafts.append({"question": q, "draft": draft, "reference": reference, "accepted": ok,
                           "problems": problems})
        passed += ok
        exact += same
        accepted_exact += ok and same
        for problem in problems:
            failures[problem.partition(":")[0]] += 1
    return {"questions": len(rows), "accepted": passed, "exact": exact,
            "accepted_exact": accepted_exact, "median_ms": round(statistics.median(elapsed), 2),
            "rejections": dict(failures), **({"drafts": drafts} if details else {})}


def external_rows(path, examples):
    """Reject reused prompts before scoring an independent set."""
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    if not rows:
        raise ValueError("empty external benchmark")

    def key(text):
        return " ".join(re.findall(r"\w+", text.casefold()))

    seen = {key(e["question"]) for e in examples}
    for question, evidence, answer in rows:
        if not question.strip() or not isinstance(evidence, list) or not evidence or not answer.strip():
            raise ValueError("each external example needs a question, evidence and a reference")
        if key(question) in seen:
            raise ValueError(f"repeated external or training question: {question}")
        seen.add(key(question))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--external", help="JSON rows of [question, evidence, reference]")
    parser.add_argument("--augment", help="also check external questions against this training JSONL")
    parser.add_argument("--details", action="store_true", help="include questions, references and drafts in the report")
    parser.add_argument("writers", nargs="+")
    args = parser.parse_args(argv)
    examples, corpus = load_data(args.data)
    train, held = split_examples(examples, args.seed)
    if not held:
        parser.error("need at least ten distinct questions")
    common, rare = name_stats(corpus + [e["answer"] for e in train])
    original = [(e["question"], e["evidence"], e["answer"]) for e in held]
    rng = random.Random(7)
    swapped = [swap_names(*row, rng, common, rare, real=0.3) for row in original]
    # Do not credit unchanged examples as successful transfers to new names.
    changed = [b for a, b in zip(original, swapped) if a != b]
    if args.augment:
        with open(args.augment, encoding="utf-8") as f:
            examples.extend(json.loads(line) for line in f if line.strip())
    external = external_rows(args.external, examples) if args.external else None
    output = {}
    for path in args.writers:
        net = TinyTransformer.load(path)
        output[path] = {"name": net.name, "parameters": net.n_params,
                        "answer_loss": round(answer_loss(net, original), 4),
                        "copy_names": bool(net.cfg.get("copy_names")),
                        "original": score(net, original, args.details),
                        "renamed": score(net, changed, args.details) if changed else None}
        if external:
            output[path]["external"] = score(net, external, args.details)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
