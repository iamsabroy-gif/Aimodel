"""Create fictional, evidence-backed practice for copying names, numbers and short facts."""
from __future__ import annotations

import json
import random

from .train_writer import fake_word


def examples(count=640, seed=42):
    rng = random.Random(seed)
    patterns = [
        ("Where is {x}?", "{x} is in {y}.", ""),
        ("What is the capital of {y}?", "{x} is the capital of {y}.", ""),
        ("What is a {animal}?", "A {animal} is a {kind}.", ""),
        ("What does a {animal} eat?", "A {animal} eats {food}.", ""),
        ("Who wrote {y}?", "{x} wrote {y}.", ""),
        ("Where was {x} born?", "{x} was born in {y}.", ""),
        ("How many books does {x} have?", "{x} has {n} books.", ""),
        ("When was {x} founded?", "{x} was founded in {year}.", ""),
        ("Is {x} in {y}?", "{x} is in {y}.", "Yes. "),
        ("Is {x} in {y}?", "{x} is not in {y}.", "No. "),
    ]
    used = set()

    def name():
        while True:
            word = fake_word(rng)
            if word not in used:
                used.add(word)
                return word.capitalize()

    def values():
        return dict(x=name(), y=name(), animal=name().lower(), kind=rng.choice(["mammal", "bird", "fish"]),
                    food=rng.choice(["plants", "fish", "berries", "grass"]), n=rng.randrange(2, 90),
                    year=rng.randrange(1600, 2000))

    for i in range(count):
        question, fact, prefix = patterns[i % len(patterns)]
        data = values()
        correct = fact.format(**data)
        evidence = [correct]
        if rng.random() < 0.5:
            evidence.append(fact.format(**values()))
            rng.shuffle(evidence)
        yield {"question": question.format(**data), "answer": prefix + correct, "evidence": evidence,
               "weight": 0.7, "kind": "copy practice"}


if __name__ == "__main__":
    for example in examples():
        print(json.dumps(example))
