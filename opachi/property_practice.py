"""Supplement existing writer practice with fictional number and symbol lookups."""
import json
import random
import string
import sys

from .train_writer import fake_word


def practice(seed=71, count=1200):
    rng = random.Random(seed)
    seen = set()
    while len(seen) < count:
        name = fake_word(rng).capitalize()
        if name in seen:
            continue
        seen.add(name)
        number = f"{name} has atomic number {rng.randint(1, 199)}."
        symbol = rng.choice(string.ascii_uppercase) + rng.choice(string.ascii_lowercase)
        label = f"The chemical symbol for {name.lower()} is {symbol}."
        for question, answer in [(f"What atomic number is assigned to {name}?", number),
                                 (f"Which symbol stands for {name}?", label)]:
            facts = [number, label]
            rng.shuffle(facts)
            yield dict(question=question, answer=answer, evidence=facts, weight=0.8,
                       kind="fictional element practice")


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as source:
        for line in source:
            print(line.rstrip())
    for example in practice():
        print(json.dumps(example))
