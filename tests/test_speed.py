"""Answers must stay fast as the brain grows. A slowdown once went unnoticed because only scores were checked."""
import random
import statistics
import time
import unittest

from opachi import LearningModel
from opachi.quantities import find_names


def _brain(sentences: int) -> LearningModel:
    model = LearningModel(seed=0)
    model.add_document("Mars is the fourth planet from the Sun. Mars has two small moons. "
                       "Marie Curie was a physicist. She was born in Warsaw.", "notes.txt")
    rng = random.Random(0)
    syllables = "ka lo mi ru te sa no vi be du".split()

    def name():
        return "".join(rng.choice(syllables) for _ in range(4)).capitalize()

    part = 0
    while len(model.knowledge) < sentences:
        model.add_document(" ".join(f"{name()} is a town in {name()} with {rng.randint(100, 99999)} people."
                                    for _ in range(500)), f"towns{part}.txt")
        part += 1
    return model


class SpeedTest(unittest.TestCase):
    def test_answers_stay_fast_with_5000_sentences(self):
        model = _brain(5000)
        questions = ["What is Mars?", "How many moons does Mars have?", "Where was Marie Curie born?",
                     "Who was Albert Einstein?", "How old is the Moon?"]
        model.respond(questions[0], learn=False)  # the first answer builds the indexes
        times = []
        for q in questions * 2:
            start = time.perf_counter()
            model.respond(q, learn=False)
            times.append(time.perf_counter() - start)
        # About 0.05 s on a laptop-class CPU; it was 0.6-0.8 s before names were indexed.
        self.assertLess(statistics.median(times), 0.3)

    def test_find_names_same_result_with_many_names(self):
        names = [f"Town{i} Hill" for i in range(3000)] + ["Mount Everest", "the Nile", "Marie Curie"]
        self.assertEqual(find_names("Is Everest taller than anything near the Nile?", names),
                         ["Mount Everest", "the Nile"])
        self.assertEqual(find_names("Where was Marie Curie born?", names), ["Marie Curie"])
        self.assertEqual(find_names("What about Town12 Hill and Town1 Hill?", names), ["Town12 Hill", "Town1 Hill"])


if __name__ == "__main__":
    unittest.main()
