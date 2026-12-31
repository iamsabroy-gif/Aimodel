"""Questions that invite a confident wrong answer: swapped roles, things that nearly happened, repeated events."""
import json
import os
import unittest

from opachi.model import LearningModel
from opachi.writer import verdict

HERE = os.path.dirname(os.path.abspath(__file__))


def right(case) -> tuple[bool, str]:
    m = LearningModel(seed=0)
    for i, doc in enumerate(case.get("docs", [])):
        m.add_document(doc, f"note{i}.txt")
    for told in case.get("tell", []):
        m.respond(told)
    reply = m.respond(case["q"], learn=False)[0] or ""
    disagrees = reply.startswith("My sources disagree")
    yes = verdict(reply) in ("yes", "probably yes")
    want = case["want"]
    if want in ("yes", "not yes"):
        return yes == (want == "yes"), reply
    if want == "disagree":
        return disagrees, reply
    return bool(reply) and not disagrees and (want == "agree" or want in reply), reply


class TestTraps(unittest.TestCase):
    def test_every_trap(self):
        with open(os.path.join(HERE, "fixtures", "traps.json"), encoding="utf-8") as f:
            cases = json.load(f)
        for case in cases:
            with self.subTest(kind=case["kind"], q=case["q"], docs=case.get("docs") or case.get("tell")):
                ok, reply = right(case)
                self.assertTrue(ok, f"wanted {case['want']!r}, got {reply!r}")


if __name__ == "__main__":
    unittest.main()
