"""Comparisons one sentence settles, amounts, sources that disagree, and numbers you correct."""
import json
import os
import unittest

from opachi.chat_release_trial import correct, run, score
from opachi.model import LearningModel
from opachi.writer import verdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def model(*docs):
    m = LearningModel(seed=0)
    for i, text in enumerate(docs):
        m.add_document(text, f"note{i}.txt")
    return m


def ask(m, q):
    return m.respond(q, learn=False)[0]


class TestStatedComparisons(unittest.TestCase):
    def setUp(self):
        self.m = model("Jupiter is a planet. Jupiter is much bigger than Earth. "
                       "The blue whale is heavier than any dinosaur. "
                       "A cheetah is faster than a lion because of its light body. Earth is smaller than Neptune. "
                       "Rex is not older than Tom. Ann is taller than Bob. Bob is taller than Ann.")

    def test_yes_and_no_from_one_sentence(self):
        self.assertTrue(ask(self.m, "Is Jupiter bigger than Earth?").startswith("Yes."))
        self.assertTrue(ask(self.m, "Is Earth bigger than Jupiter?").startswith("No."))
        self.assertTrue(ask(self.m, "Is Jupiter smaller than Earth?").startswith("No."))
        self.assertTrue(ask(self.m, "Is a cheetah faster than a lion?").startswith("Yes."))
        self.assertTrue(ask(self.m, "Is the blue whale heavier than a dinosaur?").startswith("Yes."))
        self.assertTrue(ask(self.m, "Is Neptune bigger than Earth?").startswith("Yes."))

    def test_unknown_negated_or_contradicted_is_left_open(self):
        for q in ("Is Jupiter bigger than Mars?", "Is Tom older than Rex?"):
            self.assertIsNone(ask(self.m, q), q)
        self.assertEqual(ask(self.m, "Is Rex older than Tom?"), "No. Rex is not older than Tom.")  # said outright
        self.assertNotRegex(ask(self.m, "Is Ann taller than Bob?") or "", "^(Yes|No)")


class TestAmounts(unittest.TestCase):
    def test_a_percentage_the_amount_finder_misses_is_still_searched(self):
        m = model("Around 71% of the Earth's surface is covered by oceans. Bread is about 40 percent water.")
        reply = ask(m, "What percentage of the Earth is covered by water?")
        self.assertIn("71%", reply)
        self.assertNotIn("is a covered", reply)


class TestDisagreements(unittest.TestCase):
    def test_both_numbers_are_shown(self):
        for docs, q in [(("Alderwick Beacon is 34 metres tall.", "Alderwick Beacon is 67 metres tall."),
                         "How tall is Alderwick Beacon?"),
                        (("Alderwick Beacon opened in 1912.", "Alderwick Beacon opened in 1937."),
                         "When did Alderwick Beacon open?")]:
            m = model(*docs)
            reply, confidence = m.respond(q, learn=False)
            self.assertTrue(reply.startswith("My sources disagree"), reply)
            for number in ("34", "67") if "tall" in q else ("1912", "1937"):
                self.assertIn(number, reply)
            self.assertEqual(confidence, 0.0)

    def test_different_subjects_do_not_disagree(self):
        m = model("Alderwick Beacon opened in 1912.", "Alderwick Pier opened in 1937.")
        self.assertEqual(ask(m, "When did Alderwick Beacon open?"), "Alderwick Beacon opened in 1912.")

    def test_a_new_number_you_tell_me_replaces_the_old_one(self):
        m = LearningModel(seed=0)
        m.respond("Rex is 5 years old")
        self.assertIn("Updated", m.respond("Rex is 6 years old")[0])
        self.assertEqual(ask(m, "How old is Rex?"), "Rex is 6 years old.")
        m.respond("Tom has 3 toys")
        m.respond("Rex has 2 toys")
        self.assertIn("3", ask(m, "How many toys does Tom have?"))


class TestYesNoFromText(unittest.TestCase):
    def setUp(self):
        self.m = model("Marie Curie was a physicist. She was born in Warsaw in 1867. "
                       "Marie Curie was the first woman to win a Nobel Prize. Marie Curie died in 1934. "
                       "The waggle dance was explained by Karl von Frisch, who won a Nobel Prize in 1973.")

    def test_a_sentence_that_says_so(self):
        for q in ("Did Marie Curie win a Nobel Prize?", "Did Marie Curie die in 1934?"):
            self.assertIn(verdict(ask(self.m, q)), ("yes", "probably yes"), q)

    def test_nothing_said_or_a_negated_question_is_not_a_yes(self):
        for q in ("Did Marie Curie die in 1950?", "Did Marie Curie not win a Nobel Prize?"):
            self.assertNotIn(verdict(ask(self.m, q) or ""), ("yes", "probably yes"), q)

    def test_she_is_spelled_out_when_the_question_names_only_a_thing(self):
        self.m.respond("Who was Marie Curie?", learn=False)
        reply = ask(self.m, "Did she win a Nobel Prize?")
        self.assertIn("Marie Curie", reply)
        self.assertNotIn("Frisch", reply)


class TestReading(unittest.TestCase):
    def test_percent_signs_are_kept_in_facts(self):
        from opachi import reasoning as rsn
        fact = rsn.extract_fact("Around 71% of the Earth's surface is covered by oceans.")
        self.assertIn("71%", fact["subj"])

    def test_its_that_belongs_to_the_question_is_left_alone(self):
        m = model("Mars is the fourth planet from the Sun.", "Melanin is the pigment that gives skin its color.")
        m.respond("What is Mars?", learn=False)
        self.assertEqual(m.follow_up("What gives skin its color?")[0], "What gives skin its color?")
        self.assertIn("Mars", m.follow_up("How long is its day?")[0])


class TestChatReleaseTrial(unittest.TestCase):
    def test_every_case_without_a_writer(self):
        with open(os.path.join(ROOT, "tests", "fixtures", "chat_release.json"), encoding="utf-8") as f:
            cases = json.load(f)
        rows = run(cases, modes=("default",))
        wrong = [(r["case"]["question"], r["outputs"]["default"]["reply"]) for r in rows
                 if not correct(r["case"], r["outputs"]["default"]["reply"])]
        self.assertEqual(wrong, [])
        self.assertEqual(score(rows)["default"]["total"], [len(cases), len(cases)])


if __name__ == "__main__":
    unittest.main()
