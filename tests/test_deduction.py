"""Working things out from several notes: family, order, amounts, rules, time, and where things are."""

import datetime
import os
import unittest

from opachi import LearningModel
from opachi.deduce import Deduction
from opachi.deduction_trial import run

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def told(*lines):
    m = LearningModel(seed=0)
    for line in lines:
        m.respond(line)
    return m


def ask(m, question):
    return m.respond(question, learn=False)[0]


def deduce(*lines, today=datetime.date(2027, 1, 1)):
    return Deduction([{"text": t, "source": "notes"} for t in lines], today)


class TestTrial(unittest.TestCase):
    def score(self, name):
        return run(os.path.join(HERE, name))

    def test_build_sets(self):
        for name, floor in (("deduction.json", 102), ("deduction2.json", 66)):
            rows = [r["verdict"] for r in self.score(name)]
            self.assertEqual(rows.count("wrong"), 0, name)
            self.assertGreaterEqual(rows.count("right"), floor, name)

    def test_unseen_set(self):
        rows = [r["verdict"] for r in self.score("deduction_holdout.json")]
        self.assertEqual(rows.count("wrong"), 0)
        self.assertGreaterEqual(rows.count("right"), 80)


class TestInChat(unittest.TestCase):
    def test_rules_said_in_chat_are_kept_and_used(self):
        m = told("If it rains, the match is cancelled.", "Every dog barks.", "My dog is called Rex.", "Rex is a dog.")
        self.assertNotRegex(ask(m, "Is the match cancelled?") or "", r"^Yes")
        m.respond("It is raining.")
        self.assertRegex(ask(m, "Is the match cancelled?"), r"^Yes\. It is raining\.")
        self.assertRegex(ask(m, "Why is the match cancelled?"), r"^Because it is raining")
        self.assertRegex(ask(m, "Does my dog bark?"), r"^Yes\.")

    def test_forgetting_a_fact_undoes_what_followed_from_it(self):
        m = told("Anna is taller than Ben.", "Ben is taller than Cara.")
        self.assertRegex(ask(m, "Is Anna taller than Cara?"), r"^Yes\.")
        m.respond("Forget that Ben is taller than Cara")
        self.assertNotRegex(ask(m, "Is Anna taller than Cara?") or "", r"^Yes")

    def test_a_changed_amount_changes_the_total(self):
        m = told("The rent is 18,000 rupees a month.", "The water bill is 500 rupees a month.")
        self.assertIn("18,500", ask(m, "How much are the rent and the water bill together?"))
        m.respond("The water bill is 700 rupees a month.")
        self.assertIn("18,700", ask(m, "How much are the rent and the water bill together?"))

    def test_small_talk_is_not_kept(self):
        m = LearningModel(seed=0)
        for text in ("If you want, tell me a joke", "If you are free, help me", "No thanks, I am good", "Members only", "What if it rains?"):
            self.assertFalse(m._deduction().useful(text), text)

    def test_order_request_needs_no_question_mark(self):
        m = told("Anna is taller than Ben.", "Ben is taller than Cara.")
        self.assertRegex(ask(m, "Put them in order from tallest to shortest"), r"^Anna, Ben, Cara\.")


class TestCaution(unittest.TestCase):
    def test_beliefs_maybes_and_reports_prove_nothing(self):
        m = told()
        m.add_document("Some people believe that Tom is rich. All rich people are happy. Lena said that Ben is a thief. All thieves are dishonest. "
                       "Maybe Sam is a doctor. All doctors are kind. Kim used to be taller than Jo. Ada is a friend of Bea. Bea is a friend of Cal. "
                       "Most birds can fly. Some cars are electric. My car is blue.", "notes")
        for q in ("Is Tom happy?", "Is Ben dishonest?", "Is Sam kind?", "Is Kim taller than Jo?", "Is Ada a friend of Cal?", "Can all birds fly?", "Is my car electric?"):
            self.assertNotRegex(ask(m, q) or "", r"^(?:Probably )?[Yy]es", q)

    def test_notes_that_disagree(self):
        reply, confidence, _ = deduce("Tea is better than coffee.", "Coffee is better than tea.").answer("Is tea better than coffee?")
        self.assertTrue(reply.startswith("Your notes disagree"))
        self.assertEqual(confidence, 0.0)

    def test_someone_elses_mother_is_not_an_answer(self):
        m = told("My mother is Kavita.", "My best friend is Joy.")
        self.assertIsNone(ask(m, "Who is Joy's mother?"))

    def test_one_way_rules(self):
        d = deduce("If it rains, the match is cancelled.", "The match is cancelled.")
        self.assertIsNone(d.answer("Is it raining?"))


class TestAmountsAndDates(unittest.TestCase):
    def test_periods_are_put_together_by_the_month(self):
        d = deduce("The rent is 22,000 rupees per month.", "The gym costs Rs 18,000 per year.")
        self.assertIn("23,500 rupees a month", d.answer("How much are the rent and the gym?")[0])

    def test_currencies_are_not_mixed(self):
        d = deduce("The laptop costs $900.", "The printer costs 12,000 rupees.")
        self.assertIn("I can't add", d.answer("How much are the laptop and the printer together?")[0])
        self.assertIsNone(d.answer("Which is more expensive, the laptop or the printer?"))

    def test_a_missing_amount_is_named(self):
        d = deduce("The rent is 22,000 rupees per month.")
        self.assertIn("gas bill", d.answer("How much are the rent and the gas bill together?")[0])

    def test_days_until(self):
        d = deduce("The car service is due on 20 February 2027.")
        self.assertTrue(d.answer("How many days until the car service?")[0].startswith("50 days"))

    def test_long_chains_stay_fast(self):
        d = deduce(*[f"P{i} is taller than P{i + 1}." for i in range(800)])
        self.assertTrue(d.answer("Who is the tallest?")[0].startswith("P0 "))


class TestAdvice(unittest.TestCase):
    def test_may_i_and_how_long(self):
        rows = [r["verdict"] for r in run(os.path.join(HERE, "advice.json"))]
        self.assertEqual(rows.count("wrong"), 0)
        self.assertGreaterEqual(rows.count("right"), 57)

    def test_a_narrower_note_gives_it_depends(self):
        m = told()
        m.add_document("Honey should not be given to babies under one year. I must not eat peanuts.", "notes")
        self.assertTrue(ask(m, "Can I give honey to a baby?").startswith("It depends."))
        self.assertNotRegex(ask(m, "Can I eat almonds?") or "", "^No")

    def test_a_length_is_not_a_time(self):
        m = told()
        m.add_document("The Nile is a young river, having followed its present course for about 15,000 years. The exam lasts 90 minutes.", "notes")
        self.assertNotIn("15,000", ask(m, "How long is the Nile?") or "")
        self.assertIn("90 minutes", ask(m, "How long is the exam?"))

    def test_is_it_safe_is_not_about_the_last_topic(self):
        m = told()
        m.add_document("Bleach must not be mixed with ammonia. Wool should be washed in cold water.", "notes")
        m.respond("Should I wash wool in cold water?")
        self.assertTrue(m.respond("Is it safe to mix ammonia with bleach?")[0].startswith("No."))


class TestLead(unittest.TestCase):
    def test_the_name_asked_about_comes_first(self):
        m = told()
        m.add_document("The capital of Belgium is Brussels. The capital of France is Paris. Shah Jahan built the Taj Mahal. My landlord is Mr Shah.", "notes")
        self.assertTrue(ask(m, "What is the capital of France?").startswith("The capital of France is Paris"))


class TestKinds(unittest.TestCase):
    """"Is India a fruit?" once got sentences about a war and about sugar."""

    def setUp(self):
        self.m = LearningModel(seed=0)
        self.m.add_document(
            "India is a country. India is in Asia. Asia is the largest continent in the world. Goa is a state in India. The Federated States of Micronesia is a country. "
            "South Africa is a country. Asia is larger than Africa. The capital of France is Paris. The Sun is a star. Gold is a chemical element. Singapore is a country. "
            "India and Pakistan went to war over the area. Fructose is the sugar that is in fruits. The war was one of the deadliest wars in history. "
            "My dog is called Rex. Rex is a dog. Ravi is my brother. Mercury is a chemical element. Apple is a company.", "notes")

    def test_one_kind_rules_out_another(self):
        for q, want in (("Is India a fruit?", "No. India is a country, not a fruit."), ("is india a fruit", "No. India is a country, not a fruit."),
                        ("Is Goa a country?", "No. Goa is a state, not a country."), ("Is Paris an animal?", "No. Paris is a city, not an animal."),
                        ("Is the Sun a planet?", "No. The Sun is a star, not a planet."), ("Is Rex a country?", "No. Rex is a dog, not a country."),
                        ("Is Ravi a fruit?", "No. Ravi is a person, not a fruit."), ("Is India a fruit or a country?", "India is a country, not a fruit.")):
            self.assertEqual(ask(self.m, q), want)

    def test_no_false_yes_through_a_name_or_a_place(self):
        for q in ("Is India a continent?", "Is Africa a country?", "Is Asia a country?", "Is Goa a country?"):
            self.assertNotRegex(ask(self.m, q) or "", "^(Yes|Probably yes)", q)

    def test_what_may_go_together_is_left_open(self):
        for q in ("Is Singapore a city?", "Is Mercury a planet?", "Is Apple a fruit?", "Is Ravi a doctor?"):
            self.assertNotRegex(ask(self.m, q) or "", r"^(Yes|Probably yes|No\.)", q)

    def test_says_only_what_is_about_the_thing_asked(self):
        self.assertNotRegex(ask(self.m, "Is India a democracy?") or "", "(?i)fructose|deadliest")


if __name__ == "__main__":
    unittest.main()
