import os
import unittest

from opachi import devset, web
from opachi.evaluation import judge
from opachi.model import LearningModel
from opachi.text import past_forms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CURIE = ("Marie Curie was a Polish-born physicist and chemist. She was born in Warsaw in 1867. "
         "In 1895 she married the physicist Pierre Curie. Marie Curie died on 4 July 1934 in France. "
         "Her daughter also won a Nobel Prize.")
MARS = ("Mars is the fourth planet from the Sun. Mars has a diameter of about 6,779 kilometres, a little more than "
        "half the diameter of Earth. A day on Mars lasts 24 hours and 37 minutes. Mars has two small moons.")
VENUS = ("Venus is the second planet from the Sun. Venus has a diameter of about 12,104 kilometres, almost as "
         "large as Earth. A day on Venus lasts 243 Earth days. Venus has no moons.")
BEES = ("A honeybee is a flying insect that lives in large colonies and makes honey. Worker bees collect nectar "
        "and pollen from flowers. To make honey, worker bees store nectar in wax cells and fan it with their wings. "
        "The queen is the only bee that lays eggs. The waggle dance was described by Karl von Frisch in 1927. "
        "When a worker bee finds flowers, she tells the other bees where they are with a waggle dance. "
        "Honeybees are threatened by the varroa mite.")


def model(*docs):
    m = LearningModel(seed=0)
    for text, name in docs:
        m.add_document(text, name)
    return m


class TestFollowUps(unittest.TestCase):
    def setUp(self):
        self.m = model((CURIE, "Marie_Curie.txt"), (MARS, "Mars.txt"), (VENUS, "Venus.txt"))

    def ask(self, q):
        return self.m.respond(q, learn=False)[0] or ""

    def test_she_means_the_person_just_talked_about(self):
        self.ask("Who was Marie Curie?")
        self.assertIn("Warsaw", self.ask("Where was she born?"))
        self.assertIn("1934", self.ask("When did she die?"))  # "die" finds "died", not "born"
        self.assertIn("Pierre", self.ask("Who did she marry?"))
        self.assertEqual(self.m.last_trace[0]["kind"], "context")
        self.assertIn("Marie Curie", self.m.last_trace[0]["text"])

    def test_short_follow_up_switches_from_place_to_time(self):
        self.ask("Where was Marie Curie born?")
        self.assertIn("1867", self.ask("And when?"))
        self.assertIn("Warsaw", self.ask("And where?"))

    def test_it_means_the_thing_and_what_about_asks_again(self):
        self.ask("What is Mars?")
        self.assertIn("37 minutes", self.ask("How long is its day?"))
        self.assertIn("two", self.ask("How many moons does it have?"))
        self.assertIn("no moons", self.ask("What about Venus?"))

    def test_the_wrong_pronoun_or_a_new_name_is_left_alone(self):
        self.ask("Who was Marie Curie?")
        self.assertEqual(self.m.follow_up("Where was he born?"), ("Where was he born?", None))  # she, not he
        self.assertEqual(self.m.follow_up("Where is Mars?"), ("Where is Mars?", None))

    def test_her_before_a_noun_is_possessive(self):
        self.ask("Who was Marie Curie?")
        self.assertEqual(self.m.follow_up("What did her daughter win?")[0], "What did Marie Curie's daughter win?")
        self.assertEqual(self.m.follow_up("Who met her in Paris?")[0], "Who met Marie Curie in Paris?")

    def test_a_person_is_she_in_a_joined_answer(self):
        self.assertNotIn(" It ", self.m.respond("Tell me about Marie Curie", learn=False)[0])


class TestPeopleAcrossTopics(unittest.TestCase):
    def setUp(self):
        self.m = model((CURIE, "Marie_Curie.txt"), (MARS, "Mars.txt"), (BEES, "Honeybee.txt"))

    def ask(self, q):
        return self.m.respond(q)[0] or ""

    def test_she_means_the_sister_you_just_told_me_about(self):
        self.ask("My sister Priya lives in Delhi")
        self.assertIn("Delhi", self.ask("Where does she live?"))

    def test_he_means_the_last_man_even_after_a_question_about_a_woman(self):
        self.ask("My brother Arjun works in Pune")
        self.ask("Who was Marie Curie?")
        reply = self.ask("Where does he work?")
        self.assertIn("Pune", reply)
        self.assertNotIn("radioactive", reply)
        self.assertIn("1934", self.ask("When did she die?"))

    def test_who_was_asks_about_a_person(self):
        self.ask("Who was Karl von Frisch?")
        self.assertIn("Karl von Frisch", self.ask("What did he do?"))

    def test_it_in_what_time_is_it_means_nothing(self):
        self.ask("What is Mars?")
        reply = self.ask("What time is it?")
        self.assertNotIn("Mars", reply)
        self.assertIn("clock", reply)


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.m = model((MARS, "Mars.txt"), (VENUS, "Venus.txt"))

    def test_side_by_side_from_what_it_read(self):
        reply = self.m.respond("Compare Mars and Venus.", learn=False)[0]
        self.assertIn("fourth planet", reply)
        self.assertIn("second planet", reply)
        self.assertIn("6,779", reply)
        self.assertIn("12,104", reply)
        for wording in ("What is the difference between Mars and Venus?", "How is Mars different from Venus?",
                        "Mars vs Venus"):
            self.assertIn("12,104", self.m.respond(wording, learn=False)[0], wording)

    def test_numbers_with_a_comment_after_them_still_count(self):
        self.assertTrue(self.m.respond("Which is bigger, Mars or Venus?", learn=False)[0].startswith("Venus"))
        self.assertTrue(self.m.respond("Is Mars bigger than Venus?", learn=False)[0].startswith("No"))

    def test_something_it_never_read_about_is_declined(self):
        self.assertIsNone(self.m.respond("Compare Mars and Saturn.", learn=False)[0])

    def test_a_request_is_not_noted_as_a_fact(self):
        reply = self.m.respond("Compare Jupiter and Saturn.")[0]
        self.assertIsNone(reply)
        self.assertFalse(any("Jupiter" in f["text"] for f in self.m.facts))


class TestRateComparisons(unittest.TestCase):
    def test_direction_and_evidence(self):
        m = model(("The north pipe carries an average of about 1,200 litres of water per minute. "
                   "The south pipe carries an average of about 850 litres of water per minute.", "pipes.txt"))
        reply, _ = m.respond("Does the north pipe carry more water than the south pipe?", learn=False)
        self.assertTrue(reply.startswith("Yes."))
        self.assertIn("1,200", reply)
        self.assertIn("850", reply)
        self.assertTrue(m.respond("Does the north pipe carry less water than the south pipe?",
                                  learn=False)[0].startswith("No."))

    def test_ambiguous_rates_do_not_imply_no(self):
        for extra in ("", "Beta pumps 12 litres of oil per hour.", "Beta pumps 12 gallons of oil per day.",
                      "Beta uses 12 litres of oil per day.", "Beta pumps 10 litres of oil per day.",
                      "Beta pumps 12 litres of oil per day. Beta pumps 8 litres of oil per day."):
            with self.subTest(extra=extra):
                m = model(("Alpha pumps 10 litres of oil per day. " + extra, "rates.txt"))
                self.assertIsNone(m.respond("Does Alpha pump more oil than Beta?", learn=False)[0])


class TestSummaries(unittest.TestCase):
    def test_original_words_survive_subject_expansion_and_reload(self):
        article = "Titan is a moon of Saturn. It has a thick atmosphere."
        m = model((article, "Titan.txt"))
        self.assertIn("Titan has", m.knowledge[1]["text"])
        restored = LearningModel.from_dict(m.to_dict())
        reply, _ = restored.respond("Summarise the article about Titan.", learn=False)
        self.assertEqual(reply, article)
        self.assertEqual(restored.last_trace[1]["text"], "It has a thick atmosphere.")

    def test_new_subject_overrides_article_topic(self):
        sentence = "Oil is lighter than the water around it, so it floats."
        self.assertEqual(LearningModel._name_the_subject(sentence, "lake", "the lake"), sentence)

    def setUp(self):
        self.m = model((BEES, "Honeybee.txt"), (MARS, "Mars.txt"))

    def test_it_quotes_the_central_sentences_in_order(self):
        reply = self.m.respond("Summarise the article about honeybees.", learn=False)[0]
        self.assertTrue(reply.startswith("A honeybee is a flying insect"))
        sentences = [s.strip() for s in reply.split(". ") if s.strip()]
        self.assertEqual(len(sentences), 3)
        for s in sentences:
            self.assertIn(s.rstrip("."), BEES)
        self.assertEqual(self.m.last_trace[-1]["kind"], "inference")

    def test_how_many_sentences_and_which_document(self):
        reply = self.m.respond("Can you summarize the Mars article in two sentences?", learn=False)[0]
        self.assertTrue(reply.startswith("Mars is the fourth planet"))
        self.assertEqual(reply.count("."), 2 + reply.count(","))  # "6,779" has no full stop; two sentences
        self.assertIn("Mars", self.m.respond("Summarise this.", learn=False)[0])  # the one read last

    def test_no_such_document_is_declined(self):
        self.assertIsNone(self.m.respond("Summarise the article about volcanoes.", learn=False)[0])


class TestExplain(unittest.TestCase):
    def setUp(self):
        self.m = model((BEES, "Honeybee.txt"))

    def test_how_questions_and_topics(self):
        self.assertIn("nectar", self.m.respond("Explain how bees make honey.", learn=False)[0])
        reply = self.m.respond("Explain the waggle dance.", learn=False)[0]
        self.assertTrue(reply.startswith("When a worker bee finds flowers"))  # what it does before its history

    def test_for_a_child_it_says_less(self):
        full = self.m.respond("Explain the waggle dance.", learn=False)[0]
        short = self.m.respond("Explain the waggle dance to a child.", learn=False)[0]
        self.assertLessEqual(len(short), len(full))

    def test_something_it_never_read_about_is_declined(self):
        self.assertIsNone(self.m.respond("Explain quantum computing.", learn=False)[0])
        self.assertIsNone(self.m.respond("Write a poem about bees.", learn=False)[0])


class TestTimesAndTenses(unittest.TestCase):
    def test_past_forms(self):
        self.assertEqual(past_forms("die"), {"died"})
        self.assertIn("married", past_forms("marry"))
        self.assertIn("stopped", past_forms("stop"))
        self.assertIn("won", past_forms("win"))

    def test_how_long_is_a_day_asks_for_a_time(self):
        m = model((MARS, "Mars.txt"))
        self.assertIn("24 hours", m.respond("How long is a day on Mars?", learn=False)[0])


class TestGrading(unittest.TestCase):
    def test_new_checks(self):
        self.assertTrue(judge("Venus, at 12104 km (the other is Mars).", "compare", ["venus"],
                              {"winner": ["venus", "mars"]}))
        self.assertFalse(judge("Mars, then Venus.", "compare", ["venus"], {"winner": ["venus", "mars"]}))
        self.assertTrue(judge("One thing. Two things.", "summary", [], {"sentences": 2}))
        self.assertFalse(judge("One thing.", "summary", [], {"min_sentences": 2}))
        text = "She was born in Warsaw in 1867. She died in 1934."
        self.assertTrue(judge("Marie Curie was born in Warsaw in 1867.", "summary", [], {"from_text": text}))
        self.assertFalse(judge("She was born in Paris in 1867.", "summary", [], {"from_text": text}))
        self.assertTrue(judge("It is 1.88 Earth years.", "lookup", ["1.88"], {}))


class TestWebRefusals(unittest.TestCase):
    def test_articles_already_fetched_are_kept(self):
        calls = []

        def get(url):
            calls.append(url)
            if "list=search" in url:
                return '{"query": {"search": [{"title": "Tea"}, {"title": "Coffee"}]}}'
            if len(calls) > 2:
                raise OSError("HTTP Error 429: Too Many Requests")
            return '{"query": {"pages": {"1": {"title": "Tea", "extract": "Tea is a drink made from leaves."}}}}'

        found = web.wikipedia("tea", get=get)
        self.assertEqual([title for title, _, _ in found], ["Tea"])

    def test_a_refused_search_does_not_break_the_answer(self):
        m = LearningModel(seed=0)

        def refuse(url):
            raise OSError("HTTP Error 429: Too Many Requests")
        m.fetch = refuse
        notes = []
        self.assertIsNone(m.respond("Compare Jupiter and Saturn.", use_web=True, notify=notes.append)[0])
        self.assertTrue(any("couldn't reach the web" in n for n in notes))


class TestEverydaySets(unittest.TestCase):
    """sample_data/everyday was built against, so its score is a floor. everyday2 is the holdout."""

    def test_the_build_set(self):
        result = devset.run(os.path.join(ROOT, "sample_data", "everyday"))
        ok, total = result["answerable"]
        self.assertGreaterEqual(ok, 21, f"{ok}/{total}")
        self.assertEqual(result["wrong"], 0)
        self.assertEqual(result["declined_correctly"][0], result["declined_correctly"][1])


if __name__ == "__main__":
    unittest.main()
