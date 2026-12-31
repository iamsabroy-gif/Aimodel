import unittest

from opachi import LearningModel
from opachi.evaluation import run_recall


class TestConversation(unittest.TestCase):
    def setUp(self):
        self.m = LearningModel(seed=7)
        self.m.add_document("Ada Holt was a writer. She was born in Leeds in 1921.", "Ada_Holt.txt")
        self.m.add_document("The Miro is a river in Spain. A town grew up along the Miro. "
                            "The Miro flows into the Silver Sea.", "Miro.txt")

    def test_person_to_place_and_feedback(self):
        m = self.m
        m.respond("Who was Ada Holt?")
        self.assertIn("Leeds", m.respond("Where was she born?")[0])
        self.assertTrue(m.feedback(True))
        self.assertEqual(m.memories[-1]["prompt"], "Where was Ada Holt born?")
        m.respond("What is the Miro?")
        self.assertIsNone(m.follow_up("Where was she born?")[1])
        self.assertIn("Silver Sea", m.respond("Where does it flow into?")[0])

    def test_quizzes_leave_the_current_topic_alone(self):
        self.m.respond("Who was Ada Holt?")
        self.m.quiz()
        run_recall(self.m)
        self.assertEqual(self.m.follow_up("Where was she born?")[0], "Where was Ada Holt born?")

    def test_fraction_retrieval_requires_a_unique_match(self):
        m = self.m
        m.add_document("Two thirds of the forest lies in Alvia.", "forest.txt")
        q = "What percentage of the forest lies in Alvia?"
        self.assertIn("Two thirds", m.respond(q, learn=False)[0])
        m.add_document("25% of the forest lies in Alvia.", "other.txt")
        self.assertEqual(m.respond(q, learn=False), (None, 0.0))

    def test_conflicting_evidence_is_not_promoted(self):
        m = self.m
        m.add_document("Rex is a mammal.", "a.txt")
        m.add_document("Rex is not a mammal.", "b.txt")
        reply, score = m.respond("Is Rex a mammal?")
        self.assertIn("disagree", reply)
        self.assertEqual(score, 0)
        self.assertEqual({s["source"] for s in m.last_trace}, {"a.txt", "b.txt"})
        self.assertFalse(m.feedback(True))
        self.assertFalse(m.memories)

    def test_repeated_teaching_and_competing_answers(self):
        m = self.m
        m.learn("Where do otters live?", "Wetlands.")
        m.learn("where  do otters live", "Wetlands.")
        self.assertEqual(len(m.memories), 1)
        q = "Where do otters live?"
        _, original = m.respond(q, learn=False)
        m.learn(q, "Rivers.")
        response, reduced = m.respond(q, learn=False)
        self.assertEqual(response, "Wetlands.")
        self.assertLess(reduced, original)
        self.assertEqual(LearningModel.from_dict(m.to_dict()).respond(q, learn=False), (response, reduced))

    def test_synonyms_keep_question_type_and_polarity(self):
        m = LearningModel()
        m.learn("Where do otters reside?", "Wetlands.")
        self.assertEqual(m.respond("Where do otters live?")[0], "Wetlands.")
        for question in ("When do otters live?", "Where do otters not live?"):
            self.assertIsNone(m.respond(question)[0])

    def test_sleep_consolidates_legacy_duplicates_and_preserves_feedback_target(self):
        m = LearningModel.from_dict({"memories": [
            {"prompt": "What is jade?", "response": "A stone.", "weight": 1.0},
            {"prompt": "What is ink?", "response": "A liquid.", "weight": 1.0},
            {"prompt": "what is jade", "response": "A stone.", "weight": 1.0},
            {"prompt": "What is jade?", "response": "A colour.", "weight": 0.5},
        ]})
        m.respond("What is jade?", learn=False)
        self.assertEqual(m.sleep()["merged"], 1)
        self.assertEqual(len(m.memories), 3)
        self.assertEqual(m.memories[m.last_match]["weight"], 1.5)
        self.assertTrue(m.feedback(True))
        self.assertEqual(m.memories[0]["weight"], 2)
        self.assertEqual(m.sleep()["merged"], 0)

    def test_sentence_initial_subject_beats_a_place_in_the_reply(self):
        m = LearningModel()
        m.add_document("Belmar is a village near Danton. Belmar has a population of 510 people.", "places.txt")
        m.respond("What is Belmar?")
        self.assertEqual(m.follow_up("How many residents does it have?")[0],
                         "How many residents does Belmar have?")
        self.assertIn("510", m.respond("How many residents does it have?")[0])
