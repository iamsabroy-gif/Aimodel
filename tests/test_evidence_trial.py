import unittest

from opachi.evidence_trial import select
from opachi.model import LearningModel


class EvidenceTrialTests(unittest.TestCase):
    def test_selector_abstains_on_ties_and_preserves_symbol_case(self):
        facts = ["Copper has atomic number 29.", "The chemical symbol for copper is Cu."]
        self.assertEqual(select("Which symbol stands for copper?", facts), facts[1])
        self.assertEqual(select("Describe copper.", facts), "")
        self.assertEqual(select("When was the train built?", []), "")

    def test_birthplace_followup_then_missing_measurement(self):
        model = LearningModel(seed=0)
        model.add_document("Nora Vale was a painter. Nora Vale was born in Lisbon in 1982.",
                           "Nora_Vale.txt")
        self.assertIn("Lisbon", model.respond("Where was Nora Vale born?", learn=False)[0])
        self.assertIn("1982", model.respond("And when?", learn=False)[0])
        self.assertEqual(model.respond("How tall was Nora Vale?", learn=False), (None, 0.0))
