import math
import random
import unittest

import numpy as np

from opachi import LearningModel
from opachi.benchmark_writer import answer_loss
from opachi.train_writer import Batches, split_examples
from opachi.transformer import CharTokenizer, END
from opachi.writer import check_draft


class TestTrainingData(unittest.TestCase):
    def test_split_keeps_variants_together_and_preserves_stronger_examples(self):
        rows = []
        for n in range(20):
            row = {"question": f"Where is town {n}?", "evidence": ["North.", "South."],
                   "answer": "North.", "weight": 1}
            rows.extend([row, dict(row, question=f" WHERE is  town {n} ", weight=3,
                                   evidence=["South.", "North."])])
        train, test = split_examples(rows, 5)
        self.assertEqual((len(train), len(test)), (18, 2))
        self.assertTrue(all(e["weight"] == 3 for e in train + test))
        self.assertEqual(len({e["question"] for e in train + test}), 20)
        self.assertEqual(split_examples(rows[::-1], 5), (train, test))

    def test_dynamic_batch_preserves_answer_and_end_token(self):
        tok = CharTokenizer.build(["Question Answer"])
        rows = [{"question": "Question", "answer": "Answer", "evidence": []}]
        batch = Batches(tok, rows, [], 128, random.Random(0))
        x, y, mask = batch.get(2, 0)
        self.assertEqual(x.shape, y.shape)
        self.assertEqual(mask.shape, y.shape)
        self.assertLess(x.shape[1], 128)
        self.assertEqual(y[0][mask[0].astype(bool)].tolist(), tok.encode("Answer") + [END])

    def test_loss_excludes_prompt_positions(self):
        class UniformAnswers:
            tokenizer = CharTokenizer.build(["Question Answer"])
            block = 128

            def forward(self, ids):
                scores = np.zeros((len(ids), len(self.tokenizer)))
                scores[:-len(self.tokenizer.encode("Answer")) - 1, 0] = 1000
                return scores

        net = UniformAnswers()
        self.assertAlmostEqual(answer_loss(net, [("Question", [], "Answer")]), math.log(len(net.tokenizer)))


class TestComparisonProofs(unittest.TestCase):
    def test_inverses_and_evidence(self):
        m = LearningModel()
        m.add_document("Lina is taller than Max. Eden is taller than Jo.", "one.txt")
        m.add_document("Eden is shorter than Max.", "two.txt")
        answer, _ = m.respond("Is Lina taller than Jo?", learn=False)
        self.assertTrue(answer.startswith("Yes."))
        self.assertEqual([s["source"] for s in m.last_trace], ["one.txt", "two.txt", "one.txt"])
        self.assertTrue(m.respond("Is Jo taller than Lina?", learn=False)[0].startswith("No."))
        self.assertTrue(m.respond("Is Jo shorter than Lina?", learn=False)[0].startswith("Yes."))

    def test_cycles_and_mixed_dimensions_do_not_prove_comparisons(self):
        m = LearningModel()
        m.add_document("Lina is taller than Max. Max is taller than Jo. Jo is taller than Lina. "
                       "Jo is faster than Ada.", "order.txt")
        reply, confidence = m.respond("Is Lina taller than Jo?", learn=False)
        self.assertTrue(reply.startswith("Your notes disagree"))
        self.assertEqual(confidence, 0)
        self.assertIsNone(m.respond("Is Lina faster than Ada?", learn=False)[0])


class TestDraftChecks(unittest.TestCase):
    def test_swapping_numbers_or_dropping_a_sign_is_rejected(self):
        reference = "Red recorded 20 points and Blue recorded 30 points."
        swapped = "Red recorded 30 points and Blue recorded 20 points."
        self.assertFalse(check_draft(swapped, [reference], reference=reference)[0])
        self.assertTrue(check_draft(reference, [reference], reference=reference)[0])
        self.assertFalse(check_draft("The value is 2.5.", ["The value is -2.5."],
                                     reference="The value is -2.5.")[0])

    def test_reversing_or_negating_a_conclusion_is_rejected(self):
        ev = ["Cats are mammals.", "Mammals are animals."]
        ref = "Cats are mammals, and mammals are animals, so cats are animals."
        for conclusion in ["animals are cats.", "cats are not animals."]:
            draft = ref.split("so ")[0] + "so " + conclusion
            self.assertFalse(check_draft(draft, ev, reference=ref)[0])
