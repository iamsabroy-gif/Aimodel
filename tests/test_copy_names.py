import json
import os
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from opachi.benchmark_writer import external_rows
from opachi.copy_names import aliases, label_inputs, replace_words
from opachi.copy_practice import examples
from opachi.train_writer import Batches, load_data, split_examples, supplement
from opachi.transformer import CharTokenizer, END, TinyTransformer, UNK
from opachi.writer import check_draft, repeats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestCopyNames(unittest.TestCase):
    def test_labels_are_local_reversible_and_do_not_shadow_existing_letters(self):
        q = "Where does Chloë visit X?"
        evidence = ["Chloë visits Montréal and São Paulo.", "X and Y are stations."]
        question, labeled, mapping = label_inputs(q, evidence)
        self.assertIn("Chloë", mapping)
        self.assertNotIn("X", mapping.values())
        self.assertNotIn("Y", mapping.values())
        inverse = {v: k for k, v in mapping.items()}
        self.assertEqual(replace_words(question, inverse), q)
        self.assertEqual([replace_words(e, inverse) for e in labeled], evidence)
        self.assertEqual(aliases("Where is Zürich?", ["Zürich is a city."]), {"Zürich": "X"})

    def test_whole_words_only_and_no_relabeling_after_exhaustion(self):
        names = "Ari Bao Chao Dara Eli Folu Gao Hani Irina Jae"
        mapping = aliases(names, [names])
        self.assertEqual(len(mapping), 8)
        self.assertEqual(replace_words("X XL X-ray", {"X": "Bao"}), "Bao XL X-ray")
        self.assertEqual(replace_words("Irina Jae", mapping), "Irina Jae")

    def test_labels_are_not_derived_from_the_answer(self):
        row = {"question": "Where is Łódź?", "evidence": ["Łódź is in Poland."],
               "answer": "Łódź is in Poland."}
        tok = CharTokenizer.build([])
        batch = Batches(tok, [row], [], 128, random.Random(0), swap=0, copy_names=True)
        ids, mask = batch._qa()
        self.assertNotIn(UNK, ids)
        answer = tok.decode([i for i, active in zip(ids[1:], mask) if active])
        self.assertEqual(answer, "X is in Y.")

    def test_inference_restores_names_after_save_and_reload(self):
        tok = CharTokenizer.build([])
        net = TinyTransformer.random(tok, arch="llama")
        net.cfg["copy_names"] = True
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "writer.npz")
            net.save(path)
            loaded = TinyTransformer.load(path)
        with patch.object(loaded, "generate", return_value=tok.encode("X is in Y.")) as generate:
            answer = loaded.write("Where is Łódź?", ["Łódź is in Poland."])
        self.assertEqual(answer, "Łódź is in Poland.")
        self.assertNotIn(UNK, generate.call_args.args[0])

    def test_collapsed_lists_and_tautologies_trigger_fallback(self):
        self.assertFalse(repeats("Lima is in Peru, and Peru is in South America."))
        evidence = ["Owls are birds.", "Owls eat mice and insects."]
        reference = "Owls are birds. Owls eat mice and insects."
        self.assertTrue(check_draft(reference, evidence, reference=reference)[0])
        for draft in ("Owls are birds. Owls eat mice and mice.", "Birds are birds. Owls eat mice and insects."):
            ok, problems = check_draft(draft, evidence, reference=reference)
            self.assertFalse(ok)
            self.assertIn("it repeats itself", problems)

    def test_unknown_token_cannot_loop(self):
        tok = CharTokenizer.build([])
        net = TinyTransformer.random(tok)
        logits = np.zeros((1, len(tok)), dtype=np.float32)
        logits[0, UNK], logits[0, END] = 8, 7
        with patch.object(net, "forward", return_value=logits), patch.object(net, "_step") as step:
            self.assertEqual(net.generate([7], max_new=5), [])
            step.assert_not_called()

    def test_last_only_logits_match_full_forward_and_stay_float32(self):
        for arch in ("gpt", "llama"):
            net = TinyTransformer.random(CharTokenizer.build([]), arch=arch)
            ids = [8, 11, 9]
            cache = []
            last = net.forward(ids, cache, last_only=True)
            self.assertEqual(last.dtype, np.float32)
            np.testing.assert_allclose(last, net.forward(ids)[-1:], atol=1e-5)
            self.assertEqual(net._step(7, len(ids), cache).dtype, np.float32)


class TestPractice(unittest.TestCase):
    def test_no_training_or_validation_questions_reused(self):
        path = os.path.join(ROOT, "tests", "fixtures", "writer_real_world.json")
        original, _ = load_data(os.path.join(ROOT, "sample_data"))
        extra = list(examples())
        train, held = split_examples(original, 0)
        initial = len(train)
        supplement(train, original, extra + [extra[0], dict(held[0], question=held[0]["question"].upper())])
        self.assertEqual(len(train) - initial, 640)
        self.assertEqual(len(external_rows(path, original + extra)), 20)
        with open(path, encoding="utf-8") as f:
            duplicate = json.load(f)[0][0].upper()
        with self.assertRaises(ValueError):
            external_rows(path, [{"question": duplicate}])

    def test_examples_are_reproducible_and_supported(self):
        self.assertEqual(list(examples(20)), list(examples(20)))
        for e in examples():
            self.assertTrue(check_draft(e["answer"], e["evidence"], e["question"], e["answer"])[0])
