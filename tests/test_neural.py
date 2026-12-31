import os
import tempfile
import unittest

import numpy as np

from opachi.neural import WordEmbeddings


class TestWordEmbeddings(unittest.TestCase):
    def test_batch_preserves_order_counts_and_initial_vectors(self):
        sentences = [["sky", "blue", "sky"], [], ["blue", "sea"]]
        net = WordEmbeddings(seed=7)
        net.train(sentences, epochs=0)
        expected = WordEmbeddings(seed=7)
        for sentence in sentences:
            if sentence:
                expected._add_words(sentence)
        self.assertEqual(net.words, ["sky", "blue", "sea"])
        np.testing.assert_array_equal(net.counts, [2, 2, 1])
        np.testing.assert_array_equal(net.w_in, expected.w_in)

    def test_sentence_vectors_refresh_after_training(self):
        net = WordEmbeddings(seed=7)
        net.train([["sky", "blue", "sea"]])
        for tokens in (["cloud"], ["sky"], ["sky", "blue", "cloud"]):
            net.sentence_vectors([["sky"]])
            version = net.version
            net.train([tokens])
            self.assertGreater(net.version, version)
            ids = [net.vocab[t] for t in ["cloud", "sky"]]
            weights = 1e-3 / (1e-3 + net.counts / net.counts.sum())
            expected = (weights[ids, None] * net._centered()[ids]).sum(0)
            expected /= np.linalg.norm(expected)
            actual = net.sentence_vectors([["cloud", "sky"], ["unknown"]])
            np.testing.assert_allclose(actual[0], expected, atol=1e-6)
            np.testing.assert_array_equal(actual[1], 0)

    def test_load_compressed_then_save_retrained_network(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "words.npz")
            net = WordEmbeddings(seed=7)
            net.train([["sky", "blue"]])
            np.savez_compressed(path, words=net.words, counts=net.counts,
                                w_in=net.w_in, w_out=net.w_out,
                                params=[net.dim, net.window, net.negatives])
            loaded = WordEmbeddings.load(path)
            loaded.train([["cloud"]])
            loaded.save(path)
            restored = WordEmbeddings.load(path)
            self.assertEqual(restored.words, ["sky", "blue", "cloud"])
            for name in ("counts", "w_in", "w_out"):
                np.testing.assert_array_equal(getattr(restored, name), getattr(loaded, name))

    def test_unchanged_save_skips_only_the_intact_checkpoint(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "words.npz")
            backup = os.path.join(folder, "backup.npz")
            net = WordEmbeddings()
            net.train([["sky"]])
            net.save(path)
            net = WordEmbeddings.load(path)
            with patch("numpy.savez", wraps=np.savez) as write:
                net.save(path)
                write.assert_not_called()
                net.train([["sky"]])
                net.save(path)
                self.assertEqual(WordEmbeddings.load(path).counts[0], 2)
                with open(path, "wb") as f:
                    f.write(b"damaged")
                net.save(path)
                os.unlink(path)
                net.save(path)
                net.save(backup)
                self.assertEqual(write.call_count, 4)
                self.assertEqual(WordEmbeddings.load(backup).words, ["sky"])
