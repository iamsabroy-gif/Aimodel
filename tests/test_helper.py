"""The chat helper: who answers, what is checked, and the download. No real model is needed: a stand-in plays llama-server."""

import hashlib
import http.server
import os
import stat
import sys
import tempfile
import textwrap
import threading
import unittest
from unittest import mock

from opachi import helper
from opachi.helper import Helper, HelperError, Unsure, agree, follows_up, may_try, split_question, unsupported, wants_writing
from opachi.server import AppState

ENGINE = textwrap.dedent('''\
    #!%s
    import http.server, json, os, sys
    port = int(sys.argv[sys.argv.index("--port") + 1])
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
        def do_POST(self):
            if self.headers["Authorization"] != "Bearer " + os.environ["LLAMA_API_KEY"]:
                self.send_response(401); self.end_headers(); return
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            said = b["messages"][-1]["content"]
            out = "Dear sister, see you on Monday!" if "message" in said else "Paris." if "France" in said else "Answer %%s." %% os.urandom(4).hex() if "Who is" in said else "ECHO " + b["messages"][0]["content"]
            self.send_response(200); self.end_headers()
            for part in (out[:5], out[5:]):
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": part}}]}).encode() + b"\\n\\n")
            self.wfile.write(b"data: [DONE]\\n\\n")
    http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
    ''') % sys.executable


class TestRules(unittest.TestCase):
    def test_what_is_writing(self):
        for text in ("Write a poem about rain", "Please write a message to my boss", "Can you translate to French: hello", "Tell me a joke", "Give me five names for a cat"):
            self.assertTrue(wants_writing(text), text)
        for text in ("Write down that my flight is at 6", "Who wrote Hamlet?", "My sister writes poems", "Tell me about India", "Remember to write to mum"):
            self.assertFalse(wants_writing(text), text)
        self.assertTrue(follows_up("make it shorter"))
        self.assertFalse(follows_up("Make tea at 5 for the guests and my mother"))

    def test_never_guesses_about_you_or_safety(self):
        for text in ("What is my blood group?", "Is it safe to take two tablets?", "Can I eat raw chicken?", "How much paracetamol is too much?"):
            self.assertFalse(may_try(text), text)
        for text in ("What is the capital of Kenya?", "I'm tired today"):
            self.assertTrue(may_try(text), text)

    def test_disagreement_means_guessing(self):
        q = "Who founded the Ostrel Institute?"
        self.assertFalse(agree(q, ["It was founded by Dr. Elena Ostrel.", "It was founded by Dr. Anna Ostrel.", "Dr. Elena Martin founded it."]))
        self.assertFalse(agree("What is the capital of Brastovia?", ["The capital of Brastovia is Brastov."] * 3))
        self.assertFalse(agree("What is Ann's number?", ["I don't have access to phone numbers."] * 3))
        self.assertTrue(agree("Who wrote Hamlet?", ["William Shakespeare.", "Shakespeare wrote Hamlet.", "Hamlet was written by William Shakespeare."]))
        self.assertTrue(agree("How many legs does a spider have?", ["Eight.", "A spider has 8 legs.", "8"]))

    def test_draft_is_checked_against_what_you_said(self):
        sources = ["Write an email asking my boss for leave on Friday", "My boss is Mr Khanna."]
        self.assertEqual(unsupported("Dear Mr Khanna,\n\nI'd like leave on Friday.\n\nBest regards,\n[Your Name]", sources), [])
        self.assertEqual(unsupported("I'd like leave on Friday. I'm back at 5 and Rahul will cover.", sources), ["5", "Rahul"])

    def test_several_questions(self):
        self.assertEqual(split_question("Where does my sister live and when does the insurance expire?"),
                         ["Where does my sister live?", "When does the insurance expire?"])
        for whole in ("Who lives in Delhi and pays rent?", "Can I mix bleach and ammonia?", "What is the difference between tea and coffee?",
                      "Tom has 3 apples and buys 2, how many does he have?"):
            self.assertEqual(split_question(whole), [whole])


class TestWithEngine(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        engine = os.path.join(folder.name, "llama-server")
        with open(engine, "w") as f:
            f.write(ENGINE)
        os.chmod(engine, os.stat(engine).st_mode | stat.S_IXUSR)
        os.makedirs(os.path.join(folder.name, "models"))
        open(os.path.join(folder.name, "models", "qwen3-0.6b.gguf"), "w").close()
        self.state = AppState(os.path.join(folder.name, "brain.json"), online=False)
        self.state.helper.engine = engine
        self.addCleanup(self.state.helper.stop)
        self.state.model.add_document("My sister Priya lives in Delhi. My landlord is Mr Shah. The capital of France is Testville.", "notes")

    def test_notes_answer_first(self):
        r = self.state.chat("What is the capital of France?")
        self.assertIn("Testville", r["reply"])
        self.assertNotEqual(r["source"], "helper")

    def test_helper_does_not_fill_gaps_in_notes(self):
        r = self.state.chat("What is Mr Shah's phone number?")
        self.assertIsNone(r["reply"])
        self.assertIn("Your notes don't say", r["error"])

    def test_writing_uses_notes_and_is_checked_and_not_learned(self):
        before = (len(self.state.model.memories), len(self.state.model.knowledge))
        r = self.state.chat("Write a message for my sister")
        self.assertEqual((r["source"], r["notes"], r["check"]), ("helper", 1, ["Monday"]))
        self.assertIn("isn't saved", self.state.rate(True)["message"])
        self.assertEqual(before, (len(self.state.model.memories), len(self.state.model.knowledge)))

    def test_guess_is_not_shown(self):
        r = self.state.chat("Who is Darvin Oquell?")
        self.assertIsNone(r["reply"])
        self.assertIn("I'm not sure", r["error"])

    def test_each_question_gets_its_own_answer(self):
        r = self.state.chat("Where does my sister live and what is my blood group?")
        self.assertIn("1. Your sister Priya lives in Delhi.", r["reply"])
        self.assertIn("2. What is my blood group?", r["reply"])

    def test_off_means_off(self):
        self.state.set_helper(False)
        self.assertNotEqual(self.state.chat("Write a poem about rain")["source"], "helper")

    def test_engine_that_cannot_run(self):
        self.state.helper.engine = os.path.join(self.state.helper.folder, "qwen3-0.6b.gguf")
        self.assertIn("can't run", self.state.chat("Write a poem about rain")["error"])


class TestDownload(unittest.TestCase):
    def setUp(self):
        data = self.data = os.urandom(700_000)
        self.ranges = ranges = []

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
                ranges.append(start)
                self.send_response(206 if start else 200)
                self.end_headers()
                self.wfile.write(data[start:] if start else data[:300_000])  # the first time it is cut off

        web = http.server.HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=web.serve_forever, daemon=True).start()
        self.addCleanup(web.server_close)
        self.addCleanup(web.shutdown)
        self.entry = {**helper.MODELS[helper.DEFAULT], "url": f"http://127.0.0.1:{web.server_address[1]}/m", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def fetch(self, **change):
        with mock.patch.dict(helper.MODELS, {helper.DEFAULT: {**self.entry, **change}}), mock.patch.object(threading.Event, "wait", lambda *a: None), \
                mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1"}):
            h = Helper(self.folder, sys.executable)
            h._fetch()
            return h

    def test_goes_on_where_it_stopped(self):
        h = self.fetch()
        self.assertEqual((h.error, self.ranges), ("", [0, 300_000]))
        with open(h.path, "rb") as f:
            self.assertEqual(f.read(), self.data)
        self.assertTrue(h.ready)
        h.delete()
        self.assertFalse(h.ready)

    def test_wrong_file_is_thrown_away(self):
        h = self.fetch(sha256="0" * 64)
        self.assertIn("damaged", h.error)
        self.assertEqual(os.listdir(self.folder), [])

    def test_unknown_model(self):
        with self.assertRaises(HelperError):
            Helper(self.folder, sys.executable).download("../../etc")
        self.assertTrue(issubclass(Unsure, HelperError))


if __name__ == "__main__":
    unittest.main()
