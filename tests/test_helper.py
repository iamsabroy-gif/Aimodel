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
from opachi.documents import notes_from_photo
from opachi.helper import Helper, HelperError, Unsure, agree, backed, follows_up, may_try, readable, split_question, translation, unsupported, wants_writing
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
            if "input" in b:  # "doctor" and "dentist" mean nearly the same; anything else is its own thing
                rows = [[1.0, 0.1] if "dentist" in t or "doctor" in t else [0.0, 1.0] for t in b["input"]]
                self.send_response(200); self.end_headers()
                self.wfile.write(json.dumps({"data": [{"index": i, "embedding": r} for i, r in enumerate(rows)]}).encode()); return
            said = b["messages"][-1]["content"]
            if isinstance(said, list):  # a recording or a photo
                out = "language English<asr_text>My sister lives in Delhi." if said[0]["type"] == "input_audio" and "--mmproj" in sys.argv else ("TOTAL 60\\nCASH 60\\nA 1\\n" if "good" in str(said) else "") + "New\\nCele\\n" * 9
            elif "using only the notes" in b["messages"][0]["content"]:
                said = said if "doctor for teeth" in said else ""
                out = "Your dentist is Dr Mehta." if said else "NOT FOUND"
            elif "Priya" in said: out = "Happy birthday, Priya!" if "whole message" in b["messages"][0]["content"] else "Dear Priya,"
            else: out = "Dear sister, see you on Monday!" if "message" in said else "Paris." if "France" in said else "Answer %%s." %% os.urandom(4).hex() if "Who is" in said else "ECHO " + b["messages"][0]["content"]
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

    def test_what_it_reads_out_must_be_in_the_notes(self):
        notes = ["Curd keeps for five days in the fridge."]
        self.assertTrue(backed("How long is yoghurt good?", "Curd keeps for five days.", notes))
        self.assertFalse(backed("How long is yoghurt good?", "Curd keeps for seven days.", notes))
        self.assertFalse(backed("How long is yoghurt good?", "The notes do not mention yoghurt.", notes))
        self.assertFalse(backed("How old is Saturn?", "Saturn's orbital period is 29.45 years.", ["Saturn has an orbital period of 29.45 years."]))
        self.assertFalse(backed("Where do bananas grow best?", "Bananas grow best in 135 countries.", ["Bananas are grown in 135 countries."]))
        self.assertFalse(backed("Who runs the shop?", "Ravi runs the shop in Pune.", ["Ravi runs a school.", "The shop is in Pune."]))
        self.assertTrue(readable("How long is yoghurt good?"))
        self.assertFalse(readable("Can penguins fly?"))

    def test_a_bill_becomes_notes(self):
        notes = notes_from_photo("SHARMA ELECTRICALS\nBill No: 4471\nLED Bulb 9W 2 x 120.00 240.00\nCeiling Fan 1 x 2,450.00 2,450.00\nGST 18% 484.20\nTOTAL 3,174.20")
        self.assertEqual(notes.split("\n"), ["The bill number on the Sharma Electricals bill is 4471.", "The LED Bulb on the Sharma Electricals bill costs 240.00 (9W 2 x 120.00).",
                                             "The Ceiling Fan on the Sharma Electricals bill costs 2,450.00 (1 x 2,450.00).", "The GST on the Sharma Electricals bill is 484.20 (18%).",
                                             "The total on the Sharma Electricals bill is 3,174.20."])
        notes = notes_from_photo("CAFE ROMA\nAVOCADO COFFEE\n1\n61,000\nSUBTOTAL\nTOTAL\n61,000\n55,000\nCASH\n60,000")  # amounts on lines of their own
        self.assertEqual(notes.split("\n"), ["The AVOCADO COFFEE on the Cafe Roma bill costs 61,000 (1).", "The subtotal on the Cafe Roma bill is 61,000.",
                                             "The total on the Cafe Roma bill is 55,000.", "The cash on the Cafe Roma bill is 60,000."])
        self.assertEqual(notes_from_photo("The library opens at nine and\ncloses at six."), "The library opens at nine and closes at six.")

    def test_translation(self):
        self.assertEqual(translation("Translate to Hindi: I am late."), ("Hindi", "I am late."))
        self.assertEqual(translation("Please translate 'good morning' into Bengali"), ("Bengali", "good morning"))
        self.assertIsNone(translation("Translate"))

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
        open(os.path.join(folder.name, "models", "minilm.gguf"), "w").close()
        self.state = AppState(os.path.join(folder.name, "brain.json"), online=False)
        self.state.helper.engine = engine
        self.addCleanup(self.state.helper.stop)
        self.state.model.add_document("My sister Priya lives in Delhi. My landlord is Mr Shah. My dentist is Dr Mehta. The capital of France is Testville.", "notes")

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

    def test_notes_are_found_by_meaning(self):
        r = self.state.chat("Who is the doctor for teeth?")
        self.assertEqual((r["reply"], r["source"]), ("Your dentist is Dr Mehta.", "reading"))
        self.assertIn("My dentist is Dr Mehta.", [t["text"] for t in r["trace"]])

    def test_hears_and_sees(self):
        h = self.state.helper
        self.assertRaises(HelperError, h.hear, b"RIFF")
        for model in ("qwen3-asr", "qwen3.5-2b"):
            self.assertFalse(h.has(model))
            for path, _ in h._files(model):
                open(path, "w").close()
            self.assertTrue(h.has(model))
        self.assertEqual(h.hear(b"RIFF"), "My sister lives in Delhi.")
        with mock.patch.dict(helper.MODELS["qwen3.5-2b"], {"look": "good"}):
            self.assertEqual(h.see(b"\xff\xd8"), "TOTAL 60\nCASH 60\nA 1")  # going round in circles is cut off
        self.assertRaises(HelperError, h.see, b"\xff\xd8")  # and nothing else means it couldn't read it
        self.assertEqual(list(h._runs), ["big"])  # one big model in memory at a time
        h.delete("qwen3-asr")
        self.assertEqual((h.can("hear"), h.can("see"), h.ready), (None, "qwen3.5-2b", True))

    def test_a_message_that_stops_at_the_greeting(self):
        self.assertEqual(self.state.helper.reply("Write a birthday wish for Priya"), "Happy birthday, Priya!")

    def test_speed_is_remembered(self):
        h = self.state.helper
        self.assertIsNone(h.speed("qwen3-4b"))
        h._note_speed("granite-1b", 20.0)
        again = Helper(h.folder)
        self.assertEqual(again.speed("granite-1b"), 15.0)
        self.assertLess(again.speed("qwen3-4b"), 7)

    def test_what_was_erased_is_gone(self):
        h = self.state.helper
        h.index([k["text"] for k in self.state.model.knowledge])
        self.assertTrue(os.path.exists(h._index_path))
        h.index(["My sister Priya lives in Delhi."])
        self.assertEqual(len(h._vectors), 1)
        self.state.erase()
        self.assertFalse(os.path.exists(h._index_path))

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
            h._todo = [helper.DEFAULT]
            h._fetch()
            return h

    def test_goes_on_where_it_stopped(self):
        h = self.fetch()
        self.assertEqual((h.error, self.ranges), ("", [0, 300_000]))
        with open(h.path(helper.DEFAULT), "rb") as f:
            self.assertEqual(f.read(), self.data)
        self.assertTrue(h.ready)
        h.delete()
        self.assertFalse(h.ready)

    def test_an_extra_leaves_the_chat_model_alone(self):
        extra = {"role": "hear", **{k: self.entry[k] for k in ("url", "size", "sha256")}, "second": self.entry}
        with mock.patch.dict(helper.MODELS, {"qwen3-asr": extra}), mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1"}), tempfile.TemporaryDirectory() as folder:
            h = Helper(folder)
            open(h.path("granite-1b"), "w").close()
            h._todo = ["qwen3-asr"]
            h._fetch()
            self.assertEqual((h.error, h.has("qwen3-asr"), h.has("granite-1b")), ("", True, True))
            with mock.patch.dict(helper.MODELS, {helper.DEFAULT: self.entry}):
                h._todo = [helper.DEFAULT]
                h._fetch()
            self.assertEqual((h.has(helper.DEFAULT), h.has("granite-1b"), h.has("qwen3-asr")), (True, False, True))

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
