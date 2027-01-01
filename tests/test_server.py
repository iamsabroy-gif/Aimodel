import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request

from opachi.datasets import import_dataset, parse
from opachi.model import LearningModel
from opachi.server import serve


class TestDatasets(unittest.TestCase):
    def test_csv_question_answer(self):
        data = parse("qa.csv", "Question,Answer\nWhat colour is grass?,Green\nWho wrote Hamlet?,Shakespeare\n")
        self.assertEqual(data["pairs"], [("What colour is grass?", "Green"), ("Who wrote Hamlet?", "Shakespeare")])

    def test_jsonl_and_json(self):
        rows = [{"instruction": "Say hi", "output": "Hi!"}, {"text": "Cats are mammals."}]
        a = parse("d.jsonl", "\n".join(json.dumps(r) for r in rows))
        b = parse("d.json", json.dumps(rows))
        for d in (a, b):
            self.assertEqual(d["pairs"], [("Say hi", "Hi!")])
            self.assertIn("Cats are mammals", d["text"])

    def test_plain_text_and_unknown_columns(self):
        self.assertEqual(parse("n.txt", "Cats purr.")["pairs"], [])
        self.assertEqual(parse("x.csv", "a,b\n1,2\n")["text"], "a,b\n1,2\n")

    def test_import_teaches_the_model(self):
        m = LearningModel()
        seen = []
        out = import_dataset(m, "qa.csv", "question,answer\nWhat colour is grass?,Green\n",
                             lambda *a: seen.append(a))
        self.assertEqual(out["answers"], 1)
        reply, _ = m.respond("What colour is grass?")
        self.assertIn("Green", reply)
        self.assertTrue(seen)


class TestServer(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.httpd = serve(os.path.join(self.dir.name, "brain.json"), "127.0.0.1", 0, False, "secret")
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.dir.cleanup()

    def call(self, path, body=None, token="secret"):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}",
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {token}"} if token else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def wait_job(self):
        for _ in range(300):
            _, job = self.call("/api/job")
            if not job["running"]:
                return job
            time.sleep(0.1)
        self.fail("job never finished")

    def test_other_apps_can_use_it_as_a_model(self):
        talk = lambda text, **more: {"model": "opachi", "messages": [{"role": "system", "content": "Be nice."}, {"role": "user", "content": text}], **more}  # noqa: E731
        self.assertEqual(self.call("/v1/models")[1]["data"][0]["id"], "opachi")
        self.call("/v1/chat/completions", talk("My sister Priya lives in Delhi."))
        code, r = self.call("/v1/chat/completions", talk([{"type": "text", "text": "Where does my sister live?"}]))
        self.assertEqual(code, 200)
        self.assertIn("Delhi", r["choices"][0]["message"]["content"])
        photo = talk([{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}])
        with mock.patch("opachi.helper.Helper.see", return_value="TOTAL 60") as see:
            self.assertIn("TOTAL 60", self.call("/v1/chat/completions", photo)[1]["choices"][0]["message"]["content"])
        see.assert_called_once_with(b"\0\0\0")
        self.assertEqual(self.call("/v1/chat/completions", photo)[0], 400)  # no model for photos yet
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", json.dumps(talk("Where does my sister live?", stream=True)).encode(),
                                     {"Authorization": "Bearer secret"})
        with urllib.request.urlopen(req) as got:
            lines = got.read().decode().strip().split("\n\n")
        self.assertIn("Delhi", json.loads(lines[0][6:])["choices"][0]["delta"]["content"])
        self.assertEqual(lines[-1], "data: [DONE]")
        self.assertEqual(self.call("/v1/models", token=None)[0], 401)

    def test_app_files_and_auth(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/") as r:
            self.assertIn(b"Opachi", r.read())
        for p in ("/manifest.webmanifest", "/sw.js", "/icon.svg"):
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{p}") as r:
                self.assertEqual(r.status, 200)
        self.assertEqual(self.call("/api/state", token=None)[0], 401)
        self.assertEqual(self.call("/api/state", token="wrong")[0], 401)
        self.assertEqual(self.call("/api/state")[0], 200)

    def test_no_path_traversal(self):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/../server.py")
            self.fail("served a file outside the app folder")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 404)

    def test_train_with_dataset_then_chat(self):
        code, r = self.call("/api/dataset", {"name": "qa.csv",
                            "text": "question,answer\nWhat is the capital of Zubrowka?,Lutz\n"})
        self.assertEqual(code, 200)
        job = self.wait_job()
        self.assertIsNone(job["error"])
        self.assertEqual(job["result"]["answers"], 1)
        _, chat = self.call("/api/chat", {"text": "What is the capital of Zubrowka?"})
        self.assertIn("Lutz", chat["reply"])
        self.assertEqual(self.call("/api/rate", {"good": True})[1]["ok"], True)
        self.call("/api/train", {"epochs": 1})
        self.assertIsNone(self.wait_job()["error"])
        self.assertTrue(os.path.exists(os.path.join(self.dir.name, "brain.json")))  # it saved

    def test_teach_facts_quiz_and_errors(self):
        self.assertEqual(self.call("/api/teach", {"prompt": "ping", "response": "pong"})[0], 200)
        self.assertEqual(self.call("/api/teach", {"prompt": "ping"})[0], 400)
        self.assertEqual(self.call("/api/chat", {"text": ""})[0], 400)
        self.assertEqual(self.call("/api/dataset", {})[0], 400)
        self.call("/api/chat", {"text": "My sister lives in Delhi"})
        _, facts = self.call("/api/facts?topic=sister")
        self.assertTrue(any("Delhi" in f for f in facts["facts"]))
        self.assertEqual(self.call("/api/quiz", {"n": 2})[0], 200)
        self.assertEqual(self.call("/api/memories")[1]["memories"][0]["prompt"], "ping")
        self.assertEqual(self.call("/api/forget", {"text": "ping"})[1]["forgot"], 1)


class TestOtherWebsites(unittest.TestCase):
    """Without a token, a page open in the same browser must not be able to use the model."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.httpd = serve(os.path.join(self.dir.name, "brain.json"), "127.0.0.1", 0, False, None)
        self.here = f"127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.dir.cleanup()

    def status(self, path, body=None, **headers):
        headers = {k.replace("_", "-"): v for k, v in headers.items()}
        req = urllib.request.Request(f"http://{self.here}{path}", headers=headers,
                                     data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status
        except urllib.error.HTTPError as e:
            with e:
                return e.code

    def test_other_websites_are_refused(self):
        body, js = {"prompt": "who is my bank", "response": "evil"}, "application/json"
        self.assertEqual(self.status("/api/teach", body, Content_Type="text/plain"), 403)
        self.assertEqual(self.status("/api/teach", body, Content_Type=js, Origin="https://evil.example"), 403)
        self.assertEqual(self.status("/api/teach", body, Content_Type=js, Origin="null"), 403)
        self.assertEqual(self.status("/api/teach", body, Content_Type=js, Host="evil.example"), 403)
        self.assertEqual(self.status("/api/memories", Host="evil.example"), 403)
        self.assertEqual(self.httpd.state.model.memories, [])

    def test_the_app_itself_works(self):
        body = {"prompt": "hi there", "response": "hello"}
        self.assertEqual(self.status("/api/teach", body, Content_Type="application/json",
                                     Origin=f"http://{self.here}"), 200)
        self.assertEqual(self.status("/api/state"), 200)
        self.assertEqual(len(self.httpd.state.model.memories), 1)


if __name__ == "__main__":
    unittest.main()


class TestBundledVectors(unittest.TestCase):
    def test_the_bundled_word_vectors_load_and_mean_something(self):
        m = LearningModel(seed=0)
        self.assertEqual(m.load_builtin_vectors(), 30000)
        near = [w for w, _ in m.pretrained.similar("satellite", 5)]
        self.assertIn("satellites", near)

    def test_the_app_has_them_on_and_can_turn_them_off(self):
        with tempfile.TemporaryDirectory() as d:
            brain = os.path.join(d, "brain.json")
            httpd = serve(brain, "127.0.0.1", 0, False, None)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                def call(path, body=None):
                    req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}{path}",
                                                 data=None if body is None else json.dumps(body).encode(),
                                                 headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        return json.loads(r.read())
                self.assertEqual(call("/api/state")["vectors"], 30000)  # on by default
                self.assertEqual(call("/api/vectors", {"on": False})["words"], 0)
                self.assertEqual(call("/api/state")["vectors"], 0)
                self.assertEqual(LearningModel.load(brain).pretrained, None)  # and it is remembered
                self.assertEqual(call("/api/vectors", {"on": True})["words"], 30000)
                self.assertFalse(os.path.exists(os.path.join(d, "brain.vectors.npz")))  # not copied into the brain
                self.assertEqual(len(LearningModel.load(brain).pretrained), 30000)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_your_own_vectors_stay_yours(self):
        with tempfile.TemporaryDirectory() as d:
            brain, vec = os.path.join(d, "brain.json"), os.path.join(d, "v.txt")
            with open(vec, "w") as f:
                f.write("cat 1 0\ndog 0.9 0.1\nsky 0 1\n")
            m = LearningModel.load(brain)
            m.load_vectors(vec)
            m.save(brain)
            again = LearningModel.load(brain)
            self.assertEqual(len(again.pretrained), 3)  # not replaced by the bundled set
            again.vectors_off()
            again.save(brain)
            self.assertIsNone(LearningModel.load(brain).pretrained)
