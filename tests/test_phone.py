"""The Android app's Python side (opachi/phone.py)."""
import json
import os
import tempfile
import unittest
import urllib.error
import urllib.request
import zipfile

from opachi import phone
from opachi.server import AppState

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ask(address, route, body=None, key=True):
    base, token = address.split("/?token=")
    headers = {"Content-Type": "application/json", **({"Authorization": "Bearer " + token} if key else {})}
    data = json.dumps(body).encode() if body is not None else None
    with OPENER.open(urllib.request.Request(base + route, data, headers), timeout=20) as r:
        return json.loads(r.read())


class TestPhone(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = os.path.join(self.tmp.name, "brain")
        self.address = phone.start(self.folder, "1.0")

    def tearDown(self):
        phone.stop()
        self.tmp.cleanup()

    def say(self, text):
        return ask(self.address, "/api/chat", {"text": text})["reply"]

    def test_notes_survive_a_restart(self):
        self.say("My sister Priya lives in Delhi")
        phone.stop()
        self.address = phone.start(self.folder, "1.0")
        self.assertIn("Delhi", self.say("Where does my sister live?"))

    def test_starting_twice_gives_the_same_server(self):
        self.assertEqual(phone.start(self.folder, "1.0"), self.address)

    def test_other_apps_are_refused(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            ask(self.address, "/api/state", key=False)
        self.assertEqual(e.exception.code, 401)

    def test_lookups_start_off_and_the_choice_is_remembered(self):
        self.assertFalse(ask(self.address, "/api/state")["online"])
        ask(self.address, "/api/online", {"on": True})
        phone.stop()
        self.address = phone.start(self.folder, "1.0")
        self.assertTrue(ask(self.address, "/api/state")["online"])

    def test_the_app_is_never_updated_from_github(self):
        status = ask(self.address, "/api/update?check=force")
        self.assertTrue(status["app"])
        self.assertFalse(status["can_update"])
        with self.assertRaises(urllib.error.HTTPError):
            ask(self.address, "/api/update/apply", {})

    def test_backup_and_restore(self):
        copy = os.path.join(self.tmp.name, "copy.zip")
        self.say("My sister Priya lives in Delhi")
        phone.backup(self.folder, copy)
        self.say("My sister Priya lives in Pune")
        self.address = phone.restore(self.folder, copy)
        self.assertIn("Delhi", self.say("Where does my sister live?"))

    def test_a_wrong_or_damaged_file_changes_nothing(self):
        self.say("My sister Priya lives in Delhi")
        bad = os.path.join(self.tmp.name, "bad.zip")
        for name, data in (("photo.jpg", "x"), ("brain.json", "{broken")):
            with zipfile.ZipFile(bad, "w") as z:
                z.writestr(name, data)
            with self.assertRaises(ValueError):
                phone.restore(self.folder, bad)
        with open(bad, "w") as f:
            f.write("not a zip")
        with self.assertRaises(ValueError):
            phone.restore(self.folder, bad)
        self.assertIn("Delhi", self.say("Where does my sister live?"))


class TestLookupsSwitch(unittest.TestCase):
    def test_off_stays_off_after_a_restart_and_offline_wins(self):
        with tempfile.TemporaryDirectory() as d:
            brain = os.path.join(d, "brain.json")
            AppState(brain).set_online(False)
            self.assertFalse(AppState(brain).online)
            AppState(brain).set_online(True)
            self.assertTrue(AppState(brain).online)
            self.assertFalse(AppState(brain, online=False).online)


if __name__ == "__main__":
    unittest.main()
