"""The mobile app's backend: a small web server (stdlib only) that serves the app and drives the model.

    python -m opachi.server                 # this device only: http://127.0.0.1:8765
    python -m opachi.server --host 0.0.0.0  # let your phone on the same Wi-Fi connect (uses an access token)
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hmac
import json
import mimetypes
import os
import secrets
import signal
import socket
import sys
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .datasets import import_dataset
from .documents import DocumentError, notes_from_photo
from .helper import Helper, HelperError, Unsure, asks_fact, follows_up, known_subject, may_try, readable, related, split_question, wants_writing
from .model import LearningModel
from .updater import UpdateError, Updater, env

APP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the folder that holds opachi/ (and .git)
CHECK_EVERY = float(env("CHECK_SECONDS", str(30 * 60)))  # seconds between automatic looks at GitHub
MAX_BODY = 25_000_000  # bytes: the biggest dataset upload
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
NET_ERRORS = (urllib.error.URLError, TimeoutError, OSError, ValueError)


class Job:
    """One background task (training / reading a dataset) whose progress the app polls."""

    def __init__(self) -> None:
        self.state = {"running": False, "kind": None, "done": 0, "total": 0, "message": "", "result": None,
                      "error": None}

    def snapshot(self) -> dict:
        return dict(self.state)


APPS_PORT = 8765


class AppState:
    def __init__(self, brain: str, online: bool = True) -> None:
        self.brain = brain
        self.online = online
        self.lock = threading.RLock()  # the model is not thread-safe: one operation at a time
        self._load()
        self.job = Job()
        self.updater = Updater(ROOT)
        self.restart = None  # set by main(): start the server again so new code is loaded
        self.settings_path = os.path.join(os.path.dirname(os.path.abspath(brain)), "aimodel_settings.json")  # name from before the rename
        settings = self._read_settings()
        self.auto_update = settings.get("auto_update", True)
        # the switch in the app is remembered; --offline starts without lookups whatever it says
        self.online = bool(settings.get("online", online)) and online
        self._last_check = 0.0
        self.helper = Helper(os.path.join(os.path.dirname(os.path.abspath(brain)), "models"))
        self.helper_on = settings.get("helper", True) is not False
        self.apps_server: list | None = None  # [server or None] in the phone app
        self._several = False  # the last message held more than one question
        self._helped = None  # the question the helper answered last, until Opachi answers one itself

    def _load(self) -> None:
        self.model = LearningModel.load(self.brain)
        sibling = os.path.join(os.path.dirname(os.path.abspath(self.brain)), "writer.npz")
        if self.model.writer is None and os.path.exists(sibling):
            try:
                self.model.load_writer(sibling)
            except (OSError, ValueError, KeyError):
                pass

    # -- updates
    def _read_settings(self) -> dict:
        try:
            with open(self.settings_path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def set_auto_update(self, on: bool) -> None:
        self.auto_update = bool(on)
        self._write_setting("auto_update", self.auto_update)

    def set_online(self, on: bool) -> None:
        """Remembered, so lookups you switched off stay off after a restart or an update."""
        self.online = bool(on)
        self._write_setting("online", self.online)

    def _write_setting(self, name: str, value: bool) -> None:
        data = self._read_settings()
        data[name] = value
        with open(self.settings_path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def update_status(self, check: bool = False, force: bool = False) -> dict:
        """What version this is and whether GitHub has newer code. Automatic checks are at most once every 20
        seconds; pressing "Check for updates" (force) always looks."""
        if check and (force or time.time() - self._last_check > 20):
            self._last_check = time.time()
            self.updater.check()
        return {**self.updater.status(), "auto": self.auto_update, "restart": self.restart is not None}

    def apply_update(self) -> dict:
        """Pull the new code, save the brain and (if I can) restart so the new code runs."""
        if self.job.state["running"]:
            raise UpdateError("A task is still running. Wait for it to finish, then update.")
        with self.lock:
            result = self.updater.apply()
            self.save()
        result["restarting"] = bool(result["updated"] and self.restart)
        if result["restarting"]:
            threading.Timer(1.0, self.restart).start()  # after this answer has been sent
        return result

    def auto_update_loop(self, stop: threading.Event, first_after: float = 30.0) -> None:
        """Every so often: if auto-update is on and nothing is running, bring in what was pushed."""
        wait = min(first_after, CHECK_EVERY)
        while not stop.wait(wait):
            wait = CHECK_EVERY
            if not self.auto_update or self.job.state["running"]:
                continue
            try:
                self._last_check = time.time()
                status = self.updater.check()
                if status["available"] and status["can_update"]:
                    self.apply_update()
            except UpdateError:
                pass  # the app shows the problem the next time it asks

    # -- helpers
    def save(self) -> None:
        self.model.save(self.brain)

    def overview(self) -> dict:
        m = self.model
        return {"stats": m.stats(), "online": self.online, "job": self.job.snapshot(),
                "version": self.updater.current(),
                "vectors": len(m.pretrained) if m.pretrained is not None else 0,
                "name": m.user_name() or None, "model": m.model_name(), "writer": m.writer is not None and m.writer_enabled}

    # -- chat
    def chat(self, text: str) -> dict:
        """A reply; a message with several questions is answered one question at a time."""
        parts = split_question(text) if not self.model._exact_memory(text) else [text]
        self._several = len(parts) > 1
        if not self._several:
            return self._one(text)
        answers = [(p, self._one(p)) for p in parts]
        self._helped = None
        if all(a["reply"] is None for _, a in answers):
            return self._one(text)
        sources = {a["source"] for _, a in answers if a["reply"]}
        return {"reply": "\n".join(f"{i}. " + (a["reply"] or f"{p} " + (a.get("error") or "I don't know that yet."))
                                   + (" (not from your notes, may be wrong)" if a["source"] == "helper" else "") for i, (p, a) in enumerate(answers, 1)),
                "confidence": min(a["confidence"] for _, a in answers if a["reply"]) if sources != {"helper"} else 0.0,
                "source": sources.pop() if len(sources) == 1 else "several",
                "trace": [{**t, "text": f"({i}) {t['text']}"} for i, (_, a) in enumerate(answers, 1) for t in a["trace"]]}

    def _one(self, text: str) -> dict:
        m = self.model
        helper = self.helper if self.helper_on and self.helper.state()["ready"] else None
        again = bool(helper and self._helped and follows_up(text))
        if helper and (again or wants_writing(text)) and not m._exact_memory(text):
            return self._help(text, again)
        with self.lock:
            self._helped = None
            try:
                reply, confidence = m.respond(text, use_web=self.online)
            except NET_ERRORS:
                reply, confidence = m.respond(text)
            source = m.last_source
            trace = [{"kind": s["kind"], "text": s["text"], "source": s["source"]}
                     for s in m.last_trace if s.get("source") != "my reasoning" or s["kind"] == "inference"]
            self.save()
        if reply is None and helper and readable(text):  # the words differ: look by meaning, and answer only from what is there
            try:
                found = helper.read(text, list(m.knowledge))
            except HelperError:
                found = None  # the search failed; the helper may still know
            if found:
                return {"reply": found[0], "confidence": 0.6, "source": "reading",
                        "trace": [{"kind": "note", "text": n["text"], "source": n["source"]} for n in found[1]]}
        if reply is None and helper and may_try(text):
            return self._help(text)
        return {"reply": reply, "confidence": round(float(confidence or 0), 2), "source": source, "trace": trace}

    def _help(self, text: str, follow_up: bool = False) -> dict:
        """The chat helper's reply. It is not learned, and it says that it isn't from your notes."""
        m = self.model
        with self.lock:
            about = None if follow_up or not asks_fact(text) else known_subject(text, m.knowledge)
            if about:  # your notes come first: the helper may not fill their gaps with guesses
                return {"reply": None, "confidence": 0.0, "source": None, "trace": [],
                        "error": f"Your notes don't say. They do say: {about['text']}"}
            notes = [] if follow_up else related(text, m.knowledge) if wants_writing(text) else []
            name = m.user_name() or ""
        try:
            reply = self.helper.reply(text, [n["text"] for n in notes], follow_up, name)
        except Unsure:
            return {"reply": None, "confidence": 0.0, "source": None, "trace": [],
                    "error": "I'm not sure. It isn't in your notes, and I came up with a different answer each time I tried."}
        except HelperError as e:
            return {"reply": None, "confidence": 0.0, "source": None, "trace": [], "error": str(e)}
        self._helped = text
        trace = [{"kind": "helper", "text": "Written by a small language model on this device. It can be wrong.", "source": "not your notes"}]
        trace += [{"kind": "note", "text": n["text"], "source": n["source"]} for n in notes]
        return {"reply": reply, "confidence": 0.0, "source": "helper", "trace": trace, "notes": len(notes),
                "check": self.helper.doubts}

    def set_helper(self, on: bool) -> None:
        self.helper_on = bool(on)
        self._write_setting("helper", self.helper_on)
        if not on:
            self.helper.stop()

    # ---- letting other apps on this device talk to Opachi
    def apps_state(self) -> dict:
        """On a computer the app's own address serves them too; a phone has a switch for it, off at first."""
        if self.apps_server is None:
            return {"switch": False}
        httpd = self.apps_server[0]
        return {"switch": True, "on": httpd is not None, "address": f"http://127.0.0.1:{APPS_PORT}/v1", "model": "opachi",
                "key": self._read_settings().get("apps_key", "") if httpd else ""}

    def set_apps(self, on: bool) -> None:
        if self.apps_server is None:
            raise ValueError("That switch is only in the phone app.")
        httpd = self.apps_server[0]
        if on and httpd is None:
            key = self._read_settings().get("apps_key") or secrets.token_urlsafe(18)
            try:
                httpd = ThreadingHTTPServer(("127.0.0.1", APPS_PORT), make_handler(self, key, True))
            except OSError:
                raise ValueError(f"Another app is using the address I need (port {APPS_PORT}). Close it and try again.") from None
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            self._write_setting("apps_key", key)
            self.apps_server = [httpd]
        elif not on and httpd is not None:
            httpd.shutdown()
            httpd.server_close()
            self.apps_server = [None]
        self._write_setting("apps", on)

    def helper_state(self) -> dict:
        return {**self.helper.state(), "on": self.helper_on}

    def rate(self, good: bool, better: str = "") -> dict:
        m = self.model
        if self._several:
            return {"ok": False, "message": "That was several answers at once. Ask that question on its own, then rate it."}
        if self._helped is not None:  # only your own words are learned, never the helper's
            if good:
                return {"ok": True, "message": "Thanks! I only learn from you, not from what I made up, so this one isn't saved."}
            if better.strip():
                return {**self.teach(self._helped, better.strip()), "message": "Thanks, I'll say that next time."}
            return {"ok": True, "message": "Okay. What isn't from your notes is often wrong."}
        with self.lock:
            if m.last_reply is None:
                return {"ok": False, "message": "Nothing to rate yet."}
            if good:
                m.feedback(True)
                msg = "Thanks! I'll remember that."
            elif better.strip():
                m.correct(m.last_query, better.strip())
                msg = "Thanks, I corrected myself."
            else:
                m.feedback(False)
                msg = "Okay, I'll trust that answer less."
            self.save()
        return {"ok": True, "message": msg}

    def teach(self, prompt: str, response: str) -> dict:
        with self.lock:
            self.model.learn(prompt, response)
            self.save()
        return {"ok": True, "message": "Got it, I learned that."}

    # -- background work
    def start_job(self, kind: str, work) -> bool:
        """Run work(progress) in a thread. Returns False if another job is already running."""
        with self.lock:
            if self.job.state["running"]:
                return False
            self.job.state.update(running=True, kind=kind, done=0, total=0, message="Starting...",
                                  result=None, error=None)

        def progress(done: int, total: int, message: str) -> None:
            self.job.state.update(done=done, total=total, message=message)

        def run() -> None:
            try:
                with self.lock:
                    result = work(progress)
                    self.save()
                total = self.job.state["total"] or 1
                self.job.state.update(result=result, message="Done", done=total, total=total)
            except DocumentError as e:
                self.job.state.update(error=str(e))
            except NET_ERRORS as e:
                self.job.state.update(error=f"Couldn't reach it: {e}")
            except Exception as e:  # keep the server alive; show the problem in the app
                self.job.state.update(error=f"{type(e).__name__}: {e}")
            finally:
                self.job.state["running"] = False
                if self.helper_on:
                    self.helper.index_soon([k["text"] for k in self.model.knowledge])

        threading.Thread(target=run, daemon=True).start()
        return True

    def add_dataset(self, name: str, text: str | bytes) -> bool:
        return self.start_job("dataset", lambda progress: import_dataset(self.model, name, text, progress))

    def add_url(self, url: str) -> bool:
        def work(progress):
            progress(0, 1, "Reading the page")
            n = self.model.read(url)
            progress(1, 1, "Done")
            return {"name": url, "format": "web page", "answers": 0, "sentences": n}
        return self.start_job("dataset", work)

    def train(self, epochs: int) -> bool:
        def work(progress):
            loss = None
            for i in range(epochs):
                progress(i, epochs, f"Practice round {i + 1} of {epochs}")
                loss = self.model.retrain(1)
            progress(epochs, epochs, "Done")
            return {"epochs": epochs, "loss": None if loss is None else round(float(loss), 3)}
        return self.start_job("train", work)

    def study(self) -> bool:
        def work(progress):
            progress(0, 3, "Looking into open questions")
            result = self.model.study_session(use_web=self.online)
            progress(3, 3, "Done")
            return {"exam": {"score": result["exam"]["score"], "total": result["exam"]["total"]},
                    "curious": len(result["curiosity"]), "slept": result["sleep"]["kept"]}
        return self.start_job("study", work)

    # -- reports
    def quiz(self, n: int) -> dict:
        with self.lock:
            result = self.model.quiz(n)
            self.save()
        return {"score": result["score"], "total": result["total"],
                "results": [{"q": r["q"], "reply": r["reply"], "answer": r["answer"], "correct": r["correct"]}
                            for r in result["results"]]}

    def facts(self, topic: str) -> list[str]:
        from .reasoning import state, stem
        words = {stem(w) for w in topic.lower().split()}
        with self.lock:
            found = [f for f in self.model.facts
                     if not words or words & {stem(t) for t in f["subj"].lower().split() + f["obj"].lower().split()}]
            return [state(f) for f in found[-100:]][::-1]

    def memories(self) -> list[dict]:
        with self.lock:
            return [{"prompt": m["prompt"], "response": m["response"]} for m in self.model.memories[-100:]][::-1]

    def notes(self, about: str, limit: int = 200) -> dict:
        """What it remembers from you, files and pages, newest first, for the list in the app."""
        with self.lock:
            found = self.model.notes(about)
            return {"notes": found[:limit], "total": len(found), "sources": self.model.note_sources()}

    def forget_note(self, text: str, source: str, whole_source: bool) -> int:
        """Delete one note, or everything read from one file or page."""
        with self.lock:
            if whole_source:
                n = self.model.forget_source(source)
            else:
                n = self.model.forget_entries([e for e in self.model.knowledge + self.model.shelf
                                               if e["text"] == text and e["source"] == source])
            self.save()
            self.helper.index_soon([k["text"] for k in self.model.knowledge])  # what it kept about them goes too
        return n

    def forget_taught(self, prompt: str, response: str) -> int:
        with self.lock:
            n = self.model.forget_taught(prompt, response)
            self.save()
        return n

    def erase(self) -> None:
        """Start again with an empty brain. A trained writer and the app's settings are kept."""
        with self.lock:
            if self.job.state["running"]:
                raise ValueError("A task is still running. Wait for it to finish, then try again.")
            base = os.path.splitext(self.brain)[0]
            for path in (self.brain, base + ".neural.npz", base + ".eval.json"):
                if os.path.exists(path):
                    os.remove(path)
            self._load()
            self.save()
            self.helper.forget()
            self._helped = None
            self.job.state.update(kind=None, result=None, error=None, message="")

    def forget(self, text: str) -> int:
        with self.lock:
            n = self.model.forget(text)
            self.save()
        return n

    def evaluate(self, quick: bool) -> bool:
        def work(progress):
            from .evaluation import evaluate_all, format_report, history_path, load_history, save_run
            progress(0, 1, "Running the standard tests")
            hist = history_path(self.brain)
            report = evaluate_all(self.model, self.brain, quick=quick)
            runs = load_history(hist)
            text = format_report(report, runs[-1] if runs else None)
            save_run(hist, report)
            return {"report": text}
        return self.start_job("evaluate", work)


def make_handler(state: AppState, token: str | None, apps_only: bool = False):
    class Handler(BaseHTTPRequestHandler):
        server_version = "Opachi"

        def log_message(self, fmt, *args):  # quiet
            pass

        # -- plumbing
        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, code: int = 200) -> None:
            self._send(code, json.dumps(data).encode(), "application/json", {"Cache-Control": "no-store"})

        def _authorized(self) -> bool:
            if not token:
                return True
            given = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            return hmac.compare_digest(given, token)

        def _foreign(self) -> str | None:
            """Why this request may come from another website, or None if it is fine.

            Without a token (this device only) any page open in the browser could otherwise send requests here
            and teach or read the model. With a token, the token already keeps them out.
            """
            if token:
                return None
            host = self.headers.get("Host", "")
            try:
                name = urlparse("//" + host).hostname
            except ValueError:
                name = None
            if name not in LOCAL_HOSTS:
                return "This app only answers on this device (http://127.0.0.1). Use --host 0.0.0.0 for others."
            origin = self.headers.get("Origin")
            if origin is not None and origin.lower() != "http://" + host.lower():
                return "Requests from other websites are not allowed."
            if self.command == "POST" and self.headers.get_content_type() != "application/json":
                return "Send JSON (Content-Type: application/json)."
            return None

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise ValueError("That file is too big (limit 25 MB).")
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8", errors="replace") or "{}")
            if not isinstance(data, dict):
                raise ValueError("bad request")
            return data

        # -- routes
        def do_GET(self) -> None:
            path = urlparse(self.path)
            if apps_only and not path.path.startswith("/v1/"):
                return self._json({"error": "not found"}, 404)
            if path.path.startswith(("/api/", "/v1/")):
                if problem := self._foreign():
                    return self._json({"error": problem}, 403)
                if not self._authorized():
                    return self._json({"error": "Not authorized. Open the link the server printed."}, 401)
                try:
                    return self._api_get(path.path, parse_qs(path.query))
                except Exception as e:
                    return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            self._static(path.path)

        def do_POST(self) -> None:
            if not self.path.startswith("/v1/" if apps_only else ("/api/", "/v1/")):
                return self._json({"error": "not found"}, 404)
            if problem := self._foreign():
                return self._json({"error": problem}, 403)
            if not self._authorized():
                return self._json({"error": "Not authorized. Open the link the server printed."}, 401)
            try:
                body = self._body()
                return self._api_post(self.path, body)
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
            except Exception as e:
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def _static(self, route: str) -> None:
            name = "index.html" if route in ("/", "") else route.lstrip("/")
            full = os.path.realpath(os.path.join(APP_DIR, name))
            if not full.startswith(os.path.realpath(APP_DIR) + os.sep) or not os.path.isfile(full):
                return self._send(404, b"Not found", "text/plain")
            with open(full, "rb") as f:
                data = f.read()
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype += "; charset=utf-8"
            self._send(200, data, ctype, {"Cache-Control": "no-cache"})

        def _api_get(self, route: str, q: dict) -> None:
            if route == "/v1/models":
                return self._json({"object": "list", "data": [{"id": "opachi", "name": "Opachi", "object": "model", "owned_by": "you",
                                                                "context_length": 4096, "description": "Your own assistant on this device. It answers from your notes first."}]})
            if route == "/api/state":
                with state.lock:
                    return self._json(state.overview())
            if route == "/api/job":
                return self._json(state.job.snapshot())
            if route == "/api/helper":
                return self._json(state.helper_state())
            if route == "/api/apps":
                return self._json(state.apps_state())
            if route == "/api/update":
                mode = (q.get("check") or [""])[0]
                return self._json(state.update_status(check=bool(mode), force=mode == "force"))
            if route == "/api/facts":
                return self._json({"facts": state.facts((q.get("topic") or [""])[0])})
            if route == "/api/notes":
                return self._json(state.notes((q.get("about") or [""])[0]))
            if route == "/api/memories":
                return self._json({"memories": state.memories()})
            self._json({"error": "not found"}, 404)

        def _completion(self, b: dict) -> None:
            """The whole of Opachi as a model for other apps on this device, in the form OpenAI's API made common.

            Opachi keeps the conversation and your notes itself, so only the newest message is read.
            """
            said = next((m.get("content") for m in reversed(b.get("messages") or []) if isinstance(m, dict) and m.get("role") == "user"), "")
            photo = None
            if isinstance(said, list):
                photo = next((u for x in said if isinstance(x, dict) and x.get("type") == "image_url"
                              for u in [str((x.get("image_url") or {}).get("url", ""))] if u.startswith("data:image/") and "," in u), None)
                said = " ".join(str(x.get("text", "")) for x in said if isinstance(x, dict) and x.get("type") == "text")
            if photo:  # its text is shown and not learned: you may want to correct it first
                try:
                    read = state.helper.see(base64.b64decode(photo.split(",", 1)[1]))
                except (binascii.Error, HelperError) as e:
                    raise ValueError(str(e)) from None
                r = {"reply": "The text in the picture:\n\n" + (read or "I found none."), "source": "photo"}
            elif not str(said or "").strip():
                raise ValueError("Say something first.")
            else:
                r = state.chat(str(said).strip())
            text = r["reply"] if r["reply"] is not None else r.get("error") or "I don't know how to reply to that yet."
            if r["source"] == "helper":
                text += "\n\n(Not from your notes, may be wrong.)"
            head = {"id": "chatcmpl-" + secrets.token_hex(8), "created": int(time.time()), "model": "opachi"}
            if not b.get("stream"):
                return self._json({**head, "object": "chat.completion", "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                                   "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]})
            parts = [{"delta": {"role": "assistant", "content": text}, "finish_reason": None}, {"delta": {}, "finish_reason": "stop"}]
            lines = [json.dumps({**head, "object": "chat.completion.chunk", "choices": [{"index": 0, **x}]}) for x in parts] + ["[DONE]"]
            self._send(200, "".join(f"data: {x}\n\n" for x in lines).encode(), "text/event-stream", {"Cache-Control": "no-store"})

        def _api_post(self, route: str, b: dict) -> None:
            text = lambda key: str(b.get(key, "")).strip()  # noqa: E731
            if route == "/api/chat":
                if not text("text"):
                    raise ValueError("Say something first.")
                return self._json(state.chat(text("text")))
            if route == "/v1/chat/completions":
                return self._completion(b)
            if route == "/api/rate":
                return self._json(state.rate(bool(b.get("good")), text("better")))
            if route == "/api/teach":
                if not text("prompt") or not text("response"):
                    raise ValueError("Both a question and an answer are needed.")
                return self._json(state.teach(text("prompt"), text("response")))
            if route == "/api/dataset":
                if text("url"):
                    if not text("url").startswith(("http://", "https://")):
                        raise ValueError("The link must start with http:// or https://")
                    started = state.add_url(text("url"))
                elif text("base64"):  # a file the browser could not read as text (a PDF)
                    try:
                        raw = base64.b64decode(str(b["base64"]), validate=False)
                    except (binascii.Error, ValueError):
                        raise ValueError("That file didn't arrive properly.") from None
                    started = state.add_dataset(text("name") or "document", raw)
                elif text("text"):
                    started = state.add_dataset((text("name") or "pasted text") + (".txt" if b.get("photo") else ""),
                                                notes_from_photo(str(b["text"])) if b.get("photo") else str(b["text"]))
                else:
                    raise ValueError("Choose a file, paste text, or give a link.")
                return self._json({"started": started, "message": "" if started else "Another task is running."},
                                  200 if started else 409)
            if route == "/api/train":
                epochs = max(1, min(int(b.get("epochs") or 5), 50))
                started = state.train(epochs)
                return self._json({"started": started}, 200 if started else 409)
            if route == "/api/study":
                started = state.study()
                return self._json({"started": started}, 200 if started else 409)
            if route == "/api/evaluate":
                started = state.evaluate(bool(b.get("quick", True)))
                return self._json({"started": started}, 200 if started else 409)
            if route == "/api/quiz":
                return self._json(state.quiz(max(1, min(int(b.get("n") or 5), 20))))
            if route == "/api/forget":
                if not text("text"):
                    raise ValueError("Say what to forget.")
                return self._json({"forgot": state.forget(text("text"))})
            if route == "/api/notes/delete":
                if not text("source"):
                    raise ValueError("Say which note to delete.")
                return self._json({"forgot": state.forget_note(str(b.get("text", "")), str(b["source"]), b.get("all") is True)})
            if route == "/api/memories/delete":
                return self._json({"forgot": state.forget_taught(str(b.get("prompt", "")), str(b.get("response", "")))})
            if route == "/api/erase":
                if b.get("sure") is not True:
                    raise ValueError("Confirm that everything should be erased.")
                state.erase()
                return self._json({"ok": True})
            if route == "/api/helper":
                what = text("do")
                try:
                    if what == "download":
                        if not state.helper.state()["able"]:
                            raise HelperError(state.helper.state()["why_not"])
                        state.helper.download(text("model"))
                    elif what == "cancel":
                        state.helper.cancel()
                    elif what == "delete":
                        state.helper.delete(text("model"))
                    elif what in ("on", "off"):
                        state.set_helper(what == "on")
                    else:
                        raise ValueError("Say what to do with the models.")
                except HelperError as e:
                    raise ValueError(str(e)) from None
                return self._json(state.helper_state())
            if route in ("/api/hear", "/api/see"):  # speech or a photo in, its words out; you decide what to do with them
                try:
                    raw = base64.b64decode(str(b.get("base64", "")), validate=True)
                except (binascii.Error, ValueError):
                    raise ValueError("That didn't arrive properly.") from None
                if not raw.startswith(b"RIFF" if route == "/api/hear" else b"\xff\xd8"):
                    raise ValueError("That isn't a recording." if route == "/api/hear" else "That isn't a photo I can read.")
                try:
                    return self._json({"text": state.helper.hear(raw) if route == "/api/hear" else state.helper.see(raw)})
                except HelperError as e:
                    raise ValueError(str(e)) from None
            if route == "/api/apps":
                state.set_apps(b.get("on") is True)
                return self._json(state.apps_state())
            if route == "/api/online":
                state.set_online(bool(b.get("on")))
                return self._json({"online": state.online})
            if route == "/api/update/apply":
                try:
                    return self._json(state.apply_update())
                except UpdateError as e:
                    return self._json({"updated": False, "error": str(e)}, 409)
            if route == "/api/update/settings":
                state.set_auto_update(bool(b.get("auto")))
                return self._json(state.update_status())
            if route == "/api/vectors":
                with state.lock:
                    if b.get("on", True):
                        n = state.model.load_builtin_vectors()
                        if not n:
                            raise ValueError("The bundled word vectors are missing from this copy of Opachi.")
                    else:
                        state.model.vectors_off()
                        n = 0
                    state.save()
                return self._json({"words": n})
            if route == "/api/writer":
                with state.lock:
                    state.model.writer_enabled = bool(b.get("on"))
                    state.save()
                return self._json({"ok": True})
            self._json({"error": "not found"}, 404)

    return Handler


def lan_address() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packet is sent; it just picks the Wi-Fi interface
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def serve(brain: str, host: str, port: int, online: bool, token: str | None) -> ThreadingHTTPServer:
    state = AppState(brain, online)
    httpd = ThreadingHTTPServer((host, port), make_handler(state, token))
    httpd.state = state  # type: ignore[attr-defined]
    return httpd


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run the Opachi app (open it in your phone's browser).")
    ap.add_argument("--brain", default="brain.json", help="where to save what it learns")
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 = this device only; 0.0.0.0 = other devices on your Wi-Fi too")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--offline", action="store_true", help="never look things up on the web")
    ap.add_argument("--token", help="access token for other devices (made up for you if omitted)")
    args = ap.parse_args(argv)

    local = args.host in LOCAL_HOSTS
    token = None if local else (args.token or secrets.token_urlsafe(9))
    httpd = serve(args.brain, args.host, args.port, not args.offline, token)
    restart_args = ["--brain", args.brain, "--host", args.host, "--port", str(args.port)]
    restart_args += (["--offline"] if args.offline else []) + (["--token", token] if token else [])

    def restart() -> None:
        """Start the server again in this same process, with the same settings and the same access link."""
        httpd.state.helper.stop()  # type: ignore[attr-defined]
        httpd.state.save()  # type: ignore[attr-defined]
        httpd.server_close()
        print("\nOpachi was updated: restarting...", flush=True)
        os.execv(sys.executable, [sys.executable, "-m", "opachi.server", *restart_args])

    httpd.state.restart = restart  # type: ignore[attr-defined]
    stop = threading.Event()
    threading.Thread(target=httpd.state.auto_update_loop, args=(stop,), daemon=True).start()  # type: ignore[attr-defined]
    where = "127.0.0.1" if local else lan_address()
    suffix = f"/?token={token}" if token else "/"
    print(f"Opachi app is running. Open this on your phone's browser:\n\n    http://{where}:{args.port}{suffix}\n")
    if not local:
        print("Anyone with that link can use and teach your model, so keep it to your own Wi-Fi.")
    print("Then use the browser menu: 'Add to Home screen' to install it. Ctrl+C stops it.")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # stopped by the system: still save, and stop the models too
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        httpd.state.helper.stop()  # type: ignore[attr-defined]
        httpd.state.save()  # type: ignore[attr-defined]
        httpd.server_close()
        print("\nSaved. Bye!")


if __name__ == "__main__":
    main()
