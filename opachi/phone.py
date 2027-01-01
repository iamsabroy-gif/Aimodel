"""The Android app's side in Python: runs the same server as `python -m opachi.server`, inside the app.

The app shows it in a full-screen web view. It listens on this phone only, on a free port, and needs a key made up
at each start, so other apps on the phone can't read or teach the model.
"""

from __future__ import annotations

import os
import secrets
import threading
import zipfile

from . import server
from .updater import UpdateError

BRAIN = "brain.json"
KEPT = (BRAIN, "brain.neural.npz", "brain.writer.npz", "brain.eval.json", "writer.npz", "aimodel_settings.json")
_running = None
_engine = ""
_lock = threading.Lock()


class AppUpdater:
    """The code inside an installed app can't be replaced from GitHub: a new version is a new app file."""

    def __init__(self, version: str) -> None:
        self.version = version

    def current(self) -> dict:
        return {"commit": "app " + self.version, "date": "", "subject": "", "mode": "app"}

    def check(self) -> dict:
        return self.status()

    def status(self) -> dict:
        return {"current": self.current(), "latest": None, "available": False,
                "changes": [], "can_update": False, "why_not": "", "error": None, "checked": False, "app": True}

    def apply(self) -> dict:
        raise UpdateError("Install the new app file to update. Your notes stay.")


def start(folder: str, version: str = "", engine: str = "") -> str:
    """Start the server (once) with its files in `folder`, and return the address to open. `engine` is the program
    inside the app that runs the chat helper."""
    global _running, _engine
    with _lock:
        _engine = engine or _engine
        if _running is None:
            os.makedirs(folder, exist_ok=True)
            token = secrets.token_urlsafe(24)
            httpd = server.serve(os.path.join(folder, BRAIN), "127.0.0.1", 0, True, token)
            state = httpd.state
            state.online = state._read_settings().get("online", False) is True  # private until you switch it on
            state.updater = AppUpdater(version)
            state.auto_update = False
            state.helper.engine = _engine or state.helper.engine
            state.apps_server = [None]
            if state._read_settings().get("apps") is True:
                try:
                    state.set_apps(True)
                except ValueError:
                    pass  # the switch shows that it is off
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            _running = httpd, token
        httpd, token = _running
        return f"http://127.0.0.1:{httpd.server_address[1]}/?token={token}"


def stop() -> None:
    global _running
    with _lock:
        if _running is not None:
            _running[0].state.helper.stop()
            if _running[0].state.apps_server and _running[0].state.apps_server[0]:  # the switch itself stays as you set it
                _running[0].state.apps_server[0].shutdown()
                _running[0].state.apps_server[0].server_close()
            _running[0].shutdown()
            _running[0].server_close()
            _running = None


def backup(folder: str, target: str) -> None:
    """Everything it has learned, as one zip file."""
    if _running is not None:
        with _running[0].state.lock:
            _running[0].state.save()
            _pack(folder, target)
    else:
        _pack(folder, target)


def _pack(folder: str, target: str) -> None:
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for name in KEPT:
            path = os.path.join(folder, name)
            if os.path.exists(path):
                z.write(path, name)


def restore(folder: str, source: str) -> str:
    """Put a backup back, replacing what is there. Returns the new address; ValueError if it isn't a backup."""
    try:
        with zipfile.ZipFile(source) as z:
            names = [n for n in z.namelist() if n in KEPT]  # nothing else, and never outside the folder
            if BRAIN not in names or z.testzip():
                raise ValueError("That file is not an Opachi backup.")
            files = {n: z.read(n) for n in names}
    except zipfile.BadZipFile:
        raise ValueError("That file is not an Opachi backup.") from None
    trial = os.path.join(folder, "restore-check")
    os.makedirs(trial, exist_ok=True)
    try:
        for name, data in files.items():
            with open(os.path.join(trial, name), "wb") as f:
                f.write(data)
        try:
            server.LearningModel.load(os.path.join(trial, BRAIN))
        except Exception:
            raise ValueError("That backup is damaged, so I kept what you have.") from None
        version = _running[0].state.updater.version if _running is not None else ""
        if _running is not None and _running[0].state.job.state["running"]:
            raise ValueError("A task is still running. Wait for it to finish, then restore.")
        stop()
        for name in KEPT:
            if name in files:
                os.replace(os.path.join(trial, name), os.path.join(folder, name))
            elif os.path.exists(os.path.join(folder, name)):
                os.remove(os.path.join(folder, name))
    finally:
        for name in KEPT:
            if os.path.exists(os.path.join(trial, name)):
                os.remove(os.path.join(trial, name))
        os.rmdir(trial)
    return start(folder, version)
