"""Keep this copy of Opachi up to date with what was pushed to GitHub.

Two ways, chosen by how it was installed:
  * git      a clone (git clone ...): fetch, then fast-forward only. Never merges or overwrites your changes.
  * download a ZIP or Pydroid copy with no .git: download the latest ZIP and copy its files over this folder.
             Your brain, your own vectors and writer files are never in the ZIP, so they are never touched.
The app asks for a check, shows what changed, and a button applies it (then the server restarts itself).
"""

from __future__ import annotations

import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

def env(name: str, default: str) -> str:
    """A setting from OPACHI_<name>, or from AIMODEL_<name> as it was called before the rename."""
    return os.environ.get("OPACHI_" + name, os.environ.get("AIMODEL_" + name, default))


REPO = env("REPO", "iamsabroy-gif/Aimodel")
BRANCH = env("BRANCH", "main")
API_URL = env("API_URL", f"https://api.github.com/repos/{REPO}/commits/{BRANCH}")
ZIP_URL = env("ZIP_URL", f"https://codeload.github.com/{REPO}/zip/{{sha}}")
UA = {"User-Agent": "Opachi-updater"}
CHECKS_URL = env("CHECKS_URL", f"https://api.github.com/repos/{REPO}/commits/{{sha}}/check-runs")
MAX_ZIP = 120_000_000
VERSION_FILE = ".aimodel_version"  # kept from before the rename: copies already have it
BACKUP_DIR = ".opachi_previous"    # the files an update replaced, so a failed update can be undone
BAD_FILE = ".opachi_bad_version"   # a version that failed its start-up check here: never installed again
# Run by the new code, in its own process, before the app restarts into it.
SMOKE = """
import opachi.server, opachi.cli
from opachi.model import LearningModel
m = LearningModel(seed=0)
m.add_document("Rex is a dog. Rex lives in Leeds.", "check.txt")
assert "Leeds" in (m.respond("Where does Rex live?", learn=False)[0] or "")
"""
START_WAIT = 60.0  # seconds the new server gets to answer


class UpdateError(Exception):
    """Something the person can act on; the message says what."""


def github_checks(sha: str, url: str | None = None) -> str:
    """'passed', 'failed', 'pending' or 'unknown': what GitHub's tests said about this exact version."""
    try:
        req = urllib.request.Request((url or CHECKS_URL).format(sha=sha),
                                     headers={**UA, "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            runs = json.loads(r.read(2_000_000)).get("check_runs", [])
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, AttributeError):
        return "unknown"
    if not runs:
        return "pending"  # tests start a few seconds after a push
    if any(r.get("status") == "completed" and r.get("conclusion") not in ("success", "neutral", "skipped")
           for r in runs):
        return "failed"
    return "passed" if all(r.get("status") == "completed" for r in runs) else "pending"


def start_up_check(root: str) -> tuple[bool, str]:
    """Load the new code in its own process and answer one question. (ok, what went wrong)."""
    if not os.path.exists(os.path.join(root, "opachi", "__init__.py")):
        return True, ""  # nothing of Opachi's to check here
    env_vars = {**os.environ, "PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", "")}
    try:
        done = subprocess.run([sys.executable, "-c", SMOKE], cwd=root, env=env_vars, capture_output=True,
                              text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return False, "the new version took too long to start"
    if done.returncode != 0:
        return False, _last_line(done.stderr or done.stdout)
    return _server_answers(root, env_vars)


def _last_line(text: str) -> str:
    lines = text.strip().splitlines()
    return lines[-1] if lines else "the new version failed to start"


def _server_answers(root: str, env_vars: dict) -> tuple[bool, str]:
    """Really start the new server, on a spare port with an empty brain of its own, and open the app once."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    scratch = tempfile.mkdtemp(prefix="opachi-check-")
    log_path = os.path.join(scratch, "log.txt")
    with open(os.path.join(scratch, "aimodel_settings.json"), "w", encoding="utf-8") as f:
        json.dump({"auto_update": False}, f)  # the trial run must not start an update of its own
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # this device: never through a proxy
    try:
        with open(log_path, "w", encoding="utf-8") as log:
            server = subprocess.Popen([sys.executable, "-m", "opachi.server", "--offline", "--port", str(port),
                                       "--brain", os.path.join(scratch, "brain.json")],
                                      cwd=root, env=env_vars, stdout=log, stderr=subprocess.STDOUT)
        try:
            give_up = time.time() + START_WAIT
            while time.time() < give_up:
                if server.poll() is not None:
                    with open(log_path, encoding="utf-8", errors="replace") as f:
                        return False, _last_line(f.read())
                try:
                    for page in ("/", "/api/state"):
                        with opener.open(f"http://127.0.0.1:{port}{page}", timeout=10) as r:
                            r.read()
                    return True, ""
                except urllib.error.HTTPError as e:
                    return False, f"the new server answered with error {e.code}"
                except (urllib.error.URLError, TimeoutError, OSError):
                    time.sleep(0.2)
            return False, "the new server did not answer"
        finally:
            server.kill()
            server.wait()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _git(root: str, *args: str, timeout: float = 40.0) -> str:
    try:
        done = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise UpdateError("git is not installed here.") from None
    except subprocess.TimeoutExpired:
        raise UpdateError("Talking to GitHub took too long. Check the connection and try again.") from None
    if done.returncode != 0:
        raise UpdateError((done.stderr or done.stdout).strip().splitlines()[-1] if (done.stderr or done.stdout).strip()
                          else f"git {args[0]} failed")
    return done.stdout.strip()


SUBDIR = "Aimodel/"  # where the project lives inside the GitHub repo


class Updater:
    def __init__(self, root: str, api_url: str | None = None, zip_url: str | None = None,
                 checks=None, start_check=None) -> None:
        """`checks(sha)` says whether GitHub's tests passed for a version (set OPACHI_REQUIRE_TESTS=0 to skip
        that, e.g. for a fork without tests); `start_check(root)` tries the new code before the app restarts."""
        self.root = os.path.abspath(root)
        self.api_url, self.zip_url = api_url or API_URL, zip_url or ZIP_URL
        if checks is None:
            checks = github_checks if env("REQUIRE_TESTS", "1") != "0" else (lambda sha: "passed")
        self.checks, self.start_check = checks, start_check or start_up_check
        self.mode = self._detect()
        self.last = {"checked": None, "error": None, "behind": 0, "latest": None, "changes": []}

    # -- what kind of install is this
    def _detect(self) -> str:
        if os.path.exists(os.path.join(self.root, ".git")):
            try:
                _git(self.root, "rev-parse", "--is-inside-work-tree")
                return "git"
            except UpdateError:
                pass
        return "download"

    def _branch(self) -> tuple[str, str]:
        """(local branch, the remote branch it follows)."""
        branch = _git(self.root, "symbolic-ref", "--short", "HEAD")
        try:
            upstream = _git(self.root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
        except UpdateError:
            upstream = f"origin/{branch}"
        return branch, upstream

    # -- version of what is running
    def current(self) -> dict:
        if self.mode == "git":
            try:
                full = _git(self.root, "rev-parse", "HEAD")
                when = _git(self.root, "log", "-1", "--format=%cs")
                subject = _git(self.root, "log", "-1", "--format=%s")
                return {"commit": full[:7], "date": when, "subject": subject, "mode": "git"}
            except UpdateError:
                pass
        path = os.path.join(self.root, VERSION_FILE)
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return {"commit": str(data.get("commit", ""))[:7] or "unknown", "date": data.get("date", ""),
                    "subject": "", "mode": "download"}
        except (OSError, ValueError):
            return {"commit": "unknown", "date": "", "subject": "", "mode": "download"}

    # -- is there something new?
    def check(self) -> dict:
        """Look at GitHub. Returns the same dict as status() with fresh information."""
        self.last["error"] = None
        try:
            if self.mode == "git":
                self._check_git()
            else:
                self._check_download()
        except UpdateError as e:
            self.last["error"] = str(e)
        self.last["checked"] = time.time()
        return self.status()

    def _check_git(self) -> None:
        branch, upstream = self._branch()
        remote, _, remote_branch = upstream.partition("/")
        _git(self.root, "fetch", "--quiet", remote, remote_branch or branch)
        behind = int(_git(self.root, "rev-list", "--count", f"HEAD..{upstream}") or 0)
        ahead = int(_git(self.root, "rev-list", "--count", f"{upstream}..HEAD") or 0)
        changes = _git(self.root, "log", "-n", "8", "--format=%s", f"HEAD..{upstream}").splitlines() if behind else []
        dirty = bool(_git(self.root, "status", "--porcelain", "--untracked-files=no"))
        full = _git(self.root, "rev-parse", upstream)
        self.last.update(behind=behind, ahead=ahead, dirty=dirty, changes=changes, latest=full[:7], full=full,
                         tests=self.checks(full) if behind else None)

    def _check_download(self) -> None:
        try:
            req = urllib.request.Request(self.api_url, headers={**UA, "Accept": "application/vnd.github.sha"})
            with urllib.request.urlopen(req, timeout=20) as r:
                latest = r.read(200).decode().strip()
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise UpdateError(f"Couldn't reach GitHub ({e}).") from None
        if not latest or len(latest) < 7 or not all(c in "0123456789abcdef" for c in latest.lower()[:40]):
            raise UpdateError("GitHub gave an answer I couldn't read.")
        mine = self.current()["commit"]
        newer = mine == "unknown" or not latest.startswith(mine)
        self.last.update(behind=1 if newer else 0, ahead=0, dirty=False, latest=latest[:7], full=latest[:40],
                         tests=self.checks(latest[:40]) if newer else None,
                         changes=["There is a newer version (I can't list what changed in a downloaded copy)."]
                         if newer else [])

    def status(self) -> dict:
        info = self.current()
        behind = self.last.get("behind", 0)
        problem = self.last.get("error")
        can = behind > 0 and not problem
        why = ""
        tests = self.last.get("tests")
        if self.mode == "git" and behind > 0 and self.last.get("dirty"):
            can, why = False, "You have changed files in this copy, so I won't overwrite them."
        elif self.mode == "git" and behind > 0 and self.last.get("ahead"):
            can, why = False, "This copy has changes that are not on GitHub, so it can't be fast-forwarded."
        elif behind > 0 and self.last.get("full") and self.last["full"] == self._bad():
            can, why = False, "This version failed its start-up check here, so I'm staying on the one that works."
        elif behind > 0 and tests != "passed":
            can, why = False, {"failed": "GitHub's tests failed for this version, so I won't install it.",
                               "pending": "Waiting for GitHub's tests on this version to finish."}.get(
                tests, "I couldn't confirm that GitHub's tests passed for this version, so I'll try again later.")
        return {"mode": self.mode, "current": info, "latest": self.last.get("latest"), "behind": behind,
                "changes": self.last.get("changes", []), "available": behind > 0, "can_update": can,
                "why_not": why, "error": problem, "checked": self.last.get("checked"), "tests": tests}

    # -- do it
    def apply(self) -> dict:
        """Bring this copy up to date. Raises UpdateError with advice if it can't."""
        self.check()
        st = self.status()
        if st["error"]:
            raise UpdateError(st["error"])
        if not st["available"]:
            return {"updated": False, "message": "Already up to date.", "current": st["current"]}
        if not st["can_update"]:
            raise UpdateError(st["why_not"] or "I can't update this copy.")
        target = self.last.get("full")
        if self.mode == "git":
            previous = _git(self.root, "rev-parse", "HEAD")
            _git(self.root, "merge", "--ff-only", "--quiet", target)  # exactly the version that was tested
            undo = lambda: _git(self.root, "reset", "--keep", "--quiet", previous)  # noqa: E731
        else:
            undo = self._apply_download()
        ok, problem = self.start_check(self.root)
        if not ok:
            undo()
            self._mark_bad(target)
            self.last.update(behind=0, changes=[])
            raise UpdateError(f"The new version failed its start-up check ({problem}), so I went back to the "
                              "previous one. I won't try that version again.")
        self.last.update(behind=0, changes=[])
        return {"updated": True, "message": "Updated.", "current": self.current()}

    def _bad(self) -> str:
        try:
            with open(os.path.join(self.root, BAD_FILE), encoding="utf-8") as f:
                return f.read().strip()
        except OSError:
            return ""

    def _mark_bad(self, sha: str | None) -> None:
        if sha:
            with open(os.path.join(self.root, BAD_FILE), "w", encoding="utf-8") as f:
                f.write(sha)

    def _apply_download(self):
        """Copy the new files in; returns a function that undoes it."""
        try:
            # exactly the version that was tested, even if something newer was pushed a second ago
            req = urllib.request.Request(self.zip_url.format(sha=self.last["full"]), headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read(MAX_ZIP + 1)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise UpdateError(f"Couldn't download the update ({e}).") from None
        if len(data) > MAX_ZIP:
            raise UpdateError("The update is bigger than I expected, so I stopped.")
        try:
            archive = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile:
            raise UpdateError("The download wasn't a valid ZIP file.") from None
        names = [n for n in archive.namelist() if n and not n.endswith("/")]
        top = names[0].split("/")[0] + "/" if names else ""
        # The project may sit in a subfolder of the repo (Opachi/opachi/...): unpack just that folder.
        sub = SUBDIR if any(n.startswith(top + SUBDIR + "opachi/") for n in names) else ""
        staged = tempfile.mkdtemp(prefix="opachi-update-")
        try:
            for name in names:  # unpack to a scratch folder first: nothing changes unless it all unpacks
                rel = name[len(top):] if name.startswith(top) else name
                if sub:
                    if not rel.startswith(sub):
                        continue  # repo files outside the project folder
                    rel = rel[len(sub):]
                target = os.path.realpath(os.path.join(staged, rel))
                if not rel or not target.startswith(os.path.realpath(staged) + os.sep):
                    continue  # a path that would escape the folder: skip it
                if rel.split("/")[0] == ".git":
                    continue
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with archive.open(name) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            backup = os.path.join(self.root, BACKUP_DIR)
            shutil.rmtree(backup, ignore_errors=True)  # only the last update can be undone
            added = []
            version = os.path.join(self.root, VERSION_FILE)
            if os.path.exists(version):
                os.makedirs(backup, exist_ok=True)
                shutil.copyfile(version, os.path.join(backup, VERSION_FILE))
            for folder, _, files in os.walk(staged):
                for file in files:
                    src = os.path.join(folder, file)
                    rel = os.path.relpath(src, staged)
                    dest = os.path.join(self.root, rel)
                    if os.path.exists(dest):  # keep the old file until the new code has started once
                        os.makedirs(os.path.dirname(os.path.join(backup, rel)), exist_ok=True)
                        shutil.copyfile(dest, os.path.join(backup, rel))
                    else:
                        added.append(dest)
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    tmp = dest + ".update"
                    shutil.copyfile(src, tmp)
                    os.replace(tmp, dest)  # one file at a time, each replaced in one step
        finally:
            shutil.rmtree(staged, ignore_errors=True)
        with open(os.path.join(self.root, VERSION_FILE), "w", encoding="utf-8") as f:
            json.dump({"commit": self.last.get("latest") or "", "date": time.strftime("%Y-%m-%d")}, f)

        def undo() -> None:
            """Put back the files this update replaced and remove the ones it added."""
            for path in added:
                try:
                    os.remove(path)
                except OSError:
                    pass
            if not os.path.exists(os.path.join(backup, VERSION_FILE)):
                try:
                    os.remove(version)
                except OSError:
                    pass
            for folder, _, files in os.walk(backup):
                for file in files:
                    src = os.path.join(folder, file)
                    dest = os.path.join(self.root, os.path.relpath(src, backup))
                    tmp = dest + ".undo"
                    shutil.copyfile(src, tmp)
                    os.replace(tmp, dest)
        return undo
