"""The chat helper: a small ready-made language model for what Opachi can't do itself, such as writing and small talk.

Opachi answers first, from your notes and its own reasoning. The helper is asked only to write something ("write a
birthday message for my sister") or when Opachi has no answer, and its replies say so. It is never asked about your
own life or about what is safe, because a model this small makes things up. Nothing it says is learned.

The model (640 MB or 1.1 GB, your choice) is downloaded once, when you ask for it, and then runs on this device with llama.cpp
(https://github.com/ggml-org/llama.cpp, MIT licence). Your messages and notes are not sent anywhere.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

from .reasoning import stem
from .text import STOPWORDS

# More models can be added here: each is a GGUF file at a fixed address, checked against its SHA-256.
MODELS = {
    "qwen3-1.7b": {
        "name": "Qwen3 1.7B", "by": "the Qwen team at Alibaba", "licence": "Apache 2.0", "title": "Better",
        "url": "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf",
        "size": 1107409472, "sha256": "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897",
        "memory": 5_000_000_000,  # bytes the device should have in all; the model itself takes about 1.5 GB
        "ask": {"chat_template_kwargs": {"enable_thinking": False}},
    },
    "qwen3-0.6b": {
        "name": "Qwen3 0.6B", "by": "the Qwen team at Alibaba", "licence": "Apache 2.0", "title": "Smaller",
        "url": "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf",
        "size": 639446688, "sha256": "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
        "memory": 2_500_000_000,
        "ask": {"chat_template_kwargs": {"enable_thinking": False}},
    },
}
DEFAULT = "qwen3-0.6b"
IDLE = 300  # seconds without a question before its memory is given back
LONGEST = 400  # tokens in one reply, about 300 words

_DO = (r"write|compose|draft|translate|rewrite|rephrase|reword|paraphrase|proofread|brainstorm|invent|make up|come up with|"
       r"continue the story|(?:give|suggest|think of|tell)(?: me| us)? (?:(?:a|an|some|another|one|two|three|four|five|ten|\d+) )?"
       r"(?:\w+ ){0,2}?(?:ideas?|names?|jokes?|story|stories|poems?|riddles?|titles?|captions?|slogans?|suggestions?|tips)")
_WRITE = re.compile(rf"^\W*(?:(?:hi|hey|hello|ok|okay|please|opachi)\b\W*)*(?:(?:can|could|would|will) you (?:please )?|please |help me (?:to )?|i (?:want|need) you to )?(?:{_DO})\b", re.I)
_KEEP = re.compile(r"^\W*(?:please )?(?:write|note|jot) (?:this |that |it )?down\b", re.I)  # "write down that ...": a note
_AGAIN = re.compile(r"^\W*(?:please )?(?:(?:can|could) you )?(?:make|turn|keep) (?:it|that|this) (?:\w+ ){0,4}\w+\W*$|^\W*(?:please )?(?:shorter|longer|simpler|funnier|again|another one|one more|"
                    r"more formal|less formal|try again|(?:translate|rewrite|rephrase) (?:it|that|this)\b.*)\W*$", re.I)
_MINE = re.compile(r"\b(?:i|me|my|mine|we|us|our|ours|i'm|i've|i'll)\b", re.I)
_ASKS = re.compile(r"\?\s*$|^\W*(?:who|what|when|where|which|why|how|is|are|was|were|do|does|did|can|could|should|may|must|will|would|has|have|had|whose)\b", re.I)
_CARE = re.compile(r"\b(?:safe|safely|dangerous|poison\w*|toxic|dos(?:e|es|age)|tablets?|pills?|medicines?|medication|drugs?|paracetamol|ibuprofen|aspirin|antibiotics?|insulin|overdose|"
                   r"bleach|ammonia|suicid\w*|kill|self-harm|chest pain|bleed\w*|pregnan\w*|symptoms?|diagnos\w*|cure|treat(?:ment)?|vaccin\w*|legal|lawsuit|invest\w*|loan)\b", re.I)
_MAY = re.compile(r"^\W*(?:can|could|may|should|must|is it (?:ok|okay|fine|alright|all right)) (?:i|we|you|my|babies|children|kids|dogs?|cats?|someone|people|it)\b", re.I)


_TITLES = {"Mr", "Mrs", "Ms", "Dr", "Miss", "Prof", "Sir", "I"}
_FILLER = {"dr", "mr", "mrs", "ms", "prof", "professor", "sir", "new", "novel", "book", "written", "wrote", "author", "known", "called", "located", "city", "country",
           "famous", "first", "born", "built", "founded", "discovered", "invented", "created", "people", "approximately", "about", "around", "fictional", "character"}
_NUMBERS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


class HelperError(Exception):
    """Something the person should read."""


class Unsure(HelperError):
    """It gave different answers to the same question, so none of them is worth showing."""


def wants_writing(text: str) -> bool:
    return bool(_WRITE.match(text)) and not _KEEP.match(text)


def follows_up(text: str) -> bool:
    return bool(_AGAIN.match(text))


def may_try(text: str) -> bool:
    """A question Opachi could not answer: may the helper? Not about your life, and not where a wrong answer hurts."""
    if _CARE.search(text) or _MAY.match(text):
        return False
    return not (_ASKS.search(text) and _MINE.search(text))


def asks_fact(text: str) -> bool:
    """A question with a right and a wrong answer, as opposed to chat or writing."""
    return bool(_ASKS.search(text)) and not wants_writing(text) and not re.search(r"\byou(?:r|rs|rself)?\b", text, re.I)


def known_subject(text: str, sentences: list[dict]) -> dict | None:
    """A note about something the question names ("Mr Shah", "Goa"). Your notes decide there, so the helper may not guess."""
    text = re.sub(r"['’]s\b", "", text)
    names = {w for w in re.findall(r"(?<=[\w,] )[A-Z][\w'-]+", text) if w.lower() not in STOPWORDS and w not in _TITLES}
    for s in sentences:
        if names & set(re.findall(r"[A-Z][\w-]+", s["text"])):
            return s
    return None


def _telling(answer: str, question: str) -> set[str]:
    """The words of an answer that were not in the question: what it claims."""
    asked = {stem(w) for w in re.findall(r"\w+", question.lower())}
    words = re.findall(r"\w+", re.sub(r"(?<=\d),(?=\d)", "", answer.lower()))
    said = {stem(_NUMBERS.get(w, w)) for w in words if w not in STOPWORDS and w not in _FILLER and (len(w) > 1 or w.isdigit())}
    return {w for w in said - asked if not (len(w) > 3 and any(a.startswith(w) for a in asked))}  # "Brastov" says nothing about Brastovia


def _names(answer: str, question: str) -> set[str]:
    """The last word of each name in an answer: surnames and places."""
    runs = re.findall(r"(?<![.!?] )(?<!^)\b[A-Z][\w'-]+(?: (?:[A-Z]\.? )*[A-Z][\w'-]+)*", answer)
    return {r.split()[-1].lower() for r in runs} - {w.lower() for w in re.findall(r"[\w'-]+", question)} - _FILLER


def agree(question: str, answers: list[str]) -> bool:
    """Do all the answers claim the same thing? A model that is making something up says something else each time."""
    claims = [_telling(a, question) for a in answers]
    if not all(claims) or any(re.search(r"\b(?:don't know|not sure|no (?:record|information)|don't have|not aware|cannot|unable)\b", a, re.I) for a in answers):
        return False
    names = [_names(a, question) for a in answers]
    if all(names) and not set.intersection(*names):  # the same first name is not the same person
        return False
    shared = set.intersection(*claims)
    return bool(shared) and len(shared) >= 0.6 * min(len(c) for c in claims)


_LETTER = re.compile(r"\b(?:message|e-?mail|letter|note|text|reply|whatsapp|sms|invitation|invite|card|reminder|application|complaint|apology)\b", re.I)
_USUAL = set("""birthday christmas diwali eid holi new year happy merry regards best thank thanks subject whatsapp congratulations leave request
    kind sincerely hi hello dear hey good morning evening afternoon name your warm wishes love yours truly faithfully sir madam ma'am team mr mrs ms dr
    i i'm i'll i've i'd english hindi french""".split())


def unsupported(draft: str, sources: list[str]) -> list[str]:
    """Names, numbers, days and times in a message that came neither from your request nor from your notes."""
    known = {stem(_NUMBERS.get(w, w)) for s in sources for w in re.findall(r"\w+", s.lower())}
    found = re.findall(r"\b\d[\d:.,]*\d\b|\b\d\b", draft)
    for line in draft.splitlines():
        if re.match(r"\W*subject\b", line, re.I):
            continue
        for run in re.finditer(r"\b[A-Z][\w'’-]*", line):
            starts = not line[:run.start()].strip() or re.search(r"[.!?:,\]\n–—-]\W*$|[^\w\s,'’]\s*$", line[:run.start()])
            if not starts or re.match(r"(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day$", run[0]):
                found.append(run[0])
    return [w for w in dict.fromkeys(found) if w.lower().replace("’", "'") not in _USUAL
            and not all(stem(_NUMBERS.get(p, p)) in known for p in re.findall(r"\w+", w.lower()))]


_ASKING = (r"(?:write|translate|give me|tell me) (?:a|an|this|some|\w+) \w+|(?:who|whom|whose|what|when|where|which|why|how)(?: \w+){0,2}? (?:is|are|was|were|do|does|did|can|could|should|will|would|has|have|had|may|must)\b|who \w+s\b|who wrote\b|"
           r"(?:is|are|was|were|do|does|did|can|could|should|will|would|has|have|had|may|must) (?:i|you|we|he|she|it|they|the|a|an|my|our|his|her|their|there|this|that|[A-Z]\w+)\b")


def split_question(text: str) -> list[str]:
    """'Where does my sister live and when does the insurance expire?' is two questions. Anything else stays whole."""
    parts = []
    for one in re.split(r"(?<=\?)\s+", text.strip()):
        parts += re.split(rf"(?:,? and (?:also )?|, )(?=(?i:{_ASKING.replace('[A-Z]', '(?-i:[A-Z])')}))", one)
    parts = [p.strip(" ,?.") for p in parts if p.strip(" ,?.")]
    if not 2 <= len(parts) <= 5 or not all(re.match(rf"(?i:{_ASKING.replace('[A-Z]', '(?-i:[A-Z])')})", p) and len(p.split()) >= 3 for p in parts):
        return [text]
    return [p[0].upper() + p[1:] + "?" for p in parts]


def related(text: str, sentences: list[dict], limit: int = 5) -> list[dict]:
    """The notes that share the most telling words with what was asked."""
    asked = {stem(w) for w in re.findall(r"[a-z']+", text.lower()) if w not in STOPWORDS and not re.fullmatch(_DO, w)}
    asked -= {stem(w) for w in ("message", "poem", "story", "email", "letter", "note", "short", "line", "about", "please", "word", "words", "say", "ask", "asking", "thank", "tell")}
    counts: dict[str, int] = {}
    hits = []
    for s in sentences:
        both = asked & {stem(w) for w in re.findall(r"[a-z']+", s["text"].lower())}
        if both and len(s["text"]) < 300:
            hits.append((both, s))
            for w in both:
                counts[w] = counts.get(w, 0) + 1
    hits.sort(key=lambda h: -sum(1 / counts[w] for w in h[0]))  # a rare word says more than a common one
    return [s for _, s in hits[:limit]]


def _memory() -> int:
    """Bytes of memory in this device, or 0 if it won't say."""
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            return int(re.search(r"MemTotal:\s+(\d+)", f.read())[1]) * 1024
    except (OSError, TypeError, ValueError):
        return 0


class Helper:
    def __init__(self, folder: str, engine: str | None = None, model: str = DEFAULT) -> None:
        self.folder = folder
        self.choose(next((k for k in MODELS if os.path.exists(os.path.join(folder, k + ".gguf"))),
                         next((k for k in MODELS if os.path.exists(os.path.join(folder, k + ".gguf.part"))), model)))
        self.engine = engine or os.environ.get("OPACHI_LLAMA_SERVER") or shutil.which("llama-server")
        self.doubts: list[str] = []  # what the last draft says that you didn't
        self.partial = ""  # what it has written so far, for the app to show
        self.history: list[dict] = []
        self.error = ""
        self._done = 0
        self._loading = False
        self._cancel = threading.Event()
        self._lock = threading.Lock()  # one reply at a time
        self._run: tuple[subprocess.Popen, str, str] | None = None  # process, address, key
        self._used = 0.0
        atexit.register(self.stop)

    def choose(self, model: str) -> None:
        self.key, self.about = model, MODELS[model]
        self.path = os.path.join(self.folder, model + ".gguf")

    # ------------------------------------------------------------------ the file
    def state(self) -> dict:
        memory = _memory()
        why = ("" if self.engine and os.path.exists(self.engine) else
               "This copy has no engine to run it. On a computer, install llama.cpp (it includes llama-server) and start Opachi again.")
        fits = [k for k, m in MODELS.items() if not memory or memory >= m["memory"]]
        if not why and not fits and not self.ready:
            why = "This device has too little memory for it (it needs about 3 GB)."
        choices = [{"key": k, "title": MODELS[k]["title"], "name": MODELS[k]["name"], "size": MODELS[k]["size"]} for k in fits]
        return {"able": not why, "why_not": why, "ready": not why and self.ready, "downloading": self._loading, "done": self._done,
                "size": self.about["size"], "name": self.about["name"], "by": self.about["by"], "licence": self.about["licence"],
                "choices": choices, "error": self.error, "partial": self.partial}

    @property
    def ready(self) -> bool:
        return not self._loading and os.path.exists(self.path)

    def download(self, model: str = "") -> bool:
        """Fetch the model in the background. A download that was cut off goes on where it stopped."""
        if self._loading or self.ready:
            return False
        if model:
            if model not in MODELS:
                raise HelperError("I don't know that model.")
            self.choose(model)
            for other in MODELS:  # a half-finished download of the other one only takes up space
                if other != model and os.path.exists(os.path.join(self.folder, other + ".gguf.part")):
                    os.remove(os.path.join(self.folder, other + ".gguf.part"))
        self._loading, self.error = True, ""
        self._cancel.clear()
        threading.Thread(target=self._fetch, daemon=True).start()
        return True

    def _fetch(self) -> None:
        part = self.path + ".part"
        try:
            os.makedirs(self.folder, exist_ok=True)
            for attempt in range(5):  # a phone's connection drops now and then
                have = os.path.getsize(part) if os.path.exists(part) else 0
                if shutil.disk_usage(self.folder).free < self.about["size"] - have + 200_000_000:
                    raise HelperError(f"There isn't enough free space: it needs about {self.about['size'] // 1_000_000 + 200} MB.")
                try:
                    if have < self.about["size"]:
                        self._fetch_from(part, have)
                    break
                except (urllib.error.URLError, OSError) as e:
                    if self._cancel.is_set() or attempt == 4 or getattr(e, "errno", None) == 28:
                        raise
                    self._cancel.wait(2 * (attempt + 1))
            if self._cancel.is_set():
                return
            digest = hashlib.sha256()
            with open(part, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != self.about["sha256"]:
                os.remove(part)
                raise HelperError("The download was damaged, so I threw it away. Please try again.")
            os.replace(part, self.path)
        except HelperError as e:
            self.error = str(e)
        except (urllib.error.URLError, OSError, ValueError) as e:
            self.error = f"The download stopped ({getattr(e, 'reason', e)}). Tap Download to go on where it stopped."
        finally:
            self._loading = False

    def _fetch_from(self, part: str, have: int) -> None:
        self._done = have
        asked = urllib.request.Request(self.about["url"], headers={"User-Agent": "Opachi", **({"Range": f"bytes={have}-"} if have else {})})
        with urllib.request.urlopen(asked, timeout=30) as r:
            if have and r.status != 206:  # it sends everything again
                have = self._done = 0
            with open(part, "ab" if have else "wb") as f:
                while not self._cancel.is_set():
                    block = r.read(1 << 18)
                    if not block:
                        break
                    f.write(block)
                    self._done += len(block)
                    if self._done > self.about["size"]:
                        break  # not the file it should be; the check below says so
        if not self._cancel.is_set() and self._done < self.about["size"]:
            raise OSError("the connection was cut off")

    def cancel(self) -> None:
        self._cancel.set()

    def delete(self) -> None:
        if self._loading:
            raise HelperError("It is still downloading. Cancel that first.")
        with self._lock:
            self.stop()
            for path in (self.path, self.path + ".part"):
                if os.path.exists(path):
                    os.remove(path)
            self._done, self.error, self.history = 0, "", []

    # ------------------------------------------------------------------ the engine
    def _start(self) -> tuple[str, str]:
        if self._run and self._run[0].poll() is None:
            return self._run[1:]
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        key = secrets.token_urlsafe(24)  # other apps on this device can't use it
        here = os.path.dirname(os.path.abspath(self.engine))
        env = {**os.environ, "LLAMA_API_KEY": key,
               "LD_LIBRARY_PATH": os.pathsep.join(filter(None, [here, os.environ.get("LD_LIBRARY_PATH")]))}
        threads = max(1, min(4, (os.cpu_count() or 2) - (1 if (os.cpu_count() or 2) > 2 else 0)))
        try:
            process = subprocess.Popen(
                [self.engine, "--model", self.path, "--host", "127.0.0.1", "--port", str(port), "--ctx-size", "2048",
                 "--parallel", "1", "--threads", str(threads), "--jinja", "--cache-ram", "0"],
                cwd=here if os.access(here, os.X_OK) else None, env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            raise HelperError(f"The chat helper can't run on this device ({e.strerror or e}).") from None
        self._run = process, f"http://127.0.0.1:{port}", key
        end = time.time() + 120
        while time.time() < end:
            if process.poll() is not None:
                self._run = None
                raise HelperError("The chat helper stopped while starting. This device may be short of memory.")
            try:
                with _local(f"{self._run[1]}/health", timeout=5) as r:
                    if r.status == 200:
                        threading.Thread(target=self._rest, args=(process,), daemon=True).start()
                        return self._run[1:]
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.2)
        self.stop()
        raise HelperError("The chat helper took too long to start.")

    def _rest(self, process: subprocess.Popen) -> None:
        """Give the memory back after a while without questions."""
        while process.poll() is None:
            time.sleep(5)
            if time.time() - self._used > IDLE and self._lock.acquire(blocking=False):
                try:
                    if self._run and self._run[0] is process and time.time() - self._used > IDLE:
                        self.stop()
                finally:
                    self._lock.release()

    def stop(self) -> None:
        run, self._run = self._run, None
        if run and run[0].poll() is None:
            run[0].terminate()
            try:
                run[0].wait(5)
            except subprocess.TimeoutExpired:
                run[0].kill()

    # ------------------------------------------------------------------ asking it
    def reply(self, text: str, notes: list[str] = (), follow_up: bool = False, name: str = "") -> str:
        """What the helper writes for `text`. `notes` are the person's own facts it may use."""
        system = "You are Opachi, a friendly and helpful assistant. Keep replies short and in plain text."
        if wants_writing(text) or follow_up:
            system += " When asked to write, rewrite or translate something, reply with the finished text only."
        if name:
            system += f" The user's name is {name}."
        if notes:
            system += ("\nThe user wrote these notes, where \"I\" and \"my\" mean the user. Use only what helps and add no other facts about them:\n"
                       + "\n".join("- " + n for n in notes))
        messages = [{"role": "system", "content": system}, *(self.history[-2:] if follow_up else []), {"role": "user", "content": text[:3000]}]
        with self._lock:
            self._used = time.time()
            self.partial, self.doubts = "", []
            try:
                address, key = self._start()
                if asks_fact(text) and not follow_up:  # ask three times; different answers mean it is guessing
                    messages[0]["content"] += " Answer in one short sentence."
                    tries = [self._stream(address, key, messages, 60, t, False) for t in (0.0, 1.0, 1.0)]
                    self.tries = tries
                    if not agree(text, tries):
                        raise Unsure
                    said = tries[0]
                else:
                    said = self._stream(address, key, messages)
                    if _LETTER.search(text) and wants_writing(text) and not follow_up:  # check the draft against your notes
                        sources = [text, name, *notes]
                        self.doubts = unsupported(said, sources)
                        if self.doubts:
                            messages[0]["content"] += " Do not mention these, because the user did not: " + ", ".join(self.doubts) + "."
                            second = self._stream(address, key, messages)
                            if len(unsupported(second, sources)) < len(self.doubts):
                                said, self.doubts = second, unsupported(second, sources)
                    if name:
                        said = re.sub(r"\[(?:your|my) name\]", name, said, flags=re.I)
            finally:
                self._used = time.time()
                self.partial = ""
        if not said:
            raise HelperError("The chat helper had nothing to say.")
        self.history = [{"role": "user", "content": text[:1000]}, {"role": "assistant", "content": said[:2000]}]
        return said

    def _stream(self, address: str, key: str, messages: list[dict], most: int = LONGEST, heat: float = 0.5, show: bool = True) -> str:
        body = {"messages": messages, "stream": True, "max_tokens": most, "temperature": heat, "top_p": 0.95, "top_k": 40,
                **self.about["ask"]}
        request = urllib.request.Request(address + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        said, cut = "", False
        try:
            with _local(request, timeout=180) as r:
                for line in r:
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    choice = (json.loads(line[6:]).get("choices") or [{}])[0]
                    said += (choice.get("delta") or {}).get("content") or ""
                    cut = cut or choice.get("finish_reason") == "length"
                    self.partial = _clean(said) if show else ""
        except (urllib.error.URLError, OSError, ValueError):
            self.stop()
            raise HelperError("The chat helper stopped in the middle. This device may be short of memory.") from None
        said = _clean(said)
        return said + " …" if cut else said


def _local(request, timeout: float):
    """A request to this device, never through a proxy."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout)


def _clean(text: str) -> str:
    text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.S)
    return re.sub(r"\*\*(.+?)\*\*", r"\1", text).strip()
