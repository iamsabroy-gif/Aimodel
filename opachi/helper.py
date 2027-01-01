"""The models inside Opachi that do what its own code can't, such as writing, small talk, voice and photos.

Opachi answers first, from your notes and its own reasoning. The helper is asked only to write something ("write a
birthday message for my sister") or when Opachi has no answer, and its replies say so. It is never asked about your
own life or about what is safe, because a model this small makes things up. Nothing it says is learned.

The models are downloaded once, when you ask for them, and then run on this device with llama.cpp
(https://github.com/ggml-org/llama.cpp, MIT licence): one that writes, and a small one that finds your notes by meaning when the words differ. Your messages and notes are not sent anywhere.
"""

from __future__ import annotations

import atexit
import base64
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

import numpy as np

from . import verify
from .reasoning import stem
from .text import STOPWORDS

_QWEN = {"chat_template_kwargs": {"enable_thinking": False}}
# Each is a GGUF file at a fixed address, checked against its SHA-256. "memory" is what the device should have in all.
# "chat" models write and talk (you pick one), "find" looks notes up by meaning,
# "hear" and "see" are extras that turn speech and photos into text. Those need a "second" file, the part that listens or looks.
MODELS = {
    "qwen3-8b": {"role": "chat", "title": "Best, for computers", "name": "Qwen3 8B", "by": "the Qwen team at Alibaba", "licence": "Apache 2.0", "ask": _QWEN, "computer": True,
                 "url": "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf",
                 "size": 5027783488, "sha256": "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785", "memory": 15_000_000_000},
    "qwen3-4b": {"role": "chat", "title": "Smartest, slow", "name": "Qwen3 4B", "by": "the Qwen team at Alibaba", "licence": "Apache 2.0", "ask": _QWEN,
                 "url": "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q4_K_M.gguf",
                 "size": 2497281312, "sha256": "f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a", "memory": 7_000_000_000},
    "granite-1b": {"role": "chat", "title": "Recommended", "name": "Granite 4.0 1B", "by": "IBM", "licence": "Apache 2.0", "ask": {},
                   "url": "https://huggingface.co/unsloth/granite-4.0-1b-GGUF/resolve/cfdca559b6af6d2d6c443a5e51d8700ec04d67c9/granite-4.0-1b-Q4_K_M.gguf",
                   "size": 1023645792, "sha256": "ebec82f541df1fe74f9a8d1235122e6facb6098b6da2b8f7457ec292f1238d4e", "memory": 4_000_000_000},
    "qwen3-1.7b": {"role": "chat", "title": "Warmer writing", "name": "Qwen3 1.7B", "by": "the Qwen team at Alibaba", "licence": "Apache 2.0", "ask": _QWEN,
                   "url": "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf",
                   "size": 1107409472, "sha256": "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897", "memory": 5_000_000_000},
    "qwen3-0.6b": {"role": "chat", "title": "Smaller", "name": "Qwen3 0.6B", "by": "the Qwen team at Alibaba", "licence": "Apache 2.0", "ask": _QWEN,
                   "url": "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf",
                   "size": 639446688, "sha256": "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031", "memory": 2_500_000_000},
    "qwen3-asr": {"role": "hear", "title": "Voice: talk instead of typing", "name": "Qwen3-ASR 0.6B", "by": "the Qwen team at Alibaba", "licence": "Apache 2.0", "ask": {},
                  "url": "https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF/resolve/b98bf4381df3b400b929dcaff0dc83b6dafe221b/Qwen3-ASR-0.6B-Q8_0.gguf",
                  "size": 804749536, "sha256": "05c9e10cecb37f6fc0cac0e786195dba82f12c15021f0b8a09473dbf3b6f090d", "memory": 3_500_000_000,
                  "second": {"url": "https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF/resolve/b98bf4381df3b400b929dcaff0dc83b6dafe221b/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf",
                             "size": 214392544, "sha256": "3b5e371a03e7d14bc1b5a66f38ff3c5eec3a99b3f96deb72b3814da9adafb16d"}},
    "qwen3.5-2b": {"role": "see", "title": "Photos: read bills and screenshots", "name": "Qwen3.5 2B", "by": "the Qwen team at Alibaba", "licence": "Apache 2.0", "ask": _QWEN,
                   "look": "Write out all the text in this picture exactly as printed, line by line. Add nothing.",
                   "url": "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf",
                   "size": 1280835840, "sha256": "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223", "memory": 5_000_000_000,
                   "second": {"url": "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae/mmproj-F16.gguf",
                              "size": 668227264, "sha256": "7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7"}},
    "minilm": {"role": "find", "title": "", "name": "MiniLM L6", "by": "Sentence Transformers", "licence": "Apache 2.0", "ask": {},
               "url": "https://huggingface.co/second-state/All-MiniLM-L6-v2-Embedding-GGUF/resolve/544f204f2eaa2d71361ffc74d6df7170285b286a/all-MiniLM-L6-v2-Q8_0.gguf",
               "size": 25008064, "sha256": "263215c3cadd6e16740741a7624ab4cbb6c8e777688bd5331ecfbf5681c2f8ed", "memory": 0},
}
DEFAULT, FIND = "qwen3-0.6b", "minilm"


def _size(model: str) -> int:
    return MODELS[model]["size"] + MODELS[model].get("second", {}).get("size", 0)


CLOSE = 0.35  # notes less alike than this have nothing to do with the question
IDLE = 300  # seconds without a question before its memory is given back
LONGEST = 400  # tokens in one reply, about 300 words

_DO = (r"write|compose|draft|translate|rewrite|rephrase|reword|paraphrase|proofread|brainstorm|invent|make up|come up with|"
       r"continue the story|(?:give|suggest|think of|tell)(?: me| us)? (?:(?:a|an|some|another|one|two|three|four|five|ten|\d+) )?"
       r"(?:\w+ ){0,2}?(?:ideas?|names?|jokes?|story|stories|poems?|riddles?|titles?|captions?|slogans?|suggestions?|tips)")
_WRITE = re.compile(rf"^\W*(?:(?:hi|hey|hello|ok|okay|please|opachi)\b\W*)*(?:(?:can|could|would|will) you (?:please )?|please |help me (?:to )?|i (?:want|need) you to )?(?:{_DO})\b", re.I)
_KEEP = re.compile(r"^\W*(?:please )?(?:write|note|jot) (?:this |that |it )?down\b", re.I)  # "write down that ...": a note
_AGAIN = re.compile(r"^\W*(?:please )?(?:(?:can|could) you )?(?:make|turn|keep) (?:it|that|this) (?:\w+ ){0,4}\w+\W*$|^\W*(?:please )?(?:shorter|longer|simpler|funnier|again|another one|one more|"
                    r"more formal|less formal|try again|(?:translate|rewrite|rephrase) (?:it|that|this)\b.*)\W*$", re.I)
_GREETING = re.compile(r"^\W*(?:dear|hi|hello|hey)\b[^\n,:!]{0,40}[,:]\W*$", re.I)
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


# "How deep is it?" needs a note about depth, not just any length that stands near the name
_MEASURE = {"old": r"old|age|born|built|founded|formed|ago|since|dates?", "deep": r"deep|depth", "tall": r"tall|height|high|stands?|standing", "high": r"high|height|tall|elevation|altitude",
            "wide": r"wide|width|broad|across", "heavy": r"heavy|weighs?|weight|mass", "fast": r"fast|speed|per|an hour", "hot": r"hot|temperature|degrees|°", "cold": r"cold|temperature|degrees|°"}


def backed(question: str, answer: str, notes: list[str]) -> bool:
    """Is what it read out really in the notes? Every number, and nearly every word, has to be there, and in one note."""
    if not answer or re.search(r"not found|\bnot? (?:\w+ )?(?:mention|contain|provide|specif|stat|information)|notes", answer, re.I):
        return False
    claim = _telling(answer, question)
    numbers = {c for c in claim if c[0].isdigit()}
    m = re.match(r"^\W*how (\w+)", question, re.I)
    about = _MEASURE.get(m[1].lower()) if m else r"\d" if re.search(r"\btemperature\b", question, re.I) else None
    if not claim or (about == r"\d" and not numbers) or (re.match(r"^\W*where\b", question, re.I) and numbers):
        return False
    for note in notes:
        said = _telling(note, "")
        if len(claim & said) >= 0.8 * len(claim) and numbers <= said and (not about or re.search(rf"(?<!\w)(?:{about})" if about != r"\d" else about, note, re.I)):
            return verify.fit(question, answer) >= 0
    return False


def readable(text: str) -> bool:
    """A question to look up in the notes: not yes or no, which needs proof, and not about safety."""
    return asks_fact(text) and bool(re.match(r"^\W*(?:who|whom|whose|what|when|where|which|why|how)\b", text, re.I)) and not _CARE.search(text)


def _mark(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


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
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return 0


_TO = re.compile(r"^\W*(?:(?:can|could|would|will) you )?(?:please )?translate\b(?: (?:this|the following|the text|it))?\s*(?:(?:in)?to (?P<lang>[A-Za-z]+)\s*[:,-]?\s*(?P<text>.+)|"
                 r"(?P<text2>.+?) (?:in)?to (?P<lang2>[A-Za-z]+)\W*)$", re.I | re.S)


def translation(text: str) -> tuple[str, str] | None:
    """'Translate to Hindi: I am late' -> ('Hindi', 'I am late')."""
    m = _TO.match(text)
    if not m:
        return None
    said = (m["text"] or m["text2"]).strip().strip("\"'“”:")
    return ((m["lang"] or m["lang2"]).capitalize(), said) if said else None


class Helper:
    def __init__(self, folder: str, engine: str | None = None) -> None:
        self.folder = folder
        self.engine = engine or os.environ.get("OPACHI_LLAMA_SERVER") or shutil.which("llama-server")
        self.doubts: list[str] = []  # what the last draft says that you didn't
        self.partial = ""  # what it has written so far, for the app to show
        self.history: list[dict] = []
        self.error = ""
        self._todo: list[str] = []  # the models being downloaded
        self._done = 0
        self._loading = False
        self._cancel = threading.Event()
        self._lock = threading.Lock()  # one reply at a time
        self._finding = threading.Lock()  # one search at a time
        # what is running: "big" is the model that writes, "find" the small one for notes
        self._runs: dict[str, tuple[str, subprocess.Popen, str, str]] = {}  # model, process, address, key
        self._used = {"big": 0.0, "find": 0.0}
        self._vectors: dict[str, np.ndarray] | None = None
        self._speed: dict | None = None
        self._indexing = False
        atexit.register(self.stop)

    # ------------------------------------------------------------------ the files
    def path(self, model: str) -> str:
        return os.path.join(self.folder, model + ".gguf")

    def _files(self, model: str) -> list[tuple[str, dict]]:
        about = MODELS[model]
        return [(self.path(model), about)] + ([(self.path(model + ".second"), about["second"])] if "second" in about else [])

    def has(self, model: str) -> bool:
        return all(os.path.exists(path) for path, _ in self._files(model))

    def can(self, role: str) -> str | None:
        """The model on this device that can "hear" or "see"."""
        return next((k for k, m in MODELS.items() if m["role"] == role and self.has(k)), None)

    @property
    def key(self) -> str:
        """The model that writes: the one you chose."""
        return next((k for k, m in MODELS.items() if m["role"] == "chat" and self.has(k)), DEFAULT)

    @property
    def ready(self) -> bool:
        return self.has(self.key)

    def state(self) -> dict:
        memory = _memory()
        why = ("" if self.engine and os.path.exists(self.engine) else
               "This copy has no engine to run it. On a computer, install llama.cpp (it includes llama-server) and start Opachi again.")
        phone = "ANDROID_ROOT" in os.environ
        fits = [k for k, m in MODELS.items() if (not memory or memory >= m["memory"]) and not (phone and m.get("computer"))]
        if not why and not any(MODELS[k]["role"] == "chat" for k in fits) and not self.ready:
            why = "This device has too little memory for it (it needs about 3 GB)."
        choices = [{"key": k, "title": MODELS[k]["title"], "name": MODELS[k]["name"], "size": MODELS[k]["size"], "speed": self.speed(k)}
                   for k in sorted(fits, key=lambda k: MODELS[k]["title"] != "Recommended") if MODELS[k]["role"] == "chat" and not self.has(k)]
        extras = [{"key": k, "title": MODELS[k]["title"], "name": MODELS[k]["name"], "size": _size(k), "have": self.has(k)}
                  for k in fits if MODELS[k]["role"] in ("hear", "see")]
        have = [k for k in MODELS if self.has(k)]
        return {"able": not why, "why_not": why, "ready": not why and self.ready, "downloading": self._loading, "done": self._done,
                "size": sum(_size(k) for k in (self._todo if self._loading else have)),
                "models": [f"{MODELS[k]['name']} ({MODELS[k]['by']}, {MODELS[k]['licence']} licence)" for k in (self._todo if self._loading else have)],
                "speed": self.speed(self.key) if self.ready else None, "choices": choices, "extras": extras, "hears": not why and bool(self.can("hear")), "sees": not why and bool(self.can("see")), "indexing": self._indexing, "error": self.error, "partial": self.partial}

    def download(self, model: str = "") -> bool:
        """Fetch a model in the background. A download that was cut off goes on where it stopped."""
        model = model or DEFAULT
        if model not in MODELS:
            raise HelperError("I don't know that model.")
        if self._loading or self.has(model):
            return False
        for other in MODELS:  # a half-finished download of another one only takes up space
            for path, _ in self._files(other):
                if other != model and os.path.exists(path + ".part"):
                    os.remove(path + ".part")
        self._todo = [k for k in ((FIND, model) if MODELS[model]["role"] == "chat" else (model,)) if not self.has(k)]
        self._loading, self.error, self._done = True, "", 0
        self._cancel.clear()
        threading.Thread(target=self._fetch, daemon=True).start()
        return True

    def _fetch(self) -> None:
        before = 0
        try:
            os.makedirs(self.folder, exist_ok=True)
            for model in self._todo:
                for path, about in self._files(model):
                    if not os.path.exists(path):
                        self._fetch_one(path, about, before)
                    if self._cancel.is_set():
                        return
                    before += about["size"]
            if not any(MODELS[k]["role"] == "chat" for k in self._todo):
                return
            with self._lock:  # the new one replaces the one before
                self.stop("big")
                for other in MODELS:
                    if MODELS[other]["role"] == "chat" and other not in self._todo and self.has(other):
                        os.remove(self.path(other))
        except HelperError as e:
            self.error = str(e)
        except (urllib.error.URLError, OSError, ValueError) as e:
            self.error = f"The download stopped ({getattr(e, 'reason', e)}). Choose the same one again to go on where it stopped."
        finally:
            self._loading = False

    def _fetch_one(self, path: str, about: dict, before: int) -> None:
        part, size = path + ".part", about["size"]
        for attempt in range(5):  # a phone's connection drops now and then
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if shutil.disk_usage(self.folder).free < size - have + 200_000_000:
                raise HelperError(f"There isn't enough free space: it needs about {size // 1_000_000 + 200} MB.")
            try:
                if have < size:
                    self._fetch_from(part, have, about, before)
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
        if digest.hexdigest() != about["sha256"]:
            os.remove(part)
            raise HelperError("The download was damaged, so I threw it away. Please try again.")
        os.replace(part, path)

    def _fetch_from(self, part: str, have: int, about: dict, before: int) -> None:
        asked = urllib.request.Request(about["url"], headers={"User-Agent": "Opachi", **({"Range": f"bytes={have}-"} if have else {})})
        with urllib.request.urlopen(asked, timeout=30) as r:
            if have and r.status != 206:  # it sends everything again
                have = 0
            self._done = before + have
            with open(part, "ab" if have else "wb") as f:
                while not self._cancel.is_set() and have <= about["size"]:  # longer is not the file it should be
                    block = r.read(1 << 18)
                    if not block:
                        break
                    f.write(block)
                    have += len(block)
                    self._done = before + have
        if not self._cancel.is_set() and have < about["size"]:
            raise OSError("the connection was cut off")

    def cancel(self) -> None:
        self._cancel.set()

    def delete(self, model: str = "") -> None:
        """Remove one model, or all of them."""
        if model and model not in MODELS:
            raise HelperError("I don't know that model.")
        if self._loading:
            raise HelperError("It is still downloading. Cancel that first.")
        with self._lock:
            self.stop()
            for one in [model] if model else MODELS:
                for path, _ in self._files(one):
                    for file in (path, path + ".part"):
                        if os.path.exists(file):
                            os.remove(file)
            if not model:
                self.forget()
            self._done, self.error = 0, ""

    def forget(self) -> None:
        """Drop everything that came from your notes or messages."""
        with self._finding:
            self.history, self._vectors = [], None
            if os.path.exists(self._index_path):
                os.remove(self._index_path)

    # ------------------------------------------------------------------ the engine
    def _start(self, model: str) -> tuple[str, str]:
        find = MODELS[model]["role"] == "find"
        slot = "find" if find else "big"
        run = self._runs.get(slot)
        if run and run[0] == model and run[1].poll() is None:
            return run[2:]
        self.stop(slot)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        key = secrets.token_urlsafe(24)  # other apps on this device can't use it
        here = os.path.dirname(os.path.abspath(self.engine))
        env = {**os.environ, "LLAMA_API_KEY": key,
               "LD_LIBRARY_PATH": os.pathsep.join(filter(None, [here, os.environ.get("LD_LIBRARY_PATH")]))}
        threads = max(1, min(4, (os.cpu_count() or 2) - (1 if (os.cpu_count() or 2) > 2 else 0)))
        how = (["--embedding", "--pooling", "mean", "--ctx-size", "2048", "--batch-size", "2048", "--ubatch-size", "2048"] if find
               else ["--ctx-size", "4096" if "second" in MODELS[model] else "2048", "--jinja", "--cache-ram", "0"])
        if "second" in MODELS[model]:
            how += ["--mmproj", self.path(model + ".second")]
        try:
            process = subprocess.Popen(
                [self.engine, "--model", self.path(model), "--host", "127.0.0.1", "--port", str(port), "--parallel", "1", "--threads", str(threads), *how],
                cwd=here if os.access(here, os.X_OK) else None, env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            raise HelperError(f"Opachi's model can't run on this device ({e.strerror or e}).") from None
        address = f"http://127.0.0.1:{port}"
        self._runs[slot] = model, process, address, key
        end = time.time() + 180
        while time.time() < end:
            if process.poll() is not None:
                self._runs.pop(slot, None)
                raise HelperError("Opachi's model stopped while starting. This device may be short of memory.")
            try:
                with _local(f"{address}/health", timeout=5) as r:
                    if r.status == 200:
                        self._used[slot] = time.time()
                        threading.Thread(target=self._rest, args=(slot, process), daemon=True).start()
                        return address, key
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.2)
        self.stop(slot)
        raise HelperError("Opachi's model took too long to start.")

    def _rest(self, slot: str, process: subprocess.Popen) -> None:
        """Give the memory back after a while without questions."""
        lock = self._finding if slot == "find" else self._lock
        while process.poll() is None:
            time.sleep(5)
            if time.time() - self._used[slot] > IDLE and lock.acquire(blocking=False):
                try:
                    run = self._runs.get(slot)
                    if run and run[1] is process and time.time() - self._used[slot] > IDLE:
                        self.stop(slot)
                finally:
                    lock.release()

    def stop(self, slot: str | None = None) -> None:
        for name in ([slot] if slot else ["big", "find"]):
            run = self._runs.pop(name, None)
            if run and run[1].poll() is None:
                run[1].terminate()
                try:
                    run[1].wait(5)
                except subprocess.TimeoutExpired:
                    run[1].kill()

    # ------------------------------------------------------------------ hearing and seeing
    def _take_in(self, role: str, part: dict, ask: str, most: int) -> str:
        model = self.can(role)
        if not model:
            raise HelperError("Add that in Brain > Opachi's models first.")
        content = [part] + ([{"type": "text", "text": ask}] if ask else [])
        with self._lock:
            self._used["big"] = time.time()
            address, key = self._start(model)
            try:
                return self._stream(address, key, [{"role": "user", "content": content}], most, 0.0, False, 900)
            finally:
                self._used["big"] = time.time()

    def hear(self, wav: bytes) -> str:
        """What was said in a recording (16-bit WAV). Nothing is kept."""
        data = base64.b64encode(wav).decode()
        said = self._take_in("hear", {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}, "", 400)
        return re.sub(r"^.*?<asr_text>|</?asr_text>", "", said, flags=re.S).strip()

    def see(self, jpeg: bytes) -> str:
        """The text in a photo. Nothing is kept."""
        data = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
        said = self._take_in("see", {"type": "image_url", "image_url": {"url": data}}, MODELS[self.can("see")]["look"] if self.can("see") else "", 1200)
        lines = [x.strip() for x in said.splitlines() if x.strip()]
        for n in range(len(lines)):  # a photo it can't make out can send it round in circles: "New, Cele, New, Cele, ..."
            for size in range(1, 5):
                if lines[n:n + size] * 4 == lines[n:n + 4 * size]:
                    if n < 3:
                        raise HelperError("I can't read that photo. Try again closer, flatter and in better light.")
                    return "\n".join(lines[:n])
        return "\n".join(lines)

    # ------------------------------------------------------------------ finding notes by meaning
    @property
    def _index_path(self) -> str:
        return os.path.join(self.folder, "notes.npz")

    def _embed(self, texts: list[str]) -> np.ndarray:
        address, key = self._start(FIND)
        request = urllib.request.Request(address + "/v1/embeddings", json.dumps({"input": [t[:600] for t in texts]}).encode(),
                                         {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        try:
            with _local(request, timeout=120) as r:
                rows = sorted(json.load(r)["data"], key=lambda d: d["index"])
        except (urllib.error.URLError, OSError, ValueError, KeyError):
            self.stop("find")
            raise HelperError("I couldn't search your notes by meaning.") from None
        out = np.array([d["embedding"] for d in rows], dtype=np.float32)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    def index(self, texts: list[str]) -> None:
        """Work out the meaning of every note once, and drop those of notes you deleted."""
        with self._finding:
            if self._vectors is None:
                try:
                    with np.load(self._index_path) as kept:
                        self._vectors = dict(zip(kept["keys"].tolist(), kept["vectors"]))
                except (OSError, ValueError, KeyError):
                    self._vectors = {}
            wanted = {_mark(t): t for t in texts}
            gone = [k for k in self._vectors if k not in wanted]
            for k in gone:
                del self._vectors[k]
            new = [k for k in wanted if k not in self._vectors]
        for n in range(0, len(new), 16):  # let a question in between
            with self._finding:
                if self._vectors is None:  # everything was erased meanwhile
                    return
                self._used["find"] = time.time()
                self._vectors.update(zip(new[n:n + 16], self._embed([wanted[k] for k in new[n:n + 16]]).astype(np.float16)))
        with self._finding:
            if (new or gone) and self._vectors:
                keep = list(self._vectors)
                np.savez(self._index_path + ".tmp.npz", keys=np.array(keep), vectors=np.array([self._vectors[k] for k in keep]))
                os.replace(self._index_path + ".tmp.npz", self._index_path)
            elif gone and os.path.exists(self._index_path):
                os.remove(self._index_path)

    def index_soon(self, texts: list[str]) -> None:
        """The same in the background, when there is much to do."""
        if self._indexing or not (self.ready and self.has(FIND)) or not self.engine:
            return
        self._indexing = True

        def work() -> None:
            try:
                self.index(texts)
            except (HelperError, OSError):
                pass  # the word search still works
            finally:
                self._indexing = False
        threading.Thread(target=work, daemon=True).start()

    def near(self, question: str, sentences: list[dict], limit: int = 5) -> list[dict]:
        """The notes that mean something close to the question, the closest first."""
        if not self.has(FIND) or not sentences:
            return []
        known = self._vectors or {}
        missing = sum(_mark(s["text"]) not in known for s in sentences)
        if missing > 48:
            self.index_soon([s["text"] for s in sentences])
        elif missing or self._vectors is None:
            self.index([s["text"] for s in sentences])
        with self._finding:
            self._used["find"] = time.time()
            known = self._vectors or {}
            have = [(s, known[_mark(s["text"])]) for s in sentences if _mark(s["text"]) in known]
            if not have:
                return []
            scores = np.array([v for _, v in have], dtype=np.float32) @ self._embed([question])[0]
        return [have[n][0] for n in np.argsort(-scores)[:limit] if scores[n] >= CLOSE]

    def read(self, question: str, sentences: list[dict]) -> tuple[str, list[dict]] | None:
        """An answer put together from your notes alone, with the notes it came from. None unless the notes say so."""
        notes = self.near(question, sentences)
        if not notes:
            return None
        notes += [s for s in related(question, sentences, 2) if s not in notes]
        messages = [{"role": "system", "content": "Answer the question using only the notes. Reply with one short sentence that uses the words of the notes. "
                     "In the notes, \"I\" and \"my\" mean the user; call them \"you\". If the notes do not contain the answer, reply exactly: NOT FOUND."},
                    {"role": "user", "content": "Notes:\n" + "\n".join("- " + s["text"][:400] for s in notes) + "\n\nQuestion: " + question}]
        with self._lock:
            self._used["big"] = time.time()
            address, key = self._start(self.key)
            said = self._stream(address, key, messages, 80, 0.0, False)
            self._used["big"] = time.time()
        if not backed(question, said, [s["text"] for s in notes]):
            return None
        claim = _telling(said, question)
        return said, [s for s in notes if claim & _telling(s["text"], "")][:3]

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
        to = None if follow_up else translation(text)
        if to:
            system, text = f"Translate the user's text into {to[0]}. Reply with the translation only.", to[1]
        messages = [{"role": "system", "content": system}, *(self.history[-2:] if follow_up else []), {"role": "user", "content": text[:3000]}]
        with self._lock:
            self._used["big"] = time.time()
            self.partial, self.doubts = "", []
            try:
                address, key = self._start(self.key)
                if asks_fact(text) and not follow_up and not to:  # ask three times; different answers mean it is guessing
                    messages[0]["content"] += " Answer in one short sentence."
                    tries = [self._stream(address, key, messages, 60, t, False) for t in (0.0, 1.0, 1.0)]
                    self.tries = tries
                    if not agree(text, tries):
                        raise Unsure
                    said = tries[0]
                else:
                    said = self._whole(address, key, messages)
                    if _LETTER.search(text) and wants_writing(text) and not follow_up:  # check the draft against your notes
                        sources = [text, name, *notes]
                        self.doubts = unsupported(said, sources)
                        if self.doubts:
                            messages[0]["content"] += " Do not mention these, because the user did not: " + ", ".join(self.doubts) + "."
                            second = self._whole(address, key, messages)
                            if len(unsupported(second, sources)) < len(self.doubts):
                                said, self.doubts = second, unsupported(second, sources)
                    if name:
                        said = re.sub(r"\[(?:your|my) name\]", name, said, flags=re.I)
            finally:
                self._used["big"] = time.time()
                self.partial = ""
        if not said:
            raise HelperError("I couldn't come up with anything.")
        self.history = [{"role": "user", "content": text[:1000]}, {"role": "assistant", "content": said[:2000]}]
        return said

    def _whole(self, address: str, key: str, messages: list[dict]) -> str:
        """A reply that got further than "Dear Priya,". Small models now and then stop there."""
        said = ""
        for n in range(4):
            said = self._stream(address, key, messages)
            if not _GREETING.match(said):
                return said
            if n == 0:
                messages = [{**messages[0], "content": messages[0]["content"] + " Write the whole message, not just the greeting."}, *messages[1:]]
        raise HelperError("I only got as far as the greeting. Ask me again, and say what it should mention.")

    def _stream(self, address: str, key: str, messages: list[dict], most: int = LONGEST, heat: float = 0.5, show: bool = True, wait: int = 180) -> str:
        body = {"messages": messages, "stream": True, "max_tokens": most, "temperature": heat, "top_p": 0.95, "top_k": 40,
                **MODELS[self._runs["big"][0]]["ask"]}
        request = urllib.request.Request(address + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        said, cut = "", False
        model, pieces, first = self._runs["big"][0], 0, 0.0
        try:
            with _local(request, timeout=wait) as r:
                for line in r:
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    choice = (json.loads(line[6:]).get("choices") or [{}])[0]
                    more = (choice.get("delta") or {}).get("content") or ""
                    said += more
                    if more:
                        pieces += 1
                        first = first or time.time()
                    cut = cut or choice.get("finish_reason") == "length"
                    self.partial = _clean(said) if show else ""
        except (urllib.error.URLError, OSError, ValueError):
            self.stop("big")
            raise HelperError("I had to stop in the middle. This device may be short of memory.") from None
        if pieces > 20 and time.time() > first:  # remembered, to say how fast the other sizes would be here
            self._note_speed(model, pieces / (time.time() - first))
        said = _clean(said)
        return said + " …" if cut else said

    def _note_speed(self, model: str, speed: float) -> None:
        if MODELS[model]["role"] != "chat":
            return
        self._speed = {"bytes": speed * MODELS[model]["size"]}  # the time for a word grows with the size of the file
        try:
            with open(os.path.join(self.folder, "speed.json"), "w", encoding="utf-8") as f:
                json.dump(self._speed, f)
        except OSError:
            pass

    def speed(self, model: str) -> float | None:
        """Words a second this device writes with that model, going by the one it has used."""
        if self._speed is None:
            try:
                with open(os.path.join(self.folder, "speed.json"), encoding="utf-8") as f:
                    self._speed = {"bytes": float(json.load(f)["bytes"])}
            except (OSError, ValueError, KeyError, TypeError):
                self._speed = {}
        return round(0.75 * self._speed["bytes"] / MODELS[model]["size"], 1) if self._speed else None  # a word is about 1.3 pieces


def _local(request, timeout: float):
    """A request to this device, never through a proxy."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout)


def _clean(text: str) -> str:
    text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.S)
    return re.sub(r"\*\*(.+?)\*\*", r"\1", text).strip()
