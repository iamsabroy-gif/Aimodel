"""Managing what it remembers: "Remember that ...", "Forget ...", and listing or deleting single notes."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from . import reasoning as rsn
from .reasoning import stem
from .text import keywords, split_sentences, tokenize

_POLITE = r"^\W*(?:(?:hey\s+|hi\s+)?opachi[,:]?\s+)?(?:please\s+|(?:can|could|will)\s+you\s+(?:please\s+)?)?"
_REMEMBER = re.compile(
    _POLITE + r"(?:(?:always\s+)?remember|(?:do\s+not|don['’]?t|never)\s+forget|keep\s+in\s+mind|bear\s+in\s+mind|note(?:\s+down)?|"
    r"make\s+a\s+note|take\s+a\s+note|save(?:\s+this)?|write\s+down)(?:\s+this)?\s*(?P<mark>[:,-]|\bthat\b|\bof\s+this\s*:)?\s+(?P<rest>.+)$",
    re.I | re.S)
_NOT_A_NOTE = re.compile(r"^(?:to|when|how|what|where|why|who|whom|which|if|me|us|it|this|that|him|her|them|the\s+(?:time|day|days|first\s+time)\b(?!.*\b(?:is|are)\b))\b", re.I)
_REMIND = re.compile(_POLITE + r"(?:remind\s+me\b|(?:remember|(?:do\s+not|don['’]?t)\s+(?:let\s+me\s+)?forget)\s+to\b|don['’]?t\s+let\s+me\s+forget\b|"
                     r"set\s+(?:an?\s+)?(?:alarm|reminder|timer)\b|wake\s+me\b)", re.I)
_RECALL = re.compile(_POLITE + r"(?:do\s+you\s+(?:still\s+)?remember|what\s+do\s+you\s+remember\s+(?P<what>about))\s+(?P<rest>.+?)[?.!\s]*$", re.I)
_FORGET = re.compile(
    _POLITE + r"(?:(?:forget|unlearn)(?:\s+(?:that|about))?|(?:delete|remove|erase)\s+(?:the\s+|my\s+|your\s+)?(?:notes?|facts?)\s+(?:that|about|on|from))"
    r"\s+(?P<all>everything\s+(?:(?:you\s+know\s+)?(?:about|on|in|from))\s+)?(?P<rest>.+?)[.!\s]*$", re.I | re.S)
_EVERYTHING = re.compile(r"^(?:everything|all(?:\s+of\s+it)?|all\s+(?:my\s+)?(?:notes|facts|data)|it\s+all|everything\s+you\s+know)$", re.I)
_VAGUE = re.compile(r"^(?:it|this|that|about\s+it|me|him|her|them|what\s+i\s+said)$", re.I)
_SMALL = {"i", "me", "my", "mine", "you", "your", "yours", "know", "remember", "remembered", "said", "told", "note", "fact"}


class NotebookMixin:
    """Mixed into LearningModel. Uses self.knowledge, self.shelf, self.facts and self.memories."""

    # ------------------------------------------------------------------ "Remember that ..."
    @staticmethod
    def told_to_remember(text: str) -> str | None:
        """'Please remember that my dentist is Dr Mehta' -> 'my dentist is Dr Mehta'. None when it isn't that:
        a to-do ('remember to buy milk') or a question ('remember when we met?')."""
        m = _REMEMBER.match(text.strip())
        if not m:
            return None
        rest = m.group("rest").strip()
        asked = re.match(r"^\W*(?:can|could|will)\s+you\b", text, re.I)
        if rest.endswith("?"):
            if not asked:
                return None
            rest = rest.rstrip("? ")
        if (_NOT_A_NOTE.match(rest) and not (m.group("mark") and re.match(r"if\b.+,", rest, re.I))) or len(rest.split()) < 3:
            return None
        if re.match(r"^\W*(?:note|save)\s", text, re.I) and not m.group("mark"):
            return None  # "Save water ...", "Note paper is ..." say something else
        if not (m.group("mark") or re.search(r"\d", rest) or re.match(r"(?:i|we|he|she|they)\b", rest, re.I)
                or rsn.extract_fact(rest)):
            return None  # "Remember the gate code" doesn't say what it is
        return rest[0].upper() + rest[1:]

    @staticmethod
    def asked_to_recall(text: str) -> str | None:
        """'Do you remember where my sister lives?' -> 'Where my sister lives?'; '... my sister?' -> what it knows."""
        m = _RECALL.match(text.strip())
        if not m:
            return None
        rest = m.group("rest")
        if m.group("what"):
            return f"What do you know about {rest}?"
        if re.match(r"^(?:where|when|who|what|which|how|why)\b", rest, re.I):
            return rest[0].upper() + rest[1:] + "?"
        if re.match(r"^(?:that|if|whether|me|us|it|this)\b", rest, re.I):
            return None
        return f"What do you know about {rest}?"

    def _keep_as_said(self, text: str) -> list[str]:
        """You asked for it to be remembered, so keep it even when it isn't a fact it can take apart."""
        kept = []
        for s in split_sentences(text, min_words=2):
            if s not in self._known:
                self.add_document(s, "you said")
            if s in self._known:
                kept.append(s)
        return kept

    # ------------------------------------------------------------------ "Forget ..."
    def notebook_reply(self, text: str) -> str | None:
        """Answer a request to forget something (and do it), or to be reminded (which it can't do)."""
        if _REMIND.match(text):
            return ("I can't remind you or set alarms. I can keep facts and dates for you to ask about: "
                    "try \"My flight is on 12 January\".")
        asked = re.match(r"^\W*(?:can|could|will)\s+you\b", text, re.I)
        m = _FORGET.match(text.strip().rstrip("?") if asked else text.strip())
        if not m or m.group("rest").rstrip().endswith("?"):
            return None
        rest, everything = m.group("rest").strip(" \"'“”"), bool(m.group("all"))
        if _EVERYTHING.match(rest):
            return "To erase everything I know, use \"Erase everything\" on the Brain tab. It can't be undone."
        if _VAGUE.match(rest) or re.match(r"^(?:to|how)\b", rest, re.I):
            return "Tell me what to forget, such as \"Forget my flight to Goa\"."
        sources = {k["source"] for k in self.knowledge + self.shelf}
        named = next((s for s in sources if s != "you said" and s.lower() == rest.lower()), None)
        if named:
            n = self.forget_source(named)
            return f"Forgotten: {n} {'sentence' if n == 1 else 'sentences'} from {named}."
        found = self.find_notes(rest)
        if not found:
            return "I don't have a note about that."
        if len(found) > 1 and not everything:
            listed = "\n".join("• " + self._shown(e) for e in found[:5])
            more = f"\n…and {len(found) - 5} more" if len(found) > 5 else ""
            return (f"I have {len(found)} notes about that:\n{listed}{more}\nSay which one to forget, or "
                    f"\"Forget everything about {rest}\". You can also delete them on the Teach tab.")
        self.forget_entries(found)
        if len(found) == 1:
            return "Forgotten: " + self._shown(found[0])
        return f"Forgotten: {len(found)} notes about {rsn.flip_person(rest)}."

    def _shown(self, entry: dict) -> str:
        text = entry["text"]
        return rsn.sentence(rsn.flip_person(text) if entry.get("source") == "you said" else text)

    def find_notes(self, about: str) -> list[dict]:
        """Notes that hold every meaningful word of `about`; only the exact sentence when there is one."""
        same = " ".join(tokenize(rsn.flip_person(about)))
        notes = self.knowledge + self.shelf
        exact = [e for e in notes if " ".join(tokenize(rsn.flip_person(e["text"]))) == same]
        if exact:
            return exact
        wanted = {stem(w) for w in keywords(about)} - _SMALL
        if not wanted:
            return []
        return [e for e in notes if wanted <= {stem(w) for w in tokenize(e["text"])}]

    def forget_source(self, source: str) -> int:
        """Forget everything read from one file or page."""
        found = [e for e in self.knowledge + self.shelf if e["source"] == source]
        self.forget_entries(found)
        return len(found)

    def forget_entries(self, entries: list[dict]) -> int:
        """Forget these sentences for good, with the answers that were built from them."""
        if not entries:
            return 0
        ids, texts = {id(e) for e in entries}, {e["text"] for e in entries}
        gone = texts | {rsn.state(f) for f in self.facts if f["text"] in texts} | {rsn.flip_person(t) for t in texts}
        self._remove([e for e in entries if not e.get("shelved")], shelve=False)
        self.shelf = [e for e in self.shelf if id(e) not in ids]
        for e in entries:
            if self._known.get(e["text"]) is e:
                del self._known[e["text"]]
        self._drop_answers_from(texts, gone)
        # the loose word counts are made again from what is left
        self.chain = defaultdict(Counter)
        for s in [k["text"] for k in self.knowledge] + [m["response"] for m in self.memories]:
            self.observe(s)
        left = {stem(w) for k in self.knowledge + self.shelf for w in tokenize(k["text"])}
        self.interests = Counter({w: n for w, n in self.interests.items() if w in left})
        self.last_match = None
        self.last_trace = []
        self._invalidate()
        return len(entries)

    def _drop_answers_from(self, texts: set[str], said: set[str]) -> None:
        """An answer you liked is kept as a reply. When what it was built from changes, it is out of date."""
        bare = [s.rstrip(" .!") for s in said]

        def stale(m):
            if "from" in m:
                return bool(texts & set(m["from"]))
            return any(s in m["response"] for s in bare)  # liked before this was recorded
        self.memories = [m for m in self.memories if not stale(m)]
        # nor should the writer practise on it
        self.answer_log = [a for a in self.answer_log
                           if not any(s in part for s in bare
                                      for part in (*a.get("evidence", ()), str(a.get("template", "")), str(a.get("final", ""))))]
        self.last_match = None

    def forget_taught(self, prompt: str, response: str) -> int:
        """Forget one taught or liked reply."""
        before = len(self.memories)
        self.memories = [m for m in self.memories if (m["prompt"], m["response"]) != (prompt, response)]
        self.last_match = None
        return before - len(self.memories)

    # ------------------------------------------------------------------ for the app's list
    def notes(self, about: str = "", source: str | None = None) -> list[dict]:
        """Newest first: [{"text", "shown", "source"}]."""
        wanted = {stem(w) for w in keywords(about) or tokenize(about)}
        found = [e for e in self.knowledge + self.shelf if (source is None or e["source"] == source)
                 and wanted <= {stem(w) for w in tokenize(e["text"])}]
        return [{"text": e["text"], "shown": self._shown(e), "source": e["source"]} for e in reversed(found)]

    def note_sources(self) -> list[dict]:
        return [{"source": s, "count": n}
                for s, n in Counter(e["source"] for e in self.knowledge + self.shelf).most_common()]
