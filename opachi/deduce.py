"""Answers that follow from the notes without being written in any one of them.

Brings together family relations (kin.py), ordering, amounts, dates and hours (scales.py) and rules (logic.py).
Every answer comes with the sentences it was worked out from. When nothing follows, nothing is returned and the
ordinary ways of answering carry on.
"""

from __future__ import annotations

import datetime
import re

from .kin import ROLES, Kin, _join, _merge
from .logic import Logic, key, words
from .reasoning import flip_person, is_personal, lower_first, sentence
from .scales import Scales

_NAME = r"(?:(?:Dr|Mr|Mrs|Ms)\.? )?[A-Z][\w-]*(?: [A-Z][\w-]*)?"
_CALLED = re.compile(rf"^(?P<what>(?:My|Our) [a-z]+(?: [a-z]+)?)(?:['’]s name)? is (?:called |named )?(?P<name>{_NAME})$")
_NAMES = re.compile(rf"^(?P<name>{_NAME}) is (?P<what>(?:my|our) [a-z]+(?: [a-z]+)?)$")
_NOT_NAMES = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february", "march", "april", "may",
              "june", "july", "august", "september", "october", "november", "december", "the", "it", "this", "that", "he", "she", "there", "here"}
_KEPT = re.compile(r"^(?P<a>(?:[\w'’-]+ ){0,4}[\w'’-]+) (?:is|are) (?:kept |stored |always |lying |sitting )?(?P<prep>in|inside|on) (?P<b>(?:the |my |our |a )?(?:[\w'’-]+ ){0,3}[\w'’-]+)$", re.I)
_ORDERED = re.compile(r"^(?:please )?(?:put|list|sort|order|rank|arrange)\b.+\b(?:from .+ to|by (?:age|height|price|cost|size|weight|speed|date))\b|^(?:please )?add up\b", re.I)
SHOWN = 6  # reasons said in the answer; "Why?" lists them all


class Deduction:
    def __init__(self, sentences, today: datetime.date | None = None):
        self.today = today or datetime.date.today()
        self.kin = Kin(sentences)
        self.names: dict[str, str] = dict(self.kin.aliases())  # "my dog" -> "Rex"
        self.inside: dict[str, tuple] = {}
        twice = set()
        for s in sentences:
            text = s["text"].strip().rstrip(".!")
            m = _CALLED.match(text) or _NAMES.match(text)
            if m and m["name"].lower() not in _NOT_NAMES:
                what = re.sub(r"^our ", "my ", m["what"].lower())
                if what[3:] in ROLES:
                    continue
                if self.names.get(what, m["name"]) != m["name"]:
                    twice.add(what)  # two friends: "my friend" names neither
                self.names[what] = m["name"]
        for what in twice:
            del self.names[what]
        # "My sister Priya lives in Delhi" is about Priya
        plain = [{**s, "said": s["text"].strip(), "text": self._by_name(s["text"].strip())} for s in sentences]
        self._said = {p["text"]: p["said"] for p in plain}
        aliases = {key(words(k)): key(words(v)) for k, v in self.names.items()}
        self.scales = Scales(plain, aliases, self.today)
        ages = {k: (v[0], v[1][0]) for k, v in self.scales.values["age"].items() if v[2]}
        amounts = {k: (v[0], v[3][0]) for k, v in self.scales.price.items()}
        self.logic = Logic(plain, aliases, ages, amounts, {key(words(n)) for n in self.kin.names.values() if n != "you"})
        for s in plain:
            m = _KEPT.match(s["text"].rstrip(".!"))
            if m:
                a, b = (key(words(m[x])) for x in "ab")
                self.inside.setdefault(a, (b, (s["text"], s["source"]), m["a"]))

    @staticmethod
    def _by_name(text: str) -> str:
        m = re.match(r"^(?:My|Our) (?P<role>[a-z-]+) (?P<name>[A-Z][\w-]*) (?=[a-z])", text)
        return text[m.start("name"):] if m and (m["role"] in ROLES or m["role"] in ("friend", "boss", "neighbour", "neighbor", "colleague", "dog", "cat")) else text

    @staticmethod
    def is_request(text: str) -> bool:
        """'Put them in order from tallest to shortest': a question without a question mark."""
        return bool(_ORDERED.match(text.strip()))

    def useful(self, text: str) -> bool:
        """Something to keep when it's said in chat: a rule ("If it rains, ..."), a debt, a price, a comparison,
        or whatever one of the rules already known is waiting for ("It is raining")."""
        if len(text.split()) < 3 or re.match(r"^\W*(?:please|let|tell|show|give|can|could|would|will|do|don't|what|why|how|no (?:thanks|thank|worries|problem|way|idea|one cares))\b", text, re.I) \
                or re.match(r"^\W*if\b.*,\s*(?:please\b|\w+ (?:me|us)\b)", text, re.I) or text.rstrip().endswith("?") \
                or re.search(r"\b(?:you|u)\b[^,]*\b(?:tell|help|show|give|answer|know|remember|want|think|like|stupid|wrong)\b", text, re.I):
            return False
        one = [{"text": text, "source": "you said"}]
        logic, scales = Logic(one), Scales(one, today=self.today)
        if logic.rules or logic._choices_of or any(scales.more.values()) or any(scales.same.values()) or scales.gaps or scales.price or scales.owed \
                or scales.hours or scales.days or scales.dates or any(scales.events.values()):
            return True
        waiting = {(c[0], c[1]) for r in self.logic.rules for c in r.conditions if c[0] is not None}
        return any(claim in waiting for claim in logic.claims)

    def rename(self, question: str) -> str | None:
        """'Where does my dentist work?' -> 'Where does Dr Mehta work?'"""
        if re.match(r"^\W*(?:who|what)(?:'s| is| are)\b.*\b(?:my|our) [\w -]+\W*$", question, re.I):
            return None
        out = question
        for what, name in self.names.items():
            out = re.sub(rf"\b(?:my|our) {re.escape(what[3:])}\b(?!['’-]|\s+(?:called|named))", lambda m, n=name: n, out, flags=re.I)
        return out if out != question else None

    # ------------------------------------------------------------------ answers
    def _tell(self, text: str) -> str:
        said = self._said.get(text, text)
        return sentence(flip_person(said) if is_personal(said) else said)

    def _reply(self, lead: str, proof, confidence: float, always: bool = True):
        """The answer, then the sentences it follows from."""
        proof = list(dict.fromkeys(proof))
        reasons = [self._tell(text) for text, _ in proof]
        steps = [{"kind": "evidence", "text": self._tell(text), "source": source, "sentence": self._said.get(text, text), "quoted": True}
                 for text, source in proof]
        if (len(proof) > 1 or not always) and not re.match(r"(?:(?:Probably )?(?:yes|no)\b|Your notes disagree)", lead, re.I):
            steps.append({"kind": "inference", "source": "my reasoning", "text": "So: " + lead, "quoted": True})
        if not steps:
            steps = [{"kind": "inference", "source": "my reasoning", "text": lead, "quoted": True}]
        reply = " ".join([lead] + [r for r in reasons[:SHOWN] if r.rstrip(".") not in lead]) if always or len(proof) > 1 else lead
        return reply, confidence, steps

    def answer(self, question: str):
        """(reply, confidence, steps) or None."""
        found = self.kin.answer(question)
        if found:
            return self._reply(found[0], found[1], 0.9, always=False)
        found = self.scales.answer(question)
        if found:
            return self._reply(found[0], found[1], 0.0 if found[0].startswith("Your notes disagree") else 0.9)
        return self._by_rules(question) or self._contents(question)

    def _by_rules(self, question: str):
        q = question.strip().rstrip("?").strip()
        got = self.logic.yes_no(q)
        if got:
            verdict, proof, other = got
            if verdict == "conflict":
                both = tuple(dict.fromkeys(proof.sentences + other.sentences))
                return self._reply("Your notes disagree about this.", both, 0.0)
            if not proof.sentences or not proof.sure and verdict == "no" and not proof.depth:
                return None
            lead = ("Yes." if verdict == "yes" else "No.") if proof.sure else f"Probably {verdict}."
            reply, confidence, steps = self._reply(lead, proof.sentences, 0.9 if proof.sure else 0.7)
            if not proof.depth and len(proof.sentences) == 1:
                steps = [{k: v for k, v in s.items() if k != "quoted"} for s in steps]  # plainly stated: the writer may reword it
            rule = other.sentences[-1] if other and other.depth and other.sentences else None
            if rule and not proof.depth:
                reply += f" That's an exception to: {self._tell(rule[0])}"
                steps.append({"kind": "evidence", "text": self._tell(rule[0]), "source": rule[1], "sentence": rule[0], "quoted": True})
            return reply, confidence, steps
        open_ = self.logic.undecided(q)
        if open_:
            return self._reply("I can't tell from your notes.", (open_,), 0.6)
        toks = words(q)
        if len(toks) < 2:
            return None
        if toks[0] == "why":
            got = self.logic.yes_no(" ".join(toks[1:]))
            if got and got[0] == "yes" and got[1].depth:
                reasons = [self._tell(text) for text, _ in got[1].sentences]
                _, _, steps = self._reply("", got[1].sentences, 0.9)
                first = lower_first(reasons[0], self._proper(reasons[0]))
                return "Because " + " ".join([first] + reasons[1:]), 0.9, steps
            return None
        if toks[0] in ("where", "when") and len(toks) > 2 and toks[1] in ("is", "are"):
            at = self.logic.place(toks[2:], ("in", "on", "at", "under", "behind", "inside", "near", "beside") if toks[0] == "where" else ("on", "at", "in"))
            if at:
                thing, place, proof = at
                shown = re.sub(r"^my\b", "your", self.logic.show.get(thing, thing), flags=re.I)
                return self._reply(f"{shown[:1].upper() + shown[1:]} {toks[1]} {place}.", proof.sentences, 0.9)
            return None
        if toks[0] == "who" or toks[0] == "which" and len(toks) > 3:
            rest = toks[1:] if toks[0] == "who" else toks[2:]
            kind = key([toks[1]]) if toks[0] == "which" else None
            found = self.logic.who(rest)
            if kind and kind not in ("person", "one"):
                found = [f for f in found if (f[0], ("be", kind)) in self.logic.claims]
            if found and len(found) <= 12:
                names = ["you" if s == "me" else re.sub(r"^my\b", "your", self.logic.show.get(s, s), flags=re.I) for s, _ in found]
                lead = _join(names) + "."
                return self._reply(lead[:1].upper() + lead[1:], _merge(p.sentences for _, p in found), 0.9 if all(p.sure for _, p in found) else 0.7)
        return None

    @staticmethod
    def _proper(text: str) -> set[str]:
        first = text.split(" ", 1)[0]
        return set() if first.lower() in ("the", "a", "an", "it", "your", "you", "all", "every", "no", "only", "if", "this") else {first}

    def _contents(self, question: str):
        """'What is in the bedroom?', counting what is inside the things in it."""
        m = re.match(r"^what(?:'s| is| things are| do i (?:have|keep)) (?:kept |stored )?(?:in|inside|on) (?P<b>[\w' -]+)$", question.strip().rstrip("?").strip(), re.I)
        if not m:
            return None
        place = key(words(m["b"]))
        found, deep = {}, False
        for thing in self.inside:
            proof, cur, seen = [], thing, set()
            while cur in self.inside and cur not in seen:
                seen.add(cur)
                up, src, _ = self.inside[cur]
                proof.append(src)
                if up == place:
                    found[thing] = proof
                    deep |= len(proof) > 1
                    break
                cur = up
        if not deep or len(found) > 12:
            return None
        names = []
        for t in sorted(found, key=lambda t: len(found[t])):
            said = self.inside[t][2]
            names.append(re.sub(r"^(?:my|our)\b", "your", said[0].lower() + said[1:] if said.split()[0].lower() in ("the", "a", "an", "my", "our") else said, flags=re.I))
        lead = _join(names) + "."
        return self._reply(lead[:1].upper() + lead[1:], _merge(found.values()), 0.9)
