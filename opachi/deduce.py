"""Answers that follow from the notes without being written in any one of them.

Brings together family relations (kin.py), ordering, amounts, dates and hours (scales.py) and rules (logic.py).
Every answer comes with the sentences it was worked out from. When nothing follows, nothing is returned and the
ordinary ways of answering carry on.
"""

from __future__ import annotations

import datetime
import re

from . import kinds
from .advice import Advice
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
        self._capitals: dict[str, list] = {}  # "The capital of France is Paris": Paris is a city
        for s in sentences:
            m = re.match(r"^The (?:\w+ )?capital(?: city)? of .+ is ([A-Z][^,.]*)\.?$", s["text"].strip())
            if m:
                self._capitals.setdefault(key(words(m[1])), []).append((s["text"].strip(), s["source"]))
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
        self._guessed = {p["text"] for p in plain if p.get("guess")}  # "It is ..." with the name filled in, which can be wrong
        aliases = {key(words(k)): key(words(v)) for k, v in self.names.items()}
        self.advice = Advice([p for p in plain if not p.get("guess")])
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
        found = self.advice.answer(question)
        if found:
            reply, confidence, proof = found
            reply = re.sub(r"^(Yes|No|It depends)\. .*", r"\1.", reply, flags=re.S)
            _, _, steps = self._reply("", proof, confidence)
            said = " ".join(self._tell(t) for t, _ in proof)
            return (f"{reply} {said}" if reply in ("Yes.", "No.", "It depends.") else said), confidence, [s for s in steps if s["kind"] == "evidence"]
        return self._by_rules(question) or self._other_kind(question) or self._contents(question)

    # -- "Is India a fruit?"
    def _named_kinds(self, name: str) -> list[tuple[str, tuple]]:
        """[(kind word, proof)]: everything known about what this is."""
        out = []
        for (_, pred), claim in self.logic._claims_of(name):
            pred = pred[1:] if pred[0] == "past" else pred
            if pred[0] != "be" or len(pred) < 2 or True not in claim or claim[True].depth or not claim[True].sentences or claim[True].sentences[0][0] in self._guessed:
                continue
            word = kinds.noun(pred[1:])
            if not kinds.known(word):
                continue
            # the sentence itself must say so: "<name> is a ... country"
            said = re.search(rf"^(?:the |an? |my |our )?{re.escape(name.replace('my ', '', 1))}(?:s|es)?\b[^,.]{{0,40}}? (?:is|are|was|were) ((?:[\w'’-]+,? ){{0,6}}?){word}(?:s|es)?\b",
                             claim[True].sentences[0][0], re.I)
            if said and kinds.noun([w for w in words(said[1]) if w != ","] + [word]) == word:
                out.append(("person" if word in ROLES else word, claim[True].sentences))
        last = name.split()[-1]
        if kinds.known(last):
            out.append((last, ()))
        if not out and name in {key(words(n)) for n in self.kin.names.values()}:
            out.append(("person", ()))
        for text, source in self._capitals.get(name, ()):
            out.append(("city", ((text, source),)))
        return out

    def _other_kind(self, question: str):
        """No, when what it is rules out what was asked: a country is not a fruit."""
        toks = words(question.strip().rstrip("?").strip())
        if len(toks) < 3 or toks[0] not in ("is", "are", "was", "were") or "not" in toks:
            return None
        rest = toks[1:]
        for k in range(len(rest) - 1, 0, -1):
            name = self.scales.thing(" ".join(rest[:k]), add=False)
            options = [key(o.split()) for o in " ".join(rest[k:]).split(" or ")]
            if rest[k] not in ("a", "an", "the") and toks[0] not in ("are", "were") or any(o == name for o in options):
                continue
            asked = [kinds.noun(o.split()) for o in options]
            if not all(kinds.known(a) for a in asked) or any(len(o.split()) > 3 for o in options):
                continue
            facts = self._named_kinds(name)
            if not facts:
                continue
            open_ = [a for a in asked if kinds.senses(name) & kinds._KIND[a] or not all(kinds.rules_out(f, a) for f, _ in facts)]
            if open_ and not (len(asked) > 1 and len(open_) == 1 and open_[0] in [f for f, _ in facts]):
                return None
            is_a, proof = next((f for f in facts if f[0] in open_), None) or next((f for f in facts if f[1]), facts[0])
            shown = " ".join(re.findall(r"[\w'’.-]+", question)[1:k + 1])  # as you wrote it, with capitals from the notes
            written = self.logic.show.get(name, "")
            if shown.islower() and written.lower().endswith(shown.split(" ", 1)[-1]) and not kinds.known(name.split()[-1]):
                shown = re.sub(re.escape(shown.split(" ", 1)[-1]) + "$", lambda _: written[-len(shown.split(" ", 1)[-1]):], shown)
            shown = re.sub(r"^(?:my|our)\b", "your", shown, flags=re.I)
            other = next(a for a in asked if a not in open_)
            many = toks[0] in ("are", "were")
            if name.split()[-1] == is_a:  # "Is a dog a fruit?"
                fact = f"{shown} {toks[0]} not {'' if many else kinds.article(other) + ' '}{rest[-1] if many else other}"
            else:
                fact = f"{shown} {toks[0]} {kinds.article(is_a)} {is_a}, not {kinds.article(other)} {other}"
            lead = ("" if open_ else "No. ") + fact[0].upper() + fact[1:] + "."
            steps = [{"kind": "evidence", "text": self._tell(t), "source": s, "sentence": self._said.get(t, t), "quoted": True} for t, s in proof]
            steps.append({"kind": "inference", "source": "my reasoning", "text": kinds.why(is_a, other).capitalize() + ".", "quoted": True})
            return lead, 0.9, steps
        return None

    def _by_rules(self, question: str):
        q = question.strip().rstrip("?").strip()
        got = self.logic.yes_no(q)
        if got:
            verdict, proof, other = got
            if verdict == "yes" and proof.sentences and all(t in self._guessed for t, _ in proof.sentences):
                ruled_out = self._other_kind(question)
                if ruled_out:
                    return ruled_out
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
