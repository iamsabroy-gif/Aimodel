"""Deduction from rules: "All mammals are warm-blooded", "If it rains, the match is cancelled",
"Only members can enter", "The key is in the drawer or in the car".

Every sentence becomes a claim about one thing ("Moby is a whale"), a rule that holds for anything of a
kind, a condition, or a choice between claims. New claims are worked out from these until nothing new
follows. Each one remembers the sentences it came from, so an answer can always show its reasons, and a
question whose answer does not follow is left alone.

Two strengths are kept apart: what must follow ("All whales ...") and what usually follows ("Birds can
fly"), which gives way to anything more direct ("Penguins cannot fly").
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass

from .claims import unreal
from .reasoning import VERB_FORMS, stem

BE = {"is", "are", "am", "was", "were", "be"}
MODAL = {"can", "could", "may", "must", "should", "will", "would"}
DO = {"do", "does", "did"}
HAVE = {"has", "have", "had"}
_ARTICLES = {"a", "an", "the", "any", "some"}
_FILLER = {"also", "always", "very", "now", "currently", "really", "quite", "both", "either", "just", "then", "already", "still"}
_ANYONE = {"anyone", "anybody", "everyone", "everybody", "someone", "somebody", "whoever", "you", "one"}
_PEOPLE = {"person", "people", "human"}
_HE = {"they", "he", "she", "it", "you", "them", "one"}
_HUMAN = {"person", "human", "man", "woman", "boy", "girl", "child", "adult", "member", "teacher", "doctor", "student", "pupil",
          "friend", "driver", "cook", "baker", "nurse", "engineer", "lawyer", "manager", "customer", "employee", "graduate",
          "citizen", "teenager", "parent", "player", "guest", "visitor", "plumber", "dentist", "pensioner", "senior"}
_IRREGULAR = {"children": "child", "people": "person", "men": "man", "women": "woman", "mice": "mouse", "feet": "foot",
              "teeth": "tooth", "geese": "goose", "wolves": "wolf", "knives": "knife", "leaves": "leaf", "lives": "life"}
_OPPOSITE = {"off": "on", "closed": "open", "shut": "open", "unlocked": "locked", "dead": "alive", "absent": "present",
             "false": "true", "unsafe": "safe", "unhappy": "happy", "impossible": "possible", "empty": "full", "asleep": "awake",
             "invalid": "valid", "illegal": "legal", "unavailable": "available"}
_ONE_WAY = {"full", "happy", "awake", "safe"}  # "not empty" is not "full": only X -> not Y holds
_CONTRACTED = [(r"\bcannot\b", "can not"), (r"\bcan['’]t\b", "can not"), (r"\bwon['’]t\b", "will not"), (r"n['’]t\b", " not"),
               (r"\b(it|he|she|that|there)['’]s\b", r"\1 is"), (r"\bi['’]m\b", "i am"), (r"\b(you|we|they)['’]re\b", r"\1 are")]
_PREP = {"in", "on", "at", "under", "behind", "inside", "near", "beside", "above", "below", "with", "by"}
_LIMIT = re.compile(
    r"\b(?:(?P<op>over|above|older than|more than|exceeding|under|below|younger than|less than|at least|at most|up to|aged|aged over|aged under)\s+)"
    r"(?P<cur>rs\.?\s*|₹\s*|\$\s*|€\s*|£\s*)?(?P<num>\d[\d,]*(?:\.\d+)?)(?:\s+(?P<unit>rupees|dollars|euros|pounds|years old|years of age|years))?"
    r"(?P<tail>\s+or\s+(?:over|older|above|more|under|younger|below|less))?\b|"
    r"\b(?P<num2>\d+)\s+(?:years old\s+)?or\s+(?P<tail2>over|older|above|under|younger|below)\b", re.I)


# everyday verbs the fact reader does not need: base, then its other forms (past ones first)
_VERBS = dict(VERB_FORMS)
for _line in """get got gets|go went goes|come came comes|break broke breaks broken|pay paid pays|win won wins|lose lost loses|
buy bought buys|sell sold sells|wear wore wears|drive drove drives|sleep slept sleeps|cost costs|need needed needs|want wanted wants|
love loved loves|hate hated hates|enter entered enters|join joined joins|attend attended attends|receive received receives|
wake woke wakes|stop stopped stops|open opened opens|close closed closes|start started starts|travel travelled travels|
bark barked barks|swim swam swims|fly flew flies|walk walked walks|sing sang sings|speak spoke speaks|know knew knows|
help helped helps|visit visited visits|borrow borrowed borrows|sign signed signs|cook cooked cooks|bring brought brings|
take took takes|steal stole steals|escape escaped escapes|arrive arrived arrives|pass passed passes|fail failed fails|
keep kept keeps|send sent sends|require required requires|belong belonged belongs|smell smelled smells|stay stayed stays""".replace("\n", "").split("|"):
    for _w in _line.split():
        _VERBS.setdefault((_w,), _line.split()[0])


def words(text: str) -> list[str]:
    low = text.strip().lower().rstrip(".!?").strip()
    for pattern, full in _CONTRACTED:
        low = re.sub(pattern, full, low)
    return re.findall(r"[a-z0-9$₹€£][\w'’:.-]*[\w]|[a-z0-9]|,", low)


def one(word: str) -> str:
    return _IRREGULAR.get(word) or stem(word)


def _verb(word: str) -> str:
    form = _VERBS.get((word,))
    return form if form else one(word)


def _is_verb(word: str) -> bool:
    return word in BE or word in MODAL or word in DO or word in HAVE or (word,) in _VERBS


def key(toks: list[str]) -> str:
    """One spelling for a thing: 'the red boxes' -> 'red box', 'my dog' -> 'my dog', 'I' -> 'me'."""
    toks = [t for t in toks if t != ","]
    while toks and toks[0] in _ARTICLES | {"this", "that", "these", "those", "all", "every", "each"}:
        toks = toks[1:]
    if toks in (["i"], ["me"]):
        return "me"
    return " ".join([("my" if t == "our" else t) for t in toks[:-1]] + [one(t) for t in toks[-1:]])


def predicate(toks: list[str]) -> tuple[tuple, bool] | None:
    """What is claimed, with its words in one form, and whether it is denied.
    ['is', 'not', 'a', 'member'] -> (('be', 'member'), False)"""
    toks = [t for t in toks if t != "," and t not in _FILLER]
    yes = True
    if "not" in toks or "never" in toks:
        yes = (toks.count("not") + toks.count("never")) % 2 == 0
        toks = [t for t in toks if t not in ("not", "never")]
    past = False
    while toks and toks[0] in DO | {"will", "would"}:
        past |= toks[0] == "did"
        toks = toks[1:]
    if not toks or len(toks) > 12:
        return None
    first, rest = toks[0], toks[1:]
    if first in BE:
        past |= first in ("was", "were")
        if rest[:2] in (["able", "to"], ["allowed", "to"], ["permitted", "to"]):
            first, rest = "can", rest[2:]
        elif rest[:1] == ["unable"]:
            first, rest, yes = "can", rest[2:], not yes
        elif rest and len(rest[0]) > 5 and rest[0].endswith("ing") and not (len(rest) == 1 and rest[0] in ("interesting", "boring", "amazing")):
            base = rest[0][:-3]
            base = next((b for b in (base, base + "e", base[:-1]) if (b,) in _VERBS), base)
            first, rest = _verb(base), rest[1:]
        else:
            first = "be"
    elif first in ("can", "could", "may"):
        first = "can"
    elif first in HAVE:
        past |= first == "had"
        first = "have"
        if rest[:1] == ["got"]:
            rest = rest[1:]
        if rest[:1] == ["no"]:
            rest, yes = rest[1:], not yes
    elif first not in MODAL:
        base = _verb(first)
        past |= base != first and (first,) in _VERBS and not first.endswith(("s", "ing"))  # "broke", "played"
        first = base
    rest = [t for t in rest if t not in _ARTICLES]
    if first in ("can", "must", "should") and rest:
        rest = [_verb(rest[0])] + [one(t) for t in rest[1:]]
    else:
        rest = [one(t) for t in rest]
    if first == "be" and not rest:
        return None
    if first == "be" and len(rest) == 1 and rest[0] in _OPPOSITE:
        if _OPPOSITE[rest[0]] not in _ONE_WAY or yes:
            rest, yes = [_OPPOSITE[rest[0]]], not yes
    return (("past",) if past else ()) + (first, *rest), yes


def cut(toks: list[str]) -> int | None:
    """Where the subject ends: the first verb."""
    for i in range(1, min(len(toks), 9)):
        if _is_verb(toks[i]) and toks[i - 1] not in _ARTICLES | {"to"}:
            return i
    if 2 <= len(toks) <= 5 and "," not in toks:  # "Jerry leaves", "the machine stops"
        at = 2 if toks[0] in _ARTICLES | {"my", "our", "this", "that"} else 1
        return at if at < len(toks) else None
    return None


@dataclass(frozen=True)
class Proof:
    sentences: tuple      # of (text, source)
    sure: bool
    depth: int            # how many rules were used


@dataclass(frozen=True)
class Rule:
    conditions: tuple     # of (subject or None for "anything", predicate, holds)
    subject: str | None
    predicate: tuple
    holds: bool
    sure: bool
    sentence: tuple


def _plural(word: str) -> bool:
    return word in _IRREGULAR or (word.endswith("s") and not word.endswith(("ss", "us", "is")))


class Logic:
    LIMIT = 20000  # claims worked out, at most

    def __init__(self, sentences, aliases=None, ages=None, amounts=None, people=()):
        """sentences: dicts with "text" and "source". aliases: 'my dog' -> 'rex'.
        ages, amounts: thing -> (number, (text, source)), for "over 18" and "over 500 rupees"."""
        self.alias = aliases or {}
        self.numbers = {"age": ages or {}, "amount": amounts or {}}
        self.people = set(people)
        self.show: dict[str, str] = {}
        self.phrase: dict[tuple, str] = {}
        self.kinds: set[str] = set()
        self.rules: list[Rule] = []
        self.choices: list[tuple] = []  # (claims, sentence)
        self.limits: set[tuple] = set()
        self.claims: dict[tuple, dict[bool, Proof]] = {}
        self._about: dict[str, list] = defaultdict(list)  # thing -> what is claimed of it
        self._agenda: deque = deque()
        for s in sentences:
            text = s["text"].strip()
            if len(text) < 300 and not text.endswith("?"):
                self._read(text, (text, s["source"]))
        self._chain()

    # ------------------------------------------------------------------ reading sentences
    def node(self, toks: list[str], original: str | None = None) -> str:
        k = key(toks)
        k = self.alias.get(k, k)
        if original:
            self.show.setdefault(k, original)
        return k

    def _read(self, text: str, src: tuple) -> None:
        toks = words(text)
        if len(toks) < 2:
            return
        if self._condition(text, src) or self._quantified(toks, src):
            return
        if unreal(text) or any(t in toks for t in ("if", "unless", "might", "maybe", "perhaps", "probably")):
            return
        if "or" in toks and self._choice(toks, text, src):
            return
        for subject, pred, holds, generic, kind in self._clauses(toks, text):
            self._claim(subject, pred, holds, Proof((src,), True, 0))
            if generic:  # "Birds can fly" is about birds, and so about each bird, usually
                self.kinds.add(subject)
                self._rule([(None, ("be", *subject.split()), True)], None, pred, holds, kind or (pred[0] == "can" and not holds), src)

    def _clauses(self, toks: list[str], text: str = ""):
        """[(subject, predicate, holds, about a kind?, says what kind it is?)] of a plain sentence."""
        for stop in ("because", "since", "although", "while", "whereas", "which", "who", "where", "but", "so"):
            if stop in toks[2:]:
                toks = toks[:toks.index(stop, 2)]
        at = cut(toks)
        if at is None:
            return []
        subj, rest = toks[:at], toks[at:]
        if "," in subj or (set(subj) & {"who", "what", "there", "he", "she", "they", "we", "this", "most", "many", "few", "some"}
                           and subj[0] != "this" and len(subj) == 1) or subj[0] in ("some", "most", "many", "few", "there", "not"):
            return []
        subjects = [subj]
        if "and" in subj and len(subj) <= 7:
            i = subj.index("and")
            subjects = [subj[:i], subj[i + 1:]]
        parts = [rest]
        for i, t in enumerate(rest):
            if t == "and" and 0 < i < len(rest) - 1:
                if _is_verb(rest[i + 1]):
                    parts = [rest[:i], rest[i + 1:]]
                elif rest[0] in BE and i == len(rest) - 2:
                    parts = [rest[:i], [rest[0], rest[i + 1]]]
                break
        out = []
        for s in subjects:
            if not s or len(s) > 6:
                continue
            original = self._original(s, text)
            name = self.node(s, original)
            bare = s[0] not in ("the", "my", "our", "this", "that", "his", "her", "its") and "'" not in s[0]
            generic = bare and (s[0] in ("a", "an") or (_plural(s[-1]) and (original[:1].islower() or len(text) and not self._is_name(s, text))))
            for p in parts:
                got = predicate(p)
                if got is None:
                    continue
                pred, holds = got
                said = [t for t in p if t not in _FILLER and t != "not"]
                kind = said[0] in BE and len(said) > 1 and (said[1] in ("a", "an") or (_plural(s[-1]) and _plural(said[-1])))
                self.phrase.setdefault(pred, " ".join(self._original(said[1:] if said[0] in BE else said, text).split()))
                if kind and holds and len(pred) == 2 or kind and holds and pred[0] == "be":
                    self.kinds.add(" ".join(pred[1:]))
                out.append((name, pred, holds, generic, kind))
        return out

    @staticmethod
    def _is_name(subject: list[str], text: str) -> bool:
        """'Chris is tall': a name that only looks like a plural. Two capitals, or written so elsewhere."""
        found = re.match(r"\s*([A-Z][\w'-]*)\s+([A-Z][\w'-]*)", text)
        return bool(found) and len(subject) >= 2

    @staticmethod
    def _original(toks: list[str], text: str) -> str:
        """These words as they were written."""
        toks = [t for t in toks if t != ","]
        if not toks:
            return ""
        found = re.search(r"\b" + r"[\s,]+".join(re.escape(t) for t in toks) + r"\b", text, re.I)
        said = found.group(0) if found else " ".join(toks)
        if found and found.start() == 0 and said.split()[0].lower() in _ARTICLES | {"my", "our", "this", "all", "every"}:
            said = said[0].lower() + said[1:]
        return said

    def _claim(self, subject: str, pred: tuple, holds: bool, proof: Proof) -> None:
        if (subject, pred) not in self.claims:
            self._about[subject].append(pred)
        known = self.claims.setdefault((subject, pred), {})
        if proof.depth and any(p.depth == 0 for p in known.values()):
            return  # said outright: nothing worked out can change it
        old = known.get(holds)
        if old is None or (proof.sure, -proof.depth) > (old.sure, -old.depth):
            known[holds] = proof
            if old is None or proof.sure != old.sure:
                self._agenda.append((subject, pred, holds))

    def _rule(self, conditions, subject, pred, holds, sure, src) -> None:
        if len(self.rules) > 6000:
            return
        self.rules.append(Rule(tuple(conditions), subject, pred, holds, sure, src))
        if not sure:
            return
        for i, (s, p, h) in enumerate(conditions):  # and the other way round: no wings, so not a bird
            if p[0] != "limit":
                others = [c for j, c in enumerate(conditions) if j != i]
                self.rules.append(Rule((*others, (subject, pred, not holds)), s, p, not h, True, src))

    # -- "All whales ...", "Every cat ...", "No reptiles ...", "Only members ...", "Anyone over 18 ..."
    def _limit(self, toks: list[str]):
        """Take 'over 18' out of the words: (the other words, condition) or None."""
        text = " ".join(toks)
        m = _LIMIT.search(text)
        if not m:
            return None
        number = float((m["num"] or m["num2"]).replace(",", ""))
        op, tail = (m["op"] or "").lower(), (m["tail"] or m["tail2"] or "").lower()
        money = bool(m["cur"]) or (m["unit"] or "") in ("rupees", "dollars", "euros", "pounds")
        low = op.split()[-1] in ("under", "below", "than") and op not in ("older than", "more than") or op in ("at most", "up to") \
            or any(w in tail for w in ("under", "younger", "below", "less"))
        same = op in ("at least", "at most", "up to", "aged", "") or bool(tail)
        test = ("<=" if low else ">=") if same else ("<" if low else ">")
        if op == "aged" and not tail:
            test = "="
        pred = ("limit", "amount" if money else "age", test, number)
        self.limits.add(pred)
        return words(text[:m.start()]) + words(text[m.end():]) if text[m.end():].strip() or text[:m.start()].strip() else [], \
            (None, pred, True), len(words(text[:m.start()]))

    def _kind_condition(self, toks: list[str]):
        """The condition of being one of these: ['mammals'] -> be mammal. [] for 'anyone'."""
        toks = [t for t in toks if t not in _ARTICLES | {"of", "my", "our", "else"}]
        if not toks or (len(toks) == 1 and toks[0] in _ANYONE | {"those", "things", "anything", "everything", "thing"}):
            return []
        name = key(toks)
        if name in _PEOPLE:
            return [(None, ("be", "person"), True)]
        if len(toks) > 4 or any(_is_verb(t) and t not in ("plants", "plays", "works") for t in toks):
            return None
        self.kinds.add(name)
        self.show.setdefault(name, " ".join(toks))
        return [(None, ("be", *name.split()), True)]

    def _quantified(self, toks: list[str], src: tuple) -> bool:
        first, rest = toks[0], toks[1:]
        sure, holds, only = True, True, False
        if first in ("all", "every", "each", "any"):
            pass
        elif first in ("no", "none"):
            holds = False
        elif first in ("nobody", "no-one") or toks[:2] == ["no", "one"]:
            holds, rest = False, ["anyone"] + (toks[2:] if first == "no" else rest)
        elif first == "only":
            only = True
        elif first in _ANYONE - {"you", "one", "someone", "somebody"} or (first in _PEOPLE | {"those"} and rest[:1] and rest[0] in ("who", "that", "over", "under", "aged", "above", "below")):
            rest = toks
        else:
            limited = re.match(r"^[a-z]+(?: [a-z]+)? (?:over|under|above|below|aged) [\d$₹€£r]", " ".join(toks))
            if not limited or not _plural(toks[0]) and not _plural(toks[1]):
                return False
            rest = toks
        if rest[:1] == ["of"]:
            rest = rest[1:]
        conditions = []
        who = next((i for i, t in enumerate(rest[:5]) if t in ("who", "that", "which", "with", "without") and i), None)
        if who is not None:
            conditions = self._kind_condition(rest[:who])
            inner = rest[who + 1:]
            if conditions is None or len(inner) < 2:
                return True
            if rest[who] in ("with", "without"):
                inner = ["have"] + inner
            start = next((i for i in range(2 if inner[0] not in MODAL else 3, len(inner)) if _is_verb(inner[i]) and inner[i - 1] not in _ARTICLES | {"to"}
                          and inner[i - 1] != "not"), None)
            if start is None:  # "Everyone who comes gets a prize": two unknown verbs in a row
                start = 1 if len(inner) >= 3 else None
            if start is None:
                return True
            limited = self._limit(inner[:start])
            if limited:
                conditions = conditions + [limited[1]]
            else:
                got = predicate(inner[:start])
                if got is None:
                    return True
                conditions = conditions + [(None, got[0], got[1] if rest[who] != "without" else not got[1])]
            said = inner[start:]
        else:
            limited = self._limit(rest)
            if limited and limited[2] <= 3:
                left, condition, at = limited
                conditions = self._kind_condition(left[:at])
                if conditions is None:
                    return True
                conditions, said = conditions + [condition], left[at:]
            else:
                at = cut(rest)
                if at is None:
                    return True
                conditions, said = self._kind_condition(rest[:at]), rest[at:]
                if conditions is None:
                    return True
        for part in self._both(said):
            got = predicate(part)
            if got is None:
                continue
            pred, yes = got
            self.phrase.setdefault(pred, " ".join(part[1:] if part[0] in BE else part))
            if pred[0] == "be" and len(pred) > 1:
                self.kinds.add(" ".join(pred[1:]))
            if only:  # "Only members can enter": whoever can enter is a member
                for c in conditions:
                    self._rule([(None, pred, yes)], None, c[1], True, sure, src)
            elif conditions:
                self._rule(conditions, None, pred, yes == holds, sure, src)
            else:  # "Everyone must sign": holds for every person
                self._rule([(None, ("be", "person"), True)], None, pred, yes == holds, sure, src)
        return True

    @staticmethod
    def _both(toks: list[str]) -> list[list[str]]:
        for i, t in enumerate(toks):
            if t == "and" and 0 < i < len(toks) - 1 and _is_verb(toks[i + 1]):
                return [toks[:i], toks[i + 1:]]
        return [toks]

    # -- "If it rains, the match is cancelled", "You can vote if you are over 18", "... unless it is a holiday"
    def _condition(self, text: str, src: tuple) -> bool:
        t = text.strip().rstrip(".!").strip()
        m = re.match(r"^(?:if|when|whenever|once|as long as|provided that|provided)\s+(.+?)(?:,\s*then\s+|,\s+|\s+then\s+)(.+)$", t, re.I)
        kind = "if"
        if m:
            when, then = m.group(1), m.group(2)
        else:
            m = re.match(r"^unless\s+(.+?),\s+(.+)$", t, re.I)
            if m:
                when, then, kind = m.group(1), m.group(2), "unless"
            else:
                m = re.match(r"^(.+?),?\s+(if and only if|only if|if|unless|whenever|as long as|provided that|provided)\s+(.+)$", t, re.I)
                if not m:
                    return bool(re.match(r"^(if|unless)\b", t, re.I))
                then, kind, when = m.group(1), m.group(2).lower(), m.group(3)
                kind = kind if kind in ("only if", "unless", "if and only if") else "if"
        if re.search(r"\b(?:would|had|were|might)\b", t, re.I) or "?" in t:
            return True  # "If I were rich ..." says nothing about now
        for branch in re.split(r"\s+or\s+(?!(?:over|older|above|more|under|younger|below|less)\b)", when):
            subject, conditions = None, []
            bad = False
            for part in re.split(r"\s+and\s+(?=\S+\s+\S+)", branch):
                got = self._half(part, subject)
                if got is None:
                    bad = True
                    break
                subject, found = got
                conditions += found
            if bad or not conditions:
                continue
            general = subject is None
            for piece in re.split(r"\s+and\s+(?=(?:\S+\s+){1,3}(?:is|are|can|must|will|has|have|get|gets|do|does)\b)", then):
                result = self._result(piece, subject, general)
                if result is None:
                    continue
                who, pred, holds = result
                if kind in ("if", "if and only if"):
                    self._rule(conditions, who, pred, holds, True, src)
                if kind in ("only if", "if and only if"):
                    for s, p, h in conditions:
                        self._rule([(who, pred, holds)], s, p, h, True, src)
                if kind == "unless" and len(conditions) == 1:
                    s, p, h = conditions[0]
                    self._rule([(s, p, not h)], who, pred, holds, True, src)
        return True

    def _half(self, part: str, before):
        """One condition: (its subject, or None for anyone, [conditions])."""
        toks = words(part)
        if not toks:
            return None
        if _is_verb(toks[0]) and before is not None:  # "... is a member and has a card"
            toks = before.split() + toks
        limited = self._limit(toks)
        source = limited[0] if limited else toks
        at = cut(toks)
        if at is None:
            return None
        subj, rest = toks[:at], toks[at:]
        general, extra = False, []
        if len(subj) == 1 and subj[0] in _ANYONE or key(subj) in _PEOPLE:
            general = True
        elif subj[0] in ("a", "an", "any") or (subj[0] not in ("the", "my", "our", "this", "that") and _plural(subj[-1]) and not part[:1].isupper()):
            general, extra = True, self._kind_condition(subj) or []
        if subj == ["they"] or subj == ["he"] or subj == ["she"]:
            return None
        who = None if general else self.node(subj, self._original(subj, part))
        if limited:
            return who, extra + [(who, limited[1][1], True)]
        got = predicate(rest)
        if got is None:
            return None
        self.phrase.setdefault(got[0], " ".join(rest[1:] if rest[0] in BE else rest))
        return who, extra + [(who, got[0], got[1])]

    def _result(self, piece: str, subject, general: bool):
        toks = words(piece)
        at = cut(toks)
        if at is None:
            return None
        subj, rest = toks[:at], toks[at:]
        got = predicate(rest)
        if got is None:
            return None
        self.phrase.setdefault(got[0], " ".join(rest[1:] if rest[0] in BE else rest))
        if general:
            if len(subj) == 1 and subj[0] in _HE | _ANYONE or subj[0] in ("that", "a", "an", "the") and key(subj) in _PEOPLE | self.kinds:
                return None, *got
            return self.node(subj, self._original(subj, piece)), *got
        if len(subj) == 1 and subj[0] in _HE - {"you"} and subject != "it":
            return subject, *got
        return self.node(subj, self._original(subj, piece)), *got

    # -- "The key is in the drawer or in the car", "Either Mark or Lena has the keys"
    def _choice(self, toks: list[str], text: str, src: tuple) -> bool:
        if "not" in toks or toks.count("or") > 3:
            return True  # "not A or B" is not a choice
        if toks[0] == "either":
            at = next((i for i in range(2, len(toks)) if _is_verb(toks[i])), None)
            i = toks.index("or")
            if at and i < at:
                got = predicate(toks[at:])
                names = [toks[1:i], toks[i + 1:at]]
                if got and all(names):
                    self.phrase.setdefault(got[0], " ".join(toks[at:]))
                    self.choices.append((tuple((self.node(n, self._original(n, text)), *got) for n in names), src))
                return True
            toks = toks[1:]
            i = toks.index("or")  # "Either it is hot or it is cold"
            left, right = self._clauses(toks[:i], text), self._clauses(toks[i + 1:], text)
            if len(left) == len(right) == 1:
                self.choices.append((tuple((c[0], c[1], c[2]) for c in left + right), src))
            return True
        toks = [t for t in toks if t != "either"]
        at = cut(toks)
        if at is None or "or" in toks[:at]:
            return True
        subj, rest = toks[:at], toks[at:]
        pieces, now = [], []
        for t in rest[1:] + ["or"]:
            if t in ("or", ","):
                if now:
                    pieces.append(now)
                now = []
            else:
                now.append(t)
        if len(pieces) < 2 or any(len(p) > 5 for p in pieces):
            return True
        lead = pieces[0][0] if pieces[0][0] in _PREP else None
        options = []
        who = self.node(subj, self._original(subj, text))
        for p in pieces:
            if _is_verb(p[0]):
                got = predicate(p)
            else:
                got = predicate([rest[0]] + ([lead] if lead and p[0] not in _PREP else []) + p)
                if got:
                    said = ([lead] if lead and p[0] not in _PREP else []) + p
                    written = self._original(p, text)
                    self.phrase.setdefault(got[0], (lead + " " if len(said) > len(p) else "") + written)
            if got is None:
                return True
            options.append((who, *got))
        self.choices.append((tuple(options), src))
        return True

    # ------------------------------------------------------------------ working things out
    def _chain(self) -> None:
        self._by_condition = defaultdict(list)
        for r in self.rules:
            for c in r.conditions:
                self._by_condition[c[1]].append(r)
        names = {s for s, _ in self.claims} | self.kinds | set(self.numbers["age"]) | set(self.numbers["amount"])
        for r in self.rules:
            names |= {s for s, _, _ in r.conditions if s} | ({r.subject} if r.subject else set())
        for n in names:  # "a whale" is a whale; "my order" is an order
            bare = n[3:] if n.startswith("my ") else n
            if n in self.kinds or n.startswith("my ") or bare in self.kinds:
                self._claim(n, ("be", *bare.split()), True, Proof((), True, 0))
            if self._may_be_person(n):
                self._claim(n, ("be", "person"), True, Proof((), n in self.people or n == "me", 1))
            for _, what, test, number in self.limits:
                value = self.numbers[what].get(n)
                if value is not None:
                    v = value[0]
                    yes = {"<": v < number, "<=": v <= number, ">": v > number, ">=": v >= number, "=": v == number}[test]
                    self._claim(n, ("limit", what, test, number), yes, Proof((value[1],), True, 0))
        self._choices_of = defaultdict(list)
        for c in self.choices:
            for s, p, h in c[0]:
                self._choices_of[(s, p)].append(c)
        done = 0
        while self._agenda and done < self.LIMIT:
            done += 1
            subject, pred, holds = self._agenda.popleft()
            for r in self._by_condition.get(pred, ()):
                for s, p, h in r.conditions:
                    if p == pred and h == holds and (s is None or s == subject):
                        self._apply(r, subject if s is None else None)
                        break
            for options, src in self._choices_of.get((subject, pred), ()):
                left = [o for o in options if (not o[2]) not in self.claims.get((o[0], o[1]), {})]
                if len(left) == 1 and len(options) > 1:
                    against = [self.claims[(o[0], o[1])][not o[2]] for o in options if o is not left[0]]
                    s, p, h = left[0]
                    self._claim(s, p, h, self._join(against, src, True))

    def _apply(self, rule: Rule, anyone: str | None) -> None:
        proofs = []
        if anyone is None and (rule.subject is None or any(s is None for s, _, _ in rule.conditions)):
            return
        for s, p, h in rule.conditions:
            proof = self.claims.get((s or anyone, p), {}).get(h)
            if proof is None:
                return
            against = self.claims[(s or anyone, p)].get(not h)
            if against and (against.sure, -against.depth) > (proof.sure, -proof.depth):
                return
            proofs.append(proof)
        self._claim(rule.subject or anyone, rule.predicate, rule.holds, self._join(proofs, rule.sentence, rule.sure))

    @staticmethod
    def _join(proofs, sentence, sure) -> Proof:
        said = []
        for p in proofs:
            said += [s for s in p.sentences if s not in said]
        if sentence not in said:
            said.append(sentence)
        return Proof(tuple(said), sure and all(p.sure for p in proofs), 1 + max((p.depth for p in proofs), default=0))

    def _may_be_person(self, name: str) -> bool:
        if name in self.people or name == "me":
            return True
        shown = self.show.get(name, "")
        if not shown[:1].isupper() or name in self.kinds:
            return False
        return not any(p[0] == "be" and len(p) == 2 and p[1] in self.kinds and p[1] not in _HUMAN and True in got
                       for (s, p), got in self._claims_of(name))

    def _claims_of(self, name: str):
        return [((name, p), self.claims[(name, p)]) for p in self._about.get(name, ())]

    # ------------------------------------------------------------------ questions
    def settle(self, subject: str, pred: tuple):
        """(True/False, proof, the exception it overrides or None), ('conflict', proofs) or None."""
        got = self.claims.get((subject, pred))
        if not got:
            return None
        if len(got) == 2:
            yes, no = got[True], got[False]
            a, b = (yes.sure, -yes.depth), (no.sure, -no.depth)
            if yes.depth and no.depth and yes.sure and no.sure or a == b:
                return "conflict", yes, no
            return (True, yes, no) if a > b else (False, no, yes)
        holds = next(iter(got))
        return holds, got[holds], None

    def _split(self, toks: list[str], helper: str):
        """The ways of reading 'moby a whale' as a known thing and a claim about it."""
        for k in range(len(toks) - 1, 0, -1):
            name = self.node(toks[:k])
            if (name in self.show or name in self.kinds or name == "me" or name == "it") and len(toks) > k:
                got = predicate(([helper] if helper not in DO else ["did"] if helper == "did" else []) + toks[k:])
                if got:
                    yield name, got[0], got[1]

    def yes_no(self, question: str):
        """('yes'|'no'|'conflict', Proof(s), ...) for 'Is Moby warm-blooded?', or None."""
        toks = words(question)
        if len(toks) < 2 or not (toks[0] in BE | MODAL | DO | HAVE):
            return None
        helper, rest = toks[0], toks[1:]
        every = rest[0] in ("all", "every", "each")
        some = rest[0] in ("any", "some")
        if every or some:
            return self._about_kind(rest[1:], helper, every)
        if "or" in rest:
            return None
        for name, pred, holds in self._split(rest, helper):
            got = self.settle(name, pred)
            if got is None:
                continue
            if got[0] == "conflict":
                return "conflict", got[1], got[2]
            return ("yes" if got[0] == holds else "no"), got[1], got[2]
        return None

    def undecided(self, question: str):
        """The sentence that leaves a yes/no question open: 'Is Sam a cook?' after 'Sam is a cook or a baker'."""
        toks = words(question)
        if len(toks) < 3 or toks[0] not in BE | MODAL | DO | HAVE:
            return None
        for name, pred, _ in self._split(toks[1:], toks[0]):
            if not self.claims.get((name, pred)):
                for _, src in self._choices_of.get((name, pred), ()):
                    return src
        return None

    def _about_kind(self, toks, helper, every: bool):
        for kind, pred, holds in self._split(toks, helper):
            if kind not in self.kinds:
                continue
            got = self.settle(kind, pred)
            if every and got and got[0] != "conflict" and got[0] != holds:
                return "no", got[1], None
            for (s, p), claim in list(self.claims.items()):  # one of them that (doesn't)
                if p != ("be", *kind.split()) or True not in claim or s == kind:
                    continue
                other = self.settle(s, pred)
                if other and other[0] != "conflict" and (other[0] != holds if every else other[0] == holds) and other[1].sure:
                    both = Proof(tuple(dict.fromkeys(claim[True].sentences + other[1].sentences)), True, 1)
                    return ("no" if every else "yes"), both, None
            if every and got and got[0] == holds and got[1].sure and got[1].depth and got[0] != "conflict":
                return "yes", got[1], None
        return None

    def who(self, toks: list[str]) -> list[tuple[str, Proof]]:
        """Everyone of whom this is known or worked out, if at least one had to be worked out."""
        got = predicate(toks)
        if got is None:
            return []
        found = []
        for (s, p), _ in list(self.claims.items()):
            if p == got[0] and s not in self.kinds and s != "it":
                settled = self.settle(s, p)
                if settled and settled[0] is got[1]:
                    found.append((s, settled[1]))
        return found if any(p.depth for _, p in found) else []

    def place(self, toks: list[str], prepositions) -> tuple[str, str, Proof] | None:
        """Where something is, when that had to be worked out: (thing, 'in the car', proof)."""
        name = self.node(toks)
        for (s, p), got in self._claims_of(name):
            if p[0] == "be" and len(p) > 2 and p[1] in prepositions:
                settled = self.settle(s, p)
                if settled and settled[0] is True and settled[1].depth:
                    return s, self.phrase.get(p, " ".join(p[1:])), settled[1]
        return None
