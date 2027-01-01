"""Two everyday kinds of question that a note often answers in other words.

- May I, can I, should I: "Bleach must not be mixed with vinegar" answers "Can I mix vinegar with bleach?" (No).
- How long: "Cooked food keeps for three to four days in the fridge" answers "How long does cooked food last in the fridge?"

A note about something narrower than the question ("babies under one year", "unless a doctor advises it") gets
"It depends" and the note, never a plain yes or no. Nothing is answered from a note about something else.
"""

from __future__ import annotations

import re

from .logic import _is_verb, _verb, words
from .text import STOPWORDS
from .reasoning import stem

_WHO = {"i", "we", "you", "someone", "anyone", "people", "one", "somebody", "anybody"}
_SMALL = {"the", "a", "an", "my", "our", "your", "some", "any", "it", "its", "is", "are", "be", "been", "this", "that", "these", "those", "me", "us"}
_PREPS = {"with", "on", "in", "at", "to", "for", "into", "near", "under", "over", "before", "after", "from", "by", "during", "as", "onto", "through", "without", "of"}
_LIMITS = {"unless", "until", "till", "if", "when", "while", "except", "without", "before", "after", "under", "over", "during"}
_BASE = {"put": "put", "cut": "cut", "eaten": "eat", "ate": "eat", "given": "give", "gave": "give", "kept": "keep", "taken": "take", "took": "take", "drunk": "drink",
         "worn": "wear", "left": "leave", "done": "do", "made": "make", "fed": "feed", "driven": "drive", "ridden": "ride", "sold": "sell", "sent": "send",
         "told": "tell", "shown": "show", "thrown": "throw", "hidden": "hide", "built": "build", "bought": "buy", "brought": "bring", "held": "hold", "read": "read",
         "set": "set", "shut": "shut", "swum": "swim", "written": "write", "spoken": "speak", "stolen": "steal", "lent": "lend", "spent": "spend", "paid": "pay"}
_PAIRS = {"mix", "stor", "blend", "combin", "tak", "eat", "drink"}
_NOTE = re.compile(r"^(?P<who>.+?) (?P<aux>must|should|can|could|may|cannot|can['’]t|mustn['’]t|shouldn['’]t|ought to|never|do not|does not|don['’]t|doesn['’]t)"
                   r"(?P<no> not| never)? (?P<rest>.+)$", re.I)
_ASK = re.compile(r"^(?P<aux>can|could|may|should|must|do|does|ought) (?P<rest>.+)$", re.I)
_SAFE = re.compile(r"^is it (?P<bad>not )?(?:safe|ok|okay|fine|alright|all right|allowed|good|right|permitted) (?:for (?P<who>.+?) )?to (?P<rest>.+)$", re.I)


def _base(word: str) -> str:
    """One spelling for every form of a verb: mixed, mixing, mixes, mix."""
    word = _BASE.get(word) or stem(_verb(word))
    if word not in _BASE.values():
        bare = re.sub(r"(?<=[a-z]{3})(?:ing|ed)$", "", word)
        word = bare[:-1] if bare != word and re.search(r"([bdgmnprt])\1$", bare) else bare
    return word.rstrip("e") if len(word) > 3 else word


def _content(toks) -> set[str]:
    return {stem(t) for t in toks if t not in _SMALL and t not in _PREPS and t not in ("and", "or", ",", "not")}


class _Act:
    """Who does what to what: the verb, the thing it's done to, and the rest in pieces."""

    def __init__(self, who, verb, thing, extras, limits):
        self.who, self.verb, self.thing, self.extras, self.limits = who, verb, thing, extras, limits

    def everything(self) -> set[str]:
        return self.who | self.thing | {w for _, alts in self.extras for a in alts for w in a} | {w for _, a in self.limits for w in a}


def _pieces(toks):
    """['with','vinegar','or','cleaner'] -> [('with', [{vinegar}, {cleaner}])], and what limits it."""
    extras, limits, i = [], [], 0
    while i < len(toks):
        if toks[i] in _PREPS or toks[i] in _LIMITS:
            j = i + 1
            while j < len(toks) and toks[j] not in _PREPS and toks[j] not in _LIMITS:
                j += 1
            body = toks[i + 1:j]
            if toks[i] in _LIMITS:
                limits.append((toks[i], _content(body)))
            else:
                extras.append((toks[i], _either(body)))
            i = j
        else:
            i += 1
    return extras, limits


def _either(toks) -> list[set[str]]:
    out, cur = [], []
    for t in list(toks) + ["or"]:
        if t in ("or", "and", ","):
            if _content(cur):
                out.append(_content(cur))
            cur = []
        else:
            cur.append(t)
    return out


def _act(who_toks, rest) -> _Act | None:
    """('bleach', 'be mixed with vinegar') and ('i', 'mix bleach with vinegar') come out the same."""
    who = set() if set(who_toks) <= _WHO | _SMALL else _content(who_toks)
    if not rest:
        return None
    passive = rest[0] == "be" and len(rest) > 1
    verb, rest = (rest[1], rest[2:]) if passive else (rest[0], rest[1:])
    if verb in _SMALL or verb in _PREPS:
        return None
    at = next((i for i, t in enumerate(rest) if t in _PREPS or t in _LIMITS), len(rest))
    extras, limits = _pieces(rest[at:])
    base = _base(verb)
    if passive:
        thing, who = who, set()
        if at and _content(rest[:at]):
            extras.append(("", _either(rest[:at])))  # "be cut or sucked", "be stored apart"
    else:
        both = _either(rest[:at])
        if base in _PAIRS and len(both) == 2 and "and" in rest[:at]:  # "mix bleach and ammonia"
            thing = both[0]
            extras.append(("with", [both[1]]))
        else:
            thing = _content(rest[:at])
    return _Act(who, base, thing, extras, limits)


class Advice:
    def __init__(self, sentences):
        self.rules, self.harm, self.lasting, self.lengths = [], [], [], []
        for s in sentences:
            text = s["text"].strip()
            if len(text) > 260 or text.endswith("?"):
                continue
            src = (text, s["source"])
            if re.search(r"\d[ -]?(?:km|kilomet|mile|met(?:re|er)|feet|foot|ft|cm|centimet|inch)", text, re.I):
                self.lengths.append(text)
            if _DURATION.search(text):
                self.lasting.append(src)
            m = re.match(r"^(.+?) (?:is|are) (?:poisonous|toxic|deadly) (?:to|for) (.+?)\.?$", text, re.I)
            if m:
                self.harm.append((_content(words(m[1])), _either(words(m[2])), src))
                continue
            core = re.split(r",? (?:because|since|so that|as it|as they)\b|;", text.rstrip(".! "))[0]
            if re.match(r"(?i)(?:if|when|unless|some|most|many|only|nobody|no)\b", core) or re.search(r"(?i)\b(?:said|says|thinks?|believes?|maybe|might)\b", core):
                continue
            m = _NOTE.match(re.sub(r"\bcan not\b", "cannot", core, flags=re.I))
            if not m or len(m["who"].split()) > 7:
                continue
            aux = m["aux"].lower().replace("’", "'")
            no = bool(m["no"]) or aux in ("cannot", "can't", "mustn't", "shouldn't", "never", "do not", "does not", "don't", "doesn't")
            habit = aux in ("never", "do not", "does not", "don't", "doesn't")
            toks = [t for t in words(m["rest"]) if t not in ("always", "also", "only", "ever", "just")]
            act = _act(words(m["who"]), toks)
            if act and "only" not in core.lower().split():
                self.rules.append((act, no, aux, habit, src, words(m["who"])))

    def answer(self, question: str):
        """(reply, confidence, [(sentence, source)]) or None."""
        q = re.sub(r"\s+", " ", question.strip().rstrip("?!. ")).strip()
        return self._how_long(q) or self._allowed(q)

    # ------------------------------------------------------------------ can, may, should
    def _allowed(self, q: str):
        safe = _SAFE.match(q)
        m = safe or _ASK.match(q)
        if not m:
            return None
        aux = "can" if safe else m["aux"].lower()
        toks = words(m["rest"])
        if "not" in toks or (safe and safe["bad"]):
            return None
        if safe:
            asked = [_act(words(safe["who"] or "i"), toks)]
        else:  # where the subject ends: before "be", or after I / the first verb
            cuts = [toks.index("be")] if "be" in toks[1:] else [1] if toks[0] in _WHO else [
                i for i in range(1, min(len(toks), 6)) if toks[i] not in _SMALL and toks[i] not in _PREPS and toks[i - 1] not in _SMALL]
            asked = [_act(toks[:i], toks[i:]) for i in cuts]
        for act in asked:
            if not act:
                continue
            harm = self._harmful(act)
            if harm:
                return harm
            found = self._rule_for(act, aux)
            if found:
                return found
        return None

    def _harmful(self, act: _Act):
        """'Can dogs eat chocolate?', 'Can I give chocolate to my dog?'"""
        if act.verb not in ("eat", "hav", "have", "giv", "feed", "drink"):
            return None
        heard = act.everything()
        for thing, whom, src in self.harm:
            if thing and thing <= heard and any(w and w <= heard for w in whom):
                return f"No. {src[0]}", 0.9, (src,)
        return None

    def _rule_for(self, act: _Act, aux: str):
        maybe = None
        for rule, no, said, habit, src, _ in self.rules:
            if habit != (aux in ("do", "does")):
                continue
            fits = self._covers(rule, act)
            if fits is None and act.verb in _PAIRS:  # "mix vinegar with bleach"
                for i, (prep, alts) in enumerate(act.extras):
                    if prep == "with" and len(alts) == 1:
                        turned = _Act(act.who, act.verb, alts[0], act.extras[:i] + [("with", [act.thing])] + act.extras[i + 1:], act.limits)
                        fits = self._covers(rule, turned)
            if fits is None:
                continue
            if no:
                if fits:
                    return f"No. {src[0]}", 0.9, (src,)
                maybe = maybe or (f"It depends. {src[0]}", 0.7, (src,))
            elif self._says(rule, act):
                if aux in ("can", "could", "may") or aux == "should" and said in ("should", "must", "ought to") or aux == "must" and said == "must":
                    return f"Yes. {src[0]}", 0.9, (src,)
        return maybe

    @staticmethod
    def _covers(rule: _Act, act: _Act):
        """True: the note is about all of what was asked. False: about a part of it. None: about something else."""
        if rule.verb != act.verb:
            # "should not be cut or sucked"
            return None
        if rule.who and not rule.who <= act.who:
            return (False if act.who and act.who < rule.who and rule.thing == act.thing else None)
        if not rule.thing <= act.thing or (act.thing and not rule.thing and not rule.who):
            return None
        whole = True
        for prep, alts in rule.extras:
            if not prep:
                continue
            same = [a for p, al in act.extras + [(p, [a]) for p, a in act.limits] if p == prep or {p, prep} <= {"on", "onto", "in", "into", "to"} for a in al]
            if any(a <= b for a in alts for b in same):
                continue
            if any(b and b < a for a in alts for b in same):
                whole = False  # "a fire" asked, "an oil fire" told
                continue
            if prep in ("by", "of", "for", "as"):
                whole = False
                continue
            return None if same or act.extras else False
        for prep, body in rule.limits:
            said = [b for p, b in act.limits if p == prep]
            if not any(body <= b for b in said):
                whole = False
        return whole

    @staticmethod
    def _says(rule: _Act, act: _Act) -> bool:
        """A note that allows or advises it says at least all that was asked, under no condition the question leaves out."""
        return act.everything() <= rule.everything() and all(any(p == q and (b and b <= a) for q, b in act.limits) for p, a in rule.limits) \
            and all(p in [q for q, _ in rule.limits] for p, _ in act.limits)

    # ------------------------------------------------------------------ how long
    def _how_long(self, q: str):
        m = re.match(r"^(?:for )?how long (?P<aux>does|do|did|is|are|was|were|has|have|can|could|should|must|will|would) (?P<rest>.+)$", q, re.I)
        if not m or re.search(r"(?i)\b(?:ago|until|till|open|between|since|before)\b", m["rest"]):
            return None
        toks = words(m["rest"])
        doer = bool(toks) and toks[0] in _WHO
        wanted = {_base(t) for t in (toks[1:] if doer else toks) if t not in _SMALL and t not in _PREPS and t not in STOPWORDS and t not in _LIGHT}
        if not wanted:
            return None
        found = []
        for text, source in self.lasting:
            core = re.split(r",? (?:because|since)\b|;", text)[0]
            spans = [d for d in _DURATION.finditer(core) if not re.search(r"(?i)\b(?:within|every|after|before|under|over|until|in|aged?|than|last|next|past|by)\s*$", core[:d.start()])
                     and not re.match(r"(?i)\s*(?:old|ago|later|earlier|before|after)\b", core[d.end():])]
            if not spans or not re.search(r"[a-z]", core):
                continue
            heard = words(core)
            if not wanted <= {_base(t) for t in heard}:
                continue
            at = next((i for i, t in enumerate(heard) if i and _is_verb(t)), None) or next((i for i, t in enumerate(heard) if t in _LIGHT), 6)
            before = {_base(t) for t in heard[:at]}
            if not doer:  # what was asked about is what the note is about: "milk" is not "tea with milk"
                subject = []
                for t in toks[toks.index("of") + 1:] if "of" in toks else toks:  # "the term of a PPF account"
                    if t in _PREPS or subject and (t in _LIGHT or _is_verb(t) or _base(t) not in before):
                        break
                    if t not in _SMALL:
                        subject.append(t)
                lead = heard[:next((i for i, t in enumerate(heard[:at]) if i and t in _PREPS), at)]
                if not subject or not {_base(t) for t in subject} <= {_base(t) for t in lead}:
                    continue
            if m["aux"].lower() in ("is", "are", "was", "were"):
                # "The bridge took 5 years to build" and "The Nile has followed its course for 15,000 years" are not how long they are
                lead_in = words(core[:spans[0].start()])
                if "," in core[:spans[0].start()] or len(lead_in) - at > 5 or re.search(r"\bto \w+", core[spans[0].end():]):
                    continue
            found.append((text, source))
        if found and m["aux"].lower() in ("is", "are") and any(wanted <= {_base(t) for t in words(t_)} for t_ in self.lengths):
            return None  # a river or a road: its length was meant
        found = list(dict.fromkeys(found))
        return (" ".join(t for t, _ in found), 0.85, tuple(found)) if 1 <= len(found) <= 3 else None


_LIGHT = {"keep", "keeps", "kept", "last", "lasts", "lasted", "stay", "stays", "stayed", "good", "fresh", "store", "stored", "remain", "remains", "take", "takes", "took", "long", "safe",
          "run", "runs", "ran", "time", "need", "needs", "safely", "leave", "left", "been", "go", "goes", "continue", "continues", "has", "have", "be", "is", "are", "was", "were"}
_NUM = r"(?:\d[\d,.]*|an?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|sixty|ninety|half an?)"
_DURATION = re.compile(rf"\b{_NUM}(?:(?: to | or |-| and ){_NUM})?(?: or more| and a half)?[ -](?:seconds?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?)\b", re.I)
