"""Family relations worked out from a few simple ones: a mother's mother is a grandmother, a parent's brother an
uncle. Only what the notes prove is used; whether someone is a grandmother or a grandfather is left open when
no note tells."""

from __future__ import annotations

import re

ME = "me"
# word -> (relation, "f"/"m"/"")
ROLES = {"mother": ("parent", "f"), "mum": ("parent", "f"), "mom": ("parent", "f"), "father": ("parent", "m"), "dad": ("parent", "m"),
         "parent": ("parent", ""), "son": ("child", "m"), "daughter": ("child", "f"), "child": ("child", ""), "kid": ("child", ""),
         "brother": ("sibling", "m"), "sister": ("sibling", "f"), "sibling": ("sibling", ""),
         "husband": ("spouse", "m"), "wife": ("spouse", "f"), "spouse": ("spouse", ""),
         "uncle": ("pibling", "m"), "aunt": ("pibling", "f"), "nephew": ("nibling", "m"), "niece": ("nibling", "f"), "cousin": ("cousin", "")}
for _w, (_r, _g) in list(ROLES.items()):
    if _r in ("parent", "child"):
        ROLES["grand" + _w] = ("grand" + _r, _g)
        ROLES["great-grand" + _w] = ("great-grand" + _r, _g)
    if _r in ("parent", "child", "sibling"):
        ROLES[_w + "-in-law"] = (_r + "-in-law", _g)
ROLES["grandma"], ROLES["grandpa"] = ("grandparent", "f"), ("grandparent", "m")
_INVERSE = {"parent": "child", "child": "parent", "sibling": "sibling", "spouse": "spouse", "pibling": "nibling", "nibling": "pibling",
            "cousin": "cousin", "grandparent": "grandchild", "grandchild": "grandparent", "great-grandparent": "great-grandchild",
            "great-grandchild": "great-grandparent", "parent-in-law": "child-in-law", "child-in-law": "parent-in-law",
            "sibling-in-law": "sibling-in-law"}
_SAY = {"parent": ("mother", "father", "parent"), "child": ("daughter", "son", "child"), "sibling": ("sister", "brother", "brother or sister"),
        "spouse": ("wife", "husband", "husband or wife"), "pibling": ("aunt", "uncle", "aunt or uncle"),
        "nibling": ("niece", "nephew", "niece or nephew"), "cousin": ("cousin",) * 3,
        "grandparent": ("grandmother", "grandfather", "grandparent"), "grandchild": ("granddaughter", "grandson", "grandchild"),
        "great-grandparent": ("great-grandmother", "great-grandfather", "great-grandparent"),
        "great-grandchild": ("great-granddaughter", "great-grandson", "great-grandchild"),
        "parent-in-law": ("mother-in-law", "father-in-law", "parent-in-law"), "child-in-law": ("daughter-in-law", "son-in-law", "child-in-law"),
        "sibling-in-law": ("sister-in-law", "brother-in-law", "brother- or sister-in-law")}
_BLOOD = {"parent", "child", "sibling", "pibling", "nibling", "cousin", "grandparent", "grandchild", "great-grandparent", "great-grandchild"}

ROLE = r"(?P<role{0}>(?:great-)?(?:grand)?(?:" + "|".join(w for w in ROLES if not w.startswith(("grand", "great")) and "-" not in w) \
    + r"|ma|pa)(?:-in-law)?)"
_NAME = r"(?:(?:Dr|Mr|Mrs|Ms)\.? )?[A-Z][\w-]*(?: [A-Z][\w-]*)?"
_NOT_NAMES = {"the", "my", "our", "it", "he", "she", "they", "this", "that", "his", "her", "their", "who", "what", "is", "a", "i", "we", "you", "your"}
_MY_ROLE_NAME = re.compile(r"^(?:My|Our|my|our) " + ROLE.format("") + r" (?P<name>" + _NAME + r")(?= )")
_CALLED = r"(?:\s+(?:called|named))?"


def _plural_role(word: str) -> str:
    w = word.lower()
    w = {"children": "child", "grandchildren": "grandchild", "great-grandchildren": "great-grandchild", "wives": "wife",
         "parents-in-law": "parent-in-law", "brothers-in-law": "brother-in-law", "sisters-in-law": "sister-in-law"}.get(w, w)
    return w[:-1] if w not in ROLES and w.endswith("s") else w


class Kin:
    def __init__(self, sentences):
        self.names: dict[str, str] = {ME: "you"}
        self.gender: dict[str, str] = {}
        self.stated: dict[tuple, list] = {}  # (relation, a) -> [(b, (sentence,))]: b is a's <relation>
        self.roles: dict[str, set] = {}  # "my sister" -> {priya}
        todo = []
        for s in sentences:
            text = s["text"].strip().rstrip(".!").strip()
            if len(text) > 200 or not re.search(r"(?i)mother|father|mum|mom|dad|parent|son|daughter|child|kid|brother|sister|sibling|husband|wife|"
                                               r"spouse|uncle|aunt|nephew|niece|cousin|grand|married|twins", text):
                continue
            todo.append((text, (s["text"].strip(), s["source"])))
        for last in (False, True):  # "Anita's mother" can be looked up once "My mother is Anita" is known
            todo = [t for t in todo if not self._read(*t, last)]

    def people(self) -> set[str]:
        return set(self.names)

    def _person(self, phrase: str, make: bool = True) -> str | None:
        """'Ravi', 'my', 'me', "my mother's" -> who that is."""
        phrase = re.sub(r"['’]s?$", "", phrase.strip()).strip()
        if phrase.lower() in ("i", "me", "my", "our", "us", "myself"):
            return ME
        owner = re.match(r"^(?P<who>(?:my|our)\b|.+?['’]s?)\s+(?P<role>[\w-]+)$", phrase, re.I) or \
            re.match(r"^the (?P<role>[\w-]+) of (?P<who>.+)$", phrase, re.I)
        if owner and _plural_role(owner["role"]) in ROLES:
            who = self._person(owner["who"], make)
            found = self.find(who, *ROLES[_plural_role(owner["role"])]) if who else []
            return found[0][0] if len({f[0] for f in found}) == 1 else None
        low = phrase.lower()
        if low in self.names:
            return low
        if make and re.fullmatch(_NAME, phrase) and low.split()[0] not in _NOT_NAMES:
            self.names[low] = phrase
            return low
        return None

    def _link(self, role: str, a: str, b: str, src: tuple) -> None:
        """a is b's <role>."""
        relation, gender = ROLES[role]
        if a == b:
            return
        if gender:
            self.gender.setdefault(a, gender)
        for r, x, y in ((relation, b, a), (_INVERSE[relation], a, b)):
            lst = self.stated.setdefault((r, x), [])
            if y not in [p for p, _ in lst]:
                lst.append((y, (src,)))

    def _read(self, text: str, src: tuple, last: bool) -> bool:
        m = _MY_ROLE_NAME.match(text)
        if m and _plural_role(m["role"]) in ROLES and m["name"].split()[0].lower() not in _NOT_NAMES:
            self._link(_plural_role(m["role"]), self._person(m["name"]), ME, src)
            return True
        m = re.match(r"^(?:I have|(?P<who>" + _NAME + r") has) (?:(?:a|an|one|two|three|four|five|six) )?(?:(?!and\b)\w+ )?(?P<role>[\w-]+)(?:,? (?:called|named) |, |: )(?P<names>.+)$", text)
        if m and _plural_role(m["role"]) in ROLES:
            return self._many(m["names"], _plural_role(m["role"]), m["who"] or "me", src)
        m = re.match(r"^(?P<a>" + _NAME + r") and (?P<b>" + _NAME + r") are (?:both )?(?P<role>siblings|brothers|sisters|cousins|twins|married|husband and wife)(?: to each other)?$", text) \
            or re.match(r"^(?P<a>I|" + _NAME + r") (?:is|am) (?P<role>married) to (?P<b>.+)$", text)
        if m:
            a, b = self._person(m["a"]), self._person(m["b"])
            role = {"siblings": "sibling", "twins": "sibling", "brothers": "brother", "sisters": "sister", "cousins": "cousin"}.get(m["role"], "spouse")
            if a and b:
                self._link(role, a, b, src)
                if ROLES[role][1]:
                    self.gender.setdefault(b, ROLES[role][1])
                return True
            return False
        m = re.match(r"^(?P<a>.+?) (?:is|was|are) (?:the |a |an )?(?:only |elder |older |younger |eldest |youngest |big |little |twin )?(?P<role>[\w-]+) (?:of|to) (?P<b>.+)$", text)
        if m and _plural_role(m["role"]) in ROLES:
            return self._many(m["a"], _plural_role(m["role"]), m["b"], src)
        m = re.match(r"^(?P<a>.+?) (?:is|are) (?P<b>my|My|our|.+?['’]s?) (?:only |elder |older |younger |eldest |youngest |big |little |twin )?(?P<role>[\w-]+)$", text)
        if m and _plural_role(m["role"]) in ROLES:
            return self._many(m["a"], _plural_role(m["role"]), m["b"], src)
        m = re.match(r"^(?P<b>[Mm]y|[Oo]ur|.+?['’]s?) (?:only |elder |older |younger |eldest |youngest |big |little |twin )?(?P<role>[\w-]+?)(?:['’]s? names?)? (?:is|are)" + _CALLED + r" (?P<a>.+)$", text)
        if m and _plural_role(m["role"]) in ROLES:
            return self._many(m["a"], _plural_role(m["role"]), m["b"], src)
        return last

    def _many(self, names: str, role: str, other: str, src: tuple) -> bool:
        for b in re.split(r",\s*(?:and\s+)?|\s+and\s+", other):
            who = self._person(b)
            if who is None:
                return False
            for name in re.split(r",\s*(?:and\s+)?|\s+and\s+", names):
                person = self._person(name)
                if person is None:
                    return False
                self._link(role, person, who, src)
        return True

    # ------------------------------------------------------------------ working relations out
    def _step(self, relation: str, who: str) -> dict[str, tuple]:
        """Everyone who is `who`'s <relation>, each with the sentences that prove it."""
        out = {b: proof for b, proof in self.stated.get((relation, who), ())}

        def through(first, second, direct=False):
            for mid, p1 in (self._near(first, who) if direct else self._step(first, who)).items():
                for end, p2 in (self._near(second, mid) if direct else self._step(second, mid)).items():
                    if end != who and end != mid and end not in out:
                        out[end] = tuple(dict.fromkeys(p1 + p2))
        if relation == "sibling":
            out = self._siblings(who)
        elif relation == "parent":
            for sib, p1 in self._siblings(who).items():  # brothers and sisters share their parents
                for end, p2 in self._near("parent", sib).items():
                    if end != who and end not in out:
                        out[end] = p1 + p2
        elif relation == "child":
            for kid, p1 in self._near("child", who).items():
                for end, p2 in self._siblings(kid).items():
                    if end != who and end not in out:
                        out[end] = p1 + p2
        elif relation == "grandparent":
            through("parent", "parent")
        elif relation == "grandchild":
            through("child", "child")
        elif relation == "great-grandparent":
            through("grandparent", "parent")
        elif relation == "great-grandchild":
            through("grandchild", "child")
        elif relation == "pibling":
            through("parent", "sibling")
            for mid, p1 in list(out.items()):
                for end, p2 in self._near("spouse", mid).items():
                    out.setdefault(end, p1 + p2)
            for end in self._step("parent", who):
                out.pop(end, None)
        elif relation == "nibling":
            through("sibling", "child")
            for mid, p1 in self._near("spouse", who).items():
                for sib, p2 in self._siblings(mid).items():
                    for end, p3 in self._near("child", sib).items():
                        out.setdefault(end, p1 + p2 + p3)
        elif relation == "cousin":
            for par, p1 in self._step("parent", who).items():
                for sib, p2 in self._siblings(par).items():
                    for end, p3 in self._step("child", sib).items():
                        if end != who:
                            out.setdefault(end, tuple(dict.fromkeys(p1 + p2 + p3)))
        elif relation == "parent-in-law":
            through("spouse", "parent")
        elif relation == "child-in-law":
            through("child", "spouse")
        elif relation == "sibling-in-law":
            through("spouse", "sibling")
            through("sibling", "spouse")
        return out

    def _near(self, relation: str, who: str) -> dict[str, tuple]:
        return {b: proof for b, proof in self.stated.get((relation, who), ())}

    def _siblings(self, who: str) -> dict[str, tuple]:
        found, todo = {}, [(who, ())]
        while todo:
            cur, proof = todo.pop(0)
            near = dict(self._near("sibling", cur))
            for par, p1 in self._near("parent", cur).items():
                for kid, p2 in self._near("child", par).items():
                    near.setdefault(kid, tuple(dict.fromkeys(p1 + p2)))
            for other, p in near.items():
                if other != who and other not in found:
                    found[other] = tuple(dict.fromkeys(proof + p))
                    todo.append((other, found[other]))
        return found

    def find(self, who: str, relation: str, gender: str = "") -> list[tuple[str, tuple, bool]]:
        """[(person, proof, whether the gender is known to fit)]; those known not to fit are left out."""
        out = []
        for person, proof in self._step(relation, who).items():
            g = self.gender.get(person, "")
            if not gender or not g or g == gender:
                out.append((person, proof, not gender or bool(g)))
        return out

    def relation(self, a: str, b: str):
        """What a is to b: (relation, proof) or None."""
        for relation in _SAY:
            proof = self._step(relation, b).get(a)
            if proof is not None:
                return relation, proof
        return None

    def _assumed(self, relation: str, a: str, b: str) -> str:
        """Half-brothers exist, so a parent found through a brother or sister is said with its assumption."""
        return ", if they share their parents" if relation in ("parent", "child") and a not in self._near(relation, b) else ""

    # ------------------------------------------------------------------ questions
    def _say(self, relation: str, person: str) -> str:
        return _SAY[relation][{"f": 0, "m": 1}.get(self.gender.get(person, ""), 2)]

    def _of(self, who: str) -> str:
        return "your" if who == ME else self.names[who] + "'s"

    def _is(self, who: str) -> str:
        return "You are" if who == ME else self.names[who] + " is"

    def answer(self, question: str):
        """(reply, proof) or None."""
        if len(self.names) < 2:
            return None
        q = question.strip().rstrip("?").strip()
        owner = r"(?:(?P<own>.+?['’]s?|[Mm]y|[Oo]ur) (?P<role>[\w-]+)|(?:the |an? )?(?P<role2>[\w-]+) of (?P<own2>.+))"

        def parts(m):
            role = _plural_role(m["role"] or m["role2"])
            return (role, self._person(m["own"] or m["own2"], make=False)) if role in ROLES else (None, None)
        m = re.match(r"^(?:who|what) (?:is|are|was|were) (?:the names? of )?" + owner + r"(?:['’]s? names?|['’]? called)?$", q, re.I) \
            or re.match(r"^name " + owner + "$", q, re.I)
        if m:
            role, who = parts(m)
            return self._list(role, who) if who else None
        m = re.match(r"^how many (?P<role>[\w-]+) (?:does (?P<own>.+) have|do (?P<me>I|we) have)$", q, re.I)
        if m and _plural_role(m["role"]) in ROLES:
            who = self._person(m["own"] or "me", make=False)
            found = self.find(who, *ROLES[_plural_role(m["role"])]) if who else []
            if not found or not all(f[2] for f in found):
                return None
            names = _join([self.names[f[0]] for f in found])
            return f"{len(found)} that I know of: {names}.", _merge(f[1] for f in found)
        m = re.match(r"^(?:how (?:is|am|are) (?P<a>.+?) related to (?P<b>.+)|(?:what|who) (?:is|am) (?P<a2>.+?) to (?P<b2>.+)|how are (?P<a3>.+?) and (?P<b3>.+?) related)$", q, re.I)
        if m:
            a = self._person(m["a"] or m["a2"] or m["a3"], make=False)
            b = self._person(m["b"] or m["b2"] or m["b3"], make=False)
            got = self.relation(a, b) if a and b and a != b else None
            if not got:
                return None
            return f"{self._is(a)} {self._of(b)} {self._say(got[0], a)}.", got[1]
        m = re.match(r"^(?:is|are|am|was) (?P<who>.+?) (?P<rest>(?:my|our|the|an?|\S+['’]s?|\S+ \S+['’]s?) .+|[\w-]+ of .+)$", q, re.I)
        if m:
            n = re.match("^" + owner + "$", m["rest"], re.I)
            a = self._person(m["who"], make=False)
            role, b = parts(n) if n else (None, None)
            return self._check(a, role, b) if a and b and a != b else None
        m = re.match(r"^(?:does (?P<who>.+?)|do (?P<me>I|we)) have (?:an? |any )(?P<role>[\w-]+)$", q, re.I)
        if m and _plural_role(m["role"]) in ROLES:
            who = self._person(m["who"] or "me", make=False)
            found = [f for f in self.find(who, *ROLES[_plural_role(m["role"])]) if f[2]] if who else []
            if found:
                return f"Yes: {_join([self.names[f[0]] for f in found])}.", _merge(f[1] for f in found)
        return None

    def unknown(self, question: str) -> tuple[str, str] | None:
        """(person, role) when a question asks for a relative of someone here that no note tells."""
        m = re.match(r"^who (?:is|was|are) (?P<own>.+?['’]s?) (?P<role>[\w-]+)\W*$", question.strip(), re.I)
        if not m or _plural_role(m["role"]) not in ROLES:
            return None
        who, role = self._person(m["own"], make=False), _plural_role(m["role"])
        if who is None:  # someone no family note names
            name = re.sub(r"['’]s?$", "", m["own"])
            return (name, role) if re.fullmatch(_NAME, name) else None
        return (self.names[who], role) if who != ME and not self.find(who, *ROLES[role]) else None

    def _list(self, role: str, who: str):
        relation, gender = ROLES[role]
        found = self.find(who, relation, gender)
        known = [f for f in found if f[2]]
        if known:
            shown = [f[0] for f in known]
            names = _join([self.names[p] for p in shown])
            if len(shown) == 1:
                return f"{self._is(shown[0])} {self._of(who)} {self._say(relation, shown[0]) if gender else role}{self._assumed(relation, shown[0], who)}.", known[0][1]
            word = role if role not in ("child", "grandchild", "great-grandchild") else role + "ren"
            word = word if word.endswith("ren") else re.sub(r"^(\w[\w]*)", r"\1s", role) if "-in-law" in role else role + "s"
            return f"{names[0].upper() + names[1:]} are {self._of(who)} {word}.", _merge(f[1] for f in known)
        if len(found) == 1:  # a grandparent, but nothing says which
            either = _SAY[relation][2]
            return (f"{self._is(found[0][0])} {self._of(who)} {either}, but your notes don't say which.", found[0][1])
        return None

    def _check(self, a: str, role: str, b: str):
        relation, gender = ROLES[role]
        proof = self._step(relation, b).get(a)
        g = self.gender.get(a, "")
        if proof is not None:
            if not gender or g == gender:
                sure = self._assumed(relation, a, b)
                return f"{'Probably yes' if sure else 'Yes'}. {self._is(a)} {self._of(b)} {role}{sure}.", proof
            if g:
                return f"No. {self._is(a)} {self._of(b)} {self._say(relation, a)}.", proof
            return f"I can't tell which: {self._is(a)} {self._of(b)} {_SAY[relation][2]}.", proof
        got = self.relation(a, b)
        if got and relation in _BLOOD | {"spouse"} and got[0] in _BLOOD | {"spouse"}:
            return f"No. {self._is(a)} {self._of(b)} {self._say(got[0], a)}.", got[1]
        if relation == "parent" and gender:
            other = [f for f in self.find(b, relation, gender) if f[2]]
            if len(other) == 1:
                return f"No. {self._is(other[0][0])} {self._of(b)} {role}.", other[0][1]
        return None

    def aliases(self) -> dict[str, str]:
        """'my sister' -> 'priya', for every role that only one person has."""
        out = {}
        for role, (relation, gender) in ROLES.items():
            if not self.stated.get((relation, ME)) :
                continue
            found = [f for f in self.find(ME, relation, gender)]
            if len(found) == 1 and found[0][2]:
                out["my " + role] = self.names[found[0][0]]
        return out


def _merge(proofs) -> tuple:
    return tuple(dict.fromkeys(s for p in proofs for s in p))


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
