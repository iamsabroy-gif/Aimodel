"""Short story problems: "Tom has 5 apples and buys 3 more. How many apples does he have now?"

The story is read clause by clause, keeping track of *who* has *what*. A number only counts when it belongs to
the same owner and the same kind of thing as the question asks about. Everything else is declined (None) and left
to the other ways of answering: "I don't know" is better than a wrong sum that looks like a calculation.
Reading English with patterns is never perfect, so when adding a pattern, add stories it must decline too.
"""

from __future__ import annotations

import re
from fractions import Fraction

from .mathsolver import _format, join_thousands, words_to_numbers

_ADD = set("buy buys bought get gets got find finds found receive receives received gain gains gained pick picks "
           "picked add adds added earn earns earned collect collects collected win wins won arrive arrives arrived "
           "join joins joined make makes made grow grows grew plant plants planted".split())
_GIVE = {"give", "gives", "gave"}
_AWAY = set("take takes took throw throws threw fly flies flew run runs ran go goes went walk walks walked swim "
            "swims swam move moves moved".split())  # these only take something off with "away"
_SUB = _GIVE | _AWAY | set("lose loses lost eat eats ate sell sells sold spend spends spent break breaks broke use "
                           "uses used drop drops dropped leave leaves left donate donates donated remove removes "
                           "removed pay pays paid drink drinks drank waste wastes wasted disappear disappears "
                           "disappeared".split())
_HAVE = set("has have had holds hold held contains contain contained carries carry carried owns own owned".split())
_BE = {"is", "are", "was", "were"}
_VERBS = _ADD | _SUB | _HAVE | _BE | {"given"}

_HE, _SHE, _IT, _THEY = {"he", "him"}, {"she", "her"}, {"it"}, {"they", "them"}
_PRONOUNS = {w: g for g, ws in (("m", _HE), ("f", _SHE), ("n", _IT), ("p", _THEY)) for w in ws}
_FILLER = set("the a an then later next now also today so after that more another extra up away out back of".split())
# where the name of the thing ends: "5 apples | on the table"
_STOP = _VERBS | set("on in at from to for with of and each every per apiece who which that equally evenly among "
                     "between into left more now altogether together total remain remains do does did can will "
                     "sit sits sat stand stands stood play plays played share shares shared split divide divided "
                     "away back today later than a an the there".split())
_ASK_WORDS = set("how many much do does has have are is there now left remain remains remaining still in total "
                 "altogether together all the end of".split()) | set(_PRONOUNS)
_CURRENCY = set("dollar dollars euro euros pound pounds rupee rupees".split())
# amounts that are not plain numbers, things that did not really happen, comparisons: not safe to add up
_UNSAFE = re.compile(r"\b(?:half|twice|thrice|double[sd]?|triple[sd]?|dozens?|quarters?|thirds?|some|several|few|all|"
                     r"both|rest|same|percent|not|never|no|none|\w+n't|if|wants?|wanted|plans?|planned|hopes?|hoped|"
                     r"tr(?:y|ies|ied)|needs?|needed|will|would|could|might|may|should|almost|nearly|about|"
                     r"around|least|most|than|times|fewer|less|before|ago|unless|until|or)\b|%")
_IRREGULAR = {"children": "child", "people": "person", "men": "man", "women": "woman", "mice": "mouse",
              "geese": "goose", "feet": "foot", "teeth": "tooth", "leaves": "leaf", "loaves": "loaf"}
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _tokens(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+(?:['’-][^\W\d_]+)*", text)


def _is_number(token: str) -> bool:
    return bool(_NUMBER.fullmatch(token))


def _forms(word: str) -> set[str]:
    out = {word, _IRREGULAR.get(word, word)}
    if word.endswith("ies"):
        out.add(word[:-3] + "y")
    if word.endswith("es"):
        out.add(word[:-2])
    if word.endswith("s"):
        out.add(word[:-1])
    return out


def _same(a: list[str], b: list[str]) -> bool:
    """The same thing? "pens" can stand for "red pens"; "blue pens" can't. Nothing named fits anything."""
    return all(_forms(x) & _forms(y) for x, y in zip(reversed(a), reversed(b)))


def _thing(tokens: list[str]) -> list[str]:
    """The thing being counted, from the words after a number: "5 red apples on a table" -> [red, apples]."""
    if tokens and tokens[0] in ("more", "extra"):
        tokens = tokens[1:]
    out = []
    for t in tokens:
        if t in _STOP or _is_number(t):
            break
        out.append(t)
    return out


def _asked_thing(ask: list[str]) -> list[str]:
    i = next(i for i in range(len(ask) - 1) if ask[i] == "how" and ask[i + 1] in ("many", "much"))
    thing = _thing(ask[i + 2:])
    return [] if thing == ["money"] else thing


def _result(expression: str, value: Fraction, steps: list[str] | None = None) -> dict:
    return {"answer": _format(value), "expression": expression,
            "steps": steps or [f"{expression} = {_format(value)}"], "story": True}


def _amounts(story: list[list[str]]) -> list[tuple[Fraction, list[str], int, int]]:
    """Every number with its thing and where it is: (value, thing, sentence, position)."""
    return [(Fraction(t), _thing(s[i + 1:]), n, i) for n, s in enumerate(story) for i, t in enumerate(s)
            if _is_number(t)]


def _known_words(ask: list[str], story: list[list[str]], extra: str = "") -> bool:
    """Is every word of the question understood? One unknown word ("at first") can change what is asked."""
    seen = {f for s in story for t in s for f in _forms(t)}
    allowed = _ASK_WORDS | set(extra.split()) | {"money"}
    return all(t in allowed or _forms(t) & seen for t in ask)


# ------------------------------------------------------------------ the kinds of story
def _difference(ask: list[str], story: list[list[str]]):
    """ "Ann has 12 books. Bob has 8 books. How many more books does Ann have than Bob?" """
    if len(story) != 2 or "than" not in ask:
        return None
    people = []
    for s in story:
        s = [t for t in s if t not in ("the", "a", "an")]
        if len(s) < 3 or not _is_number(s[2]) or sum(map(_is_number, s)) != 1 or "more" in s:
            return None
        people.append((s[0], s[1], Fraction(s[2]), _thing(s[3:])))
    (_, verb1, _, thing1), (_, verb2, _, thing2) = people
    cut = ask.index("than")
    before, after = ask[:cut], ask[cut + 1:]
    way = next((t for t in before if t in ("more", "fewer", "less")), None)
    asked = _thing(before[before.index(way) + 1:]) if way else []
    if way is None or verb1 != verb2 or not _same(thing1, thing2) or not _same(asked, thing1 or thing2):
        return None
    first = [p for p in people if p[0] in before and p[0] not in after]
    second = [p for p in people if p[0] in after and p[0] not in before]
    if len(first) != 1 or len(second) != 1 or not _known_words(ask, story, "more fewer less than did"):
        return None
    big, small = (first[0][2], second[0][2]) if way == "more" else (second[0][2], first[0][2])
    if big < small:
        return None  # it has the story the wrong way round
    return _result(f"{_format(big)} - {_format(small)}", big - small)


def _sharing(ask: list[str], story: list[list[str]]):
    """ "24 sweets are shared equally among 6 children" and "6 children shared 24 sweets equally". """
    amounts, words = _amounts(story), [t for s in story for t in s]
    if len(amounts) != 2 or not {"each", "every", "per"} & set(ask) or {"each", "every", "per"} & set(words):
        return None
    where = [next((i for i, t in enumerate(s) if t in ("share", "shares", "shared", "split", "divide", "divides",
                                                        "divided", "distributed")), None) for s in story]
    sentence = next((n for n, i in enumerate(where) if i is not None), None)
    if sentence is None:
        return None
    verb = where[sentence]
    groups = [a for a in amounts if a[3] and story[a[2]][a[3] - 1] in ("among", "between", "into")]
    if not groups and {"equally", "evenly"} & set(words) and not {"among", "between", "into", "with"} & set(words) \
            and not _BE & set(story[sentence][max(verb - 1, 0):verb]) \
            and all(a[2] == sentence for a in amounts) and amounts[0][3] < verb < amounts[1][3]:
        groups = [amounts[0]]  # the ones doing the sharing come first
    if len(groups) != 1 or groups[0][0] == 0:
        return None
    total = next(a for a in amounts if a is not groups[0])
    if not _same(_asked_thing(ask), total[1]) or not _known_words(ask, story, "each every per get gets receive"):
        return None
    return _result(f"{_format(total[0])} / {_format(groups[0][0])}", total[0] / groups[0][0])


def _groups(ask: list[str], story: list[list[str]]):
    """ "There are 4 boxes with 6 pencils each" and "Tom buys 3 pens. Each pen costs 2 dollars". """
    amounts = _amounts(story)
    marks = [(n, i) for n, s in enumerate(story) for i, t in enumerate(s) if t in ("each", "every", "per", "apiece")]
    if len(amounts) != 2 or len(marks) != 1 or {"left", "remain", "remains", "remaining"} & set(ask):
        return None
    if not {"total", "altogether", "all", "together"} & set(ask) and not {"are", "there"} <= set(ask) \
            and not {"does", "have"} <= set(ask):
        return None
    n, i = marks[0]
    named = story[n][i + 1:i + 2]
    if named and named[0] not in _STOP | {"costs", "cost", "weighs"}:  # "each box": the other number counts boxes
        many = [a for a in amounts if a[1] and _same(named, a[1])]
    else:  # "4 boxes with 6 pencils each", "There are 4 boxes. Each has 6 pencils."
        many = [amounts[0]]
    if len(many) != 1:
        return None
    size = next(a for a in amounts if a is not many[0])
    if size[2] != n or not many[0][1] or not size[1] or _same(many[0][1], size[1]) \
            or not _same(_asked_thing(ask), size[1]) or not _known_words(ask, story, "cost pay spend"):
        return None
    return _result(f"{_format(amounts[0][0])} * {_format(amounts[1][0])}", amounts[0][0] * amounts[1][0])


class _Unclear(Exception):
    pass


class _Ledger:
    """How many of one thing one owner has, as the story goes on. Raises _Unclear rather than guess."""

    def __init__(self) -> None:
        self.owner: str | None = None  # "" when nobody owns them ("There are 15 birds")
        self.thing: list[str] = []
        self.total = Fraction(0)
        self.steps: list[str] = []
        self.subject = ""        # who the last clause was about: "It sold 20 and received 30"
        self.genders: set[str] = set()  # pronouns that have stood for the owner
        self.others = False      # somebody else was mentioned, so a new pronoun could be them

    def who(self, words: list[str]) -> str:
        """The owner's name if `words` mean the owner, else whoever they mean."""
        words = [w for w in words if w not in _FILLER]
        if not words:
            return self.subject
        gender = _PRONOUNS.get(words[-1])
        if gender:
            if self.others and gender not in self.genders:
                raise _Unclear
            self.genders.add(gender)
            return self.owner or ""
        name = " ".join(words)
        if name != self.owner:
            self.others = True
        return name

    def start(self, before: list[str], number: str, after: list[str]) -> None:
        self.thing, self.total = _thing(after), Fraction(number)
        rest = after[len(self.thing):]
        if not before:  # "15 birds are on a tree"
            if (_ADD | _SUB) & set(rest):
                raise _Unclear
            self.owner = ""
        elif before[0] == "there" and len(before) == 2 and before[1] in _BE:
            self.owner = ""
        elif before[-1] in _HAVE | _ADD and "for" not in rest and not (_ADD | _SUB) & set(rest):
            self.owner = " ".join(w for w in before[:-1] if w not in _FILLER)
            if not self.owner or set(self.owner.split()) & _VERBS:
                raise _Unclear
            if self.owner in _PRONOUNS:
                self.genders.add(_PRONOUNS[self.owner])
        else:
            raise _Unclear
        self.subject = self.owner

    def change(self, before: list[str], number: str, after: list[str]) -> None:
        thing = _thing(after)
        rest = after[len(thing) + (after[:1] in (["more"], ["extra"])):]
        if not _same(thing, self.thing):
            raise _Unclear
        up = self._by_itself(rest) if all(w in _FILLER for w in before) else self._by_someone(before, rest)
        n = Fraction(number)
        new = self.total + n if up else self.total - n
        self.steps.append(f"{_format(self.total)} {'+' if up else '-'} {_format(n)} = {_format(new)}")
        self.total = new

    def _by_itself(self, rest: list[str]) -> bool:
        """ "6 fly away", "3 more arrive", "2 are given to Ann". """
        verbs = [w for w in rest if w in _ADD | _SUB | {"given"}]
        if len(verbs) != 1 or rest.index(verbs[0]) > 1:
            raise _Unclear
        verb = verbs[0]
        if verb == "given":
            if "to" not in rest:
                raise _Unclear
            return self.who(rest[rest.index("to") + 1:]) == self.owner
        if verb in _AWAY and "away" not in rest:
            raise _Unclear
        if verb in ("arrive", "arrives", "arrived", "join", "joins", "joined"):
            return True
        if verb in _SUB - _GIVE:
            return False
        raise _Unclear  # "3 are found": by whom?

    def _by_someone(self, before: list[str], rest: list[str]) -> bool:
        at = next((i for i, w in enumerate(before) if w in _VERBS), None)
        if at is None or set(rest) & _VERBS:  # "She found 3 were broken"
            raise _Unclear
        verb, between = before[at], [w for w in before[at + 1:] if w not in _FILLER]
        others = self.others
        actor = self.subject = self.who(before[:at])
        mine = actor == self.owner
        if verb in _BE:  # "Tom is given 3 more"
            if between != ["given"] or not mine:
                raise _Unclear
            return True
        if verb in _GIVE:
            to = between or (rest[rest.index("to") + 1:] if "to" in rest else [])
            if not mine:
                self.others = others  # "Ann gave him 4": "him" isn't Ann, so she doesn't make it unclear
            receiver = self.who(to) if to else None
            self.others = self.others or not mine
            if mine and receiver != self.owner:
                return False
            if not mine and self.owner and receiver == self.owner:
                return True
            if not mine and not self.owner:
                return False  # "There are 5 apples. Tom gives 2 to Ann."
            raise _Unclear
        if between or verb in _HAVE or verb in ("leave", "leaves", "left") or verb in _AWAY and "away" not in before + rest:
            raise _Unclear
        if verb in _ADD:
            if not mine or not self.owner or {"for", "to"} & set(rest):
                raise _Unclear  # somebody else got them
            return True
        if mine or not self.owner:  # "There are 5 apples. Tom eats 2."
            return False
        raise _Unclear


def _running_total(ask: list[str], text: list[str]):
    """Start with the first number, then add or take away what happens to it."""
    ledger = _Ledger()
    try:
        for sentence in text:
            pieces = re.split(r"(\band then\b|\bthen\b|\bbut\b|,|;|\band\b)", sentence)
            for i in range(0, len(pieces), 2):
                words = _tokens(pieces[i])
                numbers = [k for k, w in enumerate(words) if _is_number(w)]
                if not numbers:
                    if set(words) & (_ADD | _SUB | {"given"}):
                        return None  # something happened, but not how much: "He eats an apple."
                    joined = i + 1 < len(pieces) and pieces[i + 1] == "and"
                    if words and joined and not set(words) & _VERBS:
                        return None  # "Tom and Ann have 5 apples"
                    if set(words) & (_VERBS | set(_PRONOUNS)):
                        ledger.others = True  # "Ann has a dog.": "she" may be Ann from here on
                    continue
                if len(numbers) > 1:
                    return None
                k = numbers[0]
                (ledger.start if ledger.owner is None else ledger.change)(words[:k], words[k], words[k + 1:])
        if ledger.owner is None or not ledger.steps or ledger.total < 0:
            return None
        if not _same(_asked_thing(ask), ledger.thing):
            return None
        # the question must be about the owner, now: every word in it has to be one I understand
        first = next(s for s in text if _NUMBER.search(s))
        known = {f for w in _tokens(first) for f in _forms(w)} - (_VERBS - _BE)
        if not all(w in _ASK_WORDS or w == "money" or _forms(w) & known for w in ask):
            return None
        for w in ask:
            if w in _PRONOUNS and ledger.owner:
                ledger.who([w])
    except _Unclear:
        return None
    return _result(ledger.steps[-1].split(" = ")[0], ledger.total, ledger.steps)


def solve_story(text: str):
    """{"answer", "expression", "steps"} for a simple story problem, or None."""
    t = join_thousands(words_to_numbers(text.strip().lower().replace("’", "'")))
    t = re.sub(r"[$€£₹]\s*(\d+(?:\.\d+)?)", r"\1 dollars", t)
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
    if len(parts) < 2 or not re.search(r"\bhow (?:many|much)\b", parts[-1]):
        return None
    story, ask = parts[:-1], _tokens(parts[-1])
    if not any(_NUMBER.search(s) for s in story) or any(_UNSAFE.search(s) for s in story):
        return None
    if {w for s in story for w in _tokens(s)} & _CURRENCY and re.search(r"[$€£₹]", text) \
            and len(set(re.findall(r"[$€£₹]", text))) > 1:
        return None  # two currencies
    words = [_tokens(s) for s in story]
    if "than" in ask:
        return _difference(ask, words)
    if {"each", "every", "per", "apiece"} & {w for s in words + [ask] for w in s}:
        return _sharing(ask, words) or _groups(ask, words)
    return _running_total(ask, story)
