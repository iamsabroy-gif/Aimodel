"""What one sentence really claims: enough to tell "Tom hit Sam" from "Sam hit Tom", something that happened from
something that nearly did, and two sources that disagree from two that are both right."""

from __future__ import annotations

import re
from functools import lru_cache

from .text import STOPWORDS, past_forms, tokenize
from .reasoning import stem

# ------------------------------------------------------------------ did it really happen?
_UNREAL = re.compile(
    r"\b(?:fail(?:s|ed|ing)?|almost|nearly|tr(?:y|ies|ied|ying) to|attempt(?:s|ed|ing)? to|refus(?:e|es|ed|ing)|"
    r"declin(?:e|es|ed) to|if|unless|would|could have|might|may have|should have|supposed(?:ly)?|alleged(?:ly)?|"
    r"reportedly|rumou?red|perhaps|maybe|(?:once|long|wrongly|mistakenly|falsely) (?:thought|believed)|"
    r"(?:thought|believed|considered|said|claimed|expected) (?:that|to)|"
    r"(?:people|scientists|some|many|they|others|critics|experts) (?:\w+ )?(?:think|thought|believe|believed|claim|claimed|say|said)|"
    r"(?:plan(?:s|ned)?|hop(?:e|es|ed)|want(?:s|ed)?|intend(?:s|ed)?|wish(?:es|ed)?|dream(?:s|ed|t)?|pretend(?:s|ed)?) (?:to|of)|"
    r"(?:once|formerly|previously) (?:called|known as|classed as|considered)|used to|formerly|"
    r"myths?|legends?|hardly|barely|instead of|rather than)\b", re.I)


def unreal(sentence: str, question: str = "") -> bool:
    """'Anna failed to win', 'Scientists once thought Mars had canals': it does not say the thing is so.
    A question that asks in the same words ("Did Anna fail to win?") may still use the sentence."""
    if _UNREAL.search(question):
        return False
    if re.search(r"\b(?:if|unless)\b", sentence, re.I):
        return True
    # only up to the last word asked about: "birds which live almost exclusively in the south" are still birds
    missing = [{stem(w)} | {stem(f) for f in past_forms(w)} for w in tokenize(question) if w not in STOPWORDS]
    end = len(sentence)
    for m in re.finditer(r"[\w'’-]+", sentence):
        missing = [forms for forms in missing if stem(m.group().lower()) not in forms]
        if not missing:
            end = m.end()
            break
    return bool(_UNREAL.search(sentence[:end]))


_BESIDE = re.compile(r"\b(?:near|than|unlike|outside|beside)\s+(?:(?:the|a|an)\s+)?([\w'’-]+)", re.I)


def beside(sentence: str, question: str) -> bool:
    """"Rome is near Paris" and "bigger than an elephant" name the second thing only to compare or place the first."""
    if _BESIDE.search(question):
        return False
    asked = {stem(w) for w in tokenize(question) if w not in STOPWORDS}
    return any(stem(m.group(1).lower()) in asked for m in _BESIDE.finditer(sentence))


# ------------------------------------------------------------------ who did what
_ROLES = {"to", "from", "by", "of", "with", "for", "against", "under", "over", "into", "without"}
_BETWEEN = {"was", "were", "is", "are", "has", "have", "had", "been", "be", "also", "later", "then", "once", "first",
            "finally", "soon", "often", "usually", "always", "eventually", "successfully", "the", "a", "an", "his",
            "her", "its", "their", "in", "on", "at", "it", "he", "she", "they", "did", "do", "does", "can", "will"}
_MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december"}
_FIRST_TO = re.compile(r"\b(?:is|was|are|were|became) (?:the |an? )?(?:first|second|third|only|last|youngest|oldest) "
                       r"(?:\w+ ){0,3}?to\b", re.I)
_WHEN_FIRST = re.compile(r"^(?:in|on|by|during|around)\s+(?:\w+\s+){0,2}\d{3,4},?\s+", re.I)


def says_so(question: str, clause: str) -> bool:
    """Does the clause say what a yes/no question asks: the same words in the same roles?
    The subject must open the clause, the words must come in the question's order, and nothing that could
    change who did what to whom may stand between them. When in doubt: no."""
    asked = tokenize(question)[1:]  # without "did", "is" ...
    past = tokenize(question)[0] in ("did", "was", "were", "had")
    clause = _FIRST_TO.sub(" ", _WHEN_FIRST.sub("", clause.strip()))
    raw = clause.rstrip(" .!")
    heard = tokenize(raw)
    at, roles, first = 0, set(), True
    matched = False
    for word in asked:
        if word in STOPWORDS:
            if word in _ROLES:
                roles.add(word)
            continue
        forms = {stem(word)} | ({stem(f) for f in past_forms(word)} if past else set())
        spot = next((i for i in range(at, len(heard)) if stem(heard[i]) in forms), None)
        if spot is None:
            return False
        gap = heard[at:spot]
        if first and any(w not in ("the", "a", "an") for w in gap):
            return False  # "The brother of Tom hit Sam" is not about Tom
        if any(w not in _BETWEEN and w not in _ROLES and w not in _MONTHS and not w[0].isdigit() for w in gap):
            return False
        if {w for w in gap if w in _ROLES} != roles:
            return False  # "from Rome" is not "to Rome"
        at, roles, first, matched = spot + 1, set(), False, True
    if not matched or roles:
        return False
    after = heard[at] if at < len(heard) else ""
    # "Tom hit Sam's car", "Tom ate fish fingers": the last word only describes something else
    return not after or after in STOPWORDS or after[0].isdigit() or after in ("because", "during", "after", "before",
                                                                            "while", "until", "since", "near", "across", "along",
                                                                            "through", "around", "behind", "within",
                                                                            "between", "towards", "throughout") \
        or bool(re.search(re.escape(heard[at - 1]) + r"\s*[,;:(]", raw, re.I))


# ------------------------------------------------------------------ what something is
_BE = {"is", "are", "was", "were"}
_PLACED = {"in", "on", "at"}
_TURNS_AWAY = {"that", "which", "who", "whose", "than", "like", "unlike", "near", "from", "with", "by", "between",
               "for", "against", "to", "when", "where", "because", "beside", "outside"}
_KINDS = {"group", "type", "kind", "species", "genus", "breed", "family", "form", "class", "sort", "number", "order"}


def describes(question: str, clause: str) -> bool:
    """Does the clause say what "Is X a Y?" asks? X comes first, then "is" (or "listed ... as"), then Y, with
    nothing between that turns the description to something else: "Rome is near Paris" does not put Rome in Paris,
    and "the wolf is the ancestor of the dog" does not make it a dog."""
    asked, heard = tokenize(question), tokenize(clause)
    if not asked or asked[0] not in _BE or set(asked) & (_ROLES | {"and", "or", "than"}):
        return False
    words = [(w, asked[i - 1]) for i, w in enumerate(asked) if i and w not in STOPWORDS]
    if len(words) < 2:
        return False
    stems = [stem(w) for w in heard]
    # where the thing ends and its description starts isn't marked in the question, so try each split
    for cut in range(1, len(words)):
        thing, what = [stem(w) for w, _ in words[:cut]], words[cut:]
        for start in (i for i, w in enumerate(stems) if w == thing[0]):
            if start and heard[start - 1] in _ROLES | {"that", "than"}:
                continue  # "The wife of Tom is rich"
            at = start
            for w in thing[1:]:
                at = next((i for i in range(at + 1, min(at + 6, len(stems))) if stems[i] == w), None)
                if at is None:
                    break
            if at is None:
                continue
            size = len(what)
            if (start >= size and stems[start - size:start] == [stem(w) for w, _ in what]
                    and what[0][1] not in {"a", "an", "the"} | _PLACED):
                return True  # "the two-humped Bactrian camel"
            link = next((i for i in range(at + 1, min(at + 4, len(heard))) if heard[i] in _BE or heard[i] == "as"), None)
            if link is None:
                continue
            spot, ok = link, True
            for word, before in what:
                spot_was, spot = spot, next((i for i in range(spot + 1, len(stems)) if stems[i] == stem(word)), None)
                if spot is None:
                    ok = False
                    break
                gap = heard[spot_was + 1:spot]
                if any(g in _TURNS_AWAY or (g == "of" and not (k and gap[k - 1] in _KINDS)) for k, g in enumerate(gap)):
                    ok = False
                    break
                near = [g for g in gap if g not in ("the", "a", "an")][-1:]
                place = next((w for w in reversed(asked[:asked.index(word)][-2:]) if w in _PLACED), None)
                if place and near != [place]:
                    ok = False
                    break
                if not place and near and near[0] in _PLACED:
                    ok = False
                    break
            if not ok:
                continue
            after = heard[spot + 1] if spot + 1 < len(heard) else ""
            noun = what[-1][1] in ("a", "an") or (len(what) > 1 and what[0][1] in ("a", "an"))
            joined = after and after not in STOPWORDS and not after.endswith(("ed", "ing")) and after not in (
                "made", "native", "found", "known", "born", "built", "grown", "eaten", "used", "near", "because")
            ends = re.search(re.escape(heard[spot]) + r"\s*[,;:(.]", clause, re.I)
            if noun and joined and not ends:
                continue  # "Rex is a dog walker"
            return True
    return False


# ------------------------------------------------------------------ one value or many
_NUM = r"\d[\d,]*(?:\.\d+)?"
_ABOUT = r"(?:about|around|roughly|approximately|some|nearly|almost)"
_MEASURE = re.compile(  # a present-tense measurement holds one value: "is 34 metres tall", "has a diameter of 90 km"
    r"^(?P<head>.+?\s(?:is|are|weighs?|measures?|stands?|has|have)\s+(?:(?:on|at|in)\s+)?"
    r"(?:(?:an?|the)\s+(?:[\w-]+\s+){1,3}of\s+)?)(?P<about>" + _ABOUT + r"\s+)?(?P<value>" + _NUM + r")(?P<tail>%?(?![\d-]).*)$",
    re.I)
_MONTH = "|".join(m.capitalize() for m in sorted(_MONTHS))
_ONCE = re.compile(  # things that happen once: "was born in 1912", "opened in 1937"
    r"^(?P<head>.+?\s(?:(?:was|were)\s+(?:\w+ly\s+)?(?:born|founded|built|completed|established|opened|published|"
    r"invented|discovered|created|formed|launched)|opened|died|sank)(?:\s+(?:in|at|near|by)\s+[^\d,]+?)??)\s+"
    r"(?:in|on)\s+(?P<about>" + _ABOUT + r"\s+)?(?:(?:(?P<day>\d{1,2})\s+)?(?P<month>" + _MONTH + r")\s+)?"
    r"(?P<year>1\d{3}|20\d\d)(?P<tail>\D*)$", re.I)
_VAGUE = re.compile(r"^(?:it|its|this|that|these|those|there|they|he|she|his|her|their|one|some)\b", re.I)


@lru_cache(maxsize=100_000)
def single_value(sentence: str):
    """(what is stated, its value, whether it is approximate) when a sentence gives something that can only have
    one value, else None. Repeated events and past counts ("erupted in 1669", "had 200 visitors in 1990") have
    many right answers, so they give None. Every other number must match: Room 12 is not Room 14."""
    text = " ".join(sentence.split()).rstrip(" .!")
    if _VAGUE.match(text):
        return None  # "It is 30 metres tall" - what is?
    m = _ONCE.match(text)
    if m:
        # where it happened, or what else is said, does not change what the date is a date of
        return ("once", m["head"].lower()), (int(m["year"]), (m["month"] or "").lower(), int(m["day"] or 0)), bool(m["about"])
    m = _MEASURE.match(text)
    if m:
        return ("measure", m["head"].lower(), m["tail"].lower()), float(m["value"].replace(",", "")), bool(m["about"])
    return None


def values_differ(a, b) -> bool:
    """Do two single_value() results about the same thing contradict each other? Rounding does not."""
    if a is None or b is None or a[0] != b[0]:
        return False
    x, y, loose = a[1], b[1], a[2] or b[2]
    if a[0][0] == "once":
        if x[0] != y[0]:
            return not loose or abs(x[0] - y[0]) > 10
        return bool(x[1] and y[1] and x[1] != y[1]) or bool(x[2] and y[2] and x[2] != y[2])
    return abs(x - y) > 0.05 * max(abs(x), abs(y)) if loose else x != y
