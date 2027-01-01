"""Understanding a question before answering it: typos, synonyms and "which X are Y?" questions."""

from __future__ import annotations

import re

from . import reasoning as rsn
from .reasoning import stem
from .text import STOPWORDS, tokenize

# Everyday words for the things facts are usually about, mapped to the word the facts use.
SYNONYMS = {
    "dwell": "live", "dwells": "live", "reside": "live", "resides": "live", "inhabit": "live",
    "inhabits": "live", "habitat": "live",
    "consume": "eat", "consumes": "eat", "devour": "eat", "devours": "eat", "feed": "eat",
    "feeds": "eat", "diet": "eat",
    "construct": "build", "constructs": "build", "manufacture": "make", "manufactures": "make",
    "produce": "make", "produces": "make",
    "purpose": "use", "utilize": "use", "utilizes": "use",
}
# Words that mean nearly the same when asking about something. A question and the text that answers it
# often use different ones ("What do penguins eat?" / "Most penguins feed on krill").
FAMILIES = [
    "eat feed consume devour diet herbivorous carnivorous omnivorous herbivore carnivore omnivore",
    "live inhabit dwell reside habitat found range native indigenous endemic",
    "tall height high elevation tallest highest",
    "long length lengthy",
    "big large huge size sized biggest largest area",
    "small little tiny smallest",
    "old age aged",
    "deep depth",
    "wide width broad",
    "heavy weigh weight mass",
    "fast speed quick rapid",
    "make produce create manufacture generate",
    "build construct erect",
    "use utilize purpose",
    "begin start originate source headwaters",
    "die death dead killed",
    "discover find",
    "first earliest initial",
    "climb ascend ascent",
    "defend protect defence defense",
    "kind type species sort",
    "known called named",
    "similar alike",
    "area region location",
    "danger hazard risk threat",
    "buy purchase",
    "color colour hue shade colored coloured",
    "give gave given gift donate present",
    "create design invent devise develop establish",
    "sink sank sunk sinking",
    "make made making",
    "build built",
    "find found",
    "eat ate eaten",
    "take took taken",
    "grow grew grown",
    "begin began begun",
    "break broke broken",
    "write wrote written",
    "teach taught educate educated train trained instruct instructed tutor tutored",
    "baby young offspring juvenile calf cub joey pup",
    "fly flew flown",
    "draw drew drawn",
    "drive drove driven",
    "speak spoke spoken",
    "know knew known",
    "see saw seen",
    "go went gone",
    "come came",
    "run ran",
    "lead led",
    "bring brought",
    "catch caught",
    "hold held",
    "keep kept",
    "leave left",
    "lose lost",
    "pay paid",
    "send sent",
    "spend spent",
    "stand stood",
    "swim swam",
    "win won",
    "wear wore worn",
    "carry carried equipped",
    "moon satellite",
    # paraphrases between how a question is asked and how a text says it. Each group was kept only because
    # it fixed answers on the dev sets without turning a correct decline into an answer (tried one by one).
    "hunt prey predator predators stalk ambush catch kill",
    "export exports exporter sell sells trade",
    "ingredient ingredients made contain contains composed",
    "communicate communication signal signals vocalization vocalizations sound sounds call calls speak talk",
    "form formed formation arise arising arose created origin originate",
    "ban banned prohibit forbid forbade outlaw",
]
_FAMILY_OF: dict[str, set[str]] = {}
for _group in FAMILIES:
    _words = set(_group.split())
    for _w in _words:
        _FAMILY_OF.setdefault(_w, set()).update(_words)


def family(word: str) -> set[str]:
    """The word and the words that mean nearly the same ("tall" -> tall, height, high...).

    "created", "creating" and "creates" count as "create".
    """
    low = word.lower()
    forms = {low, stem(low)}
    if low.endswith("ed"):
        forms |= {low[:-2], low[:-1]}
    if low.endswith("d"):
        forms.add(low[:-1])
    if low.endswith("ing") and len(low) > 5:
        forms |= {low[:-3], low[:-3] + "e"}
    out: set[str] = set()
    for form in forms:
        out |= _FAMILY_OF.get(form, set())
    return out or {low}


_WORDS = re.compile(r"[A-Za-z']+")
_GENERIC = {"thing", "things", "one", "ones", "kind", "kinds", "type", "types", "item", "items"}


def _edits_one(a: str, b: str) -> bool:
    """Are a and b one insertion, deletion, substitution or swap of neighbours apart?"""
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1
                                  and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    short, long_ = (a, b) if la < lb else (b, a)
    i = 0
    while i < len(short) and short[i] == long_[i]:
        i += 1
    return short[i:] == long_[i + 1:]


def _subsequence(small: str, big: str) -> bool:
    it = iter(big)
    return all(c in it for c in small)


def fix_typos(text: str, vocab: set[str]) -> str:
    """Replace words I've never seen with the one known word that is a single slip away.

    Only long-enough words are touched, only when exactly one known word fits,
    and the first letter must agree, so a new name is not turned into another word.
    """
    by_len: dict[int, list[str]] = {}
    for w in vocab:
        by_len.setdefault(len(w), []).append(w)

    def fix(match: re.Match) -> str:
        word = match.group(0)
        low = word.lower()
        first = match.start() == 0
        if len(low) < (3 if first else 5) or low in vocab or stem(low) in vocab or "'" in low or word[0].isupper() and match.start() > 0:
            return word
        # "speed" is a word, not a slip of "seed": dropping a letter needs a longer word to be sure.
        sizes = (len(low), len(low) + 1) + ((len(low) - 1,) if len(low) >= 6 or first else ())
        close = {w for n in sizes for w in by_len.get(n, ())
                 if w[0] == low[0] and _edits_one(low, w)}
        if len(close) > 1 and first:  # a slip in the first word: a question word
            close &= _QUESTION_VOCAB
            if len(close) > 1:  # a dropped letter ("whre" -> "where") beats a changed one ("were")
                close = {w for w in close if _subsequence(low, w)} or close
        if len(close) != 1:
            return word
        fixed = close.pop()
        return fixed.capitalize() if word[0].isupper() else fixed

    return _WORDS.sub(fix, text)


def use_common_words(text: str) -> str:
    """"Where does the lorpan dwell?" -> "Where does the lorpan live?"."""
    return _WORDS.sub(lambda m: SYNONYMS.get(m.group(0).lower(), m.group(0)), text)


def understand(text: str, vocab: set[str]) -> str:
    return use_common_words(fix_typos(text, vocab | STOPWORDS | _QUESTION_VOCAB))


_QUESTION_VOCAB = set("what who whom whose which when where why how does did are were was is "
                      "tell about explain describe name list".split())


def members_question(text: str):
    """Parse "Which animals are birds?" into (category, class) = ("animal", "bird"), else None."""
    words = tokenize(text)
    if len(words) >= 2 and words[0] in ("name", "list", "give"):  # "Name all the mammals."
        rest = [w for w in words[1:] if w not in ("all", "the", "every", "me", "of", "some", "kinds", "types")]
        return ("", rsn.head(" ".join(rest))) if rest and not any(w in rsn.BE for w in rest) else None
    if len(words) < 3 or words[0] not in ("which", "what"):
        return None
    if words[1] in ("percentage", "percent", "proportion", "share", "fraction", "part", "amount", "number",
                    "time", "day", "date", "year"):
        return None  # "What percentage of the Earth is covered by water?" asks for an amount, not a list;
        # "What day is the bill due?" asks for a time
    be = next((i for i, w in enumerate(words) if w in rsn.BE), None)
    if be is None or be + 1 >= len(words) or be < 2:  # a category noun must come first
        return None
    middle = [w for w in words[1:be] if w not in ("all", "the", "of", "kinds", "types", "are")]
    cls = rsn.head(" ".join(words[be + 1:]))
    if not cls or (middle and middle[0] in ("is", "are")):
        return None
    if words[0] == "what" and not middle:
        return None  # "What is a bird?" asks for a definition
    return (stem(middle[-1]) if middle else ""), cls


def members(facts: list[dict], category: str, cls: str) -> list[dict]:
    """The is-a facts that put something in `cls` (and, if given, in `category` too)."""
    found, seen = [], set()
    for f in facts:
        if f["rel"] not in ("be", "be called") or f["neg"]:
            continue
        who = rsn.head(f["subj"])
        if not who or who == cls or rsn.head(f["obj"]) != cls or who in seen:
            continue
        seen.add(who)
        found.append(f)
    if category and category not in _GENERIC and stem(category) != cls:
        kept = [f for f in found if rsn.isa_chain(facts, rsn.head(f["subj"]), category)]
        found = kept or found
    return found


# ------------------------------------------------------------ "Does the lorpan eat meat?"
_AUX = ("do", "does", "did", "can", "could")


_CLAUSE = re.compile(r"\b(?:that|which)\s+(?:also\s+)?(\w+)\s+(.+)$", re.I)
_IRREGULAR = {"has": "have", "had": "have", "does": "do", "goes": "go", "is": "be", "are": "be"}


def _base(verb: str) -> str:
    verb = verb.lower()
    if verb in _IRREGULAR:
        return _IRREGULAR[verb]
    if verb.endswith("ies"):
        return verb[:-3] + "y"
    if verb.endswith(("sses", "shes", "ches", "xes")):
        return verb[:-2]
    return verb[:-1] if verb.endswith("s") and not verb.endswith("ss") else verb


def _properties(f: dict):
    """(verb, what, negated) said by a fact: "birds have wings", or "animals that have feathers"."""
    if f["rel"] not in ("be", "be called"):
        yield f["rel"].split()[0], f["obj"], f["neg"]
    m = _CLAUSE.search(f["obj"])
    if m and f["rel"] in ("be", "be called") and not f["neg"]:
        yield _base(m.group(1)), m.group(2), False


def _claims(facts: list[dict], subject: str):
    """Everything said about `subject`: (verb, what, negated, facts that say it, inherited?)."""
    kinds = {subject: []}
    for kind, path in ancestors(facts, subject).items():
        kinds[kind] = path
    for f in facts:
        who = rsn.head(f["subj"])
        if who in kinds:
            for verb, what, neg in _properties(f):
                yield verb, what, neg, kinds[who] + [f], who != subject


def check_claim(facts: list[dict], text: str):
    """Answer "Does X <verb> Y?" from what I know about X, and about the kinds X belongs to.

    Returns (verdict, facts_used) or None. Verdicts: "yes" (X's own fact), "inherited" (a kind X
    belongs to has it: a good rule, not a proof), "no" (a fact denies it), and "not known" (I know
    what X does with that verb but Y isn't part of it: "not as far as I know", never a bare no).
    Nothing known about X with that verb gives None.
    """
    words = tokenize(text)
    if len(words) < 4 or words[0] not in _AUX:
        return None
    verbs = {v for f in facts for v, _, _ in _properties(f)}
    for verb in verbs:
        if verb not in words[2:-1]:
            continue
        at = words.index(verb, 2)
        if {"and", "or", "both", "either"} & set(words[1:at]):
            continue  # several subjects: not a question about one thing
        subject, asked = rsn.head(" ".join(words[1:at])), words[at + 1:]
        wanted = {stem(w) for w in asked if w not in STOPWORDS}
        claims = [c for c in _claims(facts, subject) if c[0] == verb]
        if not claims or not wanted:
            continue
        for _, what, neg, used, inherited in sorted(claims, key=lambda c: c[4]):
            if neg:  # "has no air and no liquid water on its surface" denies air and water, not the surface
                what = re.split(r"\b(?:on|in|at|from|with|of|to|for|by|under|over)\b", what)[0]
            if wanted <= {stem(t) for t in tokenize(what)}:
                return ("no" if neg else "inherited" if inherited else "yes"), used
        direct = [c[3][-1] for c in claims if not c[4]]
        return ("not known", direct) if direct else None
    return None


# ------------------------------------------------- "What do mammals and birds have in common?"
_COMMON = re.compile(r"\b(in common|alike|similar|the same)\b")


def common_question(text: str):
    """Pull the two things out of "What do X and Y have in common?" / "How are X and Y alike?"."""
    low = " ".join(tokenize(text))
    if not _COMMON.search(low):
        return None
    low = re.sub(r"^(what|how)\s+(do|does|is|are|can)\s+", "", low)
    low = re.sub(r"\s+(have|share|has)?\s*(in common|alike|similar|the same)\b.*$", "", low)
    low = re.sub(r"^(both|common between|common to)\s+", "", low)
    parts = [p.strip() for p in re.split(r"\s+(?:and|with|to)\s+", low) if p.strip()]
    return (parts[0], parts[1]) if len(parts) == 2 else None


def ancestors(facts: list[dict], start: str) -> dict[str, list[dict]]:
    """Everything `start` is, with the is-a facts that lead there (nearest first)."""
    edges: dict[str, list] = {}
    for f in facts:
        if f["rel"] in ("be", "be called") and not f["neg"]:
            a, b = rsn.head(f["subj"]), rsn.head(f["obj"])
            if a and b and a != b:
                edges.setdefault(a, []).append((b, f))
    found: dict[str, list[dict]] = {}
    frontier = [(start, [])]
    for _ in range(5):
        nxt = []
        for node, path in frontier:
            for b, f in edges.get(node, ()):
                if b not in found and b != start:
                    found[b] = path + [f]
                    nxt.append((b, found[b]))
        frontier = nxt
    return found


def in_common(facts: list[dict], a: str, b: str):
    """The nearest thing both a and b are, as (kind, path_a, path_b), or None."""
    ha, hb = rsn.head(a), rsn.head(b)
    up_a, up_b = ancestors(facts, ha), ancestors(facts, hb)
    shared = [k for k in up_a if k in up_b]
    if not shared:
        return None
    best = min(shared, key=lambda k: (len(up_a[k]) + len(up_b[k]), k))
    return best, up_a[best], up_b[best]
