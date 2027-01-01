"""Everyday requests, answered only from what it has read: follow-up questions, comparing two things,
summarising a document and explaining a topic.

Every sentence in these replies is one it read (sometimes with "she" replaced by the name), so nothing is
made up. When it has nothing to go on, it says it doesn't know, like everywhere else.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from functools import lru_cache

from . import reasoning as rsn
from .quantities import find_names
from .text import STOPWORDS, keywords, tokenize

_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
          "ten": 10, "a few": 3, "a couple of": 2}
_POLITE = r"^(?:(?:please|can you|could you|would you|will you|now|ok|okay|so)[\s,]+)*"
_SUMMARY = re.compile(_POLITE + r"(?:summari[sz]e|sum up|give me (?:a |an )?(?:short |brief |quick )?summary of|"
                      r"(?:a |an )?(?:short |brief |quick )?summary of|tl;?dr(?: of)?|what is the gist of)\s+(?P<rest>.+)$",
                      re.I)
_HOW_MANY = re.compile(r"\s+in\s+(?P<n>\d+|one|two|three|four|five|six|seven|eight|nine|ten|a few|a couple of)\s+"
                       r"(?:sentences?|lines?|points?)\b", re.I)
_COMPARE = [re.compile(_POLITE + p + r"$", re.I) for p in (
    r"compare\s+(?P<a>.+?)\s+(?:and|with|to|against|vs\.?|versus)\s+(?P<b>.+?)",
    r"(?:what(?:'s| is| are)\s+)?(?:the\s+)?(?:main\s+)?differences?\s+between\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)",
    r"how\s+(?:is|are|does|do)\s+(?P<a>.+?)\s+(?:different|differ)\s+from\s+(?P<b>.+?)",
    r"how\s+do\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)\s+differ",
    r"(?P<a>[^,?]+?)\s+(?:vs\.?|versus)\s+(?P<b>.+?)")]
_EXPLAIN = re.compile(_POLITE + r"(?P<verb>explain|describe|tell me (?:something |more |all )?about|what do you know about|"
                      r"give me an overview of|teach me about)\s+(?P<rest>.+)$", re.I)
_AUDIENCE = re.compile(r"\s+(?:(?:to|for)\s+(?:a|an|my)\s+(?:child|kid|beginner|\w+[- ]year[- ]old)|"
                       r"(?:to|for)\s+(?:children|kids|beginners)|simply|in simple (?:terms|words)|"
                       r"like i'?m (?:five|5)|briefly|in a few words)$", re.I)
_WH = ("how ", "why ", "what ", "when ", "where ", "who ", "which ", "whether ")
_ARTICLE = re.compile(r"^(?:the|a|an)\s+", re.I)
_ABOUT_DOC = re.compile(r"^(?:the\s+)?(?:article|text|page|document|file|story|notes?)\s+(?:about|on|of)\s+", re.I)
_DOC_TAIL = re.compile(r"\s+(?:article|text|page|document|file|notes?)$", re.I)
_HERE = {"this", "it", "that", "this article", "that article", "the article", "this text", "this document",
         "the document", "the text", "this page", "the page"}

# Follow-ups: "he/she" mean the person last talked about, "it/its" the thing; "What about Venus?" asks the last
# question again about something else.
_PERSON_WORDS = {"he": "m", "him": "m", "his": "m", "she": "f", "her": "f", "hers": "f"}
_THING_WORDS = {"it", "its"}
_WHAT_ABOUT = re.compile(r"^(?:and\s+)?(?:what|how)\s+about\s+(?P<x>.+?)[\s?.!]*$|^and\s+(?P<y>[^,?]{1,40}?)\s*\?$", re.I)
# "it" that stands for nothing: never replace it with the last topic.
_EMPTY_IT = re.compile(r"\b(?:what (?:time|day|date|month|year) is it|how(?:'s| is) it going|is it (?:raining|snowing|"
                       r"sunny|cold|hot|warm|late|early|night|morning|true|ok|okay|possible)|it(?:'s| is) (?:raining|"
                       r"snowing|sunny|cold|hot|late|early|ok|okay))\b", re.I)
_RELATIVE = re.compile(r"\b[Mm]y (sister|brother|mother|mum|mom|father|dad|wife|husband|son|daughter|aunt|uncle|"
                       r"cousin|niece|nephew|grandmother|grandma|grandfather|grandpa|girlfriend|boyfriend|friend|"
                       r"boss|colleague|neighbour|neighbor|teacher|partner)\s+([A-Z][\w'-]+)")
_FEMALE = {"sister", "mother", "mum", "mom", "wife", "daughter", "aunt", "niece", "grandmother", "grandma", "girlfriend"}
_MALE = {"brother", "father", "dad", "husband", "son", "uncle", "nephew", "grandfather", "grandpa", "boyfriend"}
_NOT_POSSESSED = {"to", "in", "on", "at", "for", "with", "from", "by", "and", "or", "about", "as", "than", "if"}
_CAPITALS = re.compile(r"\b[A-Z][\w'-]*(?:\s+(?:of\s+|de\s+|von\s+|van\s+)?[A-Z][\w'-]*)*")
_LEADING = re.compile(r"^(?:(?:Who|What|When|Where|Which|Why|How|Is|Are|Was|Were|Did|Does|Do|Can|Compare|Tell|"
                      r"Explain|Describe|And)\b\s*)+|'s$")
_YEAR = re.compile(r"\b(?:1[0-9]|20)\d\d\b")
_EVENTS = re.compile(r"\b(?:born|died|married|lived|grew up)\b")


def _root(word: str) -> str:
    """'volcanoes' and 'volcano', 'honeybees' and 'Honeybee' come out the same."""
    s = rsn.stem(word.lower())
    return s[:-1] if len(s) > 4 and s.endswith("e") else s


@lru_cache(maxsize=200_000)
def _roots(text: str) -> frozenset[str]:
    """Remembered: the same sentences are checked again for every question."""
    return frozenset(_root(w) for w in keywords(text))


def _own_its(words: list[str]) -> bool:
    """'What gives skin its color?': 'its' belongs to the word just before it, not to the last topic.
    ('How long is its day?' still means the last topic.)"""
    if "it" in words or "its" not in words:
        return False
    before = words[words.index("its") - 1] if words.index("its") else ""
    return bool(before) and before not in STOPWORDS


def _count(word: str) -> int | None:
    word = word.lower()
    return int(word) if word.isdigit() else _WORDS.get(word)


def _clean(phrase: str) -> str:
    return re.sub(r"[\s?.!]+$", "", phrase.strip())


def _source_words(source: str) -> set[str]:
    """'Marie_Curie.txt' -> {marie, curie}; 'https://en.wikipedia.org/wiki/Honey_bee' -> {honey, bee}."""
    name = source.rstrip("/").rsplit("/", 1)[-1] if source.startswith("http") else os.path.basename(source)
    name = re.sub(r"\.\w{1,5}$", "", name)
    return _roots(re.sub(r"[_\-%.]+|\d+", " ", name))


def _vector(text: str) -> Counter:
    return Counter(_root(w) for w in keywords(text))


def _cosine(a: Counter, b: Counter) -> float:
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    if not dot:
        return 0.0
    return dot / (math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values())))


class EverydayMixin:
    """Mixed into LearningModel. Uses self.knowledge, self.shelf, self.explain and self._names."""

    # -- what kind of request is it?
    def everyday_kind(self, text: str) -> str | None:
        t = _clean(text)
        if _SUMMARY.match(t):
            return "summary"
        if any(p.match(t) for p in _COMPARE):
            return "compare"
        if _EXPLAIN.match(t):
            return "explain"
        return None

    def everyday(self, text: str):
        """(reply, confidence, steps) for a summary, comparison or explanation request; None if it isn't one
        or I know too little to answer it."""
        t = _clean(text)
        kind = self.everyday_kind(t)
        if kind == "summary":
            return self._summarise(_SUMMARY.match(t).group("rest"))
        if kind == "compare":
            m = next(p.match(t) for p in _COMPARE if p.match(t))
            return self._compare(_clean(m.group("a")), _clean(m.group("b")))
        if kind == "explain":
            m = _EXPLAIN.match(t)
            return self._explain_topic(m.group("rest"), m.group("verb").lower() in ("explain", "describe"))
        return None

    def everyday_topics(self, text: str) -> list[str]:
        """What to look up on the web for a request: each of the two things being compared, or the topic."""
        t = _clean(text)
        kind = self.everyday_kind(t)
        if kind == "compare":
            m = next(p.match(t) for p in _COMPARE if p.match(t))
            return [_clean(m.group("a")), _clean(m.group("b"))]
        if kind == "explain":
            rest = _AUDIENCE.sub("", _clean(_EXPLAIN.match(t).group("rest"))).strip()
            return [rest]
        return []

    # -- the sentences it has read
    def _all_sentences(self) -> list[dict]:
        return [e for e in list(self.knowledge) + list(self.shelf) if e.get("source") != "you said"]

    def _mentions(self, name: str) -> list[dict]:
        """Sentences that contain every word of the name ('Olympus Mons', 'the Nile')."""
        want = _roots(name)
        if not want:
            return []
        return [e for e in self._all_sentences() if want <= _roots(e["text"])]

    @staticmethod
    def _opens_with(entry: dict, name: str) -> bool:
        """'Mars is the fourth planet ...', 'The Nile is ...': the sentence is about the name."""
        bare = _ARTICLE.sub("", name).lower()
        text = _ARTICLE.sub("", entry["text"]).lower()
        return text.startswith(bare + " ") or text.startswith(bare + ",") or text.startswith(bare + "'")

    def _defining(self, name: str, pool: list[dict]) -> dict | None:
        """The sentence that says what the name is ('Mars is the fourth planet from the Sun ...')."""
        bare = re.escape(_ARTICLE.sub("", name).lower())
        defs = [e for e in pool if re.match(r"^(?:the |a |an )?" + bare + r"\s+(?:is|are|was|were)\s+(?!\w+ed\b|born\b|"
                                            r"known\b|made\b|built\b|found\b|given\b|taken\b|seen\b|written\b|"
                                            r"won\b|held\b|led\b|thought\b|brought\b|sold\b|told\b|kept\b)",
                                            e["text"].lower())]  # "X was explained by ..." says what happened to X
        if not defs:
            return None
        named = [e for e in defs if _roots(name) <= _source_words(e["source"])]  # from the article about it
        return min(named or defs, key=lambda e: (e.get("pos", 99), len(e["text"])))

    # -- summarising a document
    def _documents(self) -> list[str]:
        seen = []
        for e in self._all_sentences():
            if e["source"] not in seen:
                seen.append(e["source"])
        return seen

    def _find_document(self, topic: str) -> str | None:
        docs = self._documents()
        if not docs:
            return None
        if topic.lower() in _HERE:
            return docs[-1]  # the one read last
        want = _roots(topic)
        if not want:
            return None
        best, best_score = None, 0.0
        for source in docs:
            score = len(want & _source_words(source)) / len(want)
            if score < 1:  # or an article that opens by naming it: "A honeybee is ..."
                first = next((e for e in self._all_sentences() if e["source"] == source and e.get("pos") == 0), None)
                if first and want <= _roots(" ".join(first["text"].split()[:6])):
                    score = max(score, 0.9)
            if score > best_score:
                best, best_score = source, score
        return best if best_score >= 0.5 else None

    def _summarise(self, rest: str):
        rest = _clean(rest)
        n = None
        m = _HOW_MANY.search(rest)
        if m:
            n, rest = _count(m.group("n")), (rest[:m.start()] + rest[m.end():]).strip()
        rest = re.sub(r"\s+(?:for me|please)$", "", rest, flags=re.I)
        rest = _DOC_TAIL.sub("", _ABOUT_DOC.sub("", rest)).strip()
        rest = _ARTICLE.sub("", rest) if rest.lower() not in _HERE else rest
        source = self._find_document(rest)
        if source is None:
            return None
        sentences = sorted((e for e in self._all_sentences() if e["source"] == source), key=lambda e: e.get("pos", 0))
        if len(sentences) < 2:
            return None
        n = max(1, min(n or 3, len(sentences)))
        # Subject expansion helps retrieval, but can change the meaning of a quote.
        sentences = [{**e, "text": e["original"]} if "original" in e else e for e in sentences]
        chosen = self._central(sentences, n)
        reply = " ".join(e["text"] for e in chosen)
        steps = [{"kind": "summary", "text": e["text"], "source": e["source"], "quoted": True} for e in chosen]
        steps.append({"kind": "inference", "source": "my reasoning",
                      "text": f"Picked the {len(chosen)} of its {len(sentences)} sentences that share the most "
                              f"with the rest of {source}, in the order they appear"})
        return reply, 0.8, steps

    @staticmethod
    def _central(sentences: list[dict], n: int) -> list[dict]:
        """The n sentences that best stand for the whole text: the opening one (it usually says what the text
        is about), then the ones most like all the others, skipping near-repeats. In the text's order."""
        vectors = [_vector(e["text"]) for e in sentences]
        count = len(sentences)
        # Sum of pairwise cosines = dot with the sum of unit vectors,
        # excluding the sentence itself. Avoid scanning every pair.
        total = Counter()
        norms = [math.sqrt(sum(x * x for x in v.values())) for v in vectors]
        for v, norm in zip(vectors, norms):
            for word, freq in v.items():
                total[word] += freq / norm
        scores = []
        for i, v in enumerate(vectors):
            similarity = sum(freq / norms[i] * total[word] for word, freq in v.items())
            shared = (similarity - bool(v)) / max(1, count - 1)
            scores.append(shared + 0.05 * (1 - i / count) + (1.0 if i == 0 else 0.0))
        chosen: list[int] = []
        for i in sorted(range(count), key=lambda i: -scores[i]):
            if len(chosen) == n:
                break
            if all(_cosine(vectors[i], vectors[j]) < 0.5 for j in chosen):
                chosen.append(i)
        return [sentences[i] for i in sorted(chosen)]

    # -- comparing two things
    def _compare(self, a: str, b: str):
        if not a or not b or _roots(a) == _roots(b):
            return None
        pools = [self._mentions(x) for x in (a, b)]
        if not all(pools):
            return None
        picked, steps = [], []
        for name, pool in zip((a, b), pools):
            d = self._defining(name, pool)
            if d is not None:
                picked.append(d)
        names = _roots(a) | _roots(b)
        about = [[e for e in pool if e not in picked and self._opens_with(e, x)] or
                 [e for e in pool if e not in picked] for x, pool in zip((a, b), pools)]
        pairs = []
        for ea in about[0]:
            va = _roots(ea["text"]) - names
            for eb in about[1]:
                if ea is eb or eb in pools[0]:  # a sentence about both says nothing about the difference
                    continue
                vb = _roots(eb["text"]) - names
                shared = va & vb
                numbers = bool(re.search(r"\d", ea["text"])) and bool(re.search(r"\d", eb["text"]))
                if len(shared) >= 2 or (shared and numbers):
                    pairs.append((len(shared) / len(va | vb) + (0.2 if numbers else 0), ea, eb))
        used = set()
        for _, ea, eb in sorted(pairs, key=lambda p: -p[0]):
            if len(picked) >= 6:
                break
            if id(ea) in used or id(eb) in used:
                continue
            used.update((id(ea), id(eb)))
            picked += [ea, eb]
        if len(picked) < 2:
            return None
        if not any(e in pools[0] for e in picked) or not any(e in pools[1] for e in picked):
            return None
        reply = " ".join(e["text"] for e in picked)
        steps = [{"kind": "fact", "text": e["text"], "source": e["source"], "quoted": True} for e in picked]
        steps.append({"kind": "inference", "source": "my reasoning",
                      "text": f"Put what I read about {a} and {b} side by side, matching sentences on the same thing"})
        return reply, 0.7, steps

    # -- explaining a topic
    def _explain_topic(self, rest: str, explain: bool):
        """'Explain how bees make honey' is a how-question. 'Explain X' gathers what I read about what X is
        and does; 'Tell me about X' is answered the usual way when it can be, and otherwise by gathering."""
        rest = _clean(rest)
        simple = bool(_AUDIENCE.search(rest))
        rest = _AUDIENCE.sub("", rest).strip()
        if rest.lower().startswith(_WH):  # "explain how bees make honey": a how/why question
            question = rest[0].upper() + rest[1:] + "?"
            return self.explain(question)
        usual = lambda: self.explain(f"Tell me about {rest}")  # not "explain": it would find "was explained by"
        if not explain and (answer := usual()) is not None:
            return answer
        topic = _ARTICLE.sub("", rest)
        pool = self._mentions(topic)
        if not pool:
            return (usual() if explain else None) or self.explain(f"What is {rest}?")
        person = self._is_person(topic) is not None
        n = 2 if simple else 3
        first = self._defining(topic, pool)

        def score(e):
            s = 1.0 if self._opens_with(e, topic) else 0.0
            s += 0.5 if _roots(topic) <= _source_words(e["source"]) else 0.0
            s -= 0.01 * e.get("pos", 0)
            if explain and not person and _YEAR.search(e["text"]):
                s -= 1.5  # what a thing is and does explains it better than its history
            if simple:
                s -= len(tokenize(e["text"])) / 40
            return s

        rest_pool = sorted((e for e in pool if e is not first), key=score, reverse=True)
        chosen = ([first] if first else []) + rest_pool[:n - (1 if first else 0)]
        if first is None and not explain:  # no "X is ..." sentence: keep them in reading order
            chosen.sort(key=lambda e: (e["source"], e.get("pos", 0)))
        reply = " ".join(e["text"] for e in chosen)
        steps = [{"kind": "fact", "text": e["text"], "source": e["source"], "quoted": True} for e in chosen]
        steps.append({"kind": "inference", "source": "my reasoning",
                      "text": f"Gathered what I read about {topic}" + (", choosing the simplest sentences" if simple else "")})
        return reply, 0.7, steps

    def _pronoun_for(self, fact: dict) -> str:
        """'it' for a thing, 'she' or 'he' for a person (or the name, if I can't tell which)."""
        said = rsn.pronoun(fact)
        if said != "it":
            return said
        gender = self._is_person(fact["subj"])
        return said if gender is None else {"m": "he", "f": "she"}.get(gender, fact["subj"])

    @staticmethod
    def proportion_question(question: str):
        return re.match(r"^what (?:share|proportion|percentage|fraction|percent) of (.+)", question, re.I)

    def proportion_answer(self, match: re.Match):
        """Find a stated proportion even when the source uses a fraction instead of a percent."""
        terms = _roots(re.sub(r"\b(?:have|has|had)\b", "", match[1], flags=re.I))
        if not terms:
            return None
        amount = re.compile(r"\b(?:\d+(?:\.\d+)?\s*(?:%|per\s*cent\b)|\d+/\d+\b|"
                            r"(?:a|one|two|three|four|five|six|seven|eight|nine|\d+)[ -]"
                            r"(?:half|third|quarter|fourth|fifth|sixth|seventh|eighth|ninth|tenth)s?\b)", re.I)
        matches = []
        for entry in self.knowledge:
            sentence = entry["text"]
            if amount.search(sentence) and terms <= _roots(sentence):
                matches.append(entry)
        if len(matches) > 1:
            return False  # several amounts: they may disagree, so no answer (not even from the usual search)
        if not matches:
            return None
        e = matches[0]
        quote = e.get("original", e["text"])
        return quote, 0.8, [{"kind": "evidence", "source": e["source"], "text": quote,
                             "sentence": e["text"], "quoted": True}]

    # -- follow-up questions
    def _is_person(self, name: str) -> str | None:
        """'m', 'f' or '?' for a person, None for a thing: people are born, die and marry."""
        pool = self._mentions(name)
        if not any(self._opens_with(e, name) and _EVENTS.search(e["text"].lower()) for e in pool):
            return None
        sources = Counter(e["source"] for e in pool)
        words = Counter()
        for e in self._all_sentences():
            if e["source"] == sources.most_common(1)[0][0]:
                words.update(t for t in tokenize(e.get("original", e["text"])) if t in ("he", "his", "him", "she", "her", "hers"))
        male = words["he"] + words["his"] + words["him"]
        female = words["she"] + words["her"] + words["hers"]
        return "m" if male > 2 * female else "f" if female > 2 * male else "?"

    def _named(self, text: str) -> list[str]:
        """The names the text mentions, as it spells them: 'Marie Curie', 'the Nile'."""
        names = find_names(text, self._names())
        runs = [(m.start(), m.end()) for m in _CAPITALS.finditer(text)]
        out = []
        for name in names:
            bare = re.escape(_ARTICLE.sub("", name))
            m = re.search(r"\b(?:(?:the|The)\s+)?" + bare + r"\b", text, re.I)
            if not m:
                continue
            start, end = m.span()
            for a, b in runs:  # the whole name: 'Marie Curie', not just 'Marie'
                if a <= m.start(m.lastindex or 0) < b or a < end <= b:
                    start, end = min(start, a), max(end, b)
            shown = _LEADING.sub("", text[start:end])
            if shown and shown not in out:
                out.append(shown)
        # Names used only at sentence starts are absent from the mid-sentence
        # capitalisation index. Check explicit subjects before guessing from a reply.
        if not out:
            for start, end in runs:
                candidate = _LEADING.sub("", text[start:end])
                if candidate and any(_ARTICLE.sub("", f["subj"]) == candidate for f in self.facts):
                    out.append(candidate)
        return out

    def follow_up(self, text: str) -> tuple[str, str | None]:
        """The question with 'she', 'it' or 'what about X' spelled out from the conversation, and a note
        saying what was taken to mean what (None if nothing changed)."""
        if re.match(r"^\W*is it (?:not )?(?:safe|ok|okay|fine|all ?right|allowed|good|right|permitted)\b.* to \w", text, re.I):
            return text, None  # this "it" is nothing said before
        ctx = getattr(self, "_context", None) or {}
        # Reuse a resolved subject and predicate only for a time/place pair.
        short = re.fullmatch(r"(?:and\s+)?(when|where)[?.!]*", text.strip(), re.I)
        prior = ctx.get("question", "")
        previous = re.match(r"^(when|where)\s+(?:was|were|did|is|are|does|do)\s+", prior, re.I)
        subject = ctx.get("subject")
        if (short and previous and subject and short[1].lower() != previous[1].lower()
                and re.search(r"\b" + re.escape(subject) + r"\b\s+\w", prior, re.I)):
            asked = short[1].capitalize() + prior[previous.end(1):]
            return asked, f"Took '{text.strip()}' to mean: {asked}"
        m = _WHAT_ABOUT.match(text.strip())
        if m and ctx.get("question") and ctx.get("subject"):
            new = _clean(m.group("x") or m.group("y"))
            old = ctx["subject"]
            q = ctx["question"]
            spot = re.search(r"\b" + re.escape(old) + r"\b", q, re.I)
            if spot and new and len(new.split()) <= 5:
                asked = q[:spot.start()] + new + q[spot.end():]
                return asked, f"Took '{text.strip()}' to mean: {asked}"
        words = tokenize(text)
        if _EMPTY_IT.search(text):
            return text, None
        named = self._named(text)
        # "Did she win a Nobel Prize?" names a prize, not a person: 'she' still needs spelling out
        names_a_person = any(self._is_person(n) is not None for n in named)
        person = ctx.get("person")
        said = {_PERSON_WORDS[w] for w in words if w in _PERSON_WORDS}
        if len(said) == 1 and person and person[1] not in ("?", *said):
            # 'he' after talking about a woman: the last man we talked about, even on an earlier topic
            earlier = ctx.get("people", {}).get(next(iter(said)))
            person = (earlier, next(iter(said))) if earlier else person
        thing = ctx.get("thing")
        out, used = text, None
        if person and not names_a_person and any(w in _PERSON_WORDS for w in words):
            name, gender = person
            said = {_PERSON_WORDS[w] for w in words if w in _PERSON_WORDS}
            if gender == "?" or said == {gender}:
                out = self._replace_pronouns(out, set(_PERSON_WORDS), name)
                used = name
        elif thing and not named and any(w in _THING_WORDS for w in words) and not _own_its(words):
            out = self._replace_pronouns(out, _THING_WORDS, thing)
            used = thing
        if used is None or out == text:
            return text, None
        return out, f"Took {', '.join(sorted({w for w in words if w in _PERSON_WORDS or w in _THING_WORDS}))} to mean {used}"

    @staticmethod
    def _replace_pronouns(text: str, pronouns: set[str], name: str) -> str:
        def swap(m):
            word, after = m.group(1), m.group(2) or ""
            low = word.lower()
            nxt = re.match(r"\s+([A-Za-z']+)", after)
            possessive = low in ("his", "its", "hers") or (
                low == "her" and nxt is not None and nxt.group(1).lower() not in _NOT_POSSESSED)
            start = m.start(1) == 0
            shown = name[0].upper() + name[1:] if start else name
            return (shown + "'s" if possessive else shown) + after
        pattern = r"\b(" + "|".join(sorted(pronouns, key=len, reverse=True)) + r")\b(\s+[A-Za-z']+)?"
        return re.sub(pattern, swap, text, flags=re.I)

    def remember_context(self, question: str, reply: str | None) -> None:
        """Note who or what the conversation is about now, for the next 'she' or 'it'."""
        if self.everyday_kind(question):
            return
        names = self._named(question) or (self._named(reply.split(".")[0]) if reply else [])
        ctx = getattr(self, "_context", None) or {}
        if not names:
            if reply is not None:
                ctx["question"] = question
            self._context = ctx
            return
        subject = names[0]
        # Don't silently reuse a person or thing from a previous topic, but remember who 'he' and 'she' were.
        people = dict(ctx.get("people", {}))
        ctx = {"subject": subject, "question": question}
        gender = self._is_person(subject)
        if gender is None:  # someone already called 'he' or 'she' in this conversation stays a person
            gender = next((g for g, name in people.items() if name == subject), None)
        if gender is None and re.match(r"^\s*who\s+(?:was|is|were)\b", question, re.I):
            gender = "?"  # 'Who was Karl von Frisch?' asks about a person
        if gender is not None:
            ctx["person"] = (subject, gender)
            if gender in ("m", "f"):
                people[gender] = subject
        else:
            ctx["thing"] = subject
        if people:
            ctx["people"] = people
        self._context = ctx

    def remember_person(self, statement: str) -> None:
        """'My sister Priya lives in Delhi': the next 'she' means Priya."""
        found = _RELATIVE.search(statement)
        if not found:
            return
        relation, name = found[1].lower(), found[2]
        gender = "f" if relation in _FEMALE else "m" if relation in _MALE else "?"
        ctx = dict(getattr(self, "_context", None) or {})
        people = dict(ctx.get("people", {}))
        if gender != "?":
            people[gender] = name
        self._context = {"subject": name, "question": "", "person": (name, gender),
                         **({"people": people} if people else {})}
