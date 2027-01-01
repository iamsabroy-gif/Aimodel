"""Ordering and arithmetic over the notes: who is taller than whom (also through a third person), ages, prices,
dates and opening hours. "The rent is 18,000 rupees" and "The electricity bill is 2,000 rupees" answer "How much
are they together?", "Which costs more?" and "How much more?".

Things are only compared when the notes put them on the same scale, and amounts are only added when they are all
known, in the same currency, and for the same period.
"""

from __future__ import annotations

import datetime
import re
from collections import defaultdict, deque

from .logic import key, words

ME = "me"
# comparative -> (scale, +1 more / -1 less)
_COMPARE = {}
for _scale, _up, _down in (
        ("height", "taller", "shorter"), ("age", "older elder", "younger newer"), ("weight", "heavier", "lighter"), ("speed", "faster quicker", "slower"),
        ("size", "bigger larger greater", "smaller littler"), ("wealth", "richer wealthier", "poorer"), ("strength", "stronger", "weaker"),
        ("heat", "hotter warmer", "colder cooler"), ("price", "dearer costlier pricier", "cheaper"), ("quality", "better", "worse"),
        ("level", "higher", "lower"), ("time", "later", "earlier sooner"), ("depth", "deeper", "shallower"), ("width", "wider broader", "narrower"),
        ("noise", "louder noisier", "quieter"), ("difficulty", "harder tougher", "easier simpler"), ("brightness", "brighter", "darker dimmer"),
        ("distance", "farther further", "closer nearer"), ("length", "longer", ""), ("thickness", "thicker", "thinner"),
        ("cleanness", "cleaner", "dirtier"), ("smartness", "smarter cleverer", ""), ("safety", "safer", ""), ("busyness", "busier", "")):
    for _w in _up.split():
        _COMPARE[_w] = (_scale, 1)
    for _w in _down.split():
        _COMPARE[_w] = (_scale, -1)
_ADJECTIVE = {"expensive": "price", "costly": "price", "old": "age", "tall": "height", "heavy": "weight", "fast": "speed", "big": "size",
              "large": "size", "rich": "wealth", "strong": "strength", "hot": "heat", "warm": "heat", "high": "level", "deep": "depth",
              "wide": "width", "loud": "noise", "hard": "difficulty", "long": "length", "thick": "thickness", "good": "quality",
              "difficult": "difficulty", "late": "time", "far": "distance", "bright": "brightness", "clever": "smartness", "smart": "smartness"}
_MOST = {"best": ("quality", 1), "worst": ("quality", -1), "farthest": ("distance", 1), "furthest": ("distance", 1), "eldest": ("age", 1),
         "first": ("time", -1), "last": ("time", 1)}
for _w, _v in list(_COMPARE.items()):
    if _w.endswith("er"):
        _MOST[_w[:-2] + "est"] = _v
_PLACES = [(r"(?:directly |just )?north of", r"(?:directly |just )?south of", "north"), (r"(?:directly |just )?east of", r"(?:directly |just )?west of", "east"),
           (r"(?:to |on )?(?:the )?left of", r"(?:to |on )?(?:the )?right of", "left"), (r"above|over|on top of", r"below|under|beneath|underneath", "above"),
           (r"in front of|ahead of", r"behind", "ahead")]
_ADJ = r"(?:" + "|".join(sorted(_COMPARE, key=len, reverse=True)) + r"|(?:more|less) [a-z]+)"
_MUCH = r"(?:much |far |a lot |a bit |a little |slightly |even |way )?"
_THING = r"(?:[\w'’&.-]+ ){0,5}?[\w'’&.-]+"
_IS = r"(?:is|are|am|was|were|runs|comes|happens|takes place|costs|starts|begins|ends)"
_SYMBOL = {"₹": "rupees", "rs": "rupees", "rs.": "rupees", "inr": "rupees", "rupee": "rupees", "$": "dollars", "usd": "dollars", "dollar": "dollars",
           "€": "euros", "eur": "euros", "euro": "euros", "£": "pounds", "gbp": "pounds", "pound": "pounds"}
_MONEY = (r"(?:(?P<cur>rs\.?|inr|₹|\$|usd|€|£)\s*(?P<n1>\d[\d,]*(?:\.\d+)?)(?P<m1>k\b| ?(?:lakhs?|crores?|thousand|million))?|"
          r"(?P<n2>\d[\d,]*(?:\.\d+)?)(?P<m2>k\b| ?(?:lakhs?|crores?|thousand|million))?\s*(?P<cur2>rupees?|rs|inr|dollars?|euros?|pounds?|usd)\b)")
_TIMES = {"k": 1e3, "thousand": 1e3, "lakh": 1e5, "crore": 1e7, "million": 1e6}
_PERIOD = r"(?P<period>\s*(?:per|a|an|each|every|/)\s*(?:day|week|month|year|quarter)|\s+(?:daily|weekly|monthly|yearly|annually))?"
_PER_YEAR = {"day": 365, "week": 52, "month": 12, "quarter": 4, "year": 1}
_CLOCK = r"(?P<h{0}>\d{{1,2}})(?:[:.](?P<mi{0}>\d\d))?\s*(?P<ap{0}>am|pm|a\.m\.?|p\.m\.?|in the morning|in the afternoon|in the evening|at night|o['’]clock)?"
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
_MONTH = r"(?:" + "|".join(m[:3] + "(?:" + m[3:] + ")?" if len(m) > 3 else m for m in _MONTHS) + r"|sept)"
_DATE = r"(?:(?P<d1>\d{1,2})(?:st|nd|rd|th)?(?: of)? (?P<mo1>" + _MONTH + r")|(?P<mo2>" + _MONTH + r") (?P<d2>\d{1,2})(?:st|nd|rd|th)?),?(?: (?P<y>\d{4}))?"
_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_EVENT = {"open": "opens", "opens": "opens", "close": "closes", "closes": "closes", "start": "starts", "starts": "starts", "begin": "starts",
          "begins": "starts", "end": "ends", "ends": "ends", "finish": "ends", "finishes": "ends", "leave": "leaves", "leaves": "leaves",
          "depart": "leaves", "departs": "leaves", "arrive": "arrives", "arrives": "arrives"}
_LOOSE = {"them", "these", "those", "all", "everyone", "everybody", "everything", "us", "the", "three", "two", "four", "lot"}


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def _say(n: float) -> str:
    return f"{n:,.0f}" if abs(n - round(n)) < 1e-9 else f"{n:,.2f}"


def _money(m) -> tuple[float, str]:
    n = _number(m["n1"] or m["n2"])
    times = (m["m1"] or m["m2"] or "").strip().rstrip("s")
    cur = (m["cur"] or m["cur2"]).lower()
    return n * _TIMES.get(times, 1), _SYMBOL.get(cur, cur if cur.endswith("s") else cur + "s")


def _each(text: str | None) -> str | None:
    found = re.search(r"day|dail|week|month|quarter|year|annual", text or "")
    return {"dail": "day", "annual": "year"}.get(found.group(0), found.group(0)) if found else None


def _minutes(h, mi, ap, other=None) -> int | None:
    h, mi, ap = int(h), int(mi or 0), (ap or other or "").lower().replace(".", "")
    if h > 24 or mi > 59 or (not ap and h <= 12):
        return None
    if ap in ("pm", "in the afternoon", "in the evening", "at night") and h < 12:
        h += 12
    if ap in ("am", "in the morning") and h == 12:
        h = 0
    return h * 60 + mi


def _clock(minutes: int) -> str:
    h, mi = divmod(minutes % 1440, 60)
    return f"{(h - 1) % 12 + 1}{f':{mi:02d}' if mi else ''} {'pm' if h >= 12 else 'am'}"


def _date(m, today: datetime.date):
    month = next(i for i, name in enumerate(_MONTHS) if name[:3] == (m["mo1"] or m["mo2"]).lower()[:3]) + 1
    try:
        return datetime.date(int(m["y"] or today.year), month, int(m["d1"] or m["d2"]))
    except ValueError:
        return None


def _list(text: str) -> list[str]:
    return [i.strip() for i in re.split(r",\s*(?:and\s+|or\s+|plus\s+)?|\s+(?:and|or|plus|&)\s+", text) if i.strip()]


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


class Scales:
    def __init__(self, sentences, aliases=None, today: datetime.date | None = None):
        self.today = today or datetime.date.today()
        self.alias = aliases or {}
        self.show: dict[str, str] = {ME: "you"}
        self.more: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))  # scale -> a -> [(b, sentence)]: a is more than b
        self.same: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        self.gaps: list[tuple] = []       # (scale, a, b, difference or None, ratio or None, unit, sentence)
        self.values: dict[str, dict[str, tuple]] = defaultdict(dict)  # scale -> thing -> (number, proof, exact?)
        self.price: dict[str, tuple] = {}  # thing -> (amount, currency, period, proof)
        self.owed: list[tuple] = []       # (who owes, to whom, amount, currency, sentence)
        self.hours: dict[str, tuple] = {}  # thing -> (from, to, sentence)
        self.days: dict[str, tuple] = {}   # thing -> ({weekdays}, sentence)
        self.events: dict[str, dict[str, tuple]] = defaultdict(dict)  # "opens" -> thing -> (minutes, proof)
        self.dates: dict[str, tuple] = {}  # thing -> (date, proof, how it was said)
        self._valued: dict[str, list] = {}
        seen = set()
        for s in sentences:
            text = s["text"].strip()
            if text.lower() in seen or len(text) > 220 or text.endswith("?") or re.search(r"(?i)\b(?:or|used to|maybe|perhaps|might)\b", text) or re.match(r"(?i)(if|when|unless|whenever|only|all|every|no)\b", text):
                continue
            seen.add(text.lower())
            self._read(re.sub(r"\s+", " ", text.rstrip(".!").strip()), (text, s["source"]))
        self._fill()

    def thing(self, phrase: str, add: bool = True) -> str:
        k = key(words(phrase))
        k = "my salary" if k in ("my income", "my pay", "my wage") else k
        k = self.alias.get(k, k)
        if add and k != ME and k:
            said = phrase.strip()
            if said.split()[0].lower() in ("the", "a", "an", "my", "our"):
                said = said[0].lower() + said[1:]
            self.show.setdefault(k, said)
        return k

    # ------------------------------------------------------------------ reading
    def _read(self, text: str, src: tuple) -> None:
        proof = (src,)
        m = re.match(rf"^(?P<a>{_THING}) {_IS} (?P<not>not )?(?:about )?(?:(?P<n>\d[\d,.]*) ?(?P<unit>[a-z]+) |(?P<times>\d+|two|three|four|five) times |(?P<money>{_MONEY}) )?{_MUCH}"
                     rf"(?P<adj>{_ADJ}) than (?P<b>{_THING})$", text, re.I)
        if m:
            scale = self._scale(m["adj"])
            if scale and not m["not"]:
                name, sign = scale
                a, b = self.thing(m["a"]), self.thing(m["b"])
                if a == b:
                    return
                hi, lo = (a, b) if sign > 0 else (b, a)
                self.more[name][hi].append((lo, src))
                if m["n"]:
                    self.gaps.append((name, hi, lo, _number(m["n"]), m["unit"].lower(), src))
            return
        for more, less, name in _PLACES:
            m = re.match(rf"^(?P<a>{_THING}) (?:is|are|sits|lies|stands|hangs)(?: located)? (?:(?P<up>{more})|(?P<down>{less})) (?P<b>{_THING})$", text, re.I)
            if m:
                a, b = self.thing(m["a"]), self.thing(m["b"])
                if a != b:
                    self.more[name][a if m["up"] else b].append((b if m["up"] else a, src))
                return
        m = re.match(rf"^(?P<a>{_THING}) {_IS} (?:scheduled |due )?(?:(?P<up>after)|(?P<down>before)) (?P<b>{_THING})$", text, re.I)
        if m and not re.search(r"\d", m["b"]):
            a, b = self.thing(m["a"]), self.thing(m["b"])
            if a != b:
                self.more["time"][a if m["up"] else b].append((b if m["up"] else a, src))
            return
        m = re.match(rf"^(?P<a>{_THING}) (?:is|are|am) (?P<not>not )?(?:just |exactly )?as (?P<adj>\w+) as (?P<b>{_THING})$", text, re.I) \
            or re.match(rf"^(?P<a>{_THING}) (?:is|are|am) (?P<not>not )?the same (?P<adj>age|height|price|size|weight|length) as (?P<b>{_THING})$", text, re.I)
        if m:
            name = _ADJECTIVE.get(m["adj"].lower(), m["adj"].lower())
            a, b = self.thing(m["a"]), self.thing(m["b"])
            if m["not"]:
                if m["adj"].lower() in _ADJECTIVE:  # "not as tall as" says shorter
                    self.more[name][b].append((a, src))
            else:
                self.same[name][a].append((b, src))
                self.same[name][b].append((a, src))
            return
        m = re.match(rf"^(?P<a>{_THING}) (?:is|are|am|costs?) (?P<r>twice|half|\w+ times) as (?P<adj>\w+) as (?P<b>{_THING})$", text, re.I)
        if m:
            name = {"much": "price"}.get(m["adj"].lower()) or _ADJECTIVE.get(m["adj"].lower())
            ratio = {"twice": 2, "half": 0.5, "three times": 3, "four times": 4, "five times": 5}.get(m["r"].lower())
            if name and ratio:
                self.gaps.append((name, self.thing(m["a"]), self.thing(m["b"]), None, ratio, src))
            return
        m = re.match(rf"^(?P<a>{_THING}) (?:is|am|are) (?:now )?(?P<n>\d{{1,3}}) years? old(?: and .*)?$", text, re.I) or re.match(r"^(?P<a>[A-Z]\w+|I) (?:is|am) (?P<n>\d{1,2})$", text)
        if m:
            self.values["age"].setdefault(self.thing(m["a"]), (float(m["n"]), proof, True))
            return
        m = re.match(rf"^(?P<a>{_THING}) (?:was|were) born (?:in|on) (?:{_DATE}|(?P<only>\d{{4}}))$", text, re.I)
        if m and (m["only"] or m["y"]):
            thing = self.thing(m["a"])
            if m["only"]:
                self.values["age"].setdefault(thing, (self.today.year - int(m["only"]) - 0.5, proof, False))
            else:
                day = _date(m, self.today)
                if day:
                    had = (self.today.month, self.today.day) >= (day.month, day.day)
                    self.values["age"].setdefault(thing, (float(self.today.year - day.year - (not had)), proof, True))
            return
        m = re.match(rf"^I (?:earn|make|am paid|get paid|get) {_MONEY}{_PERIOD}$", text, re.I)
        if m and m["period"]:
            n, currency = _money(m)
            self.price.setdefault(self.thing("my salary"), (n, currency, _each(m["period"]), proof))
            return
        m = re.match(rf"^(?P<a>{_THING}) owes? (?P<b>{_THING}) {_MONEY}$", text, re.I)
        if m:
            self.owed.append((self.thing(m["a"]), self.thing(m["b"]), *_money(m), src))
            return
        m = re.match(rf"^(?:the )?(?:price|cost) of (?P<a>{_THING}) is (?:about )?{_MONEY}{_PERIOD}$", text, re.I) \
            or re.match(rf"^(?P<a>{_THING}?)(?:['’]s (?:price|cost))? (?:is|are|costs?|comes? to|amounts? to|was)(?: about| around)? {_MONEY}{_PERIOD}$", text, re.I)
        if m:
            n, currency = _money(m)
            self.price.setdefault(self.thing(m["a"]), (n, currency, _each(m["period"]), proof))
            return
        t1, t2 = _CLOCK.format("a"), _CLOCK.format("b")
        m = re.match(rf"^(?P<a>{_THING}) (?:is|are) open (?P<days>(?:on |from )?\w*days?(?: (?:to|until|through|and) \w+days?)?,?) (?P<hours>(?:from |between )?\d.*)$", text, re.I)
        if m:  # "open Monday to Saturday from 10 am to 7 pm"
            text = f"{m['a']} is open {m['hours']} {m['days']}"
        m = re.match(rf"^(?P<a>{_THING}) (?:is|are) open (?:daily )?(?:from |between )?{t1}\s*(?:to|until|till|and|-|–)\s*{t2}(?P<rest> .*)?$", text, re.I)
        if m:
            end = _minutes(m["hb"], m["mib"], m["apb"])
            start = _minutes(m["ha"], m["mia"], m["apa"], m["apb"])
            if start is not None and end is not None:
                a = self.thing(m["a"])
                self.hours[a] = (start, end, src)
                self.events["opens"].setdefault(a, (start, proof))
                self.events["closes"].setdefault(a, (end, proof))
                self._read_days(a, m["rest"] or "", src)
            return
        m = re.match(rf"^(?P<a>{_THING}) (?:is|are) (?P<not>not )?(?P<state>open|closed) (?P<rest>.*(?:day|week).*)$", text, re.I)
        if m:
            self._read_days(self.thing(m["a"]), m["rest"], src, (m["state"].lower() == "open") != bool(m["not"]))
            return
        m = re.match(rf"^(?P<a>{_THING}) (?P<verb>is|are|{'|'.join(_EVENT)}) at {t1}(?: (?:and|on|every|from) .*)?$", text, re.I)
        if m:
            at = _minutes(m["ha"], m["mia"], m["apa"])
            if at is not None:
                self.events[_EVENT.get(m["verb"].lower(), "starts")].setdefault(self.thing(m["a"]), (at, proof))
            return
        m = re.match(rf"^(?P<a>{_THING}?) (?:is|are|was|falls|expires?|ends?|starts?|begins?|is due|are due|is booked|is scheduled|runs out|renews)(?: due)? (?:on |by |for )(?:\w+day,? )?{_DATE}$", text, re.I)
        if m:
            day = _date(m, self.today)
            if day:
                self.dates.setdefault(self.thing(m["a"]), (day, proof, m["y"] is not None))

    def _read_days(self, thing: str, text: str, src: tuple, is_open: bool = True) -> None:
        low = text.lower()
        span = re.search(r"(\w+day)s?\s*(?:to|-|–|through|until)\s*(\w+day)", low)
        found = set()
        if span and span[1] in _DAYS and span[2] in _DAYS:
            i, j = _DAYS.index(span[1]), _DAYS.index(span[2])
            found = {k % 7 for k in range(i, (j if j >= i else j + 7) + 1)}
        elif re.search(r"every day|daily|all week", low):
            found = set(range(7))
        elif "weekday" in low:
            found = set(range(5))
        elif "weekend" in low:
            found = {5, 6}
        else:
            found = {i for i, d in enumerate(_DAYS) if d in low}
        if found and "except" in low and not span:
            found, is_open = {i for i, d in enumerate(_DAYS) if d in low.split("except")[1]}, not is_open
        if found:
            self.days.setdefault(thing, (found if is_open else set(range(7)) - found, src))

    def _scale(self, adj: str) -> tuple[str, int] | None:
        adj = adj.lower().strip()
        if adj in _COMPARE:
            return _COMPARE[adj]
        m = re.match(r"^(more|less) (\w+)$", adj)
        if m and m[2] not in ("than", "money", "people", "time"):
            return _ADJECTIVE.get(m[2], m[2]), 1 if m[1] == "more" else -1
        return None

    def _fill(self) -> None:
        """'Priya is 5 years older than Ravi' and Ravi's age give Priya's age."""
        for _ in range(6):
            changed = False
            for gap in self.gaps:
                name, a, b = gap[0], gap[1], gap[2]
                src = gap[-1]
                store = self.values["age"] if name == "age" else None
                if gap[3] is not None:
                    there, back = (lambda v, d=gap[3]: v + d), (lambda v, d=gap[3]: v - d)
                    if name != "age" or not gap[4].startswith("year"):
                        continue
                else:
                    there, back = (lambda v, r=gap[4]: v * r), (lambda v, r=gap[4]: v / r)
                for x, y, f in ((b, a, there), (a, b, back)):
                    if name == "price" and x in self.price and y not in self.price:
                        n, cur, per, p = self.price[x]
                        self.price[y] = (f(n), cur, per, p + (src,))
                        changed = True
                    elif store is not None and x in store and y not in store and store[x][2]:
                        store[y] = (f(store[x][0]), store[x][1] + (src,), True)
                        changed = True
            if not changed:
                break

    # ------------------------------------------------------------------ comparing
    def _value(self, scale: str, a: str):
        if scale == "price" and a in self.price:
            n, cur, per, proof = self.price[a]
            return n * _PER_YEAR.get(per, 1), proof, (cur, bool(per)), 0  # a month's rent and a year's insurance compare by the year
        if scale == "age" and a in self.values["age"]:
            n, proof, exact = self.values["age"][a]
            return n, proof, "years", 0 if exact else 1
        if scale == "time" and a in self.dates:
            day, proof, year = self.dates[a]
            return day.toordinal(), proof, ("date", year), 0
        return None

    def _nodes(self, scale: str) -> set[str]:
        out = set(self.more[scale]) | {b for lst in self.more[scale].values() for b, _ in lst} | set(self.same[scale])
        return out | set({"price": self.price, "age": self.values["age"], "time": self.dates}.get(scale, ()))

    def above(self, scale: str, a: str) -> dict[str, tuple]:
        """Everything `a` is more than, each with the sentences that prove it."""
        start = (a, False)
        before: dict[tuple, tuple] = {start: None}  # how each thing was reached; the proof is read back from it
        ends: dict[str, tuple] = {}
        todo = deque([start])
        while todo:
            now = todo.popleft()
            cur, strict = now
            steps = [(b, True, (s,)) for b, s in self.more[scale].get(cur, ())] + [(b, False, (s,)) for b, s in self.same[scale].get(cur, ())]
            steps += self._less_valued(scale, cur)
            for b, more, why in steps:
                then = (b, strict or more)
                if then not in before:
                    before[then] = (now, why)
                    if then[1]:
                        ends.setdefault(b, then)
                    todo.append(then)
        return _Proofs(before, ends)

    def _less_valued(self, scale: str, a: str) -> list[tuple]:
        """Things whose known number is smaller."""
        if scale not in ("price", "age", "time"):
            return []
        if scale not in self._valued:
            self._valued[scale] = [(n, v) for n in self._nodes(scale) for v in [self._value(scale, n)] if v]
        mine = self._value(scale, a)
        return [(n, True, mine[1] + v[1]) for n, v in self._valued[scale]
                if n != a and v[2] == mine[2] and mine[0] > v[0] + mine[3] + v[3]] if mine else []

    def _match(self, phrase: str, among) -> str | None:
        """Which of `among` a question means: its exact name, or the only one holding all its words."""
        among = set(among)
        k = self.thing(phrase, add=False)
        if k in among:
            return k
        bare = [n for n in among if n.replace("my ", "", 1) == k.replace("my ", "", 1)]
        if len(bare) == 1:
            return bare[0]
        want = set(k.split()) - {"my"}
        hits = [n for n in among if want and want <= set(n.split())]
        return hits[0] if len(hits) == 1 else None

    def _name(self, k: str) -> str:
        said = self.show.get(k, k)
        return re.sub(r"^(?:my|our)\b", "your", said, flags=re.I)

    def _be(self, k: str) -> str:
        return "are" if k == ME else "is"

    def _sup(self, word: str) -> tuple[str, int] | None:
        word = word.lower()
        if word in _MOST:
            return _MOST[word]
        m = re.match(r"^(most|least) (\w+)$", word)
        return (_ADJECTIVE.get(m[2], m[2]), 1 if m[1] == "most" else -1) if m else None

    def _ranked(self, scale: str, pool: set[str]):
        """{thing: {those it is more than: proof}} within the pool, or None when the notes contradict themselves."""
        over = {n: {b: p for b, p in self.above(scale, n).items() if b in pool} for n in pool}
        return None if any(n in over[n] or any(n in over[b] for b in over[n]) for n in pool) else over

    def _pool(self, scale: str, noun: str, options: list[str] | None):
        nodes = self._nodes(scale)
        if options:
            pool = {self._match(self._with(o, noun), nodes) or self._match(o, nodes) for o in options}
            return pool if None not in pool and len(pool) == len(options) else None
        noun = key(words(noun)) if noun else ""
        if noun and noun not in ("one", "person", "thing", "who", "item", "people", "kid", "child", "sibling", "friend", "box of all"):
            named = {n for n in nodes if noun in n.split()}
            if len(named) < 2:
                return None
            return named
        return nodes if len(nodes) >= 2 else None

    @staticmethod
    def _with(option: str, noun: str) -> str:
        return option if not noun or noun.rstrip("s") in option else f"{option} {noun}"

    def _best(self, scale: str, sign: int, pool: set[str], place: int = 1):
        """The most (or least) in the pool and the proof, when the notes settle it."""
        if place == 1:  # follow the order from anything to an end of it: only that one can be the answer
            ahead: dict[str, list] = defaultdict(list)
            if sign < 0:
                for b, lst in self.more[scale].items():
                    if b in pool:
                        for a, _ in lst:
                            ahead[a].append(b)
            else:
                for a, lst in self.more[scale].items():
                    if a in pool:
                        for b, _ in lst:
                            ahead[b].append(a)
            values = {n: v for n in pool for v in [self._value(scale, n)] if v}
            top = None
            if values:
                top = (max if sign > 0 else min)(values, key=lambda n: values[n][0])
            ends = [n for n in pool if not ahead[n] and (n not in values or values[n][0] == values[top][0])]
            if len(ends) == 1 and sign > 0:
                found = self.above(scale, ends[0])
                if ends[0] not in found and all(n in found for n in pool if n != ends[0]):
                    return ends[0], _merge(found[n] for n in list(pool)[:200] if n != ends[0])
                return None
        if len(pool) > 60:
            known = {n: self._value(scale, n) for n in pool}
            if place > 1 or self.more[scale] or None in known.values() or len({v[2] for v in known.values()}) > 1 or any(v[3] for v in known.values()):
                return None
            (n, v), (_, w) = sorted(known.items(), key=lambda i: i[1][0] * -sign)[:2]
            return (n, v[1]) if v[0] != w[0] else None
        over = self._ranked(scale, pool)
        if over is None:
            return None
        if sign < 0:
            under: dict[str, dict] = {n: {} for n in pool}
            for a in pool:
                for b, p in over[a].items():
                    under[b][a] = p
            over = under
        for n in pool:
            beaten = [a for a in pool if n in over[a]]
            if len(beaten) == place - 1 and len(over[n]) == len(pool) - place:
                return n, _merge([over[a][n] for a in beaten] + list(over[n].values()))
        return None

    # ------------------------------------------------------------------ questions
    def answer(self, question: str):
        q = re.sub(r"\s+", " ", question.strip().rstrip("?.! ").strip())
        q = re.sub(r"^(what|who)['’]s ", r"\1 is ", q, flags=re.I)
        q = re.sub(r"^(?:please |can you |could you |tell me )+", "", q, flags=re.I)
        for step in (self._compare, self._place_order, self._is_most, self._superlative, self._versus, self._those, self._gap, self._in_order, self._left, self._total,
                     self._per, self._debts, self._opening, self._between, self._worked_out):
            got = step(q)
            if got:
                return got
        return None

    def _pair(self, scale, sign, a, b, yesno, word):
        """Settle 'is a <word> than b'."""
        up, down = self.above(scale, a).get(b), self.above(scale, b).get(a)
        if up and down:
            return "Your notes disagree about this.", _merge([up, down])
        proof = up or down
        if proof:
            return ("Yes." if bool(up) == (sign > 0) else "No."), proof
        va, vb = self._value(scale, a), self._value(scale, b)
        if va and vb and va[2] == vb[2] and va[0] == vb[0] and not va[3] + vb[3]:
            return "No. They are the same.", _merge([va[1], vb[1]])
        todo, seen = [(a, ())], {a}
        while todo:  # "as tall as"
            cur, said = todo.pop(0)
            for other, s in self.same[scale].get(cur, ()):
                if other == b:
                    return "No. They are the same.", said + (s,)
                if other not in seen:
                    seen.add(other)
                    todo.append((other, said + (s,)))
        return None

    def _compare(self, q: str):
        m = re.match(rf"^(?:is|are|am|was|does|do|did|will) (?P<rest>.+?) (?:be |come |happen |cost |costs |run )?{_MUCH}(?P<adj>{_ADJ}|more|less) than (?P<b>.+)$", q, re.I)
        if not m:
            m = re.match(r"^(?:is|are|does|do|will|was) (?P<rest>.+?) (?:be |come |happen |fall |due |expiring |ending )?(?P<adj>before|after) (?P<b>.+)$", q, re.I)
        if not m:
            return None
        adj = m["adj"].lower()
        scale = {"before": ("time", -1), "after": ("time", 1), "more": ("price", 1), "less": ("price", -1)}.get(adj) or self._scale(adj)
        if not scale:
            return None
        verb = re.search(r" (open|close|start|end|begin|leave|arrive|finish)$", m["rest"])
        b_text = re.sub(r"(?<=\w) (?:expires?|ends?|starts?|begins?|is|does|expiry|is due)$", "", m["b"])
        if scale[0] == "time" and verb:
            return self._clocks(_EVENT[verb[1]], m["rest"][:verb.start()], b_text, scale[1], True)
        if scale[0] == "time" and not (self._match(m["rest"], self._nodes("time")) and self._match(b_text, self._nodes("time"))):
            return self._clocks("starts", m["rest"], b_text, scale[1], True)
        for name in ("height", "length") if adj == "shorter" else ("price", "level") if adj in ("higher", "lower") else ("price", "size") if adj in ("bigger", "larger", "smaller") \
                else (scale[0],):
            nodes = self._nodes(name)
            a, b = self._match(m["rest"], nodes), self._match(b_text, nodes)
            if a and b and a != b:
                got = self._pair(name, scale[1], a, b, True, adj)
                if got:
                    return got
        return None

    def _place_order(self, q: str):
        for more, less, name in _PLACES:
            m = re.match(rf"^(?:is|are) (?P<a>.+?) (?:(?P<up>{more})|(?P<down>{less})) (?P<b>.+)$", q, re.I)
            if m:
                nodes = self._nodes(name)
                a, b = self._match(m["a"], nodes), self._match(m["b"], nodes)
                return self._pair(name, 1 if m["up"] else -1, a, b, True, name) if a and b and a != b else None
        return None

    def _is_most(self, q: str):
        """'Am I the oldest?'"""
        m = re.match(r"^(?:is|are|am) (?P<a>.+?) the (?P<sup>" + "|".join(sorted(_MOST, key=len, reverse=True)) + r"|(?:most|least) [a-z]+)(?: one| person)?(?: of (?:them|all|us))?$", q, re.I)
        scale = self._sup(m["sup"]) if m else None
        a = self._match(m["a"], self._nodes(scale[0])) if scale else None
        if not a:
            return None
        pool = self._nodes(scale[0])
        best = self._best(scale[0], scale[1], pool) if len(pool) >= 2 else None
        if best:
            return ("Yes, of those I know of." if best[0] == a else "No."), best[1]
        return None

    def _superlative(self, q: str):
        sup = r"(?P<sup>" + "|".join(sorted(_MOST, key=len, reverse=True)) + r"|(?:most|least) [a-z]+)"
        m = re.match(rf"^(?:who|which|what)(?: of (?:them|these|those|us))?(?: (?P<noun>[\w -]+?))?(?: is| are| was|'s| comes| came) (?:the )?(?:(?P<nth>second|third|2nd|3rd) )?{sup}"
                     r"(?: (?P<noun2>[a-z]+))?(?: (?:of|in|among) (?P<group>[\w ]+))?(?:[,:]? (?P<options>.+ or .+))?$", q, re.I)
        if not m:
            m = re.match(r"^(?:which|what|who)(?: (?P<noun>[\w -]+?))? costs (?:the )?(?P<sup>most|least)(?P<nth>)(?P<noun2>)(?P<group>)(?:[,:]? (?P<options>.+ or .+))?$", q, re.I)
            if not m:
                return None
            scale = ("price", 1 if m["sup"].lower() == "most" else -1)
        else:
            scale = self._sup(m["sup"])
        if not scale or (m["group"] and not set(m["group"].lower().split()) <= _LOOSE):
            return None
        options = _list(m["options"]) if m["options"] else None
        place = {"second": 2, "2nd": 2, "third": 3, "3rd": 3}.get((m["nth"] or "").lower(), 1)
        word = m["sup"].lower()
        names = ("height", "length") if word == "shortest" else ("price", "level") if word in ("highest", "lowest") else ("price", "size") if word in ("biggest", "largest", "smallest") else (scale[0],)
        for name in names:
            pool = self._pool(name, (m["noun"] or m["noun2"] or "").strip(), options)
            best = self._best(name, scale[1], pool, place) if pool else None
            if best:
                who = best[0]
                nth = (m["nth"].lower() + " ") if m["nth"] else ""
                if word in ("first", "last"):
                    return f"{_cap(self._name(who))} comes {word}.", best[1]
                said = f"{_cap(self._name(who))} {self._be(who)} the {nth}{'most expensive' if word == 'most' else 'least expensive' if word == 'least' else word}"
                return said + (" that I know of." if not options else "."), best[1]
        return None

    def _versus(self, q: str):
        """'Who is taller, Cara or Anna?', 'Which opens earlier, the bakery or the cafe?'"""
        m = re.match(rf"^(?:who|which|what)(?: (?P<noun>[\w -]+?))? (?P<verb>is|are|costs|comes|opens|closes|starts|ends|leaves|arrives|begins|happens|runs|was) (?:the )?{_MUCH}(?P<adj>{_ADJ}|more|less|first|last|older|eldest)"
                     r"(?: one)?(?:,|:)? (?P<a>.+?) or (?P<b>.+)$", q, re.I)
        if not m or "," in m["a"]:
            return None
        adj, verb = m["adj"].lower(), m["verb"].lower()
        scale = {"more": ("price", 1), "less": ("price", -1), "first": ("time", -1), "last": ("time", 1)}.get(adj) or self._scale(adj)
        if not scale:
            return None
        if verb in _EVENT and scale[0] == "time":
            return self._clocks(_EVENT[verb], m["a"], m["b"], scale[1], False)
        noun = (m["noun"] or "").strip()
        for name in ("height", "length") if adj == "shorter" else ("price", "level") if adj in ("higher", "lower") else ("price", "size") if adj in ("bigger", "larger", "smaller") else (scale[0],):
            nodes = self._nodes(name)
            a = self._match(self._with(m["a"], noun), nodes) or self._match(m["a"], nodes)
            b = self._match(self._with(m["b"], noun), nodes) or self._match(m["b"], nodes)
            if not a or not b or a == b:
                continue
            best = self._best(name, scale[1], {a, b})
            if best:
                how = {"costs": f"costs {adj}", "comes": f"comes {adj}", "is": f"{self._be(best[0])} {adj}", "happens": f"happens {adj}"}.get(verb, f"{self._be(best[0])} {adj}")
                return f"{_cap(self._name(best[0]))} {how}.", best[1]
        return None

    def _clocks(self, event: str, a_text: str, b_text: str, sign: int, yesno: bool):
        known = self.events[event]
        a, b = self._match(a_text, known), self._match(b_text, known)
        if not a or not b or a == b or known[a][0] == known[b][0]:
            return None
        later = known[a][0] > known[b][0]
        proof = _merge([known[a][1], known[b][1]])
        if yesno:
            return ("Yes." if later == (sign > 0) else "No."), proof
        pick = a if later == (sign > 0) else b
        return f"{_cap(self._name(pick))} {event} {'later' if sign > 0 else 'earlier'}.", proof

    def _those(self, q: str):
        """'Who is taller than Cara?'"""
        m = re.match(rf"^(?:who|which (?P<noun>[\w -]+?)|what)(?: else)? (?:is|are|costs?) (?P<adj>{_ADJ}|more|less) than (?P<b>.+)$", q, re.I)
        if not m:
            return None
        adj = m["adj"].lower()
        scale = {"more": ("price", 1), "less": ("price", -1)}.get(adj) or self._scale(adj)
        if not scale:
            return None
        b = self._match(m["b"], self._nodes(scale[0]))
        if not b:
            return None
        over = {a: p for a in self._nodes(scale[0]) if a != b for p in [self.above(scale[0], a).get(b)] if p} if scale[1] > 0 else \
            {a: p for a, p in self.above(scale[0], b).items() if a != b}
        if not over or len(over) > 12 or b in self.above(scale[0], b):
            return None
        names = sorted(over, key=lambda n: len(over[n]))
        return f"{_cap(_join([self._name(n) for n in names]))} {'is' if len(names) == 1 and names[0] != ME else 'are'} {adj} than {self._name(b)}.", _merge(over.values())

    def _in_order(self, q: str):
        m = re.match(r"^(?:put|list|sort|order|rank|arrange) (?P<who>.+?)(?: in order)?,? (?:from (?:the )?(?P<from>[a-z ]+?) to (?:the )?(?P<to>[a-z ]+)|by (?P<by>age|height|price|cost|size|weight|speed|date))(?: first)?$", q, re.I)
        if not m:
            return None
        if m["by"]:
            scale = ({"cost": "price", "date": "time"}.get(m["by"].lower(), m["by"].lower()), -1)
        else:
            scale = self._sup(m["from"])
        if not scale:
            return None
        who = m["who"].lower()
        nodes = self._nodes(scale[0])
        if set(who.split()) <= _LOOSE | {"people", "my", "things", "in", "order"}:
            pool = nodes
        elif "," in who or " and " in who:
            pool = {self._match(w, nodes) for w in _list(m["who"])}
        else:
            pool = self._pool(scale[0], re.sub(r"^(?:all |the |my |our )+", "", who), None)
        if not pool or None in pool or not 2 <= len(pool) <= 20:
            return None
        over = self._ranked(scale[0], pool)
        if over is None:
            return None
        ranked = sorted(pool, key=lambda n: -len(over[n]) * scale[1])
        if sorted(len(over[n]) for n in pool) != list(range(len(pool))):
            return None  # the notes leave some of them unordered
        return f"{_cap(', '.join(self._name(n) for n in ranked))}.", _merge(p for n in pool for p in over[n].values())

    def _gap(self, q: str):
        m = re.match(rf"^how (?:much|many years) (?P<adj>{_ADJ}|more) (?:is|are|am|does|do) (?P<a>.+?)(?: cost)? than (?P<b>.+)$", q, re.I)
        scale = None
        if m:
            adj = m["adj"].lower()
            scale = ("price", 1) if adj == "more" else self._scale(adj)
            a_text, b_text = m["a"], m["b"]
        else:
            m = re.match(r"^what(?: is|'s) the (?P<what>age |price |cost )?(?:difference|gap|time) (?:in (?P<what2>age|price|cost) )?between (?P<a>.+?) and (?P<b>.+)$", q, re.I)
            if m:
                a_text, b_text = m["a"], m["b"]
                what = (m["what"] or m["what2"] or "").strip()
                scale = ("age", 0) if what == "age" else ("price", 0)
                if not what and self._match(a_text, self.dates) and self._match(b_text, self.dates):
                    return self._between(f"how many days between {a_text} and {b_text}")
        if not scale or scale[0] not in ("price", "age"):
            return None
        nodes = self._nodes(scale[0])
        a, b = self._match(a_text, nodes), self._match(b_text, nodes)
        if not a or not b or a == b:
            return None
        va, vb = self._value(scale[0], a), self._value(scale[0], b)
        if not va or not vb:
            for name, hi, lo, n, unit, src in self.gaps:
                if name == scale[0] and {hi, lo} == {a, b} and n is not None:
                    return f"{_say(n)} {unit}.", (src,)
            return None
        if va[2] != vb[2] or va[3] or vb[3]:
            return None
        if scale[0] == "price":
            if self.price[a][2] != self.price[b][2]:
                return None
            va, vb = ((self.price[x][0], self.price[x][3], self.price[x][1:3], 0) for x in (a, b))
        d = (va[0] - vb[0]) * (scale[1] or (1 if va[0] >= vb[0] else -1))
        unit = "years" if scale[0] == "age" else va[2][0]
        per = f" a {va[2][1]}" if scale[0] == "price" and va[2][1] else ""
        proof = _merge([va[1], vb[1]])
        if d < 0:
            return f"It's the other way round, by {_say(-d)} {unit}{per}.", proof
        hi, lo = max(va[0], vb[0]), min(va[0], vb[0])
        return f"{_say(d)} {unit}{per} ({_say(hi)} - {_say(lo)}).", proof

    # -- amounts
    def _sum(self, items: list[str]):
        """(total, currency, period, proof, keys), a sentence saying why not, or None if this isn't about amounts."""
        found = [(i, self._match(i, self.price)) for i in items]
        missing = [i for i, k in found if k is None]
        if len(missing) == len(found):
            return None
        if missing:
            return f"I don't have an amount for {_join([re.sub(r'^(my|our) ', 'your ', i, flags=re.I) for i in missing])}."
        keys = [k for _, k in found]
        if len(set(keys)) != len(keys):
            return None
        return self._add(keys)

    def _add(self, keys):
        kinds = {self.price[k][1:3] for k in keys}
        if len(kinds) > 1 and len({c for c, _ in kinds}) == 1 and {p for _, p in kinds} <= {"month", "year", "quarter"}:
            # a month's rent and a year's insurance: both by the month
            currency = next(iter(kinds))[0]
            parts = [(self.price[k][0], _PER_YEAR["month"] // _PER_YEAR[self.price[k][2]]) for k in keys]
            sums = " + ".join(_say(n) if per == 1 else f"{_say(n)} / {per}" for n, per in parts)
            return sum(n / per for n, per in parts), currency, "month", _merge(self.price[k][3] for k in keys), keys, sums
        if len(kinds) > 1:
            said = "; ".join(f"{self._name(k)} is {_say(self.price[k][0])} {self.price[k][1]}" + (f" a {self.price[k][2]}" if self.price[k][2] else "") for k in keys)
            return f"I can't add these as they are, because they aren't for the same period and currency: {said}."
        currency, period = kinds.pop()
        sums = " + ".join(_say(self.price[k][0]) for k in keys)
        return sum(self.price[k][0] for k in keys), currency, period, _merge(self.price[k][3] for k in keys), keys, sums

    def _told(self, got):
        if got is None:
            return None
        if isinstance(got, str):
            return got, ()
        total, currency, period, proof, keys, sums = got
        return f"{_say(total)} {currency}{f' a {period}' if period else ''} ({sums}).", proof

    def _total(self, q: str):
        end = r"(?: (?:cost|come to|add up to|total|amount to|be|together|altogether|in total|in all|combined|all together|each month|a month|per month))+"
        m = re.match(rf"^(?:how much|what) (?:is|are|do|does|will|would) (?!(?:i|we) )(?P<items>.+?){end}$", q, re.I) \
            or re.match(r"^what(?:'s| is| are) the (?:total|sum|total cost|combined cost|total price|total amount)(?: cost| price)? of (?P<items>.+)$", q, re.I) \
            or re.match(r"^how much do (?:i|we) (?:spend|pay) (?:on|for) (?P<items>.+?)(?: together| altogether| in total| in all| a month| each month| per month)*$", q, re.I) \
            or re.match(r"^(?:add|add up|sum|total) (?P<items>.+)$", q, re.I) \
            or re.match(r"^(?:how much|what) (?:is|are) (?P<items>.+ (?:and|plus) .+)$", q, re.I)
        if not m:
            return None
        items = _list(re.sub(r"^(?:all |all of )(?=my|the)", "", m["items"]))
        if len(items) >= 2:
            return self._told(self._sum(items))
        group = re.match(r"^(?:my |our |the |all )*(\w+)$", items[0], re.I) if items else None
        if not group or not group[1].lower().endswith("s"):
            return None
        noun = key([group[1].lower()])
        keys = [k for k in self.price if (noun in ("expense", "cost") and not re.search(r"salary|income|pay|savings|budget", k)) or noun == k.split()[-1]]
        return self._told(self._add(keys)) if len(keys) >= 2 else None

    def _left(self, q: str):
        m = re.match(r"^(?:how much|what)(?: money)? (?:will be|is|would be|will i have|do i have|would i have)(?: money)? left (?:of|from|out of) (?P<a>.+?),? (?:after|if i pay|once i pay|minus)(?: paying)? (?P<b>.+)$", q, re.I)
        if not m:
            return None
        whole, got = self._match(m["a"], self.price), self._sum(_list(m["b"]))
        if not whole or got is None:
            return None
        if isinstance(got, str):
            return got, ()
        n, currency, period, proof = self.price[whole]
        if currency != got[1] or (period and got[2] and period != got[2]):
            return None
        return f"{_say(n - got[0])} {currency} ({_say(n)} - {got[5].replace(' + ', ' - ')}).", _merge([proof, got[3]])

    def _per(self, q: str):
        m = re.match(r"^(?:how much|what) (?:is|are|do|does|will) (?P<a>.+?)(?: cost| come to| be)?(?: (?:per|a|an|each|every|in a) (?P<per>day|week|month|quarter|year)| (?P<ly>yearly|monthly|weekly|annually)| (?:for|in|over) (?P<n>\d+|two|three|four|six) (?P<unit>day|week|month|quarter|year)s)$", q, re.I)
        if not m:
            return None
        k = self._match(m["a"], self.price)
        if not k or not self.price[k][2]:
            return None
        n, currency, period, proof = self.price[k]
        if m["n"]:
            want, count = m["unit"].lower(), {"two": 2, "three": 3, "four": 4, "six": 6}.get(m["n"].lower()) or int(m["n"])
        else:
            want, count = (m["per"] or _each(m["ly"].lower())).lower(), 1
        if want == period:
            times, sums = count, f"{_say(n)} x {count}"
        elif {want, period} <= {"month", "year", "quarter"}:
            times = count * _PER_YEAR[period] / _PER_YEAR[want]
            sums = f"{_say(n)} x {times:g}" if times >= 1 else f"{_say(n)} / {1 / times:g}"
        else:
            return None
        if times == 1:
            return None
        return f"{_say(n * times)} {currency} ({sums}).", proof

    def _debts(self, q: str):
        if not self.owed:
            return None
        if re.match(r"^who owes me (?:the )?(most|least)$", q, re.I):
            mine = sorted((d for d in self.owed if d[1] == ME), key=lambda d: d[2], reverse=not q.lower().endswith("least"))
            if len(mine) > 1 and mine[0][2] != mine[1][2] and len({d[3] for d in mine}) == 1:
                return f"{_cap(self._name(mine[0][0]))}, {_say(mine[0][2])} {mine[0][3]}.", tuple(d[4] for d in mine)
            return None
        to_me = re.match(r"^how much (?:am i owed|do (?:people|they|others|my friends) owe me|is owed to me)(?: in total| altogether| in all)?$", q, re.I)
        by_me = re.match(r"^how much do i owe(?: in total| altogether| in all| people)?$", q, re.I)
        if to_me or by_me:
            mine = [d for d in self.owed if d[1 if to_me else 0] == ME]
            if mine and len({d[3] for d in mine}) == 1:
                sums = f" ({' + '.join(_say(d[2]) for d in mine)})" if len(mine) > 1 else ""
                return f"{_say(sum(d[2] for d in mine))} {mine[0][3]}{sums}.", tuple(d[4] for d in mine)
            return None
        m = re.match(r"^who (?:do i owe|owes me)(?: money)?(?: to)?$", q, re.I)
        if m:
            i = 0 if "do i" in q.lower() else 1
            mine = [d for d in self.owed if d[i] == ME]
            if mine:
                return f"{_cap(_join([f'{self._name(d[1 - i])} ({_say(d[2])} {d[3]})' for d in mine]))}.", tuple(d[4] for d in mine)
        return None

    # -- opening hours and dates
    def _opening(self, q: str):
        t = _CLOCK.format("a")
        m = re.match(rf"^(?:is|are|will) (?P<a>.+?) (?:be )?(?P<state>open|closed) at (?:{t}|(?P<word>noon|midnight))$", q, re.I)
        if m:
            a = self._match(m["a"], self.hours)
            at = {"noon": 720, "midnight": 0}.get((m["word"] or "").lower()) if m["word"] else _minutes(m["ha"], m["mia"], m["apa"])
            if not a or at is None:
                return None
            start, end, src = self.hours[a]
            inside = start <= at < end if start < end else at >= start or at < end
            return ("Yes." if inside == (m["state"].lower() == "open") else "No."), (src,)
        m = re.match(r"^(?:is|are|will) (?P<a>.+?) (?:be )?(?P<state>open|closed) (?:on |this |next )?(?P<day>\w+day|weekends?|the weekend|today|tomorrow)s?$", q, re.I)
        if m:
            a, low = self._match(m["a"], self.days), m["day"].lower()
            if not a:
                return None
            days, src = self.days[a]
            want = {self.today.weekday()} if low == "today" else {(self.today.weekday() + 1) % 7} if low == "tomorrow" else {5, 6} if "weekend" in low \
                else {_DAYS.index(low)} if low in _DAYS else None
            if want is None or (want & days and want - days):
                return None
            return ("Yes." if (want <= days) == (m["state"].lower() == "open") else "No."), (src,)
        m = re.match(r"^(?:how long|how many hours|for how long|for how many hours) (?:is|does|do|are) (?P<a>.+?)(?: stay| remain)? open(?: for)?(?: a day| each day| every day| daily)?$", q, re.I)
        if m:
            a = self._match(m["a"], self.hours)
            if not a:
                return None
            start, end, src = self.hours[a]
            h, mi = divmod((end - start) % 1440, 60)
            return f"{h} hours{f' and {mi} minutes' if mi else ''} ({_clock(start)} to {_clock(end)}).", (src,)
        return None

    def _between(self, q: str):
        m = re.match(r"^how (?P<unit>many days|many weeks|long)(?: are| is)?(?: there)? between (?P<a>.+?) and (?P<b>.+)$", q, re.I)
        if m:
            a, b = self._match(m["a"], self.dates), self._match(m["b"], self.dates)
            if not a or not b or a == b or self.dates[a][2] != self.dates[b][2]:
                return None
            return self._span(abs((self.dates[a][0] - self.dates[b][0]).days), m["unit"]), _merge([self.dates[a][1], self.dates[b][1]])
        m = re.match(r"^how (?P<unit>many days|many weeks|long)(?: are| is)?(?: there)?(?: left)? (?:until|till|to|before) (?P<a>.+?)(?: expires?| starts?| ends?)?$", q, re.I)
        if m:
            a = self._match(m["a"], self.dates)
            if not a:
                return None
            day, proof, year = self.dates[a]
            if day < self.today and not year:
                day = day.replace(year=day.year + 1) if (day.month, day.day) != (2, 29) else day
            n = (day - self.today).days
            if n < 0:
                return f"That was {self._span(-n, 'many days')[:-1]} ago.", proof
            return ("It's today." if n == 0 else self._span(n, m["unit"])), proof
        return None

    @staticmethod
    def _span(days: int, unit: str) -> str:
        if "week" in unit:
            w, d = divmod(days, 7)
            return f"{w} week{'s' * (w != 1)}{f' and {d} day' + 's' * (d != 1) if d else ''}."
        return f"{days} day{'s' * (days != 1)}."

    def _worked_out(self, q: str):
        """An age or price that no note gives outright, but that follows: 'Priya is 5 years older than Ravi'."""
        m = re.match(r"^how old (?:is|am|are) (?P<a>.+?)(?: now)?$", q, re.I)
        if m:
            a = self._match(m["a"], self.values["age"])
            if a and (len(self.values["age"][a][1]) > 1 or not self.values["age"][a][2] or "born" in self.values["age"][a][1][0][0]):
                n, proof, exact = self.values["age"][a]
                return (f"{_cap(self._name(a))} {self._be(a)} {n:g} years old." if exact else f"{_cap(self._name(a))} {self._be(a)} {int(n)} or {int(n) + 1} years old."), proof
        m = re.match(r"^(?:how much|what) (?:is|does|do|are) (?P<a>.+?)(?: cost)?$", q, re.I)
        if m:
            a = self._match(m["a"], self.price)
            if a and len(self.price[a][3]) > 1:
                n, cur, per, proof = self.price[a]
                return f"{_say(n)} {cur}{f' a {per}' if per else ''}.", proof
        return None


class _Proofs(dict):
    """thing -> the sentences that prove it, put together only when asked for."""

    def __init__(self, before, ends):
        super().__init__(ends)
        self._before = before

    def __getitem__(self, name):
        said, at = [], dict.__getitem__(self, name)
        while self._before[at]:
            at, why = self._before[at]
            said.append(why)
        return tuple(dict.fromkeys(s for why in reversed(said) for s in why))

    def get(self, name, default=None):
        return self[name] if name in self else default

    def items(self):
        return [(n, self[n]) for n in self]

    def values(self):
        return [self[n] for n in self]


def _merge(proofs) -> tuple:
    return tuple(dict.fromkeys(s for p in proofs for s in p))
