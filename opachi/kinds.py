"""What kind of thing a word names, and which kinds rule each other out: a country is not a fruit.

"India is a country" answers "Is India a fruit?" only for someone who knows that countries and fruits are different
kinds of things. This small table is that knowledge. It only ever says no, and only when everything known about the
thing is of a kind that rules out the kind asked about; a word with several meanings ("star", "bank") has several kinds.
"""

from __future__ import annotations

_GROUPS = {
    "place": """place country nation state province city town village capital continent district region territory island river lake mountain hill
        ocean sea desert forest valley beach street road park airport station building house palace temple church mosque monument fort
        tower bridge museum hospital school college university hotel restaurant shop market office bank library stadium farm kingdom""",
    "sky": "planet star moon galaxy comet asteroid constellation",
    "person": """person human man woman boy girl child baby doctor nurse dentist teacher engineer lawyer scientist physicist chemist biologist
        mathematician philosopher writer author poet painter artist singer actor actress musician composer dancer director player cricketer
        footballer politician president king queen prince princess emperor soldier general farmer driver cook chef baker tailor plumber
        electrician carpenter accountant manager student pilot sailor priest monk saint friend neighbour neighbor colleague boss brother
        sister mother father son daughter uncle aunt cousin nephew niece wife husband grandfather grandmother star inventor explorer
        astronaut judge policeman journalist programmer businessman""",
    "animal": """animal mammal bird insect reptile amphibian fish dog cat cow horse lion tiger elephant whale dolphin goat sheep pig monkey
        bear wolf fox rabbit rat deer giraffe zebra camel bat snake lizard crocodile tortoise turtle frog spider ant bee butterfly mosquito
        housefly eagle parrot crow sparrow penguin ostrich owl pigeon duck chicken hen shark cheetah leopard kangaroo puppy kitten pet""",
    "food": """food fruit vegetable grain cereal spice herb drink beverage dish sweet snack dessert nut berry bread cheese soup sauce cake
        biscuit meal mango banana grape potato tomato onion rice wheat""",
    "plant": "plant tree flower shrub grass herb crop fruit vegetable nut grain cereal rose lotus mango banana grape potato tomato onion rice wheat",
    "substance": "substance element metal gas liquid chemical compound acid mineral rock alloy material",
    "organisation": "organisation organization company business corporation bank agency charity team club party school college university hospital shop restaurant hotel army",
    "machine": "machine computer phone smartphone car bus truck train ship boat aeroplane airplane bicycle motorcycle robot laptop printer camera television fridge vehicle device engine gadget",
    "furniture": "chair table bed sofa cupboard drawer desk shelf",
    "clothes": "shirt shoe hat sari dress jacket sock trouser",
    "event": "event festival holiday war battle election wedding meeting earthquake party match ceremony",
    "illness": "disease illness infection",
    "bodypart": "organ bone muscle",
    "language": "language dialect",
    "currency": "currency",
    "work": "book novel film movie song poem painting play story",
    "sport": "sport game",
    "religion": "religion",
    "colour": "colour color",
    "number": "number",
}
# kinds that can go together; every other pair rules itself out
_TOGETHER = {frozenset(p.split()) for p in ("place organisation|food plant|person animal|event sport|event organisation|event religion|work sport|"
                                            "food substance|work event|substance currency|language work|"
                                            "person work|organisation work|food colour|plant colour|substance colour|"
                                            "machine organisation|food event|place work|sport organisation").split("|")}
# within a kind: these are never the same thing
_APART = [{w: w for w in "planet star moon galaxy comet asteroid constellation".split()},
          {w: w for w in "river lake mountain ocean sea desert country building bridge street".split()},
          {w: w for w in "river lake mountain ocean sea desert city building bridge street".split()},
          {"country": "country", "state": "state", "province": "state", "river": "river", "mountain": "mountain", "ocean": "ocean"},
          {"man": "m", "boy": "m", "woman": "f", "girl": "f"}]
_CLASS = {"mammal": "mammal dog cat cow horse lion tiger elephant whale dolphin goat sheep pig monkey bear wolf fox rabbit rat deer giraffe zebra camel bat cheetah leopard kangaroo",
          "bird": "bird eagle parrot crow sparrow penguin ostrich owl pigeon duck chicken hen", "insect": "insect ant bee butterfly mosquito housefly",
          "reptile": "reptile snake lizard crocodile tortoise turtle", "amphibian": "amphibian frog", "fish": "fish shark", "spider": "spider"}
_SPECIES = set("dog cat cow horse elephant goat sheep pig camel whale bat rabbit giraffe ant bee butterfly mosquito snake crocodile".split())  # a tiger is a cat
_CLASS_OF = {w: c for c, ws in _CLASS.items() for w in ws.split()}
_KIND: dict[str, set] = {}
for _g, _ws in _GROUPS.items():
    for _w in _ws.split():
        _KIND.setdefault(_w, set()).add(_g)
for _w in "fish chicken duck".split():
    _KIND[_w].add("food")
# names with a second meaning: never ruled out from being one of these
_DOUBLE = {"mercury": "sky substance", "apple": "food plant organisation", "turkey": "place animal food", "amazon": "place organisation", "java": "place language",
           "python": "animal language", "jaguar": "animal machine organisation", "cricket": "sport animal", "orange": "food plant colour organisation",
           "jordan": "place person", "georgia": "place person", "chad": "place person", "victoria": "place person", "washington": "place person",
           "saturn": "sky", "mars": "sky organisation", "venus": "sky person", "china": "place", "polish": "language", "earth": "sky place substance",
           "kiwi": "animal food plant person", "blackberry": "food plant machine organisation", "shell": "organisation", "tata": "organisation person",
           "lotus": "plant organisation", "rose": "plant person", "swift": "animal machine language", "nile": "place", "phoenix": "place animal"}
_NAMED = {"place": "a place", "sky": "something in the sky", "person": "a person", "animal": "an animal", "food": "food", "plant": "a plant",
          "substance": "a substance", "organisation": "an organisation", "machine": "a machine", "furniture": "furniture", "clothes": "clothing", "event": "an event",
          "illness": "an illness", "bodypart": "a part of the body", "language": "a language", "currency": "money", "work": "a book, film or song",
          "sport": "a sport", "religion": "a religion", "colour": "a colour", "number": "a number"}
_END = {"in", "of", "on", "at", "from", "for", "to", "with", "that", "which", "who", "whose", "where", "by", "near", "between", "and", "or", "than", "as", "made",
        "found", "used", "known", "called", "born", "based", "located", "about", "after", "before", "famous", "because"}


def noun(toks) -> str | None:
    """The word that says what kind of thing: ['small', 'country', 'in', 'europe'] -> 'country'."""
    out = None
    for t in toks:
        if t == ",":
            continue
        if t in _END:
            break
        out = t
    return out


def known(word: str | None) -> bool:
    return word in _KIND


def senses(name: str) -> set:
    return set(_DOUBLE.get(name, "").split())


def rules_out(is_a: str, asked: str) -> bool:
    """Can something that is a `is_a` not be a `asked`?"""
    a, b = _KIND.get(is_a), _KIND.get(asked)
    if not a or not b or is_a == asked:
        return False
    if a & b:
        if is_a in _CLASS_OF and asked in _CLASS_OF:
            return _CLASS_OF[is_a] != _CLASS_OF[asked] or is_a in _SPECIES and asked in _SPECIES
        return any(is_a in s and asked in s and s[is_a] != s[asked] for s in _APART)
    if asked in ("food", "dish", "meal") and "animal" in a or asked in ("gift", "thing"):
        return False
    if a == {"animal"} and "person" in b:  # every person is an animal, but a dog is no doctor
        return True
    return not any(frozenset((x, y)) in _TOGETHER for x in a for y in b)


def why(is_a: str, asked: str) -> str:
    a, b = sorted(_KIND[is_a])[0], sorted(_KIND[asked])[0]
    if _KIND[is_a] & _KIND[asked]:
        return f"{article(is_a)} {is_a} and {article(asked)} {asked} are different things"
    return f"{article(is_a)} {is_a} is {_NAMED[a]}, {article(asked)} {asked} is {_NAMED[b]}"


def article(word: str) -> str:
    return "an" if word[:1] in "aeio" else "a"
