"""Build writer practice and evaluation files. Requires geonamescache 3.0.0."""
import json
import random
import re
from collections import Counter
from pathlib import Path

from .copy_practice import examples
from .train_writer import load_data


def key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def geography(cities, countries, excluded):
    counts = Counter(key(city["name"]) for city in cities)
    pool = []
    for city in cities:
        name = city["name"]
        country = countries.get(city["countrycode"], {}).get("name", "")
        if (not country or counts[key(name)] != 1 or key(name) in excluded
                or key(name) == key(country) or not name.istitle() or len(name) < 4):
            continue
        if country in {"United Kingdom", "United States", "Netherlands", "Philippines",
                       "Dominican Republic", "United Arab Emirates", "Czech Republic"}:
            country = "the " + country
        pool.append((name, country))
    rng = random.Random(61)
    rng.shuffle(pool)
    for i, (name, country) in enumerate(pool):
        tests = ["In which country is {} located?", "Where can I find {}?"]
        practice = ["Where is {}?", "Which country is {} in?", "Where is {} located?",
                    "Is {} in " + country + "?", "Tell me the location of {}."]
        held = i < 280
        pattern = tests[i % 2] if held else practice[i % len(practice)]
        fact = "{} is in {}."
        answer = fact.format(name, country)
        evidence = [answer]
        if i % 3:
            other = rng.choice(pool[:280] if held else pool[280:])
            if other != (name, country):
                evidence.insert(rng.randrange(2), fact.format(*other))
        yield pattern.format(name), evidence, ("Yes. " if pattern.startswith("Is ") else "") + answer


def chemistry():
    names = """Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon
    Sodium Magnesium Aluminium Silicon Phosphorus Sulfur Chlorine Argon Potassium Calcium
    Scandium Titanium Vanadium Chromium Manganese Iron Cobalt Nickel Copper Zinc
    Gallium Germanium Arsenic Selenium Bromine Krypton Rubidium Strontium Yttrium Zirconium
    Niobium Molybdenum Technetium Ruthenium Rhodium Palladium Silver Cadmium Indium Tin
    Antimony Tellurium Iodine Xenon Caesium Barium Lanthanum Cerium Praseodymium Neodymium
    Promethium Samarium Europium Gadolinium Terbium Dysprosium Holmium Erbium Thulium Ytterbium
    Lutetium Hafnium Tantalum Tungsten Rhenium Osmium Iridium Platinum Gold Mercury
    Thallium Lead Bismuth Polonium Astatine Radon Francium Radium Actinium Thorium
    Protactinium Uranium Neptunium Plutonium Americium Curium Berkelium Californium Einsteinium Fermium""".split()
    symbols = """H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn
    Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd
    Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th
    Pa U Np Pu Am Cm Bk Cf Es Fm""".split()
    for n, (name, symbol) in enumerate(zip(names, symbols), 1):
        number = f"{name} has atomic number {n}."
        label = f"The chemical symbol for {name.lower()} is {symbol}."
        evidence = [number, label]
        if n % 2:
            evidence.reverse()
        yield f"Which atomic number does {name.lower()} have?", evidence, number
        yield f"How is {name.lower()} represented on the periodic table?", evidence, label


def build(out):
    import geonamescache

    out.mkdir(parents=True, exist_ok=True)
    cache = geonamescache.GeonamesCache()
    original, corpus = load_data("sample_data")
    external = json.loads(Path("tests/fixtures/writer_real_world.json").read_text(encoding="utf8"))
    practice = list(examples(5000))
    seen = {key(row["question"]) for row in original + practice}
    excluded = set()
    for line in corpus + [str(row) for row in original + practice + external]:
        words = key(line).split()
        excluded.update(words)
        excluded.update(" ".join(words[i:i+2]) for i in range(len(words)-1))
    geo = geography(list(cache.get_cities().values()), cache.get_countries(), excluded)
    external.extend(next(geo) for _ in range(280))
    external.extend(chemistry())
    for q, _, _ in external:
        if key(q) in seen:
            raise ValueError(q)
        seen.add(key(q))
    for q, evidence, answer in geo:
        if key(q) in seen:
            continue
        seen.add(key(q))
        practice.append(dict(question=q, evidence=evidence, answer=answer, kind="GeoNames"))
        if len(practice) == 10000:
            break
    if len(practice) != 10000 or len(external) != 500:
        raise ValueError("Insufficient distinct questions")
    with (out / "practice.jsonl").open("w", encoding="utf8") as f:
        for row in practice:
            row["weight"] = 0.09
            print(json.dumps(row, ensure_ascii=False), file=f)
    (out / "external.json").write_text(json.dumps(external, ensure_ascii=False, indent=2), encoding="utf8")
    (out / "SOURCE.txt").write_text(
        "City and country names from GeoNames https://www.geonames.org/ via geonamescache 3.0.0.\n"
        "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . Filtered and converted to QA pairs.\n",
        encoding="utf8")


if __name__ == "__main__":
    build(Path("writer_data/phase6"))
