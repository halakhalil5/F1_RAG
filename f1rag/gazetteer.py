"""
Name lookup tables built once from the Kaggle CSVs (the same data loaded into the M2 graph).
Used by entity extraction to turn names, surnames, aliases and cities into graph ids.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from .config import DATA_DIR


def norm(text: str) -> str:
    """lowercase, strip accents, punctuation -> space, collapse spaces. "Räikkönen's" -> "raikkonen s"."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def compact(text: str) -> str:
    """"Red Bull" / "red-bull" / "redbull" -> "redbull"."""
    return norm(text).replace(" ", "")


# --------------------------------------------------------------------------- aliases
DRIVER_ALIASES = {          # nickname / first name of a well-known current driver -> driverId
    "lewis": 1, "checo": 815, "kimi": 8, "lando": 846, "fernando": 4, "charles": 844,
    "seb": 20, "danny ric": 817, "the iceman": 8,
}

CONSTRUCTOR_ALIASES = {     # compact alias -> constructorId
    "redbull": 9, "redbullracing": 9, "rbr": 9,
    "merc": 131, "mercedesamg": 131, "amg": 131, "mercedesamgpetronas": 131,
    "scuderiaferrari": 6, "scuderia": 6,
    "astonmartin": 117, "aston": 117,
    "alpine": 214, "alpinef1": 214,
    "haas": 210, "haasf1": 210,
    "racingbulls": 215, "vcarb": 215, "visacashapp": 215,
    "tororosso": 5, "alphatauri": 213,
    "forceindia": 10, "racingpoint": 211,
    "kicksauber": 15, "stake": 15,
}

CIRCUIT_ALIASES = {         # normalised alias -> circuitId
    "spa francorchamps": 13, "spa": 13, "cota": 69, "austin": 69, "circuit of the americas": 69,
    "monte carlo": 6, "monaco": 6, "melbourne": 1, "albert park": 1, "yas marina": 24,
    "barcelona": 4, "catalunya": 4, "montmelo": 4, "mexico city": 32, "hermanos rodriguez": 32,
    "montreal": 7, "gilles villeneuve": 7, "red bull ring": 70, "spielberg": 70, "osterreichring": 70,
    "sakhir": 3, "las vegas": 80, "vegas": 80, "marina bay": 15, "singapore": 15,
    "paul ricard": 34, "le castellet": 34, "budapest": 11, "nurburgring": 20, "hockenheim": 10,
    "interlagos": 18, "sao paulo": 18, "jeddah": 77, "losail": 78, "lusail": 78, "portimao": 75,
    "algarve": 75, "magny cours": 8, "zandvoort": 39, "imola": 21, "suzuka": 22, "monza": 14,
    "silverstone": 9, "baku": 73, "sochi": 71, "mugello": 76, "miami": 79, "shanghai": 17,
    "sepang": 2, "istanbul": 5, "fuji": 16, "kyalami": 30, "estoril": 27, "jerez": 26,
    "adelaide": 29, "watkins glen": 46, "long beach": 43, "brands hatch": 38, "hungaroring": 11,
}

GP_ALIASES = {              # how people name a Grand Prix -> race-name key (race name without "Grand Prix")
    "germany": "german", "britain": "british", "great britain": "british", "uk": "british",
    "england": "british", "silverstone": "british", "brazil": "brazilian", "italy": "italian",
    "monza": "italian", "spain": "spanish", "france": "french", "hungary": "hungarian",
    "belgium": "belgian", "spa": "belgian", "netherlands": "dutch", "holland": "dutch",
    "austria": "austrian", "japan": "japanese", "suzuka": "japanese", "china": "chinese",
    "australia": "australian", "canada": "canadian", "mexico": "mexican", "turkey": "turkish",
    "portugal": "portuguese", "russia": "russian", "malaysia": "malaysian", "saudi": "saudi arabian",
    "saudi arabia": "saudi arabian", "jeddah": "saudi arabian", "us": "united states",
    "usa": "united states", "american": "united states", "austin": "united states", "cota": "united states",
    "vegas": "las vegas", "korea": "korean", "india": "indian", "sweden": "swedish",
    "switzerland": "swiss", "south africa": "south african", "argentina": "argentine",
    "morocco": "moroccan", "imola": "emilia romagna", "baku": "azerbaijan", "sao paulo": "sao paulo",
    "interlagos": "sao paulo", "yas marina": "abu dhabi", "losail": "qatar", "lusail": "qatar",
    "marina bay": "singapore", "monte carlo": "monaco", "zandvoort": "dutch", "hungaroring": "hungarian",
    "melbourne": "australian", "montreal": "canadian", "shanghai": "chinese", "sakhir": "bahrain",
    "mexico city": "mexico city", "portimao": "portuguese", "mugello": "tuscan", "sochi": "russian",
}

# Single words that are also driver surnames/teams/places: matched only when written Capitalised
# mid-sentence (e.g. "Hill" is a driver, "hill" is not).
COMMON_WORDS = {
    "aston", "ball", "banks", "bell", "brown", "cross", "force", "green", "hall", "hill", "hunt",
    "james", "lewis", "love", "may", "mass", "miles", "pace", "palm", "rose", "ruby", "said", "scott",
    "sharp", "simon", "south", "speed", "stuck", "ward", "ide", "jean", "pic", "pon", "rol", "berg",
    "lang", "gaze", "duke", "drake", "owen", "reed", "grim", "hart", "craft", "fry", "ryan", "kelly",
    "jones", "davis", "evans", "adams", "clark", "webb", "marsh", "crook", "cade", "lucas", "march",
    "wolf", "shadow", "arrows", "ensign", "eagle", "virgin", "kent", "phoenix", "brabham", "cooper",
    "will", "power", "black", "white", "young", "rich", "little", "long", "short", "mark", "grand",
    "prix", "team", "racing", "the", "and", "for", "most", "race", "pole", "points", "lotus",
    "march", "oscar", "max", "nico", "charles", "carlos", "george", "simple", "time", "first",
    "last", "best", "top", "world", "champion", "season", "career", "average", "stop", "stops",
    "driver", "drivers", "car", "cars", "fast", "winner", "won", "win", "wins", "start", "grid",
    "chance", "chances", "fortune", "parsons", "constructor", "circuit", "place", "places", "more",
}


@dataclass
class Gazetteer:
    drivers: dict[int, dict] = field(default_factory=dict)        # id -> {name, surname, years}
    constructors: dict[int, dict] = field(default_factory=dict)   # id -> {name, years}
    circuits: dict[int, dict] = field(default_factory=dict)       # id -> {name, location, country}
    races: dict[int, dict] = field(default_factory=dict)          # id -> {year, name, key, date, circuitId}
    driver_index: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    driver_codes: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    constructor_index: dict[str, set] = field(default_factory=lambda: defaultdict(set))   # compact
    circuit_index: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    race_keys: set = field(default_factory=set)                   # "german", "abu dhabi", ...
    races_by_key_year: dict[tuple, list] = field(default_factory=lambda: defaultdict(list))
    races_by_circuit_year: dict[tuple, list] = field(default_factory=lambda: defaultdict(list))
    circuits_by_key: dict[str, set] = field(default_factory=lambda: defaultdict(set))

    # ------------------------------------------------------------------ helpers
    def driver_name(self, i: int) -> str:
        return self.drivers[i]["name"]

    def constructor_name(self, i: int) -> str:
        return self.constructors[i]["name"]

    def circuit_name(self, i: int) -> str:
        c = self.circuits[i]
        return f"{c['name']} ({c['location']}, {c['country']})"

    def race_name(self, i: int) -> str:
        r = self.races[i]
        return f"{r['year']} {r['name']}"

    def driver_active(self, i: int, years: set[int] | None) -> bool:
        return not years or bool(self.drivers[i]["years"] & years)

    def constructor_active(self, i: int, years: set[int] | None) -> bool:
        return not years or bool(self.constructors[i]["years"] & years)


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{name}.csv", na_values=["\\N"], keep_default_na=False,
                       encoding="utf-8")


@lru_cache(maxsize=1)
def load() -> Gazetteer:
    g = Gazetteer()
    drivers, ctors, circs = _csv("drivers"), _csv("constructors"), _csv("circuits")
    races, results = _csv("races"), _csv("results")

    race_year = dict(zip(races.raceId, races.year))
    results["year"] = results.raceId.map(race_year)
    d_years = results.groupby("driverId").year.apply(set).to_dict()
    c_years = results.groupby("constructorId").year.apply(set).to_dict()
    d_starts = results.groupby("driverId").size().to_dict()

    for r in drivers.itertuples():
        name = f"{r.forename} {r.surname}"
        g.drivers[r.driverId] = {"name": name, "surname": r.surname, "forename": r.forename,
                                 "years": d_years.get(r.driverId, set()),
                                 "starts": int(d_starts.get(r.driverId, 0))}
        for phrase in {norm(name), norm(r.surname), norm(str(r.driverRef).replace("_", " "))}:
            g.driver_index[phrase].add(r.driverId)
        if isinstance(r.code, str) and len(r.code) == 3:
            g.driver_codes[r.code.upper()].add(r.driverId)
    for alias, i in DRIVER_ALIASES.items():
        g.driver_index[norm(alias)] = {i}       # an alias is an explicit, unique choice

    for r in ctors.itertuples():
        g.constructors[r.constructorId] = {"name": r.name, "years": c_years.get(r.constructorId, set())}
        g.constructor_index[compact(r.name)].add(r.constructorId)
        g.constructor_index[compact(str(r.constructorRef))].add(r.constructorId)
        base = re.sub(r"\b(f1 team|racing|team|f1)\b", "", norm(r.name)).strip()
        if base and len(base) > 3:
            g.constructor_index[compact(base)].add(r.constructorId)
    for alias, i in CONSTRUCTOR_ALIASES.items():
        g.constructor_index[alias] = {i}          # an alias is an explicit, unique choice

    for r in circs.itertuples():
        g.circuits[r.circuitId] = {"name": r.name, "location": r.location, "country": r.country}
        for phrase in {norm(r.name), norm(r.location), norm(str(r.circuitRef).replace("_", " "))}:
            g.circuit_index[phrase].add(r.circuitId)
    for alias, i in CIRCUIT_ALIASES.items():
        g.circuit_index[norm(alias)] = {i}

    for r in races.itertuples():
        key = norm(re.sub(r"grand prix", "", r.name, flags=re.I)) or norm(r.name)
        g.races[r.raceId] = {"year": int(r.year), "name": r.name, "key": key, "date": r.date,
                             "circuitId": int(r.circuitId), "round": int(r.round)}
        g.race_keys.add(key)
        g.races_by_key_year[(key, int(r.year))].append(r.raceId)
        g.races_by_circuit_year[(int(r.circuitId), int(r.year))].append(r.raceId)
        g.circuits_by_key[key].add(int(r.circuitId))
    return g
