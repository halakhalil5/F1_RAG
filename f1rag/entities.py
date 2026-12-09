"""
Member 1 - entity extraction (Section 1.b).

extract(message, intent, cache, is_followup) -> contracts.Entities

* drivers: full name, surname, driverRef, 3-letter code (HAM), a few nicknames ("checo")
* constructors: name, short name, compact alias ("redbull", "mercedes amg")
* circuits: name, city/location, aliases ("cota", "spa")
* races: Grand Prix name (or country / circuit) + year -> raceId
* seasons: a year, or a range ("between 2014 and 2021", "since 2018", "before 2020", "the 2010s")

Missing required slot or a name matching several drivers -> Entities.missing / .ambiguous, and the app
asks the user instead of guessing. Candidates are first narrowed by the years in the question
("Schumacher in 2021" -> Mick), only then is the user asked.

Session cache: {"values": {...}, "names": {...}} holds the last resolved slots. A follow-up reuses it and
replaces only the slots the new message names. Besides the ENTITY_SLOTS, the cache also keeps
"gp" (Grand Prix name key, so "And in 2020?" can re-resolve the race) and "metric".
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from functools import lru_cache

from contracts import Entities
from intents import INTENTS

from .config import DATA_YEARS
from .gazetteer import COMMON_WORDS, GP_ALIASES, Gazetteer, compact, load, norm

YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-3]\d)\b")
PRONOUN_RE = re.compile(r"\b(he|his|him|she|her|they|their|them)\b", re.I)
CTOR_INTENTS = {"constructor_performance", "head_to_head", "pit_stops"}
TIME_SLOTS = ("season", "year_from", "year_to")
PLACE_SLOTS = ("gp", "circuit", "race")
COMPARE_PRONOUN_RE = re.compile(r"\b(he|his|him|she|her)\b", re.I)   # a person in "Compare him with X"


# --------------------------------------------------------------------------- metric keywords
METRIC_RULES = {   # intent -> ordered list of (regex, metric); first match wins
    "driver_stats": [(r"fastest laps|quickest laps|fastest lap (count|tally|total)|(times|races) .*fastest lap",
                      "fastest_laps"),
                     (r"compar|\bvs\.?\b|versus|season by season|year by year|each season|per season|improv|progress"
                      r"|differ", "by_season"),
                     (r"podium|top three|top 3", "podiums"), (r"average|avg|mean", "avg_finish"),
                     (r"\bwins?\b|\bwon\b|victor", "wins"), (r"point|score", "points"),
                     (r"starts?\b|how many races|races (did|has)|entered|raced", "starts")],
    "head_to_head": [(r"quali|out-?qualif|grid", "qualified_ahead"), (r".", "finished_ahead")],
    "constructor_performance": [(r"reliab|dnf|retire|classified|finish rate|finished", "reliability"),
                                (r"driver|who (drove|raced)|raced for|line-?up", "drivers"),
                                (r"\bwins?\b|\bwon\b|victor", "wins"), (r"point|score", "points")],
    "race_result": [(r"fastest lap|quickest lap|best lap|lap time", "fastest_lap"),
                    (r"retire|dnf|did not finish|didn.t finish|out of the race", "retirements"),
                    (r"podium|top three|top 3|top-three", "podium"),
                    (r"where did|finish(ed)? (in|at)|what position|result for|classification|classified|"
                     r"final position|end(ed)? up", "driver_finish"),
                    (r"\bwon\b|\bwin\b|winner|victor", "winner")],
    "circuit_facts": [(r"most (wins|races|victories|successful)|won the most|top winners|best (winning )?record",
                       "top_winners"),
                      (r"first|last|most recent|latest|when", "first_last"),
                      (r"how many|number of|times|held", "races_held"),
                      (r"where|locat|country|city", "location")],
    "qualifying_grid": [(r"\bq3\b|third session|top.?ten shoot", "q3_appearances"),
                        (r"gain|gained|places|climb|made up|positions from the grid|overtak", "grid_gain"),
                        (r"how many pole|number of pole|poles\b", "poles_count"),
                        (r"qualif(y|ied) (in|at)|qualifying position|where did .* qualif|grid slot",
                         "quali_position"),
                        (r"pole", "pole")],
    "pit_stops": [(r"(team|constructor|crew).*(average|avg|quick|fast)|(average|avg).*(team|constructor)",
                   "team_avg_duration"),
                  (r"average (number of )?stops|stops per driver|avg stops|on average", "avg_stops"),
                  (r"fastest|quickest|shortest|best", "fastest"),
                  (r"how many|number of|stops did|stopped", "stops_per_driver")],
    "season_history": [(r"chang|switch|moved|swap|new team", "team_changes"),
                       (r"(team|constructor).*(most points|leader|champion)", "constructor_leader"),
                       (r"how many (different )?drivers|number of drivers|drivers (raced|took part)",
                        "driver_count"),
                       (r"how many (races|rounds|grands prix)|number of (races|rounds)|calendar", "race_count"),
                       (r"most podiums|podiums? leader|most top.?(three|3)", "most_podiums"),
                       (r"most (wins|victories|races won)|won the most", "most_wins"),
                       (r"most points|leader|champion|top scorer|scored the most|won the (title|championship)",
                        "points_leader")],
}
DEFAULT_METRIC = {"driver_stats": "summary", "head_to_head": "finished_ahead",
                  "constructor_performance": "summary", "race_result": "winner",
                  "circuit_facts": "location", "qualifying_grid": "pole", "pit_stops": "fastest",
                  "season_history": "points_leader"}


def detect_metric(message: str, intent: str) -> str | None:
    low = message.lower()
    for pat, metric in METRIC_RULES.get(intent, []):
        if re.search(pat, low):
            return metric
    return None


# --------------------------------------------------------------------------- scanning
@dataclass
class Span:
    start: int
    end: int
    kind: str          # driver | constructor | circuit | gp
    ids: frozenset     # ids, or {key} for gp
    explicit: bool = False   # gp followed by "Grand Prix"/"GP"
    typed: str | None = None  # set when found by spelling correction: the word the user typed
    fixed: str | None = None  # ... and the name key it was corrected to


# --------------------------------------------------------------------------- spelling correction
FUZZY_CUTOFF = 0.85      # difflib similarity a misspelt name must reach ("hamiltn" ~ "hamilton" = 0.93)
FUZZY_MIN_LEN = 5        # shorter words are too easy to confuse ("hill" / "hull")


@lru_cache(maxsize=1)
def _fuzzy_tables() -> tuple[dict[str, set[str]], frozenset]:
    """Single-word name keys (>= 5 letters) -> the kinds they belong to, and the ordinary words that must
    never be "corrected" into a name (words of the example bank and the intents' examples)."""
    g = load()
    kinds: dict[str, set[str]] = {}
    for kind, index in (("driver", g.driver_index), ("circuit", g.circuit_index),
                        ("constructor", g.constructor_index)):
        for k in index:
            if " " not in k and len(k) >= FUZZY_MIN_LEN:
                kinds.setdefault(k, set()).add(kind)
    for k in set(g.race_keys) | set(GP_ALIASES):
        if " " not in k and len(k) >= FUZZY_MIN_LEN:
            kinds.setdefault(k, set()).add("gp")
    from .intent_bank import BANK
    vocab = set(COMMON_WORDS)
    for text in [q for v in BANK.values() for q in v] + [q for v in INTENTS.values() for q in v["examples"]]:
        vocab |= set(re.findall(r"[a-z]+", text.lower()))
    return kinds, frozenset(vocab - set(kinds))


def _fuzzy_spans(orig: list[str], toks: list[str], covered: set[int], g: Gazetteer) -> list[Span]:
    """Spelling correction for single words that matched nothing: the closest name key if it is at least
    FUZZY_CUTOFF similar and no other key is as close (otherwise the word is left alone)."""
    kinds, vocab = _fuzzy_tables()
    out = []
    for i, w in enumerate(toks):
        if i in covered or len(w) < FUZZY_MIN_LEN or w.isdigit() or w in vocab or w in kinds:
            continue
        scored = sorted(((difflib.SequenceMatcher(None, w, k).ratio(), k) for k in
                         difflib.get_close_matches(w, kinds, n=3, cutoff=FUZZY_CUTOFF)), reverse=True)
        if not scored or (len(scored) > 1 and scored[1][0] == scored[0][0] and scored[1][1] != scored[0][1]):
            continue                                     # nothing close, or two names equally close
        key = scored[0][1]
        for kind in kinds[key]:
            ids = {"driver": g.driver_index, "circuit": g.circuit_index,
                   "constructor": g.constructor_index}.get(kind, {}).get(key)
            if kind == "gp":
                ids = {key if key in g.race_keys else GP_ALIASES[key]}
            if ids:
                nxt = " ".join(toks[i + 1:i + 3])
                explicit = kind == "gp" and (nxt.startswith("grand prix") or nxt.split(" ")[0:1] == ["gp"])
                out.append(Span(i, i + 1, kind, frozenset(ids), explicit, typed=orig[i], fixed=key))
    return out


def _tokens(message: str) -> tuple[list[str], list[str]]:
    import unicodedata
    t = unicodedata.normalize("NFKD", message)
    t = "".join(c for c in t if not unicodedata.combining(c))
    orig = re.findall(r"[A-Za-z0-9]+", t)
    return orig, [o.lower() for o in orig]


def _gated(phrase: str, orig: list[str], i: int, n: int) -> bool:
    """Common-word names count only when Capitalised and not the first word of the sentence."""
    if n > 1 or phrase not in COMMON_WORDS:
        return True
    return i > 0 and orig[i][:1].isupper()


def scan(message: str, intent: str | None, g: Gazetteer) -> list[Span]:
    orig, toks = _tokens(message)
    cands: list[Span] = []
    for n in range(4, 0, -1):
        for i in range(len(toks) - n + 1):
            words = toks[i:i + n]
            if any(w.isdigit() for w in words):
                continue
            phrase, comp = " ".join(words), "".join(words)
            if not _gated(phrase, orig, i, n):
                continue
            nxt = " ".join(toks[i + n:i + n + 2])
            explicit = nxt.startswith("grand prix") or nxt.split(" ")[0:1] == ["gp"]
            if phrase in g.driver_index and len(phrase) > 2:
                cands.append(Span(i, i + n, "driver", frozenset(g.driver_index[phrase])))
            if n <= 3 and comp in g.constructor_index and len(comp) > 2:
                cands.append(Span(i, i + n, "constructor", frozenset(g.constructor_index[comp])))
            if phrase in g.circuit_index and len(phrase) > 2:
                cands.append(Span(i, i + n, "circuit", frozenset(g.circuit_index[phrase])))
            key = phrase if phrase in g.race_keys else GP_ALIASES.get(phrase)
            if key:
                cands.append(Span(i, i + n, "gp", frozenset([key]), explicit))
        # 3-letter driver codes, only when typed in capitals ("HAM", "VER")
    for i, o in enumerate(orig):
        if len(o) == 3 and o.isupper() and o in g.driver_codes:
            cands.append(Span(i, i + 1, "driver", frozenset(g.driver_codes[o])))
    # words that matched nothing: try spelling correction ("Hamiltn" -> Hamilton, "Ferari" -> Ferrari)
    covered = {j for c in cands for j in range(c.start, c.end)}
    cands += _fuzzy_spans(orig, toks, covered, g)

    ctor_first = intent in CTOR_INTENTS
    prio = {"gp": 0, "circuit": 1, "constructor": 2 if ctor_first else 3, "driver": 3 if ctor_first else 2}
    if not ctor_first:
        cands = [c for c in cands if c.kind != "constructor"]
    group = {"gp": "place", "circuit": "place", "constructor": "ctor", "driver": "driver"}
    cands.sort(key=lambda s: (-(s.end - s.start), prio[s.kind], s.start))
    taken: list[Span] = []
    for c in cands:
        clash = False
        for t in taken:
            overlap = c.start < t.end and t.start < c.end
            if overlap and not (group[c.kind] == group[t.kind] == "place" and c.kind != t.kind):
                clash = True
                break
        if not clash:
            taken.append(c)
    return sorted(taken, key=lambda s: s.start)


# --------------------------------------------------------------------------- years
def parse_years(message: str) -> dict:
    low = message.lower()
    years = [int(y) for y in YEAR_RE.findall(low)]
    lo, hi = DATA_YEARS
    m = re.search(r"\b(?:the )?(19[5-9]0|20[0-2]0)s\b", low)
    if m:
        d = int(m.group(1))
        return {"year_from": d, "year_to": d + 9}
    if len(years) >= 2:
        a, b = sorted(years[:2])
        return {"year_from": a, "year_to": b}
    if len(years) == 1:
        y = years[0]
        if re.search(rf"\b(since|after|from)\s+{y}", low):
            return {"year_from": y + (1 if "after" in low else 0), "year_to": hi}
        if re.search(rf"\b(before|prior to)\s+{y}", low):
            return {"year_from": lo, "year_to": y - 1}
        if re.search(rf"\b(until|up to|through|by)\s+{y}", low):
            return {"year_from": lo, "year_to": y}
        return {"season": y}
    return {}


def _years_set(t: dict) -> set[int] | None:
    if "season" in t:
        return {t["season"]}
    if "year_from" in t:
        return set(range(t["year_from"], t["year_to"] + 1))
    return None


# --------------------------------------------------------------------------- prediction extras
_WHAT_IF = re.compile(r"\bwhat if\b|\bwhat would\b|\bsuppose\b|\bimagine\b|\bhypothetical|\bwould (he|she|they)\b"
                      r"|\bif (he|she|they|[a-z]+) (had )?(start|qualif|got pole|took pole)")


def is_what_if(message: str) -> bool:
    """A hypothetical prediction ("What if Norris started P1 at Miami 2024?"): the app fills what is still
    unknown with defaults instead of asking the user for it."""
    return bool(_WHAT_IF.search(message.lower()))


def parse_prediction_features(message: str) -> dict[str, float]:
    low = message.lower()
    out: dict[str, float] = {}
    if re.search(r"\b(from|on|starting( from| on)?) pole\b", low):
        out["grid"] = 1
    m = re.search(r"\b(?:start(?:s|ed|ing)?|from|grid(?: position| slot)?)\s+(?:from\s+|on\s+)?(?:p|position\s*)?"
                  r"(\d{1,2})(?:st|nd|rd|th)?\b", low)
    if m:
        out["grid"] = int(m.group(1))
    m = re.search(r"\bqualif(?:ied|ying|ies)?\s+(?:in\s+|as\s+)?(?:p|position\s*)?(\d{1,2})(?:st|nd|rd|th)?\b", low)
    if m:
        out["quali_position"] = int(m.group(1))
    elif re.search(r"\b(on pole|took pole|pole position)\b", low) and "quali_position" not in out:
        out["quali_position"] = 1
    m = re.search(r"\bgrid penalty of (\d{1,2})|\b(\d{1,2})[- ]place (?:grid )?penalty", low)
    if m:
        out["grid_penalty"] = int(m.group(1) or m.group(2))
    if re.search(r"pit ?lane start|start(?:s|ing)? from the pit", low):
        out["pit_lane_start"] = 1
    return out


# --------------------------------------------------------------------------- resolution helpers
def _resolve_people(spans: list[Span], kind: str, years: set[int] | None, g: Gazetteer):
    """-> list of ('ok', id) | ('ambiguous', [ids]) in order of appearance, duplicates removed."""
    out, seen = [], set()
    active = g.driver_active if kind == "driver" else g.constructor_active
    for s in spans:
        if s.kind != kind:
            continue
        ids = sorted(s.ids)
        if len(ids) > 1 and years:
            # a season after the data (2025+ prediction): whoever raced in the latest season of the data
            yrs = {min(y, DATA_YEARS[1]) for y in years}
            narrowed = [i for i in ids if active(i, yrs)]
            ids = narrowed or ids
        if len(ids) > 1 and kind == "driver":
            # dominance rule: drop a namesake with under 10% of the leading candidate's starts
            # ("Hamilton" -> Lewis, not Duncan's 5 starts); Michael/Ralf/Mick Schumacher stay ambiguous
            top = max(g.drivers[i]["starts"] for i in ids)
            ids = [i for i in ids if g.drivers[i]["starts"] >= 0.1 * top]
        key = tuple(ids)
        if key in seen:
            continue
        seen.add(key)
        out.append(("ok", ids[0]) if len(ids) == 1 else ("ambiguous", ids))
    return out


def resolve_race(g: Gazetteer, year: int | None, gp: str | None, circuit: int | None) -> list[int]:
    if year is None:
        return []
    if gp:
        ids = g.races_by_key_year.get((gp, year), [])
        if ids:
            return list(ids)
        # renamed events: "2021 Brazilian GP" is the "São Paulo GP" at the same circuit
        ids = [r for c in g.circuits_by_key.get(gp, ()) for r in g.races_by_circuit_year.get((c, year), [])]
        if ids:
            return sorted(set(ids))
    if circuit is not None:
        return list(g.races_by_circuit_year.get((circuit, year), []))
    return []


def resolve_choice(message: str, candidates: list[dict]) -> dict | None:
    """Answer to a clarifying question: "Michael", "Mick Schumacher", "the second one", "2"."""
    low = norm(message)
    ordinals = {"first": 0, "1": 0, "second": 1, "2": 1, "third": 2, "3": 2, "fourth": 3, "4": 3}
    for word, idx in ordinals.items():
        if re.search(rf"\b{word}\b", low) and idx < len(candidates) and len(low.split()) <= 4:
            return candidates[idx]
    hits = [c for c in candidates if any(w in norm(c["name"]).split() for w in low.split()
                                         if len(w) > 2 and w not in COMMON_WORDS - {"max", "charles"})]
    full = [c for c in candidates if norm(c["name"]) in low]
    if len(full) == 1:
        return full[0]
    # "Michael" -> the only candidate whose name contains a word the user typed and the others do not
    if len(hits) == 1:
        return hits[0]
    return None


# --------------------------------------------------------------------------- main entry point
def extract(message: str, intent: str, cache: dict | None = None, is_followup: bool = False) -> Entities:
    g = load()
    cache = cache or {}
    c_vals: dict = dict(cache.get("values", {}))
    c_names: dict = dict(cache.get("names", {}))
    spec = INTENTS.get(intent, {"required": [], "optional": []})
    relevant = set(spec["required"]) | set(spec["optional"])
    if intent == "qualifying_grid":
        relevant |= {"race", "driver"}
    if intent in ("race_result", "pit_stops", "qualifying_grid", "podium_prediction"):
        relevant |= {"season", "gp"}

    ents = Entities()
    vals, names = ents.values, ents.names
    spans = scan(message, intent, g)

    # ---------------- time
    t = parse_years(message)
    if t:
        vals.update(t)
    years = _years_set(t)
    if not t and (is_followup or PRONOUN_RE.search(message)):
        years = _years_set({k: c_vals[k] for k in TIME_SLOTS if k in c_vals})

    # ---------------- people / teams
    drivers = _resolve_people(spans, "driver", years, g)
    ctors = _resolve_people(spans, "constructor", years, g) if intent in CTOR_INTENTS else []
    d_slots = ["driver", "driver_b"] if intent == "head_to_head" else ["driver"]
    if intent == "head_to_head" and len(drivers) == 1 and (is_followup or "driver" in c_vals) \
            and "driver" in c_vals and not PRONOUN_RE.search(message):
        d_slots = ["driver_b"] if is_followup else ["driver"]
    # "Compare him with X": the pronoun is the cached driver; after a head-to-head (two cached drivers) ask
    # which one is meant; with no cached driver the slots fill as before (and the second driver is asked)
    pronoun_h2h = False
    if intent == "head_to_head" and len(drivers) == 1 and drivers[0][0] == "ok" \
            and COMPARE_PRONOUN_RE.search(message) and "driver" in c_vals:
        named = drivers[0][1]
        if "driver_b" in c_vals and named not in (c_vals["driver"], c_vals["driver_b"]):
            ents.ambiguous["driver"] = [{"id": c_vals[k], "name": g.driver_name(c_vals[k]), "pronoun": True}
                                        for k in ("driver", "driver_b")]
            vals["driver_b"], drivers, pronoun_h2h = named, [], True
        elif "driver_b" not in c_vals and named != c_vals["driver"]:
            vals["driver"], vals["driver_b"], drivers, pronoun_h2h = c_vals["driver"], named, [], True
            ents.from_cache.append("driver")
    for slot, (status, val) in zip(d_slots, drivers):
        if status == "ok":
            vals[slot] = val
        else:
            ents.ambiguous[slot] = [{"id": i, "name": g.driver_name(i)} for i in val]
    if ctors:
        status, val = ctors[0]
        if status == "ok":
            vals["constructor"] = val
        else:
            ents.ambiguous["constructor"] = [{"id": i, "name": g.constructor_name(i)} for i in val]

    # ---------------- places
    circ = [s for s in spans if s.kind == "circuit"]
    gps = [s for s in spans if s.kind == "gp"]
    gp = next((next(iter(s.ids)) for s in gps if s.explicit), None)
    if gp is None and gps and ("season" in vals or "season" in c_vals):
        gp = next(iter(gps[0].ids))
    if gp:
        vals["gp"] = gp
    if circ:
        ids = sorted(circ[0].ids)
        if len(ids) == 1:
            vals["circuit"] = ids[0]
        elif "circuit" in relevant and "gp" not in vals:
            ents.ambiguous["circuit"] = [{"id": i, "name": g.circuit_name(i)} for i in ids]

    # ---------------- metric (kept in the cache so "And in 2020?" asks the same thing)
    metric = detect_metric(message, intent)
    if metric is None and is_followup and c_vals.get("_intent") == intent:
        metric = c_vals.get("metric")
    if intent in DEFAULT_METRIC:
        default = DEFAULT_METRIC[intent]
        # a race question naming a driver but no metric word ("Did Leclerc finish the 2019 Monaco GP?",
        # "How did Alonso do at…") asks about that driver's result, not the winner
        if intent == "race_result" and ("driver" in vals or "driver" in ents.ambiguous):
            default = "driver_finish"
        vals["metric"] = metric or default

    # ---------------- reuse the session cache
    named_now = set(vals) | set(ents.ambiguous)
    has_time_now = any(k in vals for k in TIME_SLOTS)

    last_turn = set(cache.get("last", c_vals.keys()))

    def reuse(slot):
        if slot in c_vals and slot not in named_now:
            vals[slot] = c_vals[slot]
            ents.from_cache.append(slot)

    pronoun = bool(PRONOUN_RE.search(message))
    # a NEW question that names its own driver or team is about that entity: it must not borrow a driver or
    # team from the previous turn ("how many points did redbull score in 2021" after a Verstappen question
    # must not become Verstappen's points). Follow-ups and pronouns ("he") still reuse the cache.
    names_own = any(s.kind in ("driver", "constructor") for s in scan(message, "constructor_performance", g))
    for slot in sorted(relevant):
        if slot in TIME_SLOTS and has_time_now:
            continue
        if slot == "metric":
            continue
        if is_followup and (slot in spec["required"] or slot in last_turn or slot == "gp"):
            reuse(slot)
        elif pronoun and slot == "driver":
            reuse(slot)
        elif slot in spec["required"] and not (names_own and slot in ("driver", "driver_b", "constructor")):
            reuse(slot)
    if pronoun_h2h and not has_time_now:              # "him" refers to the last turn: keep its season too
        for s in TIME_SLOTS:
            reuse(s)
    if intent == "qualifying_grid" and not is_followup and not ({"race", "driver"} & set(vals)) \
            and not ents.ambiguous:
        reuse("race") if "race" in c_vals else reuse("driver")
    # a cached race must belong to the Grand Prix / circuit of this message (or the pending question): if not,
    # drop it and resolve the race again from GP/circuit + season (or ask for the season)
    stale_race = False
    if "race" in ents.from_cache and vals.get("race") in g.races:
        r = g.races[vals["race"]]
        gp_now, circ_now = vals.get("gp"), vals.get("circuit")
        if (gp_now and r["key"] != gp_now and r["circuitId"] not in g.circuits_by_key.get(gp_now, ())) \
                or (circ_now is not None and r["circuitId"] != circ_now):
            vals.pop("race")
            ents.from_cache.remove("race")
            stale_race = True
    if intent == "season_history" and "season" not in vals and "year_from" not in vals \
            and not has_time_now:
        for s in TIME_SLOTS:
            reuse(s)
    if intent == "circuit_facts" and "circuit" not in vals and "gp" in vals:
        cs = sorted(g.circuits_by_key.get(vals["gp"], ()))
        if len(cs) == 1:
            vals["circuit"] = cs[0]

    # ---------------- race resolution (GP name or circuit + year)
    needs_race = intent in ("race_result", "pit_stops", "qualifying_grid", "podium_prediction")
    if needs_race:
        new_place = "gp" in named_now or "circuit" in named_now
        season = vals.get("season")
        if new_place or stale_race or (has_time_now and ("gp" in vals or "race" in vals or "circuit" in vals)):
            if "race" in vals and "race" in ents.from_cache and "gp" not in vals:
                vals["gp"] = g.races[vals["race"]]["key"]
            gp_key = vals.get("gp")
            circuit = vals.get("circuit") if (not gp_key or "circuit" in named_now) else None
            ids = resolve_race(g, season, gp_key, circuit)
            vals.pop("race", None)
            if "race" in ents.from_cache:
                ents.from_cache.remove("race")
            if len(ids) == 1:
                vals["race"] = ids[0]
            elif len(ids) > 1:
                ents.ambiguous["race"] = [{"id": i, "name": g.race_name(i)} for i in ids]
        if intent == "qualifying_grid" and "race" in vals and "circuit" in vals and "circuit" not in relevant:
            vals.pop("circuit", None)

    # ---------------- season_history: team changes need two seasons
    if intent == "season_history" and vals.get("metric") == "team_changes" and "season" in vals \
            and "year_from" not in vals:
        y = vals.pop("season")
        vals["year_from"], vals["year_to"] = y - 1, y

    # ---------------- drop slots this intent does not use, keep helper slots
    for k in list(vals):
        if k not in relevant and k not in ("metric", "gp") and not (needs_race and k == "circuit"):
            vals.pop(k)
    if intent == "podium_prediction":
        feats = parse_prediction_features(message)
        if feats:
            vals["features"] = feats

    # ---------------- missing required slots
    req = list(spec["required"])
    if intent == "season_history" and ("year_from" in vals):
        req = []
    if intent == "qualifying_grid" and not ({"race", "driver"} & set(vals)) and not ents.ambiguous:
        ents.missing.append("race")
    for slot in req:
        if slot not in vals and slot not in ents.ambiguous:
            ents.missing.append(slot)

    # ---------------- display names
    for slot, v in vals.items():
        if slot in ("driver", "driver_b"):
            names[slot] = g.driver_name(v)
        elif slot == "constructor":
            names[slot] = g.constructor_name(v)
        elif slot == "circuit":
            names[slot] = g.circuit_name(v)
        elif slot == "race":
            names[slot] = g.race_name(v)
        elif slot in TIME_SLOTS or slot == "metric":
            names[slot] = str(v)
        elif slot == "gp":
            names[slot] = f"{v.title()} Grand Prix"
    # ---------------- spelling corrections actually used (shown to the user and in the trace)
    used_ids = {vals.get(k) for k in ("driver", "driver_b", "constructor", "circuit")} | {vals.get("gp")}
    for s in spans:
        if s.typed and (set(s.ids) & used_ids or s.kind in {k for k in ents.ambiguous}):
            i = next(iter(s.ids & used_ids), next(iter(s.ids)))
            ents.corrections[s.typed] = {"driver": g.driver_name, "constructor": g.constructor_name,
                                         "circuit": lambda c: g.circuits[c]["name"],
                                         "gp": lambda k: f"{k.title()} Grand Prix"}[s.kind](i) \
                if len(s.ids) == 1 or s.ids & used_ids else s.fixed.title()   # ambiguous: "Schumacher"
    return ents


def merge_into_cache(cache: dict, ents: Entities, intent: str) -> dict:
    """Store the newly resolved slots; slots the message did not name stay as they were.
    A new time slot replaces the whole time group (season vs range); likewise a new Grand Prix / circuit /
    race replaces the place group (no Monaco circuit next to the British GP). A new single driver outside a
    head-to-head drops the old second driver."""
    vals = dict(cache.get("values", {}))
    names = dict(cache.get("names", {}))
    for group in (TIME_SLOTS, PLACE_SLOTS):
        if any(k in ents.values for k in group):
            for k in group:
                if k not in ents.values:
                    vals.pop(k, None)
                    names.pop(k, None)
    if "driver" in ents.values and "driver_b" not in ents.values and intent != "head_to_head":
        vals.pop("driver_b", None)
        names.pop("driver_b", None)
    for k, v in ents.values.items():
        if k == "features":
            continue
        vals[k] = v
        if k in ents.names:
            names[k] = ents.names[k]
    if "metric" not in ents.values:
        vals.pop("metric", None)
        names.pop("metric", None)
    vals["_intent"] = intent
    return {"values": vals, "names": names, "last": [k for k in ents.values if k != "features"]}
