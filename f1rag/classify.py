
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from contracts import IntentResult
from intents import INTENTS

from .config import DATA_YEARS
from .entities import YEAR_RE, _years_set, parse_years, scan
from .gazetteer import load
from .intent_bank import BANK

# --------------------------------------------------------------------------- lexical cues
F1_CUE = re.compile(r"\b(f1|formula ?1|formula one|grand prix|gp|races?|racing|drivers?|teams?|constructors?|"
                    r"pole|podiums?|qualif\w*|pit|circuit|track|season|champion\w*|points?|grid|wins?|won|"
                    r"retire\w*|dnf|q3|teammates?|stops?|laps?)\b", re.I)
FOLLOWUP_OPENER = re.compile(r"^\s*(and|what about|how about|same for|now|ok(ay)?,? (and|what about)|also)\b", re.I)

OOS_PATTERNS = [
    r"capital of", r"weather|forecast for (rain|sun)|\brain\b|temperature", r"salary|earn|paid|net worth|income|money",
    r"girlfriend|wife|married|dating|children", r"how old|\bage\b|birthday|born\b|height|how tall",
    r"recipe|movie|film|song|poem|joke|story", r"football|soccer|nba|tennis|cricket|world cup|olympic",
    r"stock|bitcoin|crypto|president|prime minister|election",
    r"\btyres?\b|\btires?\b|compound", r"lap records?|(?<!fastest )\blap times\b|lap.by.lap|lap chart|sector times?",r"top speed|horsepower|engine power|how fast (is|are|can|do|does)|\bspeed of\b|\bkm/?h\b|\bmph\b",
    r"(best|greatest|worst|favou?rite) .*(of all time|ever|driver|team)|goat\b", r"overrated|underrated|opinion|do you think .*(better|best)",
    r"\bsprint", r"\b20(2[5-9]|3\d)\b", r"standings table|current standings", r"sponsor|ticket|merch",
    r"who will win the (championship|title)", r"translate|code|python|homework",
]
OOS_RE = re.compile("|".join(f"(?:{p})" for p in OOS_PATTERNS), re.I)

PREDICT_RE = re.compile(r"\bpredict\w*|forecast\b|\bchances?\b|probabilit\w*|\blikel(y|ihood)\b|\bodds\b|"
                        r"\b(going to|gonna|expected to)\b[^?]*\b(podium|top ?3|top three)|"
                        r"\b(will|would|can|could)\b[^?]*\b(podium|top ?3|top three|finish (in )?the top)|"
                        r"\b(what if|suppose|imagine)\b[^?]*\b(start\w*|qualif\w*|pole|grid|p\d{1,2})\b", re.I)

COMPARE_RE = re.compile(r"\bcompar\w*|\bvs\.?\b|\bversus\b|season by season|year by year|improv\w*|progress\w*|"
                        r"\bdiffer\w*|\bchange[ds]?\b")

# intent -> list of (pattern, weight)
RULES: dict[str, list[tuple[str, float]]] = {
    "driver_stats": [
        (r"\bcareer\b", 2), (r"average (finish\w*|position|result)|avg finish", 2.5),
        (r"how many (podiums?|wins|victories|points|races|starts|grands? prix)\b", 1.5),
        (r"\b(podiums?|wins|victories|points|starts)\b.*\b(did|does|has|have|get|got|score|take)\b", 1),
        (r"\btop.(three|3) finishes\b|finished in the top", 1.5), (r"how (well|good) did", 1),
        (r"\bon average\b|usually finish|typical finish", 2), (r"\b(count|tally|total|number of)\b", 0.5),
        (r"fastest laps\b|quickest laps\b|(times|races) .*fastest lap", 3),     # a count over races
    ],
    "head_to_head": [
        (r"\bvs\.?\b|\bversus\b|head.?to.?head|\bh2h\b", 3), (r"\bcompare\w*\b|\bcomparison\b", 2),
        (r"teammates?|team-?mates?", 2), (r"out-?qualif\w*", 3), (r"ahead (of|more)|more often|beat\b|came out on top", 2),
    ],
    "constructor_performance": [
        (r"reliab\w*|\bdnfs?\b|finish rate|classified", 2), (r"(drove|raced|drivers?) for\b|line-?up", 2.5),
        (r"\bhow (did|well did) .* (perform|do)\b", 0.5),
    ],
    "race_result": [
        (r"chequered flag|checkered flag|crossed the line first|took the flag", 2),
        (r"final classification|classified (in|at) the|final position (in|at)", 2.5),
        (r"who won\b|winner of|won the\b(?! most)|(took|take) the (win|victory)|victory (at|in) the", 2),
        (r"on the podium|podium (at|in|of|for)|top (three|3) (at|in|finishers)", 2),
        (r"where did .* finish|finish(ed)? (at|in) the\b|result of the|end(ed)? up|finishing position", 2.5),
        (r"retire\w*|did not finish|didn.t finish|fail\w* to finish|\bdnfs?\b|crash\w*|non.?finishers", 1.5),
        (r"fastest lap\b|quickest lap\b|best lap\b|fastest lap time\b", 3),      # one race (data from 2004)
        (r"how did .+ (do|get on|go|fare|perform) (at|in) the .*(grand prix|\bgp\b)", 2.5),  # one driver, one race
    ],
    "circuit_facts": [
        (r"where is|located|which (country|city)|what country", 3), (r"\b(circuit|track)\b", 1.5),
        (r"(first|last|most recent) (race|grand prix|gp|time)\b", 2.5), (r"held (at|in)|raced at|\bhost\w*|\bstaged?\b|\bvisit\w*", 2),
        (r"(won|wins) the most|most (wins|successful|victories)|best (winning )?record", 1.5),
    ],
    "qualifying_grid": [
        (r"\bpoles?\b|pole position", 3), (r"\bq3\b|\bq2\b|\bq1\b", 3), (r"qualif\w*", 2),
        (r"(places|positions) (gained|from the grid|made up)|(gained|made up) the most|from the grid|grid (vs|to)", 3),
    ],
    "pit_stops": [(r"\bpit\b|pit.?stops?|pitted|\bstops?\b|pit crew|in the pits", 4)],
    "season_history": [
        (r"(chang|switch|moved)\w* teams?|new teams?", 3.5),
        (r"how many (different )?(drivers|races|rounds|grands prix)\b", 2),
        (r"(most|top) (grand prix )?points|points leader|scored the most|top scorer|led the (points|championship)"
         r"|(biggest|highest|largest) (grand prix )?points( total)?", 2.5),
        (r"most (podiums|wins|victories|top.?(three|3) finishes)|won the most (races|grands prix)", 2),
        (r"\bseason\b", 0.5),
    ],
}


@dataclass
class Cues:
    drivers: int
    constructors: int
    circuits: int
    gp_explicit: bool
    years: int

    @property
    def any_entity(self) -> bool:
        return bool(self.drivers or self.constructors or self.circuits or self.gp_explicit)


def _driver_spans(message: str, g) -> list:
    """Driver-first reading of the message. A word that is both a surname and a team ("Hill", "Brabham")
    counts as a driver here, but only if one of its drivers raced in the years asked about ("McLaren in 2021"
    is the team, not Bruce McLaren, who raced 1958-70)."""
    yrs = _years_set(parse_years(message))
    yrs = {min(y, DATA_YEARS[1]) for y in yrs} if yrs else None
    return [s for s in scan(message, "driver_stats", g) if s.kind == "driver"
            and any(g.driver_active(i, yrs) for i in s.ids)]


def cues(message: str) -> Cues:
    g = load()
    spans = scan(message, "constructor_performance", g)        # team-first reading (teams win overlaps)
    # a surname-and-team word counts as both, so no entity cue decides it on its own: the wording does
    drivers = _driver_spans(message, g)
    return Cues(drivers=len(drivers),
                constructors=sum(s.kind == "constructor" for s in spans),
                circuits=sum(s.kind == "circuit" for s in spans),
                gp_explicit=any(s.kind == "gp" and s.explicit for s in spans),
                years=len(YEAR_RE.findall(message)))


def mask(message: str) -> str:
    """Replace names by placeholders so the embedding sees the question shape, not the names."""
    from .entities import _tokens
    orig, _ = _tokens(message)
    g = load()
    spans = scan(message, "constructor_performance", g)
    as_driver = {(s.start, s.end) for s in _driver_spans(message, g)}
    ph = {"driver": "DRIVER", "constructor": "TEAM", "circuit": "CIRCUIT", "gp": "GP"}
    out, i = [], 0
    for s in spans:
        if s.start < i:            # GP and circuit spans can cover the same words: one placeholder
            continue
        out += orig[i:s.start]
        # surname-and-team word ("Hill") with an active driver: mask as DRIVER; the wording then decides
        out.append("DRIVER" if s.kind == "constructor" and (s.start, s.end) in as_driver else ph[s.kind])
        i = s.end
    out += orig[i:]
    text = " ".join(out)
    text = YEAR_RE.sub("YEAR", text)
    return re.sub(r"\bGP GP\b", "GP", text)


def followup_intent(message: str, last_intent: str) -> str:
    """A follow-up keeps the cached intent, except when it names the other kind of entity: "What about
    Ferrari?" after a driver question becomes a team question (and "What about Hamilton?" after a team
    question a driver question). The other cached slots (season, range) still carry over.
    A word that is both ("McLaren", "Hill") counts as whichever raced more seasons: McLaren the team,
    Graham/Damon Hill the drivers."""
    if last_intent not in ("driver_stats", "constructor_performance"):
        return last_intent
    g = load()
    teams = [s for s in scan(message, "constructor_performance", g) if s.kind == "constructor"]
    drivers = _driver_spans(message, g)
    n_team, n_driver = 0, 0
    for t in teams:
        both = [d for d in drivers if d.start < t.end and t.start < d.end]
        if both:
            team_seasons = max(len(g.constructors[i]["years"]) for i in t.ids)
            driver_seasons = max(len(g.drivers[i]["years"]) for d in both for i in d.ids)
            n_team += team_seasons > driver_seasons
            n_driver += team_seasons <= driver_seasons
        else:
            n_team += 1
    n_driver += sum(not any(t.start < d.end and d.start < t.end for t in teams) for d in drivers)
    if last_intent == "driver_stats" and n_team and not n_driver:
        return "constructor_performance"
    if last_intent == "constructor_performance" and n_driver and not n_team:
        return "driver_stats"
    return last_intent


PERSON_PRONOUN = re.compile(r"\b(he|she|him|his|her|they|them|their)\b", re.I)
# pronouns that can only mean a driver ("they/them/their" can mean a team, so they are not here)
DRIVER_PRONOUN = re.compile(r"\b(he|him|his|she|her)\b", re.I)
# intents about a driver: "driver" is a required slot, plus qualifying_grid (driver OR race, checked in code)
DRIVER_INTENTS = frozenset([k for k, v in INTENTS.items() if "driver" in v["required"]] + ["qualifying_grid"])
COMPARE_PRONOUN = re.compile(r"\b(he|his|him|she|her)\b", re.I)
CONFIDENT = 3.0          # rule score at which the rules are sure (HybridClassifier.CONFIDENT)


def confident_other(message: str, last_intent: str | None, s: dict[str, float] | None = None) -> str | None:
    """The intent the rules are confident about (top score >= CONFIDENT) if it differs from last_intent, else
    None. Used so a short new question ("Tell me about Spa") is not taken as a follow-up, and (pipeline) so a
    new question drops a pending clarification."""
    s = s if s is not None else RuleClassifier().scores(message)
    best = max(s, key=s.get)
    return best if s[best] >= CONFIDENT and best != last_intent else None


def looks_like_followup(message: str, c: Cues, last_intent: str | None = None,
                        s: dict[str, float] | None = None) -> bool:
    words = re.findall(r"\w+", message)
    # a message of <= 4 words is a new question when the rules are confident about another intent
    if len(words) <= 4 and last_intent and confident_other(message, last_intent, s):
        return False
    if FOLLOWUP_OPENER.search(message):
        return True
    # a short message counts as a follow-up only if it carries something to reuse the cache with
    return len(words) <= 4 and bool(c.any_entity or c.years or
                                    re.search(r"\b(he|she|they|him|her|his|it|that|same|them)\b", message, re.I))


# --------------------------------------------------------------------------- rule-based
class RuleClassifier:
    method = "rules"
    MIN_SCORE = 2.0

    def scores(self, message: str, c: Cues | None = None) -> dict[str, float]:
        c = c or cues(message)
        low = message.lower()
        s = {k: 0.0 for k in INTENTS}
        for intent, pats in RULES.items():
            for pat, w in pats:
                if re.search(pat, low):
                    s[intent] += w
        # entity cues
        if c.drivers >= 2:
            s["head_to_head"] += 2.5
        if c.drivers == 1 and not c.constructors:
            s["driver_stats"] += 1.0
        if c.constructors and not c.drivers:
            s["constructor_performance"] += 2.0
            s["season_history"] -= 1.0
            s["driver_stats"] -= 1.5            # "how many points did redbull score": a team, not a driver
        if c.constructors and c.drivers >= 2:
            s["head_to_head"] += 0.5
        if c.gp_explicit:
            for k in ("race_result", "qualifying_grid", "pit_stops"):
                s[k] += 1.0
            s["driver_stats"] -= 1.0
            s["circuit_facts"] -= 1.5
            s["season_history"] -= 1.5
        if c.circuits and not c.years and not c.gp_explicit:
            s["circuit_facts"] += 1.0
        # "Tell me about Spa": an open question about a circuit alone is about the circuit
        if c.circuits and not c.drivers and not c.constructors and not c.gp_explicit and \
                re.search(r"\btell me about\b|\bwhat do you know about\b", low):
            s["circuit_facts"] += 2.0
        # "Compare him with Raikkonen": one named driver + a pronoun for the other = a head-to-head
        if c.drivers == 1 and COMPARE_PRONOUN.search(low) and re.search(r"\bcompar\w*|\bvs\.?\b|\bversus\b", low):
            s["head_to_head"] += 1.0
        if c.circuits:
            s["season_history"] -= 1.5          # season-level questions do not name a circuit
        if c.circuits and c.drivers and not c.gp_explicit:
            s["circuit_facts"] -= 1.5           # "Hamilton's average finish at Monaco" is about the driver
        if not c.drivers and not c.constructors and c.years and not c.gp_explicit and not c.circuits:
            s["season_history"] += 1.5
        if c.drivers and re.search(r"\b(podiums?|wins|points)\b", low) and not c.gp_explicit:
            s["season_history"] -= 1.5
        if re.search(r"out-?qualif", low) and c.drivers >= 2:
            s["qualifying_grid"] -= 3
        # one driver + a comparison word + two or more years: the same driver's seasons, not a head-to-head
        if c.drivers == 1 and c.years >= 2 and COMPARE_RE.search(low):
            s["driver_stats"] += 3
            s["head_to_head"] -= 2
        if PREDICT_RE.search(message):
            s["podium_prediction"] += 6
        if OOS_RE.search(message):
            s["out_of_scope"] += 5
        return s

    def classify(self, message: str, last_intent: str | None = None) -> IntentResult:
        c = cues(message)
        s = self.scores(message, c)
        best = max(s, key=s.get)
        top = s[best]
        if top < self.MIN_SCORE:
            if last_intent and looks_like_followup(message, c, last_intent, s):
                return IntentResult(intent=followup_intent(message, last_intent), score=1.0, method="cached",
                                    is_followup=True)
            if not F1_CUE.search(message) and not c.any_entity:
                return IntentResult(intent="out_of_scope", score=1.0, method=self.method)
            return IntentResult(intent=None, score=top, method=self.method, needs_rephrase=True)
        if FOLLOWUP_OPENER.search(message) and last_intent and best not in ("out_of_scope", "podium_prediction") \
                and top < 3:
            return IntentResult(intent=followup_intent(message, last_intent), score=top, method="cached",
                                is_followup=True)
        return IntentResult(intent=best, score=round(top, 2), method=self.method)


# --------------------------------------------------------------------------- embedding similarity
@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


class EmbeddingClassifier:
    method = "embedding"
    MIN_SCORE = 0.55     # best cosine must reach this ...
    MARGIN = 0.04        # ... and beat the second-best intent by this much
    # chosen by leave-one-out on the example bank (eval/tune_embedding.py), not on the test set

    def __init__(self, use_mask: bool = True):
        self.use_mask = use_mask
        self._labels: list[str] = []
        self._matrix = None

    def _index(self):
        if self._matrix is None:
            texts = []
            for intent, examples in BANK.items():
                for ex in examples:
                    texts.append(ex if self.use_mask else ex.replace("DRIVER", "Hamilton"))
                    self._labels.append(intent)
            self._matrix = _embedder().encode(texts, normalize_embeddings=True)
        return self._labels, self._matrix

    def scores(self, message: str) -> dict[str, float]:
        labels, M = self._index()
        q = _embedder().encode([mask(message) if self.use_mask else message], normalize_embeddings=True)[0]
        sims = M @ q
        out: dict[str, float] = {}
        for lab, sim in zip(labels, sims):
            out[lab] = max(out.get(lab, -1.0), float(sim))
        return out

    def classify(self, message: str, last_intent: str | None = None) -> IntentResult:
        c = cues(message)
        rules = RuleClassifier().scores(message, c)
        has_intent_words = max(v for k, v in rules.items() if k != "out_of_scope") >= RuleClassifier.MIN_SCORE
        if last_intent and looks_like_followup(message, c, last_intent, rules) and not has_intent_words \
                and not OOS_RE.search(message):
            return IntentResult(intent=followup_intent(message, last_intent), score=1.0, method="cached",
                                is_followup=True)
        s = self.scores(message)
        ranked = sorted(s.items(), key=lambda kv: kv[1], reverse=True)
        (best, top), (_, second) = ranked[0], ranked[1]
        lexical_oos = bool(OOS_RE.search(message)) or (not F1_CUE.search(message) and not c.any_entity)
        if best == "out_of_scope":
            # never out of scope by similarity alone
            if lexical_oos:
                return IntentResult(intent="out_of_scope", score=round(top, 3), method=self.method)
            return IntentResult(intent=None, score=round(top, 3), method=self.method, needs_rephrase=True)
        if top < self.MIN_SCORE or top - second < self.MARGIN:
            if lexical_oos and top < self.MIN_SCORE:
                return IntentResult(intent="out_of_scope", score=round(top, 3), method=self.method)
            return IntentResult(intent=None, score=round(top, 3), method=self.method, needs_rephrase=True)
        return IntentResult(intent=best, score=round(top, 3), method=self.method)


# --------------------------------------------------------------------------- hybrid
class HybridClassifier:
    """Rules when they are confident (clear winner); embeddings for paraphrases the rules miss."""
    method = "hybrid"
    CONFIDENT = CONFIDENT

    def __init__(self):
        self.rules = RuleClassifier()
        self.emb = EmbeddingClassifier()

    def classify(self, message: str, last_intent: str | None = None) -> IntentResult:
        r = self.rules.classify(message, last_intent)
        if r.method == "cached" or r.intent in ("out_of_scope", "podium_prediction"):
            return r
        s = self.rules.scores(message)
        ranked = sorted(s.values(), reverse=True)
        if r.intent and ranked[0] >= self.CONFIDENT and ranked[0] - ranked[1] >= 1.0:
            return r
        # "How many points did he score in 2012?": a pronoun points back at the previous turn, and the rules
        # agree with that turn's intent, so the embedding model must not move it to another intent
        if r.intent and r.intent == last_intent and PERSON_PRONOUN.search(message):
            return IntentResult(intent=r.intent, score=r.score, method="cached", is_followup=True)
        # the same question after a race or team turn: "he/him/his/she/her" can only mean a driver, so when the
        # rules pick a driver intent the embedding model must not move it to the team intent
        if r.intent in DRIVER_INTENTS and DRIVER_PRONOUN.search(message):
            return r
        e = self.emb.classify(message, last_intent)
        if e.intent is None:
            # the embedding is unsure: use the rules only if their answer has no rival (one clue, lead >= 1.0);
            # a near-tie in the rules too means nobody is sure -> ask the user to rephrase
            if r.intent is not None and ranked[0] - ranked[1] >= 1.0:
                return r
            return IntentResult(intent=None, score=e.score, method="hybrid:embedding", needs_rephrase=True)
        e.method = "hybrid:" + e.method
        return e


_CLASSIFIERS = {"rules": RuleClassifier, "embedding": EmbeddingClassifier, "hybrid": HybridClassifier}
_instances: dict[str, object] = {}


def get_classifier(method: str):
    if method not in _instances:
        _instances[method] = _CLASSIFIERS[method]()
    return _instances[method]


def classify(message: str, last_intent: str | None = None, method: str | None = None) -> IntentResult:
    from .config import intent_method
    return get_classifier(method or intent_method()).classify(message, last_intent)
