"""
Member 1 - intent classification (Section 1.a).

Two approaches on the same label set (the 10 keys of intents.INTENTS):
  * RuleClassifier       - weighted keyword / paraphrase patterns + entity cues (names found by the gazetteer)
  * EmbeddingClassifier  - all-MiniLM-L6-v2; nearest intent by cosine similarity to the example bank,
                           with a minimum score and a margin -> otherwise "please rephrase"
plus a HybridClassifier (rules when they are confident, embeddings otherwise) - see eval/eval_intents.py
for the comparison that decides which one is deployed (config INTENT_METHOD).

Shared behaviour:
  * follow-ups: a message that names no intent of its own ("And in 2020?", "What about Norris?")
    keeps the cached intent (method="cached", is_followup=True)
  * out of scope is never decided by similarity alone: the embedding classifier only returns
    out_of_scope when a lexical check agrees (an out-of-scope pattern matched, or the message has
    no Formula 1 cue at all); otherwise it asks the user to rephrase.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from contracts import IntentResult
from intents import INTENTS

from .entities import YEAR_RE, scan
from .gazetteer import load
from .intent_bank import BANK

# --------------------------------------------------------------------------- lexical cues
F1_CUE = re.compile(r"\b(f1|formula ?1|formula one|grand prix|gp|races?|racing|drivers?|teams?|constructors?|"
                    r"pole|podiums?|qualif\w*|pit|circuit|track|season|champion\w*|points?|grid|wins?|won|"
                    r"retire\w*|dnf|q3|teammates?|stops?)\b", re.I)
FOLLOWUP_OPENER = re.compile(r"^\s*(and|what about|how about|same for|now|ok(ay)?,? (and|what about)|also)\b", re.I)

OOS_PATTERNS = [
    r"capital of", r"weather|forecast for (rain|sun)|\brain\b|temperature", r"salary|earn|paid|net worth|income|money",
    r"girlfriend|wife|married|dating|children", r"how old|\bage\b|birthday|born\b|height|how tall",
    r"recipe|movie|film|song|poem|joke|story", r"football|soccer|nba|tennis|cricket|world cup|olympic",
    r"stock|bitcoin|crypto|president|prime minister|election",
    r"\btyres?\b|\btires?\b|compound", r"fastest lap|lap times?|lap record", r"top speed|horsepower|engine power",
    r"(best|greatest|worst|favou?rite) .*(of all time|ever|driver|team)|goat\b", r"overrated|underrated|opinion|do you think .*(better|best)",
    r"\bsprint", r"\b20(2[5-9]|3\d)\b", r"standings table|current standings", r"sponsor|ticket|merch",
    r"who will win the (championship|title)", r"translate|code|python|homework",
]
OOS_RE = re.compile("|".join(f"(?:{p})" for p in OOS_PATTERNS), re.I)

PREDICT_RE = re.compile(r"\bpredict\w*|forecast\b|\bchances?\b|probabilit\w*|\blikel(y|ihood)\b|\bodds\b|"
                        r"\b(going to|gonna|expected to)\b[^?]*\b(podium|top ?3|top three)|"
                        r"\b(will|would|can|could)\b[^?]*\b(podium|top ?3|top three|finish (in )?the top)|"
                        r"\b(what if|suppose|imagine)\b[^?]*\b(start\w*|qualif\w*|pole|grid|p\d{1,2})\b", re.I)

# intent -> list of (pattern, weight)
RULES: dict[str, list[tuple[str, float]]] = {
    "driver_stats": [
        (r"\bcareer\b", 2), (r"average (finish\w*|position|result)|avg finish", 2.5),
        (r"how many (podiums?|wins|victories|points|races|starts|grands? prix)\b", 1.5),
        (r"\b(podiums?|wins|victories|points|starts)\b.*\b(did|does|has|have|get|got|score|take)\b", 1),
        (r"\btop.(three|3) finishes\b|finished in the top", 1.5), (r"how (well|good) did", 1),
        (r"\bon average\b|usually finish|typical finish", 2), (r"\b(count|tally|total|number of)\b", 0.5),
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
        (r"who won\b|winner of|won the\b|(took|take) the (win|victory)|victory (at|in) the", 2),
        (r"on the podium|podium (at|in|of|for)|top (three|3) (at|in|finishers)", 2),
        (r"where did .* finish|finish(ed)? (at|in) the\b|result of the|end(ed)? up|finishing position", 2.5),
        (r"retire\w*|did not finish|didn.t finish|fail\w* to finish|\bdnfs?\b|crash\w*|non.?finishers", 1.5),
    ],
    "circuit_facts": [
        (r"where is|located|which (country|city)|what country", 3), (r"\b(circuit|track)\b", 1.5),
        (r"(first|last|most recent) (race|grand prix|gp|time)\b", 2.5), (r"held (at|in)|raced at|\bhost\w*|\bstaged?\b|\bvisit\w*", 2),
        (r"(won|wins) the most|most (wins|successful|victories)", 1.5),
    ],
    "qualifying_grid": [
        (r"\bpoles?\b|pole position", 3), (r"\bq3\b|\bq2\b|\bq1\b", 3), (r"qualif\w*", 2),
        (r"(places|positions) (gained|from the grid|made up)|(gained|made up) the most|from the grid|grid (vs|to)", 3),
    ],
    "pit_stops": [(r"\bpit\b|pit.?stops?|pitted|\bstops?\b|pit crew|in the pits", 4)],
    "season_history": [
        (r"(chang|switch|moved)\w* teams?|new teams?", 3.5),
        (r"how many (different )?(drivers|races|rounds|grands prix)\b", 2),
        (r"(most|top) (grand prix )?points|points leader|scored the most|top scorer|led the (points|championship)", 2.5),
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


def cues(message: str) -> Cues:
    spans = scan(message, "constructor_performance", load())
    return Cues(drivers=sum(s.kind == "driver" for s in spans),
                constructors=sum(s.kind == "constructor" for s in spans),
                circuits=sum(s.kind == "circuit" for s in spans),
                gp_explicit=any(s.kind == "gp" and s.explicit for s in spans),
                years=len(YEAR_RE.findall(message)))


def mask(message: str) -> str:
    """Replace names by placeholders so the embedding sees the question shape, not the names."""
    from .entities import _tokens
    orig, _ = _tokens(message)
    spans = scan(message, "constructor_performance", load())
    ph = {"driver": "DRIVER", "constructor": "TEAM", "circuit": "CIRCUIT", "gp": "GP"}
    out, i = [], 0
    for s in spans:
        if s.start < i:            # GP and circuit spans can cover the same words: one placeholder
            continue
        out += orig[i:s.start]
        out.append(ph[s.kind])
        i = s.end
    out += orig[i:]
    text = " ".join(out)
    text = YEAR_RE.sub("YEAR", text)
    return re.sub(r"\bGP GP\b", "GP", text)


PERSON_PRONOUN = re.compile(r"\b(he|she|him|his|her|they|them|their)\b", re.I)


def looks_like_followup(message: str, c: Cues) -> bool:
    words = re.findall(r"\w+", message)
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
        if c.circuits and c.drivers and not c.gp_explicit:
            s["circuit_facts"] -= 1.5           # "Hamilton's average finish at Monaco" is about the driver
        if not c.drivers and not c.constructors and c.years and not c.gp_explicit and not c.circuits:
            s["season_history"] += 1.5
        if c.drivers and re.search(r"\b(podiums?|wins|points)\b", low) and not c.gp_explicit:
            s["season_history"] -= 1.5
        if re.search(r"out-?qualif", low) and c.drivers >= 2:
            s["qualifying_grid"] -= 3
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
            if last_intent and looks_like_followup(message, c):
                return IntentResult(intent=last_intent, score=1.0, method="cached", is_followup=True)
            if not F1_CUE.search(message) and not c.any_entity:
                return IntentResult(intent="out_of_scope", score=1.0, method=self.method)
            return IntentResult(intent=None, score=top, method=self.method, needs_rephrase=True)
        if FOLLOWUP_OPENER.search(message) and last_intent and best not in ("out_of_scope", "podium_prediction") \
                and top < 3:
            return IntentResult(intent=last_intent, score=top, method="cached", is_followup=True)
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
        if last_intent and looks_like_followup(message, c) and not has_intent_words and not OOS_RE.search(message):
            return IntentResult(intent=last_intent, score=1.0, method="cached", is_followup=True)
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
    CONFIDENT = 3.0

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
        e = self.emb.classify(message, last_intent)
        if e.intent is None and r.intent is not None:
            return r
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
