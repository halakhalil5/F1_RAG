"""
contracts.py - the hand-off format between the four parts of Milestone 3.

Rule: each member's function takes and returns ONLY these objects. As long as the fields stay the same,
everyone can work in parallel, and Member 4 can wire the app using the stub functions at the bottom.

Flow of one question:
  message --(M1) classify--> IntentResult --(M1) extract--> Entities
          --(M2) retrieve--> Retrieval --(M3) answer--> Answer   ==> all saved in one Turn (M4 logs it)
  podium_prediction: Entities --(M2) predict--> Prediction --(M3) explain--> Answer
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional


# ---------------------------------------------------------------- Member 1 -> everyone
@dataclass
class IntentResult:
    intent: Optional[str]              # a key of intents.INTENTS, or None if unsure
    score: float = 0.0                 # confidence (similarity or rule match)
    method: str = "rules"              # "rules" | "embedding" | "llm" | "cached"
    needs_rephrase: bool = False       # True -> the app asks the user to rephrase
    is_followup: bool = False          # no new intent named -> cached intent reused


@dataclass
class Entities:
    values: dict[str, Any] = field(default_factory=dict)        # slot -> id/year, e.g. {"driver": 1, "season": 2019}
    names: dict[str, str] = field(default_factory=dict)         # slot -> display name, e.g. {"driver": "Lewis Hamilton"}
    missing: list[str] = field(default_factory=list)            # required slots not found -> ask the user
    ambiguous: dict[str, list[dict]] = field(default_factory=dict)
    # e.g. {"driver": [{"id": 30, "name": "Michael Schumacher"}, {"id": 854, "name": "Mick Schumacher"}]}
    from_cache: list[str] = field(default_factory=list)         # slots reused from the session cache
    corrections: dict[str, str] = field(default_factory=dict)   # misspelt word -> name used, e.g. {"Hamiltn": "Lewis Hamilton"}

    @property
    def needs_clarification(self) -> bool:
        return bool(self.missing or self.ambiguous)


# ---------------------------------------------------------------- Member 2 -> Member 3 / 4
@dataclass
class Retrieval:
    template_id: str                   # e.g. "race_result.podium"
    cypher: str                        # the exact query text that ran
    params: dict[str, Any]             # e.g. {"raceId": 1020}
    columns: list[str]
    rows: list[dict[str, Any]]         # named columns, small (LIMIT or aggregation)
    is_graph: bool = False             # True -> UI draws the subgraph
    nodes: list[dict] = field(default_factory=list)   # [{"id": "d1", "label": "Driver", "name": "Lewis Hamilton"}]
    edges: list[dict] = field(default_factory=list)   # [{"source": "r9", "target": "d1", "type": "BY_DRIVER"}]
    error: Optional[str] = None        # e.g. "database unavailable"

    @property
    def empty(self) -> bool:
        return not self.rows


@dataclass
class Prediction:
    driver: str
    race: str
    features: dict[str, float]         # all M1 model features, in model_meta["features"] order
    defaulted: list[str]               # features filled with defaults (shown in gray)
    probability: float
    label: str                         # "podium" | "no podium"
    threshold: float                   # from model_meta.json (M1 validation)
    top_up: list[tuple[str, float]]    # strongest positive SHAP contributions (feature, value)
    top_down: list[tuple[str, float]]  # strongest negative SHAP contributions
    actual_finish: Optional[int] = None    # positionOrder if the race happened
    graph_facts: list[Retrieval] = field(default_factory=list)   # pre-race facts only (Race.date < scored race)


# ---------------------------------------------------------------- Member 3 -> Member 4
@dataclass
class Answer:
    model: str                         # model id shown above the column
    text: str
    prompt: str
    few_shot: bool = False
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    api_error: bool = False            # True -> UI shows only "API connection error" + fallback text
    fallback_text: str = ""            # direct reading of the rows
    # optional answer check (f1rag/answer_check.py); defaults = check off, nothing else changes
    check_enabled: bool = False
    check_passed: Optional[bool] = None    # final outcome; None when the check did not run
    check_action: str = "none"             # none | passed | retried | fallback
    check_flags: list = field(default_factory=list)   # unsupported numbers / names found on the FIRST try
    # latency_s / tokens_in / tokens_out are the first call; the totals include the retry call, if any
    latency_total_s: float = 0.0
    tokens_in_total: int = 0
    tokens_out_total: int = 0


# ---------------------------------------------------------------- Member 4: one logged turn
@dataclass
class Turn:
    message: str
    intent: IntentResult
    entities: Optional[Entities] = None
    retrieval: Optional[Retrieval] = None
    prediction: Optional[Prediction] = None
    answers: list[Answer] = field(default_factory=list)     # two models side by side
    clarifying_question: Optional[str] = None
    # added for the app (optional, existing fields unchanged):
    status: str = "answered"   # answered | clarify | rephrase | out_of_scope | no_data | graph_error | prediction
    note: Optional[str] = None # refusal / no-data / routing message shown instead of model answers

    def to_log(self) -> dict:
        return asdict(self)            # one JSON line per turn


# ---------------------------------------------------------------- stubs (replace with the real parts)
def classify(message: str, last_intent: Optional[str]) -> IntentResult:          # Member 1
    return IntentResult(intent="race_result", score=1.0)

def extract(message: str, intent: str, cache: dict) -> Entities:                 # Member 1
    return Entities(values={"race": 1020}, names={"race": "2019 German Grand Prix"})

def retrieve(intent: str, entities: Entities) -> Retrieval:                      # Member 2
    return Retrieval(template_id="race_result.winner", cypher="MATCH ... RETURN ... LIMIT 1",
                     params={"raceId": 1020}, columns=["Driver", "Constructor"],
                     rows=[{"Driver": "Max Verstappen", "Constructor": "Red Bull"}])

def answer(question: str, intent: str, entities: Entities, retrieval: Retrieval,
           model: str, few_shot: bool = False) -> Answer:                        # Member 3
    fallback = "; ".join(", ".join(f"{k}: {v}" for k, v in r.items()) for r in retrieval.rows)
    return Answer(model=model, text=fallback, prompt="(stub)", fallback_text=fallback)


if __name__ == "__main__":
    q = "Who won the 2019 German Grand Prix?"
    it = classify(q, None)
    ents = extract(q, it.intent, {})
    ret = retrieve(it.intent, ents)
    ans = answer(q, it.intent, ents, ret, model="stub")
    print(Turn(message=q, intent=it, entities=ents, retrieval=ret, answers=[ans]).to_log())
