"""
Member 4 - session state and integration.

Session.process(message) runs one chat turn through every stage and returns a contracts.Turn:
  classify -> (clarify | refuse | prediction routing) -> extract (+ entity cache) -> retrieve -> answer x2 -> log

* entity cache: last resolved slots; follow-ups replace only the slot they name (entities.merge_into_cache)
* clarification turns: ambiguous names / missing slots are asked in the thread; the reply is merged back
* out-of-scope questions get a refusal, no retrieval, and do NOT clear the cache
* empty results -> "the knowledge graph has no data" (the language model is not asked to fill the gap)
* every turn is appended to logs/turns-YYYYMMDD.jsonl
"""
from __future__ import annotations

import datetime as dt
import json
import math
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

from contracts import Entities, IntentResult, Turn
from intents import INTENTS

from .answer import DEFAULT_PROMPT_VERSION, answer
from .classify import classify, confident_other
from .config import LOG_DIR
from .entities import extract, is_what_if, merge_into_cache, resolve_choice, resolve_race
from .gazetteer import load as load_gazetteer
from .templates import retrieve, scope_of

REFUSAL = ("I don't have the knowledge to answer that. I can only answer questions that the Formula 1 knowledge "
           "graph (seasons 1950-2024) covers: driver and team results, head-to-heads, race results, circuits, "
           "qualifying and grid, pit stops (2011+), season facts, and podium predictions.")
REPHRASE = ("I'm not sure which kind of question that is - could you rephrase it? For example: "
            "\"How many podiums did Leclerc get in 2022?\", \"Who won the 2019 German Grand Prix?\" or "
            "\"Predict Norris at the 2024 Miami Grand Prix\".")
SLOT_LABEL = {"driver": "driver", "driver_b": "second driver", "constructor": "team", "circuit": "circuit",
              "race": "race", "season": "season"}


@dataclass
class Session:
    cache: dict = field(default_factory=lambda: {"values": {}, "names": {}, "last": []})
    last_intent: Optional[str] = None
    pending: Optional[dict] = None              # open clarification
    prediction_request: Optional[dict] = None   # set when a chat message routes to the prediction view
    turns: list[Turn] = field(default_factory=list)
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    # ------------------------------------------------------------------ public
    def process(self, message: str, models: list[str], few_shot: bool = False,
                prompt_version: str = DEFAULT_PROMPT_VERSION, intent_method: str | None = None,
                answer_check: bool = False) -> Turn:
        message = message.strip()
        self._answer_check = answer_check          # read by _continue when the models are called
        turn = None
        if self.pending:
            turn = self._resume(message, models, few_shot, prompt_version, intent_method)
        if turn is None:
            turn = self._fresh(message, models, few_shot, prompt_version, intent_method)
        self.turns.append(turn)
        log_turn(turn, self.session_id, {"answer_check": answer_check, "prompt_version": prompt_version,
                                         "few_shot": few_shot})
        return turn

    def cache_view(self) -> dict:
        """What the UI shows: slot -> display name (plus the cached intent)."""
        view = {k: v for k, v in self.cache.get("names", {}).items()}
        if self.last_intent:
            view = {"intent": self.last_intent, **view}
        return view

    def reset(self):
        self.__init__()

    # ------------------------------------------------------------------ stages
    def _fresh(self, message, models, few_shot, pv, method) -> Turn:
        it = classify(message, self.last_intent, method)
        if it.needs_rephrase or it.intent is None:
            return Turn(message=message, intent=it, clarifying_question=REPHRASE, status="rephrase")
        if it.intent == "out_of_scope":
            return Turn(message=message, intent=it, status="out_of_scope", note=REFUSAL)   # cache untouched
        ents = extract(message, it.intent, self.cache, it.is_followup)
        return self._continue(message, it, ents, models, few_shot, pv)

    def _resume(self, message, models, few_shot, pv, method) -> Optional[Turn]:
        p = self.pending
        # the rules are confident about another intent: a new question, whatever its length (not out of scope:
        # a reply such as "2025" to a prediction question stays an answer)
        other = confident_other(message, p["intent_result"].intent)
        if other and other != "out_of_scope":
            self.pending = None
            return None
        it_new = classify(message, None, method)
        ents: Entities = p["entities"]
        if p["kind"] == "ambiguous":
            slot = next(iter(ents.ambiguous))
            choice = resolve_choice(message, ents.ambiguous[slot])
            if choice is None:
                if it_new.intent and not it_new.needs_rephrase and len(message.split()) > 3:
                    self.pending = None            # the user moved on to a new question
                    return None
                return self._clarify(message, p["intent_result"], ents, again=True)
            ents.values[slot] = choice["id"]
            ents.names[slot] = choice["name"]
            del ents.ambiguous[slot]
            if slot == "race":
                ents.missing = [m for m in ents.missing if m != "race"]
            self._re_resolve_race(ents, p["intent_result"].intent)
            self.pending = None
            return self._continue(p["message"] + " / " + message, p["intent_result"], ents, models, few_shot, pv)
        # missing slot: treat the reply as a follow-up of the pending question
        if it_new.intent and it_new.intent not in (p["intent_result"].intent, "out_of_scope") \
                and not it_new.needs_rephrase and len(message.split()) > 4:
            self.pending = None
            return None
        partial = merge_into_cache(self.cache, ents, p["intent_result"].intent)
        partial["last"] = list(ents.values)
        new = extract(message, p["intent_result"].intent, partial, is_followup=True)
        self.pending = None
        return self._continue(p["message"] + " / " + message, p["intent_result"], new, models, few_shot, pv)

    def _re_resolve_race(self, ents: Entities, intent: str):
        if intent not in ("race_result", "pit_stops", "qualifying_grid", "podium_prediction") or "race" in ents.values:
            return
        g = load_gazetteer()
        ids = resolve_race(g, ents.values.get("season"), ents.values.get("gp"), ents.values.get("circuit"))
        if len(ids) == 1:
            ents.values["race"] = ids[0]
            ents.names["race"] = g.race_name(ids[0])
            ents.missing = [m for m in ents.missing if m != "race"]

    def _continue(self, message, it: IntentResult, ents: Entities, models, few_shot, pv) -> Turn:
        if ents.needs_clarification:
            return self._clarify(message, it, ents)
        self.cache = merge_into_cache(self.cache, ents, it.intent)
        self.last_intent = it.intent
        if it.intent == "podium_prediction":
            self.prediction_request = {"driver_id": ents.values.get("driver"), "race_id": ents.values.get("race"),
                                       "driver": ents.names.get("driver"), "race": ents.names.get("race"),
                                       "supplied": dict(ents.values.get("features", {})),
                                       "season": ents.values.get("season"),
                                       "what_if": is_what_if(message)}
            if "race" not in ents.names and ents.values.get("season"):   # race outside the data (2025+)
                gp = ents.values.get("gp")
                label = (f"{gp.title()} Grand Prix " if gp else "") + f"{ents.values['season']} (not in the data)"
                self.prediction_request["race"] = label
            where = f" at the {ents.names['race']}" if "race" in ents.names else ""
            return Turn(message=message, intent=it, entities=ents, status="prediction",
                        note=f"Opening the prediction view for {ents.names.get('driver', 'this driver')}{where}. "
                             "Check the pre-filled values (gray = not given by you) and press Predict.")
        ret = retrieve(it.intent, ents)
        if ret.error:
            return Turn(message=message, intent=it, entities=ents, retrieval=ret, status="graph_error",
                        note="The knowledge graph is unavailable right now, so I can't answer from the data.")
        if ret.empty:
            hint = scope_of(ret)
            return Turn(message=message, intent=it, entities=ents, retrieval=ret, status="no_data",
                        note="The knowledge graph has no data for that question." +
                             (f" (Scope: {hint})" if hint else ""))
        q = message.split(" / ")[0] if " / " in message else message
        check = getattr(self, "_answer_check", False)
        with ThreadPoolExecutor(max_workers=max(1, len(models))) as ex:
            answers = list(ex.map(lambda m: answer(q, it.intent, ents, ret, m, few_shot, pv, answer_check=check),
                                  models))
        return Turn(message=message, intent=it, entities=ents, retrieval=ret, answers=answers)

    def _clarify(self, message, it: IntentResult, ents: Entities, again: bool = False) -> Turn:
        self.pending = {"kind": "ambiguous" if ents.ambiguous else "missing", "intent_result": it,
                        "entities": ents, "message": message.split(" / ")[0]}
        return Turn(message=message, intent=it, entities=ents, status="clarify",
                    clarifying_question=clarifying_question(ents, it.intent, again))


def clarifying_question(ents: Entities, intent: str, again: bool = False) -> str:
    g = load_gazetteer()
    prefix = "Sorry, I still need to know: " if again else ""
    if ents.ambiguous:
        slot, cands = next(iter(ents.ambiguous.items()))
        if cands and cands[0].get("pronoun"):          # "Compare him with X" after a head-to-head
            return prefix + "Who do you mean: " + " or ".join(c["name"] for c in cands) + "?"
        opts = []
        for i, c in enumerate(cands, 1):
            extra = ""
            if slot in ("driver", "driver_b") and c["id"] in g.drivers and g.drivers[c["id"]]["years"]:
                ys = g.drivers[c["id"]]["years"]
                extra = f" ({min(ys)}-{max(ys)})"
            opts.append(f"{i}) {c['name']}{extra}")
        return prefix + f"Which {SLOT_LABEL.get(slot, slot)} do you mean? " + "; ".join(opts) + "."
    slot = ents.missing[0]
    v, n = ents.values, ents.names
    if slot == "race":
        if "gp" in v and "season" not in v:
            return prefix + f"Which year's {n['gp']} do you mean?"
        if "season" in v and "gp" not in v:
            return prefix + f"Which Grand Prix in {v['season']} do you mean?"
        if "gp" in v and "season" in v:
            return prefix + (f"I couldn't find a {n['gp']} in {v['season']} in the knowledge graph. "
                             "Which race do you mean?")
        if intent == "qualifying_grid":
            return prefix + "Which race (Grand Prix name and year) or which driver do you mean?"
        return prefix + "Which race do you mean? Please give the Grand Prix name and year."
    if slot == "driver_b":
        return prefix + f"Who should I compare {n.get('driver', 'that driver')} with?"
    if slot == "season":
        return prefix + "Which season (year) do you mean?"
    return prefix + f"Which {SLOT_LABEL.get(slot, slot)} do you mean?"


# --------------------------------------------------------------------------- logging
def _clean(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def log_turn(turn: Turn, session_id: str, extra: dict | None = None):
    LOG_DIR.mkdir(exist_ok=True)
    rec = {"ts": dt.datetime.now().isoformat(timespec="seconds"), "session": session_id, **turn.to_log()}
    if turn.retrieval is not None:
        rec["template"] = turn.retrieval.template_id
        rec["cypher"] = turn.retrieval.cypher
    rec["models"] = [a.model for a in turn.answers]
    rec["answer_checks"] = [{"model": a.model, "check_enabled": a.check_enabled, "check_passed": a.check_passed,
                             "check_action": a.check_action, "check_flags": a.check_flags,
                             "latency_total_s": a.latency_total_s, "tokens_in_total": a.tokens_in_total,
                             "tokens_out_total": a.tokens_out_total} for a in turn.answers]
    if extra:
        rec.update(extra)
    path = LOG_DIR / f"turns-{dt.date.today():%Y%m%d}.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(_clean(rec), default=str, ensure_ascii=False) + "\n")
