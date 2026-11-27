"""Resolve gold entity NAMES to ids and run the correct template -> gold rows (at evaluation time)."""
from __future__ import annotations

from contracts import Entities
from f1rag.gazetteer import load, norm
from f1rag.templates import retrieve


def _by_name(table: dict, name: str, key="name") -> int:
    n = norm(name)
    hits = [i for i, v in table.items() if norm(v[key]) == n]
    if len(hits) != 1:
        raise ValueError(f"gold name {name!r} matches {len(hits)} entries")
    return hits[0]


def gold_entities(spec: dict) -> Entities:
    g = load()
    vals, names = {}, {}
    for slot, v in spec.items():
        if slot in ("driver", "driver_b"):
            vals[slot] = _by_name(g.drivers, v)
            names[slot] = g.driver_name(vals[slot])
        elif slot == "constructor":
            vals[slot] = _by_name(g.constructors, v)
            names[slot] = g.constructor_name(vals[slot])
        elif slot == "circuit":
            vals[slot] = next(iter(g.circuit_index[norm(v)]))
            names[slot] = g.circuit_name(vals[slot])
        elif slot == "race":
            hits = [i for i in g.races if norm(g.race_name(i)) == norm(v)]
            vals[slot] = hits[0]
            names[slot] = g.race_name(hits[0])
        else:
            vals[slot] = v
            names[slot] = str(v)
    return Entities(values=vals, names=names)


def gold_retrieval(item: dict):
    if item["intent"] in ("out_of_scope", "podium_prediction") or item["expect_status"] == "clarify":
        return None, None
    ents = gold_entities(item["entities"])
    return ents, retrieve(item["intent"], ents)
