"""
End-to-end system test (Sections 2 and 4): every question type, template, metric and prediction path.

For every chat case the real Session runs the message(s) and the test checks
  * routing      intent, entities, template and status are the expected ones
  * correctness  the graph rows equal an INDEPENDENT oracle: the same answer recomputed from the CSVs in data/
                 with pandas (never from Neo4j), using the parameters the template actually received
  * trace        the Cypher is the library text unchanged (no user text inside), the parameters are ids /
                 years / dates only, every column is named, the rows sent to the LLM hide the "_" id columns,
                 and every subgraph edge is a real Milestone 2 relationship in the right direction
  * handling     out-of-scope -> refusal with no trace and the cache unchanged; no data -> no LLM call
For every prediction case: pre-fill = the M1 row, probability = the saved pipeline on that row, class = the M1
threshold, SHAP adds up, actual finish = results.csv, graph facts = oracle restricted to races before the race,
2025 / what-if / invalid manual input behave as specified.

    python -m eval.test_system
Writes eval/results/system_test_report.md (needs Neo4j running; no language-model calls).
"""
from __future__ import annotations

import math
import re
import sys
import traceback
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from f1rag import prediction as P
from f1rag.answer import explain_context, explanation_fallback
from f1rag.config import DATA_DIR
from f1rag.pipeline import REFUSAL, Session
from f1rag.templates import NON_START, T, visible_rows

OUT = Path(__file__).resolve().parent / "results"
SCHEMA = {("Race", "AT_CIRCUIT", "Circuit"), ("Race", "IN_SEASON", "Season"), ("Result", "FOR_RACE", "Race"),
          ("Result", "BY_DRIVER", "Driver"), ("Result", "FOR_CONSTRUCTOR", "Constructor"),
          ("Result", "HAS_STATUS", "Status"), ("Qualifying", "FOR_RACE", "Race"), ("Qualifying", "BY_DRIVER", "Driver"),
          ("Qualifying", "FOR_CONSTRUCTOR", "Constructor"), ("PitStop", "FOR_RACE", "Race"),
          ("PitStop", "BY_DRIVER", "Driver")}


# =============================================================================================== CSV oracle
def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / f"{name}.csv", na_values=[r"\N", ""], keep_default_na=False, encoding="utf-8")


RACES = _csv("races")
RACES["date"] = pd.to_datetime(RACES["date"])
DRV = _csv("drivers")
DRV["Driver"] = DRV.forename + " " + DRV.surname
CON = _csv("constructors").rename(columns={"name": "Constructor"})
CIRC = _csv("circuits")
STATUS = _csv("status")
R = (_csv("results").merge(RACES[["raceId", "year", "round", "circuitId", "name", "date"]], on="raceId")
     .merge(DRV[["driverId", "Driver"]], on="driverId").merge(CON[["constructorId", "Constructor"]], on="constructorId")
     .merge(STATUS, on="statusId"))
Q = (_csv("qualifying").merge(RACES[["raceId", "year", "date"]], on="raceId")
     .merge(DRV[["driverId", "Driver"]], on="driverId").merge(CON[["constructorId", "Constructor"]], on="constructorId"))
PS = _csv("pit_stops").merge(DRV[["driverId", "Driver"]], on="driverId")


def hu(x, nd):
    """Round half-up, like Cypher round(x, n)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return float(Decimal(str(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def tfilter(df: pd.DataFrame, p: dict, ycol: str = "year") -> pd.DataFrame:
    if p.get("season") is not None:
        df = df[df[ycol] == p["season"]]
    if p.get("year_from") is not None:
        df = df[df[ycol] >= p["year_from"]]
    if p.get("year_to") is not None:
        df = df[df[ycol] <= p["year_to"]]
    if p.get("before") is not None:
        df = df[df["date"] < pd.Timestamp(p["before"])]
    return df


def classified(s: pd.Series) -> pd.Series:
    return (s == "Finished") | s.str.startswith("+")


def race_name(race_id) -> str:
    r = RACES[RACES.raceId == race_id].iloc[0]
    return f"{r.year} {r['name']}"


def _driver_block(df: pd.DataFrame) -> dict:
    started = ~df.status.isin(NON_START)
    return {"Starts": df[started].raceId.nunique(), "Points": df.points.sum(), "Wins": int((df.position == 1).sum()),
            "Podiums": int((df.position <= 3).sum()), "Avg_Finish": hu(df[started].positionOrder.mean(), 2)}


def o_driver_summary(p, at_circuit=False):
    df = R[R.driverId == p["driver"]]
    if at_circuit:
        df = df[df.circuitId == p["circuit"]]
    df = tfilter(df, p)
    if df.empty:
        return {"rows": []}
    row = {**_driver_block(df), "Best_Finish": df.position.min(), "First_Season": df.year.min(),
           "Last_Season": df.year.max()}
    return {"rows": [row]}


def o_by_season(p):
    df = tfilter(R[R.driverId == p["driver"]], p)
    rows = [{"Season": y, **_driver_block(g)} for y, g in df.groupby("year")]
    return {"rows": rows[:20], "ordered_by": ["Season"]}


def o_fastest_laps(p):
    df = R[(R.driverId == p["driver"]) & (R["rank"] > 0)]
    if p.get("circuit") is not None:
        df = df[df.circuitId == p["circuit"]]
    df = tfilter(df, p)
    if df.empty:
        return {"rows": []}
    return {"rows": [{"Fastest_Laps": int((df["rank"] == 1).sum()), "Races_With_Lap_Data": len(df),
                      "First_Season": df.year.min(), "Last_Season": df.year.max()}]}


def _h2h(a: pd.DataFrame, b: pd.DataFrame, by_team: bool, p: dict) -> dict:
    keys = ["raceId", "constructorId"] if by_team else ["raceId"]
    if by_team and p.get("constructor") is not None:
        a = a[a.constructorId == p["constructor"]]
    a = tfilter(a, p).groupby(keys + (["Constructor"] if by_team else []), as_index=False).agg(
        aPos=("pos", "min"), year=("year", "first"))
    b = tfilter(b, p).groupby(keys, as_index=False).agg(bPos=("pos", "min"))
    m = a.merge(b, on=keys)
    if m.empty:
        return {"rows": []}
    grp = m.groupby("Constructor") if by_team else [("any team (not team-mates)", m)]
    rows = [{"Constructor": c, "Shared_Races": len(g), "Driver_A_Ahead": int((g.aPos < g.bPos).sum()),
             "Driver_B_Ahead": int((g.bPos < g.aPos).sum()), "From_Season": g.year.min(), "To_Season": g.year.max()}
            for c, g in grp]
    rows.sort(key=lambda r: -r["Shared_Races"])
    rows = rows[:5]
    if by_team and len(rows) > 1:
        rows.append({"Constructor": "ALL (sum of rows)", **{k: sum(r[k] for r in rows) for k in
                     ("Shared_Races", "Driver_A_Ahead", "Driver_B_Ahead")},
                     "From_Season": min(r["From_Season"] for r in rows), "To_Season": max(r["To_Season"] for r in rows)})
    return {"rows": rows, "match_on": ["Constructor"]}


def o_h2h_race(p):
    src = R.assign(pos=R.positionOrder)
    return _h2h(src[src.driverId == p["driver"]], src[src.driverId == p["driver_b"]], True, p)


def o_h2h_quali(p):
    src = Q.assign(pos=Q.position)
    return _h2h(src[src.driverId == p["driver"]], src[src.driverId == p["driver_b"]], True, p)


def o_h2h_any(p):
    src = R.assign(pos=R.positionOrder)
    return _h2h(src[src.driverId == p["driver"]], src[src.driverId == p["driver_b"]], False, p)


def o_constructor_summary(p):
    df = tfilter(R[R.constructorId == p["constructor"]], p)
    if df.empty:
        return {"rows": []}
    cls = int(classified(df.status).sum())
    return {"rows": [{"Races": df.raceId.nunique(), "Entries": len(df), "Points": df.points.sum(),
                      "Wins": int((df.position == 1).sum()), "Podiums": int((df.position <= 3).sum()),
                      "Classified": cls, "Reliability": hu(cls / len(df), 3), "Drivers_Used": df.driverId.nunique(),
                      "First_Season": df.year.min(), "Last_Season": df.year.max()}]}


def o_constructor_drivers(p):
    df = tfilter(R[R.constructorId == p["constructor"]], p)
    g = df.groupby("Driver", as_index=False).agg(Races=("resultId", "count"), Points=("points", "sum"))
    return ranked(g, ["Races", "Points"], [False, False], 15)


def _race(p):
    return R[R.raceId == p["race"]]


def o_race_top(n):
    def f(p):
        df = _race(p).rename(columns={"positionOrder": "Position", "grid": "Grid", "points": "Points"})
        return ranked(df[["Position", "Driver", "Constructor", "Grid", "Points"]], ["Position"], [True], n)
    return f


def o_driver_finish(p):
    df = _race(p)[lambda d: d.driverId == p["driver"]]
    return {"rows": [{"Driver": r.Driver, "Constructor": r.Constructor, "Classified_Position": r.positionText,
                      "Finishing_Order": r.positionOrder, "Grid": r.grid, "Points": r.points, "Status": r.status,
                      "Laps": r.laps} for r in df.head(1).itertuples()]}


def o_retirements(p):
    df = _race(p)
    st = df[~df.status.isin(NON_START)]
    if st.empty:
        return {"rows": []}
    cls = int(classified(st.status).sum())
    return {"rows": [{"Starters": len(st), "Classified_Finishers": cls, "Did_Not_Finish": len(st) - cls}]}


def o_fastest_lap(p):
    df = _race(p)
    df = df[(df["rank"] > 0) & df.fastestLapTime.notna()].rename(columns={
        "rank": "Fastest_Lap_Rank", "fastestLapTime": "Lap_Time", "fastestLap": "Lap"})
    return ranked(df[["Fastest_Lap_Rank", "Driver", "Lap_Time", "Lap"]], ["Fastest_Lap_Rank"], [True], 3)


def o_driver_fastest_lap(p):
    df = _race(p)
    df = df[(df.driverId == p["driver"]) & (df["rank"] > 0) & df.fastestLapTime.notna()]
    return {"rows": [{"Driver": r.Driver, "Lap_Time": r.fastestLapTime, "Lap": r.fastestLap,
                      "Fastest_Lap_Rank": r.rank} for r in df.itertuples()]}


def o_circuit_info(p):
    rc = tfilter(RACES[RACES.circuitId == p["circuit"]], p).sort_values("date")
    if rc.empty:
        return {"rows": []}
    c = CIRC[CIRC.circuitId == p["circuit"]].iloc[0]
    return {"rows": [{"Location": c.location, "Country": c.country, "Races_Held": len(rc),
                      "First_Race": f"{rc.iloc[0].year} {rc.iloc[0]['name']}",
                      "Last_Race": f"{rc.iloc[-1].year} {rc.iloc[-1]['name']}"}]}


def o_top_winners(p):
    df = tfilter(R[(R.circuitId == p["circuit"]) & (R.position == 1)], p)
    g = df.groupby("Driver", as_index=False).agg(Wins=("resultId", "count"))
    return ranked(g, ["Wins", "Driver"], [False, True], 5)


def o_pole(p):
    df = Q[(Q.raceId == p["race"]) & (Q.position == 1)]
    return {"rows": [{"Driver": r.Driver, "Quali_Position": 1, "Q1": r.q1, "Q2": r.q2, "Q3": r.q3}
                     for r in df.head(1).itertuples()]}


def o_quali_driver(p):
    df = Q[(Q.raceId == p["race"]) & (Q.driverId == p["driver"])]
    return {"rows": [{"Driver": r.Driver, "Quali_Position": r.position, "Q1": r.q1} for r in df.head(1).itertuples()]}


def o_pole_from_grid(p):
    df = _race(p)[lambda d: d.grid == 1]
    return {"rows": [{"Driver": r.Driver, "Grid": 1, "Finish": r.positionOrder} for r in df.head(1).itertuples()]}


def o_quali_summary(p):
    df = tfilter(Q[Q.driverId == p["driver"]], p)
    if df.empty:
        return {"rows": []}
    return {"rows": [{"Qualifying_Sessions": len(df), "Poles": int((df.position == 1).sum()),
                      "Q3_Appearances": int(df.q3.notna().sum()), "Avg_Quali_Position": hu(df.position.mean(), 2)}]}


def o_grid_gain(p):
    df = _race(p)
    df = df[(df.grid > 0) & df.position.notna()].assign(Places_Gained=lambda d: d.grid - d.position)
    df = df.rename(columns={"grid": "Grid", "position": "Finish"})
    return ranked(df[["Driver", "Grid", "Finish", "Places_Gained"]], ["Places_Gained", "Finish"], [False, True], 5)


def _pits(p):
    df = PS[PS.raceId == p["race"]]
    team = R[R.raceId == p["race"]][["driverId", "Constructor"]].drop_duplicates("driverId")
    return df.merge(team, on="driverId", how="left")


def o_pit_fastest(p):
    df = _pits(p)
    if p.get("driver") is not None:
        df = df[df.driverId == p["driver"]]
    df = df.rename(columns={"stop": "Stop", "lap": "Lap", "milliseconds": "Milliseconds"})
    return ranked(df[["Driver", "Stop", "Lap", "Milliseconds"]], ["Milliseconds"], [True], 5)


def o_driver_stops(p):
    df = _pits(p)[lambda d: d.driverId == p["driver"]].sort_values("stop")
    if df.empty:
        return {"rows": []}
    return {"rows": [{"Driver": df.Driver.iloc[0], "Stops": len(df), "Stop_Laps": df.lap.tolist()}]}


def o_avg_stops(p):
    df = _pits(p)
    if df.empty:
        return {"rows": []}
    n = df.groupby("driverId").size()
    return {"rows": [{"Drivers_Who_Stopped": len(n), "Total_Stops": int(n.sum()),
                      "Avg_Stops_Per_Driver": hu(n.mean(), 2), "Most_Stops": int(n.max())}]}


def o_team_avg(p):
    df = _pits(p)
    if p.get("constructor") is not None:
        name = CON[CON.constructorId == p["constructor"]].Constructor.iloc[0]
        df = df[df.Constructor == name]
    g = df.groupby("Constructor", as_index=False).agg(Stops=("stop", "count"), ms=("milliseconds", "mean"),
                                                      best=("milliseconds", "min"))
    g["Avg_Stop_s"] = g.ms.map(lambda v: hu(v / 1000, 3))
    g["Fastest_Stop_s"] = g.best.map(lambda v: hu(v / 1000, 3))
    return ranked(g[["Constructor", "Stops", "Avg_Stop_s", "Fastest_Stop_s"]], ["Avg_Stop_s"], [True], 10)


def _season(p):
    return R[R.year == p["season"]]


def o_season_driver(sort, filt=None):
    def f(p):
        g = _season(p).groupby("Driver", as_index=False).agg(
            Points=("points", "sum"), Wins=("position", lambda s: int((s == 1).sum())),
            Podiums=("position", lambda s: int((s <= 3).sum())))
        if filt:
            g = g[g[filt] > 0]
        cols = ["Driver"] + sort
        return ranked(g[cols], sort, [False] * len(sort), 3)
    return f


def o_constructor_leader(p):
    g = _season(p).groupby("Constructor", as_index=False).agg(
        Points=("points", "sum"), Wins=("position", lambda s: int((s == 1).sum())))
    return ranked(g, ["Points", "Wins"], [False, False], 3)


def o_counts(p):
    df = _season(p)
    return {"rows": [{"Races": int((RACES.year == p["season"]).sum()), "Drivers": df.driverId.nunique(),
                      "Constructors": df.constructorId.nunique()}]}


def o_team_changes(p):
    df = R[R.year.isin([p["year_from"], p["year_to"]])]
    e = df.groupby(["driverId", "Driver", "year", "constructorId", "Constructor"], as_index=False).size()
    e = e.sort_values(["size", "constructorId"], ascending=[False, True]).drop_duplicates(["driverId", "year"])
    rows = []
    for (did, drv), g in e.groupby(["driverId", "Driver"]):
        if len(g) == 2:
            f, t = g[g.year == p["year_from"]].iloc[0], g[g.year == p["year_to"]].iloc[0]
            if f.constructorId != t.constructorId:
                rows.append({"Driver": drv, "From_Team": f.Constructor, "To_Team": t.Constructor})
    return {"rows": sorted(rows, key=lambda r: r["Driver"])[:30], "match_on": ["Driver"]}


def ranked(df: pd.DataFrame, sort: list[str], asc: list[bool], n: int) -> dict:
    """A LIMIT-n ranking: ties at the cut may legally pick different rows, so the test checks the sort-key
    sequence of the top n and that every returned row exists in the full ranking."""
    df = df.sort_values(sort, ascending=asc, kind="stable")
    return {"rows": df.head(n).to_dict("records"), "all": df.to_dict("records"), "sort": sort}


ORACLE = {
    "driver_stats.summary": o_driver_summary, "driver_stats.at_circuit": lambda p: o_driver_summary(p, True),
    "driver_stats.by_season": o_by_season, "driver_stats.fastest_laps": o_fastest_laps,
    "head_to_head.race": o_h2h_race, "head_to_head.qualifying": o_h2h_quali, "head_to_head.any_team": o_h2h_any,
    "constructor.summary": o_constructor_summary, "constructor.drivers": o_constructor_drivers,
    "race_result.winner": o_race_top(1), "race_result.podium": o_race_top(3),
    "race_result.driver_finish": o_driver_finish, "race_result.retirements": o_retirements,
    "race_result.fastest_lap": o_fastest_lap, "race_result.driver_fastest_lap": o_driver_fastest_lap,
    "circuit.info": o_circuit_info, "circuit.top_winners": o_top_winners,
    "qualifying.pole": o_pole, "qualifying.driver_position": o_quali_driver,
    "qualifying.pole_from_grid": o_pole_from_grid, "qualifying.driver_summary": o_quali_summary,
    "qualifying.grid_gain": o_grid_gain,
    "pit_stops.fastest": o_pit_fastest, "pit_stops.driver_stops": o_driver_stops, "pit_stops.avg_stops": o_avg_stops,
    "pit_stops.team_avg": o_team_avg,
    "season.points_leader": o_season_driver(["Points", "Wins"]),
    "season.most_podiums": o_season_driver(["Podiums", "Wins"], "Podiums"),
    "season.most_wins": o_season_driver(["Wins", "Podiums"], "Wins"),
    "season.constructor_leader": o_constructor_leader, "season.counts": o_counts,
    "season.team_changes": o_team_changes,
}


def same(a, b) -> bool:
    na = lambda v: v is None or (isinstance(v, float) and math.isnan(v))
    if na(a) or na(b):
        return na(a) and na(b)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return sorted(map(str, a)) == sorted(map(str, b))
    if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(b, (int, float, np.integer, np.floating)):
        return abs(float(a) - float(b)) < 1e-6
    try:
        return float(a) == float(b)          # "1:16.167" stays a string; "27.489" vs 27.489 compare as numbers
    except (TypeError, ValueError):
        return str(a) == str(b)


def compare(tid: str, ret) -> tuple[bool, str]:
    """Graph rows vs the CSV oracle. -> (ok, detail)."""
    exp = ORACLE[tid](ret.params)
    got = visible_rows(ret)
    if tid.startswith("head_to_head.") or tid == "season.team_changes":
        key = exp["match_on"][0]
        if len(got) != len(exp["rows"]):
            return False, f"{len(got)} rows, oracle {len(exp['rows'])}"
        idx = {r[key]: r for r in got}
        for e in exp["rows"]:
            g = idx.get(e[key])
            if g is None:
                return False, f"missing row {e[key]}"
            bad = [k for k in e if k in g and not same(g[k], e[k])]
            if bad:
                return False, f"{e[key]}: " + ", ".join(f"{k} graph={g[k]} csv={e[k]}" for k in bad)
        return True, f"{len(got)} rows match"
    if "sort" in exp:                                       # LIMIT-n ranking (ties allowed at the cut)
        if len(got) != len(exp["rows"]):
            return False, f"{len(got)} rows, oracle {len(exp['rows'])}"
        gk = [tuple(r[s] for s in exp["sort"]) for r in got]
        ek = [tuple(r[s] for s in exp["sort"]) for r in exp["rows"]]
        if not all(all(same(a, b) for a, b in zip(x, y)) for x, y in zip(gk, ek)):
            return False, f"ranking keys graph={gk} csv={ek}"
        cols = list(exp["rows"][0].keys()) if exp["rows"] else []
        for g in got:
            if not any(all(same(g[c], a[c]) for c in cols if c in g) for a in exp["all"]):
                return False, f"row not in the CSV ranking: {g}"
        return True, f"{len(got)} ranked rows match"
    if len(got) != len(exp["rows"]):
        return False, f"{len(got)} rows, oracle {len(exp['rows'])}"
    for g, e in zip(got, exp["rows"]):
        bad = [k for k in e if k in g and not same(g[k], e[k])]
        missing = [k for k in e if k not in g]
        if bad or missing:
            return False, ", ".join([f"{k} graph={g[k]} csv={e[k]}" for k in bad] + [f"no column {k}" for k in missing])
    return True, f"{len(got)} rows match" if got else "0 rows (oracle also empty)"


# =============================================================================================== trace checks
def trace_problems(ret) -> list[str]:
    out = []
    if ret is None:
        return ["no retrieval"]
    if ret.template_id not in T:
        return [f"unknown template {ret.template_id}"]
    if ret.cypher != T[ret.template_id].cypher.strip():
        out.append("Cypher differs from the library text")
    for k, v in ret.params.items():
        if k == "non_start":
            ok = v == NON_START
        elif k == "before":
            ok = v is None or bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v)))
        else:
            ok = v is None or isinstance(v, (int, np.integer))
        if not ok:
            out.append(f"parameter {k}={v!r} is not an id/year/date")
    missing = [k for k in re.findall(r"\$(\w+)", ret.cypher) if k not in ret.params]
    if missing:
        out.append(f"parameters not passed: {sorted(set(missing))}")
    for c in ret.columns:
        if not re.fullmatch(r"[A-Z][A-Za-z0-9_]*", c):
            out.append(f"unnamed column {c}")
    if any(k.startswith("_") for r in visible_rows(ret) for k in r):
        out.append("id columns leak to the LLM rows")
    if ret.is_graph:
        nodes = {n["id"]: n for n in ret.nodes}
        for e in ret.edges:
            s, t = nodes.get(e["source"]), nodes.get(e["target"])
            if s is None or t is None:
                out.append(f"edge to a missing node {e}")
            elif (s["label"], e["type"], t["label"]) not in SCHEMA:
                out.append(f"edge not in the M2 schema: ({s['label']})-[:{e['type']}]->({t['label']})")
        if not ret.edges:
            out.append("graph result without edges")
    elif T[ret.template_id].graph and ret.rows:
        out.append("template has a subgraph builder but no subgraph was drawn")
    return out


def statements(ret) -> list[str]:
    lab = {n["id"]: n["label"] for n in ret.nodes}
    return sorted({f"({lab[e['source']]})-[:{e['type']}]->({lab[e['target']]})" for e in ret.edges})


# =============================================================================================== chat cases
# turns: messages in one session (the last is checked); tmpl may be a list when one message gives two turns.
# ents: slot -> text the display name must contain; cache: slots that must come from the entity cache.
C = lambda id_, turns, intent, tmpl=None, status="answered", ents=None, cache=None, note="": dict(
    id=id_, turns=turns if isinstance(turns, list) else [turns], intent=intent, tmpl=tmpl, status=status,
    ents=ents or {}, cache=cache or [], note=note)

LEC = "How many podiums did Leclerc get in 2022?"
CASES = [
    # ---- driver performance
    C("D01", LEC, "driver_stats", "driver_stats.summary", ents={"driver": "Charles Leclerc", "season": "2022"}),
    C("D02", "How many career wins does Sebastian Vettel have?", "driver_stats", "driver_stats.summary",
      ents={"driver": "Sebastian Vettel"}),
    C("D03", "What is Hamilton's average finishing position at Monaco?", "driver_stats", "driver_stats.at_circuit",
      ents={"driver": "Lewis Hamilton", "circuit": "Monaco"}),
    C("D04", "How many points did Alonso score between 2005 and 2006?", "driver_stats", "driver_stats.summary",
      ents={"driver": "Fernando Alonso", "year_from": "2005", "year_to": "2006"}),
    C("D05", "How many wins did Hamilton have at Silverstone before 2020?", "driver_stats", "driver_stats.at_circuit",
      ents={"driver": "Lewis Hamilton", "circuit": "Silverstone", "year_to": "2019"}, note="the brief's own example"),
    C("D06", "How many races has Kimi Raikkonen started?", "driver_stats", "driver_stats.summary",
      ents={"driver": "Räikkönen"}, note="name typed without diacritics"),
    C("D07", "Compare Vettel's 2010 and 2013 seasons", "driver_stats", "driver_stats.by_season",
      ents={"driver": "Sebastian Vettel"}),
    C("D08", "How many fastest laps did Bottas set in 2019?", "driver_stats", "driver_stats.fastest_laps",
      ents={"driver": "Valtteri Bottas", "season": "2019"}),
    C("D09", "How many fastest laps does Hamilton have at Silverstone?", "driver_stats", "driver_stats.fastest_laps",
      ents={"driver": "Lewis Hamilton", "circuit": "Silverstone"}),
    C("D10", "How many points did Senna score in 1988?", "driver_stats", "driver_stats.summary",
      ents={"driver": "Ayrton Senna", "season": "1988"}),
    C("D11", "How many wins did Fangio get?", "driver_stats", "driver_stats.summary", ents={"driver": "Fangio"}),
    C("D12", [LEC, "And in 2020?"], "driver_stats", "driver_stats.summary",
      ents={"driver": "Charles Leclerc", "season": "2020"}, cache=["driver"], note="follow-up replaces the season"),
    C("D13", [LEC, "What about Norris?"], "driver_stats", "driver_stats.summary",
      ents={"driver": "Lando Norris", "season": "2022"}, cache=["season"], note="follow-up replaces the driver"),
    C("D14", [LEC, "2021?"], "driver_stats", "driver_stats.summary",
      ents={"driver": "Charles Leclerc", "season": "2021"}, cache=["driver"]),
    C("D15", ["How many points did Alonso score between 2005 and 2006?", "How many points did he score in 2012?"],
      "driver_stats", "driver_stats.summary", ents={"driver": "Fernando Alonso", "season": "2012"}, cache=["driver"]),
    C("D16", "How many points did Schumacher score?", "driver_stats", status="clarify", note="ambiguous surname"),
    C("D17", ["How many points did Schumacher score?", "Michael"], "driver_stats", "driver_stats.summary",
      ents={"driver": "Michael Schumacher"}),
    C("D18", "How many wins did Schumaher have?", "driver_stats", status="clarify",
      note="misspelt, corrected, then still ambiguous"),
    C("D19", "How many wins did Verstapen have in 2023?", "driver_stats", "driver_stats.summary",
      ents={"driver": "Max Verstappen"}, note="misspelt; the year picks Max"),
    C("D20", "How many wins did Zzyzx Qwerty have?", "driver_stats", status="clarify", note="unknown driver"),
    C("D21", ["How many wins did Leclerc have in 2022?", "How many points did Williams score in 2019?",
              "Who won the 2021 Monaco Grand Prix?", "How many points did he score?"], "driver_stats",
      "driver_stats.summary", ents={"driver": "Charles Leclerc"}, cache=["driver"],
      note="'he' after a race and a team question: the driver, never the cached team"),
    C("D22", ["How many wins did Leclerc have in 2022?", "How many points did Williams score in 2019?",
              "How many points did he score?"], "driver_stats", "driver_stats.summary",
      ents={"driver": "Charles Leclerc"}, cache=["driver"], note="'he' right after a team question"),
    # ---- head-to-head
    C("H01", "Who finished ahead more often, Norris or Ricciardo at McLaren?", "head_to_head", "head_to_head.race",
      ents={"driver": "Lando Norris", "driver_b": "Daniel Ricciardo", "constructor": "McLaren"}),
    C("H02", "Who out-qualified who more often, Leclerc or Sainz?", "head_to_head", "head_to_head.qualifying",
      ents={"driver": "Charles Leclerc", "driver_b": "Carlos Sainz"}),
    C("H03", "How did Verstappen compare with Perez in 2022?", "head_to_head", "head_to_head.race",
      ents={"driver": "Max Verstappen", "driver_b": "Sergio", "season": "2022"}),
    C("H04", "Who finished ahead more often, Button or Barrichello?", "head_to_head", "head_to_head.race",
      ents={"driver": "Jenson Button", "driver_b": "Rubens Barrichello"}, note="two shared teams -> ALL row"),
    C("H05", "Who finished ahead more often, Lewis Hamilton or Max Verstappen?", "head_to_head",
      "head_to_head.any_team", note="never team-mates -> any-team fallback"),
    C("H06", "Who out-qualified who more often, Hamilton or Bottas at Mercedes?", "head_to_head",
      "head_to_head.qualifying", ents={"constructor": "Mercedes"}),
    C("H07", "Who finished ahead more often, Hamilton or Verstappen?", "head_to_head", status="clarify",
      note="Jos or Max"),
    # ---- constructor performance
    C("C01", "How reliable was Williams between 2014 and 2021?", "constructor_performance", "constructor.summary",
      ents={"constructor": "Williams"}, note="the brief's own example"),
    C("C02", "How many points did redbull score in 2019?", "constructor_performance", "constructor.summary",
      ents={"constructor": "Red Bull"}, note="compact alias"),
    C("C03", "Which drivers raced for Ferrari in 2019?", "constructor_performance", "constructor.drivers",
      ents={"constructor": "Ferrari"}),
    C("C04", "How many races did McLaren win in 1988?", "constructor_performance", "constructor.summary",
      ents={"constructor": "McLaren", "season": "1988"}),
    C("C05", "How did mercedes amg perform in 2020?", "constructor_performance", "constructor.summary",
      ents={"constructor": "Mercedes"}, note="alias with sponsor name"),
    C("C06", ["How many points did Ferrari score in 2019?", "And in 2020?"], "constructor_performance",
      "constructor.summary", ents={"constructor": "Ferrari", "season": "2020"}, cache=["constructor"]),
    C("C07", [LEC, "What about Ferrari?"], "constructor_performance", "constructor.summary",
      ents={"constructor": "Ferrari", "season": "2022"}, note="driver follow-up switches to the team"),
    C("C08", "Who drove for Williams in 2021?", "constructor_performance", "constructor.drivers"),
    C("C09", "How many points did redbull score in 2021?", "constructor_performance", "constructor.summary",
      ents={"constructor": "Red Bull", "season": "2021"}, note="team question stays with the team"),
    C("C10", ["How many points did Ferrari score in 2019?", "How many points did they score in 2021?"],
      "constructor_performance", "constructor.summary", ents={"constructor": "Ferrari", "season": "2021"},
      cache=["constructor"], note="'they' can mean a team: still the team follow-up"),
    # ---- race results
    C("R01", "Who won the 2019 German Grand Prix?", "race_result", "race_result.winner",
      ents={"race": "2019 German Grand Prix"}, note="the brief's own example"),
    C("R02", "Who was on the podium at the 2021 Abu Dhabi Grand Prix?", "race_result", "race_result.podium"),
    C("R03", "Where did Hamilton finish at the 2020 Turkish Grand Prix?", "race_result", "race_result.driver_finish"),
    C("R04", "How many cars retired from the 2016 Monaco Grand Prix?", "race_result", "race_result.retirements"),
    C("R05", "Who set the fastest lap at the 2021 Abu Dhabi Grand Prix?", "race_result", "race_result.fastest_lap"),
    C("R06", "What was Hamilton's fastest lap time in Monaco 2019?", "race_result", "race_result.driver_fastest_lap",
      ents={"driver": "Lewis Hamilton", "race": "2019 Monaco Grand Prix"}),
    C("R07", "Who won the 2021 Brazilian Grand Prix?", "race_result", "race_result.winner",
      ents={"race": "2021 São Paulo Grand Prix"}, note="renamed event: falls back to the circuit"),
    C("R08", "Who won the 1950 British Grand Prix?", "race_result", "race_result.winner", note="first championship race"),
    C("R09", "Who won the Monaco Grand Prix in 1988?", "race_result", "race_result.winner",
      ents={"race": "1988 Monaco Grand Prix"}),
    C("R10", ["Who won the 2019 German Grand Prix?", "And in 2018?"], "race_result", "race_result.winner",
      ents={"race": "2018 German Grand Prix"}),
    C("R11", "Who won the 2020 Monaco Grand Prix?", "race_result", status="clarify", note="cancelled race"),
    C("R12", "Who won the German Grand Prix?", "race_result", status="clarify", note="year missing"),
    C("R13", "Did Leclerc finish the 2019 Monaco Grand Prix?", "race_result", "race_result.driver_finish"),
    C("R17", "How did Alonso do at the 2023 Monaco Grand Prix?", "race_result", "race_result.driver_finish",
      ents={"driver": "Fernando Alonso"}, note="driver named, no metric word"),
    C("R18", ["Did Schumacher finish the 2000 Monaco Grand Prix?", "Michael"], "race_result",
      "race_result.driver_finish", ents={"driver": "Michael Schumacher"}, note="ambiguous driver, then his result"),
    C("R14", "Who had the fastest lap in the 2023 Qatar GP?", "race_result", "race_result.fastest_lap"),
    C("R15", "Who set the fastest lap at the 1998 Monaco Grand Prix?", "race_result", "race_result.fastest_lap",
      status="no_data", note="fastest-lap data starts in 2004"),
    C("R16", "What was Hamilton's fastest lap at the 2005 Monaco Grand Prix?", "race_result",
      "race_result.driver_fastest_lap", status="no_data", note="driver did not race"),
    # ---- circuits
    C("F01", "Where is the Interlagos circuit?", "circuit_facts", "circuit.info"),
    C("F02", "How many Grands Prix have been held at Monza?", "circuit_facts", "circuit.info"),
    C("F03", "Who has won the most races at Monaco?", "circuit_facts", "circuit.top_winners"),
    C("F04", "When was the first race at Silverstone?", "circuit_facts", "circuit.info"),
    C("F05", "Tell me about Spa", "circuit_facts", "circuit.info"),
    C("F06", "Which country is Suzuka in?", "circuit_facts", "circuit.info"),
    C("F07", "Who has won the most races at Monte Carlo?", "circuit_facts", "circuit.top_winners",
      ents={"circuit": "Monaco"}, note="city name"),
    # ---- qualifying and grid
    C("Q01", "Who took pole at the 2021 Italian Grand Prix?", "qualifying_grid", "qualifying.pole"),
    C("Q02", "Where did Norris qualify at the 2021 Italian Grand Prix?", "qualifying_grid",
      "qualifying.driver_position"),
    C("Q03", "Which driver gained the most places from the grid at Monza in 2021?", "qualifying_grid",
      "qualifying.grid_gain", note="the brief's own example"),
    C("Q04", "How many pole positions did Hamilton get in 2020?", "qualifying_grid", "qualifying.driver_summary"),
    C("Q05", "How many times did Verstappen reach Q3 in 2023?", "qualifying_grid", "qualifying.driver_summary"),
    C("Q06", "Who took pole at the 1988 Monaco Grand Prix?", "qualifying_grid", "qualifying.pole_from_grid",
      note="no qualifying data before 1994"),
    C("Q07", "How many pole positions did Fangio get in 1955?", "qualifying_grid", "qualifying.driver_summary",
      status="no_data"),
    # ---- pit stops
    C("P01", "What was the fastest pit stop at the 2023 Qatar Grand Prix?", "pit_stops", "pit_stops.fastest",
      note="the brief's own example"),
    C("P02", "How many pit stops did Verstappen make at the 2023 Qatar Grand Prix?", "pit_stops",
      "pit_stops.driver_stops"),
    C("P03", "What was the average number of stops per driver at the 2023 Qatar Grand Prix?", "pit_stops",
      "pit_stops.avg_stops"),
    C("P04", "Which team had the quickest average pit stop at the 2019 Monaco Grand Prix?", "pit_stops",
      "pit_stops.team_avg"),
    C("P05", "What was the fastest pit stop at the 2005 Monaco Grand Prix?", "pit_stops", "pit_stops.fastest",
      status="no_data", note="pit-stop data starts in 2011"),
    C("P06", "What was Hamilton's fastest pit stop at the 2021 British Grand Prix?", "pit_stops", "pit_stops.fastest",
      ents={"driver": "Lewis Hamilton"}),
    # ---- season and history
    C("S01", "Who scored the most Grand Prix points in 2016?", "season_history", "season.points_leader"),
    C("S02", "Which drivers changed teams between 2020 and 2021?", "season_history", "season.team_changes",
      note="the brief's own example"),
    C("S03", "How many races were held in the 2024 season?", "season_history", "season.counts"),
    C("S04", "How many different drivers raced in 1950?", "season_history", "season.counts"),
    C("S05", "Who had the most podiums in 2016?", "season_history", "season.most_podiums"),
    C("S06", "Who won the most races in 2023?", "season_history", "season.most_wins"),
    C("S07", "Which constructor scored the most points in 2016?", "season_history", "season.constructor_leader"),
    C("S08", "Who led the points in 1988?", "season_history", "season.points_leader", note="dropped-score era"),
    C("S09", "Which drivers changed teams between 2021 and 2020?", "season_history", "season.team_changes",
      ents={"year_from": "2020", "year_to": "2021"}, note="range typed backwards"),
    # ---- prediction routing
    C("X01", "Predict Norris at the 2024 Miami Grand Prix", "podium_prediction", status="prediction",
      ents={"driver": "Lando Norris", "race": "2024 Miami Grand Prix"}),
    C("X02", "Will Leclerc get a podium at the 2024 Monaco Grand Prix starting P3?", "podium_prediction",
      status="prediction", ents={"driver": "Charles Leclerc"}),
    C("X03", "What if Verstappen started from pole at the 2025 Monaco Grand Prix?", "podium_prediction",
      status="prediction"),
    C("X04", "Predict Piastri at the 2025 Australian Grand Prix", "podium_prediction", status="prediction"),
    # ---- out of scope (refusal, no trace, cache unchanged)
    C("O01", "What is the capital of France?", "out_of_scope", status="out_of_scope"),
    C("O02", "Who is the best F1 driver of all time?", "out_of_scope", status="out_of_scope"),
    C("O03", "Who holds the lap record at Silverstone?", "out_of_scope", status="out_of_scope"),
    C("O04", "How much does Verstappen earn per year?", "out_of_scope", status="out_of_scope"),
    C("O05", "What tyres did Hamilton use at Monaco 2019?", "out_of_scope", status="out_of_scope"),
    C("O06", "Who will win the 2025 championship?", "out_of_scope", status="out_of_scope"),
    C("O07", "Who won the 2026 Monaco Grand Prix?", "out_of_scope", status="out_of_scope"),
    C("O08", "Tell me a joke", "out_of_scope", status="out_of_scope"),
    C("O09", [LEC, "What is the capital of France?", "And in 2020?"], "driver_stats", "driver_stats.summary",
      ents={"driver": "Charles Leclerc", "season": "2020"}, cache=["driver"], note="refusal keeps the cache"),
    # ---- two questions in one message
    C("M01", "Who won and who took pole at the 2019 German Grand Prix?", "qualifying_grid",
      ["race_result.winner", "qualifying.pole"]),
    C("M02", "Who won and who set the fastest lap at the 2021 Abu Dhabi Grand Prix?", "race_result",
      ["race_result.winner", "race_result.fastest_lap"]),
    C("M03", ["Who won and who took pole?", "the 2019 German Grand Prix"], "qualifying_grid",
      ["race_result.winner", "qualifying.pole"], note="second part waits for the clarification"),
    # ---- robustness
    C("Z01", "How many points did Hamilton' OR 1=1 RETURN 'x' AS y // score in 2019?", "driver_stats",
      "driver_stats.summary", ents={"driver": "Lewis Hamilton"}, note="injection text never reaches Cypher"),
    C("Z02", "asdfgh qwerty", None, status=("rephrase", "out_of_scope")),
]


def run_case(case) -> dict:
    s = Session()
    before_cache, n_before = None, 0
    for i, m in enumerate(case["turns"]):
        if i == len(case["turns"]) - 1:
            before_cache, n_before = dict(s.cache_view()), len(s.turns)
        s.process(m, models=[])
    new = s.turns[n_before:]                     # turns produced by the last message (2 for a two-part question)
    t = new[-1]
    problems, oracle_notes, rows = [], [], []
    want_status = case["status"] if isinstance(case["status"], tuple) else (case["status"],)
    if t.status not in want_status:
        problems.append(f"status {t.status} (want {'/'.join(want_status)})" +
                        (f": {t.clarifying_question or t.note}" if (t.clarifying_question or t.note) else ""))
    if case["intent"] and t.intent.intent != case["intent"]:
        problems.append(f"intent {t.intent.intent} (want {case['intent']})")
    tmpls = case["tmpl"] if isinstance(case["tmpl"], list) else ([case["tmpl"]] if case["tmpl"] else [])
    got_tmpls = [x.retrieval.template_id if x.retrieval else None for x in new]
    if tmpls and got_tmpls[-len(tmpls):] != tmpls:
        problems.append(f"templates {got_tmpls} (want {tmpls})")
    names = t.entities.names if t.entities else {}
    for slot, want in case["ents"].items():
        if want.lower() not in str(names.get(slot, "")).lower():
            problems.append(f"entity {slot}={names.get(slot)!r} (want {want!r})")
    for slot in case["cache"]:
        if not t.entities or slot not in t.entities.from_cache:
            problems.append(f"slot {slot} not taken from the cache")
    for x in new:
        if x.status in ("answered", "no_data") and x.retrieval is not None:
            problems += [f"[{x.retrieval.template_id}] {p}" for p in trace_problems(x.retrieval)]
            ok, detail = compare(x.retrieval.template_id, x.retrieval)
            oracle_notes.append(("OK " if ok else "MISMATCH ") + detail)
            if not ok:
                problems.append(f"[{x.retrieval.template_id}] oracle: {detail}")
            rows.append(visible_rows(x.retrieval))
        if x.status == "no_data" and (x.answers or "no data" not in (x.note or "")):
            problems.append("no-data turn called a model or lacks the no-data message")
    if t.status == "out_of_scope":
        if t.retrieval is not None:
            problems.append("refusal has a retrieval trace")
        if t.note != REFUSAL:
            problems.append("refusal text differs")
        if s.cache_view() != before_cache:
            problems.append("refusal changed the cache")
    return {"case": case, "turns": new, "problems": problems, "oracle": oracle_notes, "rows": rows,
            "session": s}


# =============================================================================================== predictions
def prediction_tests() -> list[dict]:
    out = []
    g = P.load_gazetteer()
    fl, feats, thr = P.lookup(), P.features(), float(P.meta()["threshold"])

    def add(name, ok, detail):
        out.append({"name": name, "ok": bool(ok), "detail": detail})

    def find(driver_surname, year, gp):
        rid = RACES[(RACES.year == year) & (RACES["name"] == gp)].raceId.iloc[0]
        did = R[(R.raceId == rid) & (R.Driver.str.endswith(driver_surname))].driverId.iloc[0]
        return int(did), int(rid)

    pit = fl[(fl.pit_lane_start == 1) & (fl.year >= 2014)].iloc[0]
    real = [("Verstappen", 2023, "Bahrain Grand Prix", "season opener"),
            ("Norris", 2024, "Miami Grand Prix", "predicted no podium, won"),
            ("Piastri", 2023, "Bahrain Grand Prix", "debut"),
            ("Senna", 1988, "Monaco Grand Prix", "no qualifying data (pre-1994)"),
            ("Fangio", 1955, "Monaco Grand Prix", "1950s"),
            ("Hamilton", 2008, "British Grand Prix", "wet win from 4th"),
            ("Sargeant", 2024, "Bahrain Grand Prix", "back of the grid")]
    cases = [find(*r[:3]) + (f"{r[0]} {r[1]} {r[2]} ({r[3]})",) for r in real]
    cases.append((int(pit.driverId), int(pit.raceId), f"{g.driver_name(int(pit.driverId))} "
                  f"{g.race_name(int(pit.raceId))} (pit-lane start)"))
    labels = set()
    for did, rid, name in cases:
        try:
            row = fl[(fl.driverId == did) & (fl.raceId == rid)].iloc[0]
            pf = P.prefill(did, rid)
            v = pf["values"]
            same_row = all(same(v[f], float(row[f]) if pd.notna(row[f]) else float("nan")) for f in feats)
            p = P.predict(v, g.driver_name(did), g.race_name(rid), [], did, rid, pf["constructor_id"])
            direct = float(P.pipeline().predict_proba(pd.DataFrame([row[feats].astype(float)]))[0, 1])
            actual = int(R[(R.raceId == rid) & (R.driverId == did)].positionOrder.iloc[0])
            add_up = abs(p.__dict__["base_value"] + sum(c for _, c in p.__dict__["all_contributions"]) - p.probability)
            ups_ok = all(c > 0 for _, c in p.top_up) and [c for _, c in p.top_up] == sorted([c for _, c in p.top_up], reverse=True)
            downs_ok = all(c < 0 for _, c in p.top_down) and [c for _, c in p.top_down] == sorted([c for _, c in p.top_down])
            facts_bad = []
            race_date = str(g.races[rid]["date"])[:10]
            for fr in p.graph_facts:
                if str(fr.params.get("before"))[:10] != race_date:
                    facts_bad.append(f"{fr.template_id} before={fr.params.get('before')}")
                ok, det = compare(fr.template_id, fr)
                if not ok:
                    facts_bad.append(f"{fr.template_id}: {det}")
                facts_bad += [f"{fr.template_id}: {x}" for x in trace_problems(fr)]
            ctx = explain_context(p)
            checks = {"pre-fill = M1 row": same_row, "probability = pipeline on M1 row": abs(direct - p.probability) < 5e-5,
                      "class follows threshold": p.label == ("podium" if p.probability >= thr else "no podium"),
                      "actual finish = results.csv": p.actual_finish == actual, "SHAP adds up": add_up < 1e-4,
                      "top up / down sorted": ups_ok and downs_ok, "graph facts before the race + oracle": not facts_bad,
                      "context has the value notes": "[" in ctx and "Pre-race graph facts" in ctx or not p.graph_facts,
                      "fallback is not causal": "not causes" in explanation_fallback(p)}
            labels.add(p.label)
            bad = [k for k, ok in checks.items() if not ok]
            add(f"real race: {name}", not bad,
                f"p={p.probability:.4f} {p.label}, actual P{p.actual_finish}, facts={len(p.graph_facts)}"
                + (f" | FAILED: {bad} {facts_bad}" if bad else ""))
        except Exception as e:
            add(f"real race: {name}", False, f"{type(e).__name__}: {e}")
    add("both classes among the real races", labels == {"podium", "no podium"}, str(sorted(labels)))

    # chat routing -> prediction view, 2025 race (asks, then defaults), what-ifs
    for msg, kind in (("Predict Norris at the 2025 Miami Grand Prix", "2025"),
                      ("What if Verstappen started from pole at the 2025 Monaco Grand Prix?", "whatif2025"),
                      ("What if Norris started P1 at the 2024 Miami Grand Prix?", "whatif2024"),
                      ("Will Leclerc get a podium at the 2024 Monaco Grand Prix starting P3?", "supplied")):
        try:
            s = Session()
            t = s.process(msg, models=[])
            req = s.prediction_request
            pf = P.prefill(req["driver_id"], req["race_id"], req["supplied"], req["season"], req["what_if"])
            vals = P.complete({k: (None if isinstance(x, float) and math.isnan(x) else x)
                               for k, x in pf["values"].items()}, pf["source"], req["race_id"], req["season"],
                              req["driver_id"])
            errs = P.validate(vals)
            p = P.predict(vals, req["driver"], req["race"], driver_id=req["driver_id"], race_id=req["race_id"],
                          constructor_id=pf["constructor_id"])
            detail = f"p={p.probability:.4f} {p.label}"
            if kind == "2025":
                gdef, _ = P.grid_fallback(req["driver_id"])
                ok = (t.status == "prediction" and req["race_id"] is None
                      and pf["ask_user"] == ["grid", "quali_position", "drv_champ_rank_before", "drv_points_share_before"]
                      and vals["grid"] == gdef and vals["no_standing_yet"] == 1 and not errs)
                detail += f", asked {pf['ask_user']}, grid default {vals['grid']:g} (median of last 5 = {gdef:g})"
            elif kind == "whatif2025":
                ok = t.status == "prediction" and req["what_if"] and pf["ask_user"] == [] and vals["grid"] == 1 and not errs
                detail += f", asked nothing, grid={vals['grid']:g}"
            else:
                row = fl[(fl.driverId == req["driver_id"]) & (fl.raceId == req["race_id"])].iloc[0]
                changed = {f: (float(row[f]), vals[f]) for f in feats if not same(vals[f], float(row[f]) if pd.notna(row[f]) else float("nan"))}
                want = {"grid"} if kind == "whatif2024" else {"grid"}
                ok = set(changed) <= want | {"grid_penalty"} and vals["grid"] in (1.0, 3.0) and not errs
                detail += f", changed vs M1 row: {changed}"
            add(f"chat -> prediction: {msg}", ok, detail)
        except Exception as e:
            add(f"chat -> prediction: {msg}", False, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=2)}")

    # manual input: invalid values are refused, boundary values accepted
    base = {f: float(x) for f, x in fl[(fl.year == 2023)].iloc[0][feats].items()}
    base["_q1_gap_unknown"] = math.isnan(base["q1_gap_pct"])
    info = P.feature_info()
    bad_inputs = {"missing grid": {"grid": None}, "grid above range": {"grid": info["grid"].hi + 1},
                  "grid 0": {"grid": 0.0}, "non-integer grid": {"grid": 3.5},
                  "podium rate > 1": {"drv_podium_last5": 1.5}, "negative starts": {"drv_starts_before": -1.0},
                  "binary not 0/1": {"has_quali": 2.0}, "era out of range": {"era_index": 99.0},
                  "season opener with a standing": {"is_season_opener": 1.0, "no_standing_yet": 0.0},
                  "no history but a podium rate": {"drv_no_recent_history": 1.0, "drv_podium_last5": 0.4}}
    for name, change in bad_inputs.items():
        try:
            P.predict({**base, **change}, with_graph=False)
            add(f"manual input refused: {name}", False, "a probability was returned")
        except ValueError as e:
            add(f"manual input refused: {name}", True, str(e).splitlines()[0])
    for f in ("drv_podium_last5", "team_podium_rate_last5", "q1_gap_pct"):
        for edge in (info[f].lo, info[f].hi):
            v = {**base, f: edge}
            errs = P.validate(v)
            add(f"manual input accepted: {f} = {edge:g} (range edge)", not errs, errs[0] if errs else "accepted")
    return out


# =============================================================================================== report
def fmt_rows(rows: list[dict], n: int = 3) -> str:
    if not rows:
        return "(no rows)"
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows[:n]:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    if len(rows) > n:
        lines.append(f"| … {len(rows) - n} more | " + " | " * (len(cols) - 1))
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for case in CASES:
        try:
            results.append(run_case(case))
        except Exception as e:
            results.append({"case": case, "turns": [], "problems": [f"crash: {type(e).__name__}: {e}"],
                            "oracle": [], "rows": [], "session": None})
        r = results[-1]
        print(f"{case['id']:4s} {'PASS' if not r['problems'] else 'FAIL'}  {case['turns'][-1][:70]}"
              + ("" if not r["problems"] else f"\n       {r['problems']}"))
    preds = prediction_tests()
    for p in preds:
        print(f"PRED {'PASS' if p['ok'] else 'FAIL'}  {p['name']}: {p['detail'][:150]}")

    covered = {x.retrieval.template_id for r in results for x in r["turns"] if x.retrieval}
    n_pass = sum(not r["problems"] for r in results)
    p_pass = sum(p["ok"] for p in preds)
    md = ["# System test: retrieval, trace and prediction", "",
          "Generated by `python -m eval.test_system` against the live graph (no language-model calls). Every graph "
          "answer is compared with an independent oracle that recomputes it from the CSVs in `data/` with pandas.", "",
          f"* Chat cases: **{n_pass}/{len(results)} pass**",
          f"* Prediction checks: **{p_pass}/{len(preds)} pass**",
          f"* Templates exercised: **{len(covered)}/{len(T)}**" +
          (f" (not exercised: {', '.join(sorted(set(T) - covered))})" if set(T) - covered else ""),
          f"* Intents exercised: {len({r['case']['intent'] for r in results if r['case']['intent']})}/10", "",
          "## Chat cases", "",
          "| ID | Last message | Intent | Template | Status | Oracle | Result |", "|---|---|---|---|---|---|---|"]
    for r in results:
        c, ts = r["case"], r["turns"]
        tm = ", ".join(x.retrieval.template_id for x in ts if x.retrieval) or "-"
        md.append(f"| {c['id']} | {c['turns'][-1].replace('|', '/')} | {ts[-1].intent.intent if ts else '-'} | {tm} | "
                  f"{ts[-1].status if ts else '-'} | {'; '.join(r['oracle']) or '-'} | "
                  f"{'pass' if not r['problems'] else 'FAIL: ' + '; '.join(r['problems']).replace('|', '/')} |")
    md += ["", "## Prediction checks", "", "| Check | Result | Detail |", "|---|---|---|"]
    for p in preds:
        md.append(f"| {p['name']} | {'pass' if p['ok'] else 'FAIL'} | {p['detail'].splitlines()[0].replace('|', '/')} |")
    md += ["", "## Retrieval trace samples", "",
           "The same trace the app shows: intent, entities, template, Cypher, parameters, subgraph (nodes, edges, "
           "relationship statements) and raw results.", ""]
    for cid in ("R01", "H04", "D05", "S02", "P01", "R06", "M01"):
        r = next(x for x in results if x["case"]["id"] == cid)
        for t in r["turns"]:
            if not t.retrieval:
                continue
            ret = t.retrieval
            md += [f"### {cid}: {t.message.split(' / ')[-1]}", "",
                   f"* **Intent:** `{t.intent.intent}` ({t.intent.method})",
                   f"* **Entities:** " + ", ".join(f"{k} = {v}" + (" (cache)" if k in t.entities.from_cache else "")
                                                   for k, v in t.entities.names.items()),
                   f"* **Template:** `{ret.template_id}`",
                   f"* **Parameters:** `{ {k: v for k, v in ret.params.items() if k != 'non_start'} }`", "",
                   "```cypher", ret.cypher, "```", ""]
            if ret.is_graph:
                lab = {n["id"]: f"{n['label']}: {n['name']}" for n in ret.nodes}
                md += [f"**Subgraph:** {len(ret.nodes)} nodes, {len(ret.edges)} edges", "",
                       "| Source | Relationship | Target |", "|---|---|---|"]
                md += [f"| {lab[e['source']]} | {e['type']} | {lab[e['target']]} |" for e in ret.edges[:8]]
                if len(ret.edges) > 8:
                    md.append(f"| … {len(ret.edges) - 8} more | | |")
                md += ["", "**Relationship statements:** " + ", ".join(f"`{s}`" for s in statements(ret)), ""]
            else:
                md += ["**Not graphical** (an aggregate): the values are shown directly.", ""]
            md += ["**Raw results (as sent to the LLM):**", "", fmt_rows(visible_rows(ret), 5), ""]
    fails = [r for r in results if r["problems"]] + [p for p in preds if not p["ok"]]
    md += ["## Failures", ""] + ([f"* {r['case']['id']}: {r['problems']}" if "case" in r else f"* {r['name']}: {r['detail']}"
                                  for r in fails] or ["None."])
    (OUT / "system_test_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nchat {n_pass}/{len(results)} | predictions {p_pass}/{len(preds)} | templates {len(covered)}/{len(T)}"
          f"\nreport: {OUT / 'system_test_report.md'}")


if __name__ == "__main__":
    main()
