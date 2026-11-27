"""
Member 2 - podium prediction explainer (Section 4).

* Loads the SAVED Milestone 1 pipeline (gap imputer + scaler + random forest) from artifacts/podium_model.pkl.
  Nothing is refitted here.
* Pre-race features: artifacts/feature_lookup.parquet holds the Milestone 1 feature rows for every
  (race, driver) 1950-2024, computed from the Milestone 1 CSVs with the Milestone 1 leakage rules
  (only information available before the race: grid, qualifying, standings/form before the race ...).
  The graph is NOT extended for standings.
* Probability + class with the Milestone 1 threshold (model_meta.json).
* Local explanation computed live for the scored row with the Milestone 1 setup: shap.TreeExplainer on the
  forest (values in probability units). LIME (LimeTabularExplainer on lime_train.parquet) is optional.
* Graph facts for the explanation: Cypher templates restricted to races strictly before the scored race.
"""
from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd

from contracts import Prediction, Retrieval

from .config import ARTIFACTS_DIR, DATA_DIR
from .gazetteer import load as load_gazetteer


# --------------------------------------------------------------------------- artifacts
@lru_cache(maxsize=1)
def meta() -> dict:
    return json.loads((ARTIFACTS_DIR / "model_meta.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def pipeline():
    import cloudpickle  # noqa: F401  (the M1 gap imputer was pickled by value with cloudpickle)
    with open(ARTIFACTS_DIR / "podium_model.pkl", "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def lookup() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / "feature_lookup.parquet")


@lru_cache(maxsize=1)
def ranges() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS_DIR / "feature_ranges.csv", index_col=0)


@lru_cache(maxsize=1)
def shap_global() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS_DIR / "shap_global.csv", index_col=0)


@lru_cache(maxsize=1)
def lime_train() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / "lime_train.parquet")


@lru_cache(maxsize=1)
def tree_explainer():
    import shap
    return shap.TreeExplainer(pipeline()[-1])


def features() -> list[str]:
    return list(meta()["features"])


# --------------------------------------------------------------------------- input design (form)
@dataclass
class FeatureInfo:
    label: str
    kind: str          # "int" | "float" | "binary" | "era"
    unit: str
    help: str
    lo: float          # hard limits = min/max seen in the M1 data (feature_ranges.csv)
    hi: float
    typical: tuple     # 1%-99% range, shown as guidance


_INFO = {
    "grid": ("Starting grid position", "int", "slot", "Grid slot after penalties (1 = pole)."),
    "pit_lane_start": ("Starts from the pit lane", "binary", "", "Yes if the car starts from the pit lane."),
    "field_size": ("Number of starters", "int", "cars", "Cars taking the start (20 in the current era)."),
    "quali_position": ("Qualifying position", "int", "place", "Classified qualifying position before penalties."),
    "has_quali": ("Qualifying session data exists", "binary", "",
                  "Yes for races with qualifying classification data (1994 onwards)."),
    "q1_gap_pct": ("Gap to fastest Q1 time", "float", "%",
                   "Percent slower than the fastest Q1 lap (0 = fastest). Tick 'unknown' to let the M1 "
                   "imputer estimate it from the qualifying position."),
    "grid_penalty": ("Grid places lost to penalties", "int", "places", "Grid position minus qualifying position, if positive."),
    "drv_champ_rank_before": ("Driver's championship position before the race", "int", "place",
                              "Driver standing after the previous round (season start: last season's)."),
    "drv_points_share_before": ("Driver's share of the leader's points", "float", "0-1",
                                "Driver points / championship leader's points before this race."),
    "no_standing_yet": ("No standing yet this season", "binary", "", "Yes at the first race of the driver's season."),
    "drv_podium_last5": ("Driver podium rate, last 5 races", "float", "0-1", "Share of the driver's last 5 starts that were podiums."),
    "drv_no_recent_history": ("Driver has no recent races", "binary", "", "Yes for debutants / long breaks."),
    "drv_starts_before": ("Career starts before this race", "int", "races", "Number of Grand Prix starts so far."),
    "teammate_gap_last5": ("Average finish gap to team-mate, last 5", "float", "places",
                           "Driver finish minus team-mate finish (negative = ahead of team-mate)."),
    "teammate_gap_missing": ("No team-mate comparison available", "binary", "", "Yes when there is no recent team-mate data."),
    "team_champ_rank_before": ("Team's championship position before the race", "int", "place",
                               "Constructor standing after the previous round."),
    "team_podium_rate_last5": ("Team podium rate, last 5 races", "float", "0-1", "Share of the team's last 5 races with a podium."),
    "team_mech_dnf_rate_last5": ("Team mechanical DNF rate, last 5 races", "float", "0-1",
                                 "Share of the team's recent entries that retired for mechanical reasons."),
    "team_no_recent_history": ("Team has no recent races", "binary", "", "Yes for a new team."),
    "is_season_opener": ("Season opener", "binary", "", "Yes for round 1."),
    "era_index": ("Regulation era", "era", "", "Rule era of the season (from the M1 era table)."),
}


@lru_cache(maxsize=1)
def feature_info() -> dict[str, FeatureInfo]:
    r = ranges()
    out = {}
    for f in features():
        label, kind, unit, help_ = _INFO[f]
        out[f] = FeatureInfo(label, kind, unit, help_, float(r.loc[f, "min"]), float(r.loc[f, "max"]),
                             (float(r.loc[f, "1%"]), float(r.loc[f, "99%"])))
    return out


def era_options() -> list[tuple[int, str]]:
    idx = meta()["era_to_index"]
    hi = feature_info()["era_index"].hi
    return [(i, name) for name, i in sorted(idx.items(), key=lambda kv: kv[1]) if i <= hi]


def era_for_year(year: int) -> int:
    for lo, hi, name in meta()["eras"]:
        if lo <= year <= hi:
            return int(min(meta()["era_to_index"][name], feature_info()["era_index"].hi))
    return int(feature_info()["era_index"].hi)


def validate(values: dict) -> list[str]:
    """-> list of error messages; empty list = valid. Missing or out-of-range -> refused."""
    errors = []
    info = feature_info()
    for f in features():
        v = values.get(f)
        fi = info[f]
        if f == "q1_gap_pct" and (v is None or (isinstance(v, float) and math.isnan(v))) \
                and values.get("_q1_gap_unknown"):
            continue
        if v is None or (isinstance(v, float) and math.isnan(v)):
            errors.append(f"{fi.label}: a value is required.")
            continue
        if fi.kind == "binary" and v not in (0, 1):
            errors.append(f"{fi.label}: must be yes (1) or no (0).")
        elif fi.kind in ("int", "era") and float(v) != int(v):
            errors.append(f"{fi.label}: must be a whole number.")
        elif not (fi.lo <= float(v) <= fi.hi):
            errors.append(f"{fi.label}: {v} is outside the valid range {fi.lo:g}-{fi.hi:g} {fi.unit}".strip() + ".")
    if not errors:
        if values["has_quali"] == 0 and values.get("q1_gap_pct") not in (None,) and \
                not (isinstance(values.get("q1_gap_pct"), float) and math.isnan(values["q1_gap_pct"])) \
                and values["q1_gap_pct"] > 0:
            errors.append("Gap to fastest Q1 time: only available when qualifying session data exists.")
        if values["pit_lane_start"] == 1 and values["grid"] < values["field_size"] - 5:
            errors.append("A pit-lane starter should have a grid position near the back of the field.")
    return errors


# --------------------------------------------------------------------------- pre-fill
@lru_cache(maxsize=1)
def _results_small() -> pd.DataFrame:
    res = pd.read_csv(DATA_DIR / "results.csv", usecols=["raceId", "driverId", "constructorId"])
    races = pd.read_csv(DATA_DIR / "races.csv", usecols=["raceId", "date"])
    return res.merge(races, on="raceId")


def _defaults() -> dict[str, float]:
    lt = lime_train()
    d = {f: float(lt[f].median()) for f in features()}
    d["field_size"] = float(meta()["field_default"])
    return d


def prefill(driver_id: Optional[int], race_id: Optional[int], supplied: dict | None = None) -> dict:
    """-> {"values": {feature: value}, "source": {feature: "user"|"data"|"default"}, "row": lookup row | None,
           "constructor_id", "race_date"}.  Features the user did not supply are flagged for the gray style."""
    supplied = supplied or {}
    g = load_gazetteer()
    fl = lookup()
    vals, source = _defaults(), {f: "default" for f in features()}
    row, constructor_id, race_date = None, None, None
    if race_id is not None and race_id in g.races:
        race = g.races[race_id]
        race_date = race["date"]
        vals["era_index"] = era_for_year(race["year"])
        vals["is_season_opener"] = 1.0 if race["round"] == 1 else 0.0
        source["era_index"] = source["is_season_opener"] = "data"
    if driver_id is not None:
        rows = fl[(fl.driverId == driver_id) & (fl.raceId == race_id)] if race_id is not None else fl.iloc[0:0]
        if len(rows):
            row = rows.iloc[0]
            for f in features():
                v = row[f]
                vals[f] = float(v) if pd.notna(v) else float("nan")
                source[f] = "data"
            constructor_id = int(row["constructorId"])
        else:
            # race not in the lookup (or no race given): carry the driver's most recent form forward
            hist = fl[fl.driverId == driver_id]
            if race_date is not None:
                hist = hist[hist.date < pd.Timestamp(race_date)]
            if len(hist):
                last = hist.sort_values("date").iloc[-1]
                for f in meta()["feature_groups"]["driver_form"] + meta()["feature_groups"]["team_form"]:
                    vals[f] = float(last[f]) if pd.notna(last[f]) else vals[f]
                    source[f] = "data"
                vals["drv_starts_before"] = float(last["drv_starts_before"]) + 1
                constructor_id = int(last["constructorId"])
    for f, v in supplied.items():
        if f in vals:
            vals[f] = float(v)
            source[f] = "user"
    if "quali_position" in supplied and "grid" not in supplied and source["grid"] != "user":
        vals["grid"] = float(supplied["quali_position"]) + vals.get("grid_penalty", 0)
    if "grid" in supplied and "quali_position" not in supplied and source["quali_position"] == "default":
        vals["quali_position"] = float(supplied["grid"])
    if "grid" in supplied or "quali_position" in supplied:
        vals["grid_penalty"] = max(0.0, vals["grid"] - vals["quali_position"])
    if source["has_quali"] == "default":
        year = g.races[race_id]["year"] if race_id in g.races else 2024
        vals["has_quali"] = 1.0 if year >= 1994 else 0.0
    if source["q1_gap_pct"] == "default" or vals["has_quali"] == 0:
        vals["q1_gap_pct"] = float("nan")          # let the M1 imputer estimate it from the qualifying position
    vals["_q1_gap_unknown"] = bool(math.isnan(vals["q1_gap_pct"]))
    if constructor_id is None and driver_id is not None:
        rs = _results_small()
        rs = rs[rs.driverId == driver_id]
        if race_date is not None:
            rs = rs[rs.date < race_date]
        if len(rs):
            constructor_id = int(rs.sort_values("date").iloc[-1]["constructorId"])
    return {"values": vals, "source": source, "row": row, "constructor_id": constructor_id, "race_date": race_date}


# --------------------------------------------------------------------------- predict + explain
def _frame(values: dict) -> pd.DataFrame:
    return pd.DataFrame([[values[f] if values.get(f) is not None else np.nan for f in features()]],
                        columns=features())


def shap_contributions(values: dict) -> tuple[float, list[tuple[str, float]]]:
    X = _frame(values)
    Xt = pipeline()[:-1].transform(X)
    ex = tree_explainer()
    sv = np.asarray(ex.shap_values(Xt))
    contrib = sv[0, :, 1] if sv.ndim == 3 else np.asarray(sv[1])[0]
    base = ex.expected_value[1] if np.ndim(ex.expected_value) else ex.expected_value
    return float(base), list(zip(features(), map(float, contrib)))


def lime_contributions(values: dict, num_features: int = 8) -> list[tuple[str, float]]:
    from lime.lime_tabular import LimeTabularExplainer
    lt = lime_train()
    ex = LimeTabularExplainer(lt.values, feature_names=features(), class_names=["no podium", "podium"],
                              discretize_continuous=True, random_state=meta().get("seed", 42), mode="classification")
    fn = lambda arr: pipeline().predict_proba(pd.DataFrame(arr, columns=features()))
    row = _frame(values).fillna(lt.median()).values[0]
    exp = ex.explain_instance(row, fn, num_features=num_features, labels=(1,))
    return [(name, float(w)) for name, w in exp.as_list(label=1)]


def graph_facts(driver_id: int | None, race_id: int | None, constructor_id: int | None) -> list[Retrieval]:
    """Pre-race facts from the graph: only races strictly before the scored race's date."""
    from contracts import Entities
    from .templates import params_for, run_template
    g = load_gazetteer()
    if race_id is None or race_id not in g.races or driver_id is None:
        return []
    race = g.races[race_id]
    before = race["date"]
    out = []
    v = {"driver": driver_id, "circuit": race["circuitId"]}
    out.append(run_template("driver_stats.at_circuit", params_for(v, {"before": before})))
    out.append(run_template("driver_stats.summary", params_for({"driver": driver_id, "season": race["year"]},
                                                               {"before": before})))
    if constructor_id is not None:
        out.append(run_template("constructor.summary",
                                params_for({"constructor": constructor_id, "year_from": race["year"] - 1,
                                            "year_to": race["year"]}, {"before": before})))
    return [r for r in out if r.rows]          # a failed query (graph offline) is simply left out


def predict(values: dict, driver: str = "manual input", race: str = "manual input",
            defaulted: list[str] | None = None, driver_id: int | None = None, race_id: int | None = None,
            constructor_id: int | None = None, with_graph: bool = True, top_k: int = 4) -> Prediction:
    errors = validate(values)
    if errors:
        raise ValueError("\n".join(errors))
    feats = {f: (float(values[f]) if values.get(f) is not None else float("nan")) for f in features()}
    proba = float(pipeline().predict_proba(_frame(feats))[0, 1])
    thr = float(meta()["threshold"])
    base, contrib = shap_contributions(feats)
    ups = sorted([c for c in contrib if c[1] > 0], key=lambda c: -c[1])[:top_k]
    downs = sorted([c for c in contrib if c[1] < 0], key=lambda c: c[1])[:top_k]
    actual = None
    if driver_id is not None and race_id is not None:
        fl = lookup()
        hit = fl[(fl.driverId == driver_id) & (fl.raceId == race_id)]
        if len(hit):
            actual = int(hit.iloc[0]["positionOrder"])
    facts = graph_facts(driver_id, race_id, constructor_id) if with_graph else []
    p = Prediction(driver=driver, race=race, features=feats, defaulted=list(defaulted or []),
                   probability=round(proba, 4), label="podium" if proba >= thr else "no podium",
                   threshold=round(thr, 4), top_up=ups, top_down=downs, actual_finish=actual, graph_facts=facts)
    p.__dict__["base_value"] = round(base, 4)        # expected value of the explainer (not in the contract)
    p.__dict__["all_contributions"] = contrib
    return p


def global_findings(n: int = 8) -> list[dict]:
    sg = shap_global().sort_values("mean_abs_shap", ascending=False).head(n)
    info = feature_info()
    out = []
    for f, r in sg.iterrows():
        d = r["direction_corr"]
        direction = "higher values push the probability up" if d > 0.2 else \
            "higher values push the probability down" if d < -0.2 else "no clear direction"
        out.append({"feature": f, "label": info[f].label, "mean_abs_shap": round(float(r["mean_abs_shap"]), 4),
                    "direction": direction})
    return out
