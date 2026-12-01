"""
Member 2 - podium prediction explainer (Section 4).

* Loads the SAVED Milestone 1 pipeline (gap imputer + scaler + random forest) from artifacts/podium_model.pkl.
  Nothing is refitted here.
* Pre-race features: artifacts/feature_lookup.parquet holds the Milestone 1 feature rows for every
  (race, driver) 1950-2024, computed from the Milestone 1 CSVs with the Milestone 1 leakage rules
  (only information available before the race: grid, qualifying, standings/form before the race ...).
  The graph is NOT extended for standings.
* Order of filling a feature row (same as M1): collect values (user / lookup / history estimate) ->
  apply_m1_fill_rules() on what is still missing (default + its flag) -> only q1_gap_pct may stay blank
  (the pipeline's GapImputer fills it) -> predict_proba.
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
                              "Driver standing after the previous round. With no standing yet (always at a "
                              "season opener) M1 sets it to the number of starters."),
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
            if f == "grid_penalty" and errors:       # follows from grid / qualifying: reported there
                continue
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
        errors += _rule_conflicts(values)
    return errors


def _rule_conflicts(v: dict) -> list[str]:
    """Combinations the M1 fill rules never produce (the model never saw them): a flag says 'no data'
    but the value it governs is not the M1 default."""
    lab = lambda f: feature_info()[f].label
    out = []
    if v["is_season_opener"] == 1 and v["no_standing_yet"] == 0:
        out.append(f"{lab('no_standing_yet')}: must be yes at a season opener.")
    if v["no_standing_yet"] == 1 and (v["drv_champ_rank_before"] != v["field_size"] or v["drv_points_share_before"] != 0):
        out.append(f"{lab('no_standing_yet')} is yes, so the championship position must equal the number of "
                   f"starters ({v['field_size']:g}) and the points share must be 0 (M1 rule).")
    if v["drv_no_recent_history"] == 1 and (v["drv_podium_last5"] != 0 or v["teammate_gap_missing"] != 1):
        out.append(f"{lab('drv_no_recent_history')} is yes, so the podium rate must be 0 and "
                   f"'{lab('teammate_gap_missing')}' must be yes (M1 rule).")
    if v["teammate_gap_missing"] == 1 and v["teammate_gap_last5"] != 0:
        out.append(f"{lab('teammate_gap_missing')} is yes, so the team-mate gap must be 0 (M1 rule).")
    if v["team_no_recent_history"] == 1 and (v["team_podium_rate_last5"] != 0 or v["team_mech_dnf_rate_last5"] != 0):
        out.append(f"{lab('team_no_recent_history')} is yes, so both team rates must be 0 (M1 rule).")
    if v["has_quali"] == 0 and (v["quali_position"] != v["grid"] or v["grid_penalty"] != 0):
        out.append(f"{lab('has_quali')} is no, so the qualifying position must equal the grid slot and the "
                   f"grid penalty must be 0 (M1 rule).")
    return out


# --------------------------------------------------------------------------- pre-fill
@lru_cache(maxsize=1)
def _results_small() -> pd.DataFrame:
    res = pd.read_csv(DATA_DIR / "results.csv", usecols=["raceId", "driverId", "constructorId"])
    races = pd.read_csv(DATA_DIR / "races.csv", usecols=["raceId", "date"])
    return res.merge(races, on="raceId")


@lru_cache(maxsize=1)
def _hist() -> pd.DataFrame:
    """The M1 lookup sorted by date: one row per car that actually started (M1 rules D2/D3 already applied)."""
    h = lookup().copy()
    h["date"] = pd.to_datetime(h["date"])
    return h.sort_values(["date", "raceId"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def _standings():
    """Official standings tables (data/), as M1 used them. Not in the graph: summing graph points would
    leave out sprints and other adjustments. -> (driver standings, constructor standings, races)."""
    races = pd.read_csv(DATA_DIR / "races.csv", usecols=["raceId", "year", "round", "date"])
    races["date"] = pd.to_datetime(races["date"])
    ds = pd.read_csv(DATA_DIR / "driver_standings.csv", usecols=["raceId", "driverId", "points", "position"])
    cs = pd.read_csv(DATA_DIR / "constructor_standings.csv", usecols=["raceId", "constructorId", "position"])
    return ds, cs, races


def _latest_race_counts() -> tuple[int, int]:
    """(cars that started, teams) in the latest race of the data."""
    h = _hist()
    last = h[h.raceId == h.iloc[-1]["raceId"]]
    return len(last), int(last.constructorId.nunique())


def estimate_from_history(driver_id: int, constructor_id: int | None, race_date, year: int,
                          rnd: int | None) -> tuple[dict, dict, int | None]:
    """Step 1 for a race that is NOT in the lookup (in practice 2025+): the pre-race features computed with
    the M1 definitions from the lookup's own rows (checked against the lookup: starts, driver and team
    last-5 podium rates and their flags match 100%) and from the official standings tables.
    Returns ({feature: value}, {feature: note}, constructor_id). A feature left out is filled by the M1 rules."""
    h = _hist()
    when = pd.Timestamp(race_date) if race_date is not None else h["date"].max() + pd.Timedelta(days=1)
    v, note = {}, {}
    drv = h[(h.driverId == driver_id) & (h.date < when)]
    if constructor_id is None and len(drv):
        constructor_id = int(drv.iloc[-1]["constructorId"])
    v["drv_starts_before"] = float(len(drv))                       # races the driver actually started
    note["drv_starts_before"] = "starts in the data before the race"
    win = drv[drv.year >= year - 1].tail(5)                        # last 5 starts, current or previous season
    if len(win):
        v["drv_podium_last5"] = float(win["podium"].mean())
        v["drv_no_recent_history"] = 0.0
        last = drv.iloc[-1]                                        # fiddly to recompute: latest lookup value
        v["teammate_gap_last5"] = float(last["teammate_gap_last5"])
        v["teammate_gap_missing"] = float(last["teammate_gap_missing"])
        note["teammate_gap_last5"] = note["teammate_gap_missing"] = "latest value in the data"
    if constructor_id is not None:
        team = h[(h.constructorId == constructor_id) & (h.date < when) & (h.year >= year - 1)]
        per_race = team.groupby("raceId").agg(d=("date", "first"), share=("podium", "mean")).sort_values("d").tail(5)
        if len(per_race):
            v["team_podium_rate_last5"] = float(per_race["share"].mean())   # mean share of its cars on the podium
            v["team_no_recent_history"] = 0.0
            # "mechanical" is M1's own status mapping (D9): take the latest lookup value for the team
            v["team_mech_dnf_rate_last5"] = float(team.iloc[-1]["team_mech_dnf_rate_last5"])
            note["team_mech_dnf_rate_last5"] = "latest value in the data"
    # standings: official tables after the previous round of the SAME season (M1 standings are same-season
    # only); a season opener has no standing (true value). For a race whose round is unknown (2025+) there is
    # no same-season table: nothing is set here, so the M1 rules give "no standing yet" unless the user types
    # the championship position. Last season's final table is never used (different meaning).
    ds, cs, races = _standings()
    if rnd == 1:
        v["no_standing_yet"] = 1.0
    elif rnd is not None:
        prev = races[(races.year == year) & (races["round"] == rnd - 1)]
        note_txt = "standings after the previous round"
        if len(prev):
            pid = int(prev.iloc[0]["raceId"])
            d = ds[(ds.raceId == pid) & (ds.driverId == driver_id)]
            lead = ds.loc[ds.raceId == pid, "points"].max()
            if len(d):
                v["drv_champ_rank_before"] = float(d.iloc[0]["position"])
                v["drv_points_share_before"] = float(d.iloc[0]["points"] / lead) if lead > 0 else 0.0
                v["no_standing_yet"] = 0.0
                note["drv_champ_rank_before"] = note["drv_points_share_before"] = note_txt
            c = cs[(cs.raceId == pid) & (cs.constructorId == constructor_id)]
            if len(c):
                v["team_champ_rank_before"] = float(c.iloc[0]["position"])
                note["team_champ_rank_before"] = note_txt
    return v, note, constructor_id


def _missing(vals: dict, f: str) -> bool:
    v = vals.get(f)
    return v is None or (isinstance(v, float) and math.isnan(v))


QUALI_FROM_USER = ("grid", "quali_position")       # only the user knows them for a race outside the data
# important features that cannot be fetched for a race outside the data: asked for, optional
STANDING_FROM_USER = ("drv_champ_rank_before", "drv_points_share_before")


def grid_fallback(driver_id: int | None, race_date=None) -> tuple[float | None, str]:
    """Default grid slot when the user cannot give one (M1 has no grid default): the median of the driver's
    last 5 grid slots before the race; no history -> None (the middle of the field is used)."""
    if driver_id is None:
        return None, ""
    h = _hist()
    drv = h[h.driverId == driver_id]
    if race_date is not None:
        drv = drv[drv.date < pd.Timestamp(race_date)]
    last = drv[drv.grid > 0].tail(5)
    if not len(last):
        return None, ""
    return float(round(last.grid.median())), "default: median of the driver's last 5 grid slots"


def apply_m1_fill_rules(vals: dict, source: dict, year: int | None, n_teams: int | None = None,
                        grid_default: float | None = None, fill_grid: bool = False) -> None:
    """Step 2 of the order: the Milestone 1 predict_podium() fill rules, run on whatever is still missing.
    Each default is set together with its matching flag. The rules were checked against
    artifacts/feature_lookup.parquet (built by the M1 pipeline): every flagged row follows them.
    q1_gap_pct is left blank for the pipeline's GapImputer, as in M1. grid / quali_position get no M1 default; with
    fill_grid=True (a what-if, or the user was asked and left it blank) the grid gets grid_default, else the
    middle of the field.
    A value the user typed is never overwritten; a value implied by a flag overrides data/estimates."""
    def put(f, v):                                   # fill only if still missing
        if _missing(vals, f):
            vals[f], source[f] = float(v), "default"

    def force(f, v):                                 # value implied by a flag
        if source.get(f) != "user" and (_missing(vals, f) or vals[f] != float(v)):
            vals[f], source[f] = float(v), "default"

    year = year or int(lookup()["year"].max())
    field_latest, teams_latest = _latest_race_counts()
    # context
    put("era_index", era_for_year(year))
    put("is_season_opener", 0)
    # grid
    put("field_size", field_latest)
    put("pit_lane_start", 0)
    # qualifying (one known slot gives the other: no penalty assumed)
    # DIFFERENCE FROM M1 (documented in the report): M1's predict_podium() sets has_quali = 0 whenever the
    # qualifying position is copied from the grid. We keep has_quali = 1 from 1994 on: every modern training
    # row has qualifying data, so has_quali = 0 in 2025 would look like a 1950s row to the model.
    put("has_quali", 1 if year >= 1994 else 0)
    if fill_grid and _missing(vals, "grid") and _missing(vals, "quali_position"):
        # what-if, or the user was asked and could not give it: a default grid slot (not an M1 rule)
        put("grid", grid_default if grid_default is not None else round(vals["field_size"] / 2))
    if _missing(vals, "grid") and not _missing(vals, "quali_position"):
        put("grid", vals["quali_position"] + (0 if _missing(vals, "grid_penalty") else vals["grid_penalty"]))
    if _missing(vals, "quali_position") and not _missing(vals, "grid"):
        put("quali_position", vals["grid"])
    if not _missing(vals, "grid"):
        if vals["has_quali"] == 0:
            force("quali_position", vals["grid"])
            force("grid_penalty", 0)
            vals["q1_gap_pct"] = float("nan")
        put("grid_penalty", max(0.0, vals["grid"] - vals["quali_position"]))
    # driver form
    if vals["is_season_opener"] == 1:
        force("no_standing_yet", 1)
    put("no_standing_yet", 1 if _missing(vals, "drv_champ_rank_before") else 0)
    if vals["no_standing_yet"] == 1:
        force("drv_champ_rank_before", vals["field_size"])
        force("drv_points_share_before", 0)
    put("drv_starts_before", 0)
    put("drv_no_recent_history", 1 if _missing(vals, "drv_podium_last5") else 0)
    if vals["drv_no_recent_history"] == 1:
        force("drv_podium_last5", 0)
        force("teammate_gap_missing", 1)
    put("teammate_gap_missing", 1 if _missing(vals, "teammate_gap_last5") else 0)
    if vals["teammate_gap_missing"] == 1:
        force("teammate_gap_last5", 0)
    put("drv_podium_last5", 0)
    # team form
    put("team_no_recent_history", 1 if _missing(vals, "team_podium_rate_last5") else 0)
    if vals["team_no_recent_history"] == 1:
        force("team_podium_rate_last5", 0)
        force("team_mech_dnf_rate_last5", 0)
    if vals["is_season_opener"] == 1:                        # M1: no team standing at an opener either
        force("team_champ_rank_before", n_teams or teams_latest)
    put("team_champ_rank_before", n_teams or teams_latest)   # no team standing: number of teams (M1)
    put("team_podium_rate_last5", 0)
    put("team_mech_dnf_rate_last5", 0)


def prefill(driver_id: Optional[int], race_id: Optional[int], supplied: dict | None = None,
            season: int | None = None, what_if: bool = False) -> dict:
    """-> {"values", "source": {feature: "user"|"data"|"estimate"|"derived"|"default"}, "notes", "row",
           "constructor_id", "race_date", "ask_user": [features the user must still give]}.

    Order (same as M1):
      1) collect values: given by the user; looked up (race in feature_lookup.parquet: all 21 values exactly as
         M1 computed them, nothing recomputed; a what-if replaces only what the user gives, e.g. the grid, and
         the grid penalty follows); or estimated from history (race not in the data, i.e. 2025+);
      2) apply_m1_fill_rules() on whatever is still missing (default + matching flag);
      3) q1_gap_pct may stay blank: the saved pipeline's GapImputer fills it;
      4) predict() calls predict_proba.
    What is asked ("ask_user"), only when there is no M1 row for this driver and race:
      * a normal prediction asks for the important features that cannot be fetched: grid / qualifying
        position and, unless it is a season opener or computed from the same season, the championship position
        and points share. They are left blank in the form; if the user leaves them blank the M1 defaults are
        used (complete());
      * a what-if asks nothing: everything still unknown gets its default at once (grid: grid_fallback()).
    A real row (race in the data) asks nothing either: M1's values, a what-if replaces only what it names."""
    supplied = {k: v for k, v in (supplied or {}).items() if v is not None}
    g = load_gazetteer()
    fl = lookup()
    vals = {f: float("nan") for f in features()}
    source = {f: "default" for f in features()}
    notes: dict[str, str] = {}
    row, constructor_id, race_date, year, rnd, n_teams = None, None, None, season, None, None
    # ---- 1) collect
    if race_id is not None and race_id in g.races:
        race = g.races[race_id]
        race_date, year, rnd = race["date"], race["year"], race["round"]
        vals["era_index"] = era_for_year(year)
        vals["is_season_opener"] = 1.0 if rnd == 1 else 0.0
        source["era_index"] = source["is_season_opener"] = "data"
        in_race = fl[fl.raceId == race_id]
        if len(in_race):                             # race in the data: its real field
            vals["field_size"], source["field_size"] = float(len(in_race)), "data"
            n_teams = int(in_race.constructorId.nunique())
    elif year is not None:
        vals["era_index"], source["era_index"] = era_for_year(year), "data"
    if driver_id is not None:
        rows = fl[(fl.driverId == driver_id) & (fl.raceId == race_id)] if race_id is not None else fl.iloc[0:0]
        if len(rows):                                # looked up: M1's own values, nothing recomputed
            row = rows.iloc[0]
            for f in features():
                vals[f] = float(row[f]) if pd.notna(row[f]) else float("nan")
                source[f] = "data"
            constructor_id = int(row["constructorId"])
        else:                                        # estimated from history with the M1 definitions
            if race_id is not None:                  # race in the data but the driver did not start it
                rs = _results_small()
                hit = rs[(rs.raceId == race_id) & (rs.driverId == driver_id)]
                constructor_id = int(hit.iloc[0]["constructorId"]) if len(hit) else None
            est, notes, constructor_id = estimate_from_history(driver_id, constructor_id, race_date,
                                                               year or int(fl["year"].max()) + 1, rnd)
            for f, v in est.items():
                vals[f], source[f] = v, "estimate"
    for f, v in supplied.items():                    # given by the user
        if f in vals:
            vals[f], source[f] = float(v), "user"
    if "quali_position" in supplied and "grid" not in supplied:
        # "qualified P5": grid = qualifying slot + the known penalty (0 if none is known)
        vals["grid"] = vals["quali_position"] + (0.0 if _missing(vals, "grid_penalty") else vals["grid_penalty"])
        source["grid"] = "derived"
    if ("grid" in supplied or "quali_position" in supplied) and "grid_penalty" not in supplied:
        vals["grid_penalty"] = float("nan")          # re-derived below: max(0, grid - qualifying position)
    # ---- 2) M1 fill rules on what is still missing; 3) q1_gap_pct may stay blank for the GapImputer
    gdef, gnote = grid_fallback(driver_id, race_date)
    apply_m1_fill_rules(vals, source, year, n_teams, gdef, fill_grid=what_if)
    if what_if and source["grid"] == "default" and gnote:
        notes["grid"] = gnote
    if ("grid" in supplied or "quali_position" in supplied) and source["grid_penalty"] == "default":
        source["grid_penalty"] = "derived"           # follows the user's slot, not a default
    vals["_q1_gap_unknown"] = bool(math.isnan(vals["q1_gap_pct"]))
    if "grid" in supplied and "quali_position" not in supplied and source["quali_position"] == "default":
        source["quali_position"] = "derived"         # = the grid slot the user gave (no penalty known)
    ask = []
    if row is None and not what_if:
        ask = [f for f in QUALI_FROM_USER if _missing(vals, f)]
        if vals["is_season_opener"] != 1 and all(source[f] == "default" for f in STANDING_FROM_USER):
            ask += list(STANDING_FROM_USER)          # no same-season table: ask, blank = "no standing yet"
            for f in STANDING_FROM_USER:
                vals[f], source[f] = float("nan"), "ask"
    if constructor_id is None and driver_id is not None:
        rs = _results_small()
        rs = rs[rs.driverId == driver_id]
        if race_date is not None:
            rs = rs[rs.date < race_date]
        if len(rs):
            constructor_id = int(rs.sort_values("date").iloc[-1]["constructorId"])
    return {"values": vals, "source": source, "notes": notes, "row": row, "constructor_id": constructor_id,
            "race_date": race_date, "ask_user": ask}


def complete(values: dict, source: dict, race_id: int | None = None, season: int | None = None,
             driver_id: int | None = None) -> dict:
    """The form's submit: blanks -> missing, then the M1 fill rules on what is still missing (same step 2 as
    prefill). If the user changed the grid or qualifying slot, the grid penalty follows (M1 rule). A value the
    user was asked for and left blank gets its default, so the prediction continues (grid: grid_fallback())."""
    vals = {f: (float("nan") if values.get(f) is None else float(values[f])) for f in features()}
    vals["_q1_gap_unknown"] = values.get("_q1_gap_unknown", math.isnan(vals["q1_gap_pct"]))
    src = dict(source)
    if "user" in (src.get("grid"), src.get("quali_position")) and src.get("grid_penalty") != "user":
        vals["grid_penalty"] = float("nan")
    if "user" in (src.get("drv_champ_rank_before"), src.get("drv_points_share_before")) \
            and src.get("no_standing_yet") != "user":
        vals["no_standing_yet"] = 0.0                # the user gave a championship position: a standing exists
        src["no_standing_yet"] = "derived"
        if src.get("drv_points_share_before") != "user" and src.get("drv_points_share_before") == "default":
            vals["drv_points_share_before"] = float("nan")   # unknown: user is asked for it by validate()
    g = load_gazetteer()
    year = g.races[race_id]["year"] if race_id in g.races else season
    in_race = lookup()[lookup().raceId == race_id] if race_id is not None else lookup().iloc[0:0]
    race_date = g.races[race_id]["date"] if race_id in g.races else None
    gdef, _ = grid_fallback(driver_id, race_date)
    apply_m1_fill_rules(vals, src, year, int(in_race.constructorId.nunique()) if len(in_race) else None,
                        gdef, fill_grid=True)
    source.update(src)                               # the caller sees which blanks became defaults
    vals["_q1_gap_unknown"] = bool(math.isnan(vals["q1_gap_pct"]))
    return vals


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
    row = pipeline()[0].transform(_frame(values)).values[0]     # blank Q1 gap filled by the M1 GapImputer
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
