"""
Member 2 - graph retrieval layer (Section 2).

A library of parameterised Cypher templates over the UNCHANGED Milestone 2 schema:
  (Race)-[:AT_CIRCUIT]->(Circuit)        (Race)-[:IN_SEASON]->(Season)
  (Result)-[:FOR_RACE]->(Race)           (Result)-[:BY_DRIVER]->(Driver)
  (Result)-[:FOR_CONSTRUCTOR]->(Constructor)   (Result)-[:HAS_STATUS]->(Status)
  (Qualifying)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR]->(...)
  (PitStop)-[:FOR_RACE]->(Race)          (PitStop)-[:BY_DRIVER]->(Driver)

Rules followed by every template:
  * user text is never concatenated into Cypher - only $parameters (ids / years / dates)
  * named columns; every template ends with LIMIT or an aggregation (small context for the LLM)
  * columns starting with "_" are ids used to draw the subgraph; they are not sent to the LLM
  * the language model never writes Cypher

retrieve(intent, entities) -> contracts.Retrieval
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from contracts import Entities, Retrieval

from . import db

NON_START = ["Did not qualify", "Did not prequalify", "Withdrew"]   # same rule as M2 query 4
TIME = ("($season IS NULL OR {y} = $season) AND ($year_from IS NULL OR {y} >= $year_from) "
        "AND ($year_to IS NULL OR {y} <= $year_to)")
BEFORE = "($before IS NULL OR ra.date < date($before))"
CLASSIFIED = "(s.status = 'Finished' OR s.status STARTS WITH '+')"   # M2 query 2 definition


@dataclass
class Template:
    id: str
    cypher: str
    scope: str                                   # what the figures cover / exclude (sent to the LLM)
    graph: Optional[Callable] = None             # rows -> (nodes, edges) for the subgraph view
    key_cols: list[str] = field(default_factory=list)   # the facts an answer must contain (evaluation)
    limit_hint: Optional[int] = None             # LIMIT value, to warn when a list may be truncated


# --------------------------------------------------------------------------- subgraph helpers
class G:
    def __init__(self):
        self.nodes: dict[str, dict] = {}
        self.edges: list[dict] = []

    def node(self, label: str, key, name: str, **props) -> str:
        nid = f"{label}:{key}"
        if nid not in self.nodes:
            self.nodes[nid] = {"id": nid, "label": label, "name": str(name), **props}
        return nid

    def edge(self, src: str, rel: str, tgt: str, **props):
        e = {"source": src, "target": tgt, "type": rel, **props}
        if e not in self.edges:
            self.edges.append(e)

    def out(self):
        return list(self.nodes.values()), self.edges


def _g_results(rows, race_col="Race", with_status=False):
    """One Result per row -> FOR_RACE / BY_DRIVER / FOR_CONSTRUCTOR (/ HAS_STATUS)."""
    g = G()
    for r in rows:
        res = g.node("Result", r["_resultId"], f"P{r.get('Position') or r.get('Finishing_Order') or r.get('Finish') or '?'}")
        g.edge(res, "FOR_RACE", g.node("Race", r["_raceId"], r.get(race_col, r["_raceId"])))
        g.edge(res, "BY_DRIVER", g.node("Driver", r["_driverId"], r["Driver"]))
        if r.get("_constructorId") is not None:
            g.edge(res, "FOR_CONSTRUCTOR", g.node("Constructor", r["_constructorId"], r["Constructor"]))
        if with_status and r.get("Status"):
            g.edge(res, "HAS_STATUS", g.node("Status", r["Status"], r["Status"]))
    return g.out()


def _g_constructor_drivers(rows):
    g = G()
    for r in rows:
        c = g.node("Constructor", r["_constructorId"], r["_constructorName"])
        res = g.node("Result", f"agg-{r['_driverId']}", f"{r['Races']} results")
        g.edge(res, "BY_DRIVER", g.node("Driver", r["_driverId"], r["Driver"]))
        g.edge(res, "FOR_CONSTRUCTOR", c)
    return g.out()


def _g_circuit_winners(rows):
    g = G()
    for r in rows:
        circ = g.node("Circuit", r["_circuitId"], r["_circuitName"])
        races = g.node("Race", f"agg-{r['_driverId']}", f"{r['Wins']} races won")
        res = g.node("Result", f"agg-{r['_driverId']}", f"{r['Wins']} wins (position 1)")
        g.edge(races, "AT_CIRCUIT", circ)
        g.edge(res, "FOR_RACE", races)
        g.edge(res, "BY_DRIVER", g.node("Driver", r["_driverId"], r["Driver"]))
    return g.out()


def _g_qualifying(rows):
    g = G()
    for r in rows:
        q = g.node("Qualifying", r["_qualifyId"], f"Q P{r.get('Quali_Position', 1)}")
        g.edge(q, "FOR_RACE", g.node("Race", r["_raceId"], r["Race"]))
        g.edge(q, "BY_DRIVER", g.node("Driver", r["_driverId"], r["Driver"]))
        g.edge(q, "FOR_CONSTRUCTOR", g.node("Constructor", r["_constructorId"], r["Constructor"]))
    return g.out()


def _g_pitstops(rows):
    g = G()
    for r in rows:
        race = g.node("Race", r["_raceId"], r["Race"])
        drv = g.node("Driver", r["_driverId"], r["Driver"])
        for pid in (r["_pitIds"] if "_pitIds" in r else [r["_pitId"]]):
            p = g.node("PitStop", pid, f"stop {pid.split(':')[-1]}")
            g.edge(p, "FOR_RACE", race)
            g.edge(p, "BY_DRIVER", drv)
        if r.get("_resultId") is not None and r.get("Constructor"):
            res = g.node("Result", r["_resultId"], "race result")
            g.edge(res, "BY_DRIVER", drv)
            g.edge(res, "FOR_RACE", race)
            g.edge(res, "FOR_CONSTRUCTOR", g.node("Constructor", r["_constructorId"], r["Constructor"]))
    return g.out()


def _g_season_drivers(rows):
    g = G()
    for r in rows:
        se = g.node("Season", r["Season"], r["Season"])
        races = g.node("Race", f"season-{r['Season']}", f"{r['Season']} races")
        g.edge(races, "IN_SEASON", se)
        # label with the column the leaderboard is ranked by: the first stat column in RETURN order
        units = {"Points": "pts", "Podiums": "podiums", "Wins": "wins"}
        stat = next((f"{r[k]} {units[k]}" for k in r if k in units), "results")
        res = g.node("Result", f"agg-{r['_driverId']}", stat)
        g.edge(res, "FOR_RACE", races)
        g.edge(res, "BY_DRIVER", g.node("Driver", r["_driverId"], r["Driver"]))
    return g.out()


def _g_team_changes(rows):
    g = G()
    for r in rows:
        d = g.node("Driver", r["_driverId"], r["Driver"])
        for side in ("From", "To"):
            res = g.node("Result", f"{side}-{r['_driverId']}", f"{r[f'_{side.lower()}Season']} results")
            g.edge(res, "BY_DRIVER", d)
            g.edge(res, "FOR_CONSTRUCTOR",
                   g.node("Constructor", r[f"_{side.lower()}Id"], r[f"{side}_Team"]))
    return g.out()


def _g_h2h(rows):
    g = G()
    for r in rows:
        if r.get("_constructorId") is None:
            continue
        a = g.node("Driver", r["_driverA"], r["Driver_A"])
        b = g.node("Driver", r["_driverB"], r["Driver_B"])
        c = g.node("Constructor", r["_constructorId"], r["Constructor"])
        races = g.node("Race", f"shared-{r['_constructorId']}", f"{r['Shared_Races']} shared races")
        for drv, key in ((a, "A"), (b, "B")):
            res = g.node(r.get("_node", "Result"), f"{key}-{r['_constructorId']}", f"{r['Shared_Races']} entries")
            g.edge(res, "BY_DRIVER", drv)
            g.edge(res, "FOR_RACE", races)
            g.edge(res, "FOR_CONSTRUCTOR", c)
    return g.out()


# --------------------------------------------------------------------------- templates
T: dict[str, Template] = {}


def _t(t: Template):
    T[t.id] = t


RACE_NAME = "toString(ra.year) + ' ' + ra.name"
DNAME = "d.forename + ' ' + d.surname"

# ---------------- driver_stats (Result->Race->Season; Result->Race->Circuit)
_t(Template("driver_stats.summary", f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(se:Season)
WHERE {TIME.format(y='se.year')} AND {BEFORE}
MATCH (r)-[:HAS_STATUS]->(s:Status)
WITH d, r, ra, NOT s.status IN $non_start AS started
WITH d, count(DISTINCT CASE WHEN started THEN ra END) AS Starts, sum(r.points) AS Points,
     sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins,
     sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS Podiums,
     avg(CASE WHEN started THEN r.positionOrder END) AS avgFinish,
     min(r.position) AS Best_Finish, min(ra.year) AS First_Season, max(ra.year) AS Last_Season
RETURN {DNAME} AS Driver, Starts, Points, Wins, Podiums, round(avgFinish, 2) AS Avg_Finish,
       Best_Finish, First_Season, Last_Season, d.driverId AS _driverId
""", "Grand Prix results only (sprint races excluded), dataset seasons 1950-2024. Starts exclude "
     "non-qualifiers and withdrawals. Avg_Finish is the mean finishing order (classified or not). "
     "Wins = classified position 1, Podiums = classified position 1-3.",
    key_cols=["Starts", "Points", "Wins", "Podiums", "Avg_Finish"]))

_t(Template("driver_stats.by_season", f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(se:Season)
WHERE {TIME.format(y='se.year')} AND {BEFORE}
MATCH (r)-[:HAS_STATUS]->(s:Status)
WITH d, se, r, ra, NOT s.status IN $non_start AS started
WITH d, se, count(DISTINCT CASE WHEN started THEN ra END) AS Starts, sum(r.points) AS Points,
     sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins,
     sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS Podiums,
     avg(CASE WHEN started THEN r.positionOrder END) AS avgFinish
RETURN se.year AS Season, {DNAME} AS Driver, Starts, Points, Wins, Podiums, round(avgFinish, 2) AS Avg_Finish,
       d.driverId AS _driverId
ORDER BY Season LIMIT 20
""", "One row per season for this driver (Grand Prix results only, sprints excluded), so seasons can be "
     "compared side by side. Starts exclude non-qualifiers and withdrawals; Avg_Finish is the mean finishing "
     "order.", key_cols=["Season", "Points", "Wins", "Podiums", "Avg_Finish"], limit_hint=20))

_t(Template("driver_stats.at_circuit", f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit {{circuitId: $circuit}})
WHERE {TIME.format(y='ra.year')} AND {BEFORE}
MATCH (r)-[:HAS_STATUS]->(s:Status)
WITH d, c, r, ra, NOT s.status IN $non_start AS started
WITH d, c, count(DISTINCT CASE WHEN started THEN ra END) AS Starts, sum(r.points) AS Points,
     sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins,
     sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS Podiums,
     avg(CASE WHEN started THEN r.positionOrder END) AS avgFinish, min(r.position) AS Best_Finish,
     min(ra.year) AS First_Season, max(ra.year) AS Last_Season
RETURN {DNAME} AS Driver, c.circuit_name AS Circuit, Starts, Points, Wins, Podiums,
       round(avgFinish, 2) AS Avg_Finish, Best_Finish, First_Season, Last_Season,
       d.driverId AS _driverId, c.circuitId AS _circuitId, Starts AS _n
""", "All Grand Prix results of this driver at this circuit (any event name held there), sprints excluded. "
     "Starts exclude non-qualifiers and withdrawals; Avg_Finish is the mean finishing order.",
    graph=lambda rows: _g_driver_circuit(rows),
    key_cols=["Starts", "Points", "Wins", "Podiums", "Avg_Finish"]))

_t(Template("driver_stats.fastest_laps", f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE ($circuit IS NULL OR c.circuitId = $circuit) AND {TIME.format(y='ra.year')} AND {BEFORE}
  AND r.rank > 0                                              // rank 0 = no lap set
WITH d, sum(CASE WHEN r.rank = 1 THEN 1 ELSE 0 END) AS Fastest_Laps, count(r) AS Races_With_Lap_Data,
     min(ra.year) AS First_Season, max(ra.year) AS Last_Season
RETURN {DNAME} AS Driver, Fastest_Laps, Races_With_Lap_Data, First_Season, Last_Season
""", "Fastest laps = races where this driver set the fastest race lap (Fastest_Lap_Rank 1). Fastest-lap data "
     "exists only from 2004, so earlier fastest laps are not counted. Grand Prix only (sprints excluded).",
    key_cols=["Fastest_Laps"]))


def _g_driver_circuit(rows):
    g = G()
    for r in rows:
        res = g.node("Result", "agg", f"{r['_n']} results")
        races = g.node("Race", "agg", f"{r['_n']} races")
        g.edge(res, "BY_DRIVER", g.node("Driver", r["_driverId"], r["Driver"]))
        g.edge(res, "FOR_RACE", races)
        g.edge(races, "AT_CIRCUIT", g.node("Circuit", r["_circuitId"], r["Circuit"]))
    return g.out()


# ---------------- head_to_head (Result->Race<-Result, both ->Constructor)
_H2H = """
MATCH (a:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(xa:{node})-[:FOR_RACE]->(ra:Race)
MATCH (xa)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE ($constructor IS NULL OR c.constructorId = $constructor) AND {time}
MATCH (b:Driver {{driverId: $driver_b}})<-[:BY_DRIVER]-(xb:{node})-[:FOR_RACE]->(ra)
MATCH (xb)-[:FOR_CONSTRUCTOR]->(c)
WITH a, b, c, ra, min(xa.{pos}) AS aPos, min(xb.{pos}) AS bPos
WITH a, b, c, count(ra) AS Shared_Races,
     sum(CASE WHEN aPos < bPos THEN 1 ELSE 0 END) AS aAhead,
     sum(CASE WHEN bPos < aPos THEN 1 ELSE 0 END) AS bAhead, min(ra.year) AS fromY, max(ra.year) AS toY
RETURN a.forename + ' ' + a.surname AS Driver_A, b.forename + ' ' + b.surname AS Driver_B,
       c.constructor_name AS Constructor, Shared_Races, aAhead AS Driver_A_Ahead, bAhead AS Driver_B_Ahead,
       fromY AS From_Season, toY AS To_Season,
       c.constructorId AS _constructorId, a.driverId AS _driverA, b.driverId AS _driverB, '{node}' AS _node
ORDER BY Shared_Races DESC LIMIT 5
"""
_t(Template("head_to_head.race", _H2H.format(node="Result", pos="positionOrder", time=TIME.format(y="ra.year")),
            "Only races where BOTH drivers drove for the SAME constructor. 'Ahead' compares finishing order "
            "(retirements included). One row per shared team; the ALL row is the sum of the rows.",
            graph=_g_h2h, key_cols=["Shared_Races", "Driver_A_Ahead", "Driver_B_Ahead"]))
_t(Template("head_to_head.qualifying", _H2H.format(node="Qualifying", pos="position", time=TIME.format(y="ra.year")),
            "Qualifying sessions (data from 1994) where both drivers drove for the same constructor; "
            "'Ahead' compares qualifying position.",
            graph=_g_h2h, key_cols=["Shared_Races", "Driver_A_Ahead", "Driver_B_Ahead"]))
_t(Template("head_to_head.any_team", f"""
MATCH (a:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(xa:Result)-[:FOR_RACE]->(ra:Race)
WHERE {TIME.format(y='ra.year')}
MATCH (b:Driver {{driverId: $driver_b}})<-[:BY_DRIVER]-(xb:Result)-[:FOR_RACE]->(ra)
WITH a, b, ra, min(xa.positionOrder) AS aPos, min(xb.positionOrder) AS bPos
WITH a, b, count(ra) AS Shared_Races, sum(CASE WHEN aPos < bPos THEN 1 ELSE 0 END) AS aAhead,
     sum(CASE WHEN bPos < aPos THEN 1 ELSE 0 END) AS bAhead, min(ra.year) AS fromY, max(ra.year) AS toY
RETURN a.forename + ' ' + a.surname AS Driver_A, b.forename + ' ' + b.surname AS Driver_B,
       'any team (not team-mates)' AS Constructor, Shared_Races, aAhead AS Driver_A_Ahead,
       bAhead AS Driver_B_Ahead, fromY AS From_Season, toY AS To_Season
""", "Fallback used because the two drivers never shared a team in this period: every race both entered, "
     "any constructor. 'Ahead' compares finishing order.",
    key_cols=["Shared_Races", "Driver_A_Ahead", "Driver_B_Ahead"]))

# ---------------- constructor_performance (Result->Race->Season, Result->Status, Result->Driver)
_t(Template("constructor.summary", f"""
MATCH (c:Constructor {{constructorId: $constructor}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(se:Season)
WHERE {TIME.format(y='se.year')} AND {BEFORE}
MATCH (r)-[:HAS_STATUS]->(s:Status)
MATCH (r)-[:BY_DRIVER]->(d:Driver)
WITH c, count(r) AS Entries, count(DISTINCT ra) AS Races, sum(r.points) AS Points,
     sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins,
     sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS Podiums,
     sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS Classified,
     count(DISTINCT d) AS Drivers_Used, min(ra.year) AS First_Season, max(ra.year) AS Last_Season
RETURN c.constructor_name AS Constructor, Races, Entries, Points, Wins, Podiums, Classified,
       round(toFloat(Classified) / Entries, 3) AS Reliability, Drivers_Used, First_Season, Last_Season
""", "Grand Prix entries only (sprints excluded). Entries = car starts (2 per race usually). "
     "Reliability = Classified / Entries, where Classified means status 'Finished' or '+N Laps' "
     "(same definition as Milestone 2). Points are the sum of drivers' Grand Prix points for this team.",
    key_cols=["Points", "Wins", "Reliability", "Classified", "Entries"]))

_t(Template("constructor.drivers", f"""
MATCH (c:Constructor {{constructorId: $constructor}})<-[:FOR_CONSTRUCTOR]-(r:Result)-[:FOR_RACE]->(ra:Race)
WHERE {TIME.format(y='ra.year')}
MATCH (r)-[:BY_DRIVER]->(d:Driver)
WITH c, d, count(r) AS Races, sum(r.points) AS Points
RETURN {DNAME} AS Driver, Races, Points, d.driverId AS _driverId, c.constructorId AS _constructorId,
       c.constructor_name AS _constructorName
ORDER BY Races DESC, Points DESC LIMIT 15
""", "Drivers with at least one Grand Prix entry for this constructor in the period, with their entries "
     "and points for this team.", graph=_g_constructor_drivers, key_cols=["Driver"], limit_hint=15))

# ---------------- race_result
_RACE_ROWS = f"""
MATCH (ra:Race {{{{raceId: $race}}}})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (r)-[:HAS_STATUS]->(s:Status)
RETURN {RACE_NAME} AS Race, r.positionOrder AS Position, {DNAME} AS Driver, c.constructor_name AS Constructor,
       r.grid AS Grid, r.points AS Points, coalesce(r.time, s.status) AS Time_or_Status,
       r.resultId AS _resultId, ra.raceId AS _raceId, d.driverId AS _driverId, c.constructorId AS _constructorId
ORDER BY r.positionOrder LIMIT {{n}}
"""
_t(Template("race_result.winner", _RACE_ROWS.format(n=1),
            "Official finishing order of this Grand Prix (Position = finishing order).",
            graph=_g_results, key_cols=["Driver", "Constructor"]))
_t(Template("race_result.podium", _RACE_ROWS.format(n=3),
            "The first three in the official finishing order of this Grand Prix.",
            graph=_g_results, key_cols=["Driver"]))
_t(Template("race_result.driver_finish", f"""
MATCH (ra:Race {{raceId: $race}})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver {{driverId: $driver}})
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (r)-[:HAS_STATUS]->(s:Status)
RETURN {RACE_NAME} AS Race, {DNAME} AS Driver, c.constructor_name AS Constructor,
       r.positionText AS Classified_Position, r.positionOrder AS Finishing_Order, r.grid AS Grid,
       r.points AS Points, s.status AS Status, r.laps AS Laps,
       r.resultId AS _resultId, ra.raceId AS _raceId, d.driverId AS _driverId, c.constructorId AS _constructorId
LIMIT 1
""", "This driver's official result in this Grand Prix. Classified_Position 'R' = retired, 'D' = disqualified, "
     "'W' = withdrew, 'N' = not classified.",
    graph=lambda rows: _g_results(rows, with_status=True),
    key_cols=["Classified_Position", "Status"]))
_t(Template("race_result.retirements", f"""
MATCH (ra:Race {{raceId: $race}})<-[:FOR_RACE]-(r:Result)-[:HAS_STATUS]->(s:Status)
WHERE NOT s.status IN $non_start
WITH ra, s.status AS status, count(r) AS n
WITH ra, sum(n) AS Starters,
     sum(CASE WHEN status = 'Finished' OR status STARTS WITH '+' THEN n ELSE 0 END) AS Classified_Finishers,
     collect(CASE WHEN NOT (status = 'Finished' OR status STARTS WITH '+') THEN status + ' x' + toString(n) END) AS reasons
RETURN {RACE_NAME} AS Race, Starters, Classified_Finishers, Starters - Classified_Finishers AS Did_Not_Finish,
       reasons AS Non_Finish_Reasons
""", "Starters exclude non-qualifiers and withdrawals. A finisher has status 'Finished' or '+N Laps'; "
     "every other status (accident, engine, disqualified, ...) counts as did not finish.",
    key_cols=["Did_Not_Finish", "Starters"]))

# fastest lap: stored on each Result node (rank / fastestLap / fastestLapTime / fastestLapSpeed), data from 2004
FASTEST_SCOPE = ("Fastest-lap data exists from 2004 (earlier races have none). Fastest_Lap_Rank 1 = the fastest "
                 "race lap of the Grand Prix; Lap = the lap it was set on; Avg_Speed_kmh = average speed over "
                 "that lap. Race laps only (not qualifying, not the all-time circuit lap record).")
_t(Template("race_result.fastest_lap", f"""
MATCH (ra:Race {{raceId: $race}})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.rank > 0 AND r.fastestLapTime IS NOT NULL      // rank 0 = no lap set
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN {RACE_NAME} AS Race, r.rank AS Fastest_Lap_Rank, {DNAME} AS Driver, c.constructor_name AS Constructor,
       r.fastestLapTime AS Lap_Time, r.fastestLap AS Lap, r.fastestLapSpeed AS Avg_Speed_kmh,
       r.positionOrder AS Finish,
       r.resultId AS _resultId, ra.raceId AS _raceId, d.driverId AS _driverId, c.constructorId AS _constructorId
ORDER BY r.rank LIMIT 3
""", FASTEST_SCOPE + " Top 3 fastest laps of this race.",
    graph=_g_results, key_cols=["Driver", "Lap_Time"]))
_t(Template("race_result.driver_fastest_lap", f"""
MATCH (ra:Race {{raceId: $race}})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver {{driverId: $driver}})
WHERE r.rank > 0 AND r.fastestLapTime IS NOT NULL      // rank 0 = no lap set
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN {RACE_NAME} AS Race, {DNAME} AS Driver, c.constructor_name AS Constructor, r.fastestLapTime AS Lap_Time,
       r.fastestLap AS Lap, r.fastestLapSpeed AS Avg_Speed_kmh, r.rank AS Fastest_Lap_Rank,
       r.positionOrder AS Finish,
       r.resultId AS _resultId, ra.raceId AS _raceId, d.driverId AS _driverId, c.constructorId AS _constructorId
LIMIT 1
""", FASTEST_SCOPE + " This driver's own fastest lap in this race and how it ranked among all drivers.",
    graph=_g_results, key_cols=["Lap_Time", "Fastest_Lap_Rank"]))

# ---------------- circuit_facts (Race->Circuit; Result->Race->Circuit)
_t(Template("circuit.info", f"""
MATCH (c:Circuit {{circuitId: $circuit}})<-[:AT_CIRCUIT]-(ra:Race)
WHERE {TIME.format(y='ra.year')}
WITH c, ra ORDER BY ra.date
WITH c, collect(ra) AS races
RETURN c.circuit_name AS Circuit, c.circuit_loc AS Location, c.circuit_country AS Country,
       c.lat AS Latitude, c.lng AS Longitude, size(races) AS Races_Held,
       toString(races[0].year) + ' ' + races[0].name AS First_Race,
       toString(races[-1].year) + ' ' + races[-1].name AS Last_Race
""", "World-championship rounds held at this circuit in the dataset (1950-2024), under any event name.",
    key_cols=["Location", "Country", "Races_Held", "First_Race", "Last_Race"]))
_t(Template("circuit.top_winners", f"""
MATCH (c:Circuit {{circuitId: $circuit}})<-[:AT_CIRCUIT]-(ra:Race)<-[:FOR_RACE]-(r:Result {{position: 1}})-[:BY_DRIVER]->(d:Driver)
WHERE {TIME.format(y='ra.year')}
WITH c, d, count(r) AS Wins, collect(ra.year) AS yrs
RETURN {DNAME} AS Driver, Wins, yrs AS Winning_Years, d.driverId AS _driverId, c.circuitId AS _circuitId,
       c.circuit_name AS _circuitName
ORDER BY Wins DESC, Driver LIMIT 5
""", "Grand Prix wins at this circuit (any event name held there), top 5 drivers.",
    graph=_g_circuit_winners, key_cols=["Driver", "Wins"], limit_hint=5))

# ---------------- qualifying_grid (Qualifying->Race, Qualifying->Driver; Result grid)
_QPOS = f"""
MATCH (ra:Race {{{{raceId: $race}}}})<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
WHERE {{cond}}
MATCH (q)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN {RACE_NAME} AS Race, {DNAME} AS Driver, c.constructor_name AS Constructor, q.position AS Quali_Position,
       q.q1 AS Q1, q.q2 AS Q2, q.q3 AS Q3,
       q.qualifyId AS _qualifyId, ra.raceId AS _raceId, d.driverId AS _driverId, c.constructorId AS _constructorId
ORDER BY q.position LIMIT 1
"""
_t(Template("qualifying.pole", _QPOS.format(cond="q.position = 1"),
            "Qualifying classification (data from 1994). Pole = qualifying position 1 "
            "(grid penalties are not applied here).", graph=_g_qualifying, key_cols=["Driver"]))
_t(Template("qualifying.driver_position", _QPOS.format(cond="d.driverId = $driver"),
            "This driver's qualifying classification (data from 1994), before any grid penalty.",
            graph=_g_qualifying, key_cols=["Quali_Position"]))
_t(Template("qualifying.pole_from_grid", f"""
MATCH (ra:Race {{raceId: $race}})<-[:FOR_RACE]-(r:Result {{grid: 1}})-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN {RACE_NAME} AS Race, {DNAME} AS Driver, c.constructor_name AS Constructor, r.grid AS Grid,
       r.positionOrder AS Finish, r.resultId AS _resultId, ra.raceId AS _raceId, d.driverId AS _driverId,
       c.constructorId AS _constructorId
LIMIT 1
""", "No qualifying data for this race (qualifying nodes start in 1994): this is the driver who STARTED "
     "from grid position 1 (from the race result).", graph=_g_results, key_cols=["Driver"]))
_t(Template("qualifying.driver_summary", f"""
MATCH (d:Driver {{driverId: $driver}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(se:Season)
WHERE {TIME.format(y='se.year')}
WITH d, count(q) AS Sessions, sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS Poles,
     sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS Q3_Appearances, avg(q.position) AS avgQ,
     min(ra.year) AS First_Season, max(ra.year) AS Last_Season
RETURN {DNAME} AS Driver, Sessions AS Qualifying_Sessions, Poles, Q3_Appearances,
       round(avgQ, 2) AS Avg_Quali_Position, First_Season, Last_Season
""", "Qualifying classification data (from 1994; Q3 exists from 2006). Poles = qualifying position 1 "
     "(before grid penalties). Q3_Appearances = sessions with a recorded Q3 time.",
    key_cols=["Poles", "Q3_Appearances"]))
_t(Template("qualifying.grid_gain", f"""
MATCH (ra:Race {{raceId: $race}})<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WHERE r.grid > 0 AND r.position IS NOT NULL
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN {RACE_NAME} AS Race, {DNAME} AS Driver, c.constructor_name AS Constructor, r.grid AS Grid,
       r.position AS Finish, r.grid - r.position AS Places_Gained,
       r.resultId AS _resultId, ra.raceId AS _raceId, d.driverId AS _driverId, c.constructorId AS _constructorId
ORDER BY Places_Gained DESC, Finish LIMIT 5
""", "Places gained = starting grid slot minus classified finishing position. Only classified finishers who "
     "started from a grid slot (pit-lane starts, grid 0, excluded). Top 5.",
    graph=_g_results, key_cols=["Driver", "Places_Gained"], limit_hint=5))

# ---------------- pit_stops (PitStop->Race, PitStop->Driver; team through the driver's Result)
_t(Template("pit_stops.fastest", f"""
MATCH (ra:Race {{raceId: $race}})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE $driver IS NULL OR d.driverId = $driver
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra)
OPTIONAL MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN {RACE_NAME} AS Race, {DNAME} AS Driver, c.constructor_name AS Constructor, p.stop AS Stop, p.lap AS Lap,
       p.duration AS Duration_s, p.milliseconds AS Milliseconds,
       p.eventId AS _pitId, ra.raceId AS _raceId, d.driverId AS _driverId, res.resultId AS _resultId,
       c.constructorId AS _constructorId
ORDER BY p.milliseconds ASC LIMIT 5
""", "Pit-stop data exists from 2011. Duration is the time in the pit lane (entry to exit), not the "
     "stationary time. The team comes from the same driver's Result in this race. Top 5 fastest.",
    graph=_g_pitstops, key_cols=["Driver", "Duration_s"], limit_hint=5))
_t(Template("pit_stops.driver_stops", f"""
MATCH (ra:Race {{raceId: $race}})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver {{driverId: $driver}})
WITH ra, d, p ORDER BY p.stop
WITH ra, d, count(p) AS Stops, collect(p.lap) AS Laps, collect(p.duration) AS Durations_s,
     collect(p.eventId) AS pids
RETURN {RACE_NAME} AS Race, {DNAME} AS Driver, Stops, Laps AS Stop_Laps, Durations_s,
       pids AS _pitIds, ra.raceId AS _raceId, d.driverId AS _driverId
""", "Pit-stop data exists from 2011. Durations are pit-lane times in seconds.",
    graph=_g_pitstops, key_cols=["Stops"]))
_t(Template("pit_stops.avg_stops", f"""
MATCH (ra:Race {{raceId: $race}})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WITH ra, d, count(p) AS stops
RETURN {RACE_NAME} AS Race, count(d) AS Drivers_Who_Stopped, sum(stops) AS Total_Stops,
       round(avg(toFloat(stops)), 2) AS Avg_Stops_Per_Driver, max(stops) AS Most_Stops
""", "Pit-stop data exists from 2011. The average is over drivers who made at least one stop.",
    key_cols=["Avg_Stops_Per_Driver", "Total_Stops"]))
_t(Template("pit_stops.team_avg", f"""
MATCH (ra:Race {{raceId: $race}})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(ra)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE $constructor IS NULL OR c.constructorId = $constructor
WITH ra, c, count(p) AS Stops, avg(p.milliseconds) AS avgMs, min(p.milliseconds) AS bestMs
RETURN {RACE_NAME} AS Race, c.constructor_name AS Constructor, Stops, round(avgMs / 1000.0, 3) AS Avg_Stop_s,
       round(bestMs / 1000.0, 3) AS Fastest_Stop_s
ORDER BY avgMs ASC LIMIT 10
""", "Pit-stop data exists from 2011. Team average of pit-lane times (entry to exit) in seconds, including "
     "any unusually long stops (repairs, red flags). Team taken from each driver's Result in this race.",
    key_cols=["Constructor", "Avg_Stop_s"], limit_hint=10))

# ---------------- season_history (Result->Race->Season, Result->Constructor)
_t(Template("season.points_leader", f"""
MATCH (se:Season {{year: $season}})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WITH se, d, sum(r.points) AS Points, sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins
RETURN se.year AS Season, {DNAME} AS Driver, Points, Wins, d.driverId AS _driverId
ORDER BY Points DESC, Wins DESC LIMIT 3
""", "Sum of Grand Prix points scored in that season (sprints excluded). This is NOT necessarily the official "
     "championship order: dropped-score rules of older seasons and sprint points are not applied.",
    graph=_g_season_drivers, key_cols=["Driver", "Points"]))
_t(Template("season.most_podiums", f"""
MATCH (se:Season {{year: $season}})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WITH se, d, sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS Podiums,
     sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins
WHERE Podiums > 0
RETURN se.year AS Season, {DNAME} AS Driver, Podiums, Wins, d.driverId AS _driverId
ORDER BY Podiums DESC, Wins DESC LIMIT 3
""", "Podium = classified position 1-3 in a Grand Prix of that season (sprints excluded).",
    graph=_g_season_drivers, key_cols=["Driver", "Podiums"]))
_t(Template("season.most_wins", f"""
MATCH (se:Season {{year: $season}})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
WITH se, d, sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins,
     sum(CASE WHEN r.position <= 3 THEN 1 ELSE 0 END) AS Podiums
WHERE Wins > 0
RETURN se.year AS Season, {DNAME} AS Driver, Wins, Podiums, d.driverId AS _driverId
ORDER BY Wins DESC, Podiums DESC LIMIT 3
""", "Win = classified position 1 in a Grand Prix of that season (sprints excluded).",
    graph=_g_season_drivers, key_cols=["Driver", "Wins"]))
_t(Template("season.constructor_leader", f"""
MATCH (se:Season {{year: $season}})<-[:IN_SEASON]-(ra:Race)<-[:FOR_RACE]-(r:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH se, c, sum(r.points) AS Points, sum(CASE WHEN r.position = 1 THEN 1 ELSE 0 END) AS Wins
RETURN se.year AS Season, c.constructor_name AS Constructor, Points, Wins
ORDER BY Points DESC, Wins DESC LIMIT 3
""", "Sum of the team's drivers' Grand Prix points in that season (sprints excluded; not the official "
     "constructors' standings, which began in 1958).", key_cols=["Constructor", "Points"]))
_t(Template("season.counts", """
MATCH (se:Season {year: $season})<-[:IN_SEASON]-(ra:Race)
OPTIONAL MATCH (ra)<-[:FOR_RACE]-(r:Result)-[:BY_DRIVER]->(d:Driver)
OPTIONAL MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH se, count(DISTINCT ra) AS Races, count(DISTINCT d) AS Drivers, count(DISTINCT c) AS Constructors
RETURN se.year AS Season, Races, Drivers, Constructors
""", "Races = championship rounds in the dataset (1950-1960 include the Indianapolis 500). Drivers = every "
     "driver with a result entry that season, including non-qualifiers.",
    key_cols=["Races", "Drivers"]))
_t(Template("season.team_changes", """
MATCH (r:Result)-[:FOR_RACE]->(ra:Race)-[:IN_SEASON]->(se:Season)
WHERE se.year IN [$year_from, $year_to]
MATCH (r)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, se.year AS season, c, count(r) AS entries
ORDER BY entries DESC, c.constructorId ASC
WITH d, season, head(collect(c)) AS primaryTeam
WITH d, collect({season: season, team: primaryTeam}) AS ps
WHERE size(ps) = 2 AND ps[0].team <> ps[1].team
WITH d, [p IN ps WHERE p.season = $year_from][0].team AS ft, [p IN ps WHERE p.season = $year_to][0].team AS tt
RETURN d.forename + ' ' + d.surname AS Driver, ft.constructor_name AS From_Team, tt.constructor_name AS To_Team,
       d.driverId AS _driverId, ft.constructorId AS _fromId, tt.constructorId AS _toId,
       $year_from AS _fromSeason, $year_to AS _toSeason
ORDER BY Driver LIMIT 30
""", "Drivers who raced in BOTH seasons whose primary team (the team with most entries that season) differed "
     "(same rule as Milestone 2 query 5). Drivers who raced in only one of the two seasons are not listed.",
    graph=_g_team_changes, key_cols=["Driver"], limit_hint=30))


# --------------------------------------------------------------------------- template choice
def choose(intent: str, v: dict) -> list[str]:
    """Ordered template ids to try for this intent and entity set (fallbacks when the first is empty)."""
    m = v.get("metric")
    if intent == "driver_stats":
        if m == "fastest_laps":
            return ["driver_stats.fastest_laps"]          # career / season / at a circuit (optional filters)
        if m == "by_season" and not v.get("circuit"):
            return ["driver_stats.by_season"]
        return ["driver_stats.at_circuit"] if v.get("circuit") else ["driver_stats.summary"]
    if intent == "head_to_head":
        first = "head_to_head.qualifying" if m == "qualified_ahead" else "head_to_head.race"
        return [first] if v.get("constructor") else [first, "head_to_head.any_team"]
    if intent == "constructor_performance":
        return ["constructor.drivers"] if m == "drivers" else ["constructor.summary"]
    if intent == "race_result":
        if m == "fastest_lap":
            return ["race_result.driver_fastest_lap"] if v.get("driver") else ["race_result.fastest_lap"]
        if v.get("driver") and m not in ("winner", "podium", "retirements"):
            return ["race_result.driver_finish"]
        return {"podium": ["race_result.podium"], "retirements": ["race_result.retirements"]}.get(
            m, ["race_result.winner"])
    if intent == "circuit_facts":
        return ["circuit.top_winners"] if m == "top_winners" else ["circuit.info"]
    if intent == "qualifying_grid":
        if v.get("race"):
            if m == "grid_gain":
                return ["qualifying.grid_gain"]
            if v.get("driver"):
                return ["qualifying.driver_position"]
            return ["qualifying.pole", "qualifying.pole_from_grid"]
        return ["qualifying.driver_summary"]
    if intent == "pit_stops":
        if m == "team_avg_duration" or (v.get("constructor") and m != "fastest"):
            return ["pit_stops.team_avg"]
        if m == "avg_stops":
            return ["pit_stops.avg_stops"]
        if v.get("driver") and m == "stops_per_driver":
            return ["pit_stops.driver_stops"]
        return ["pit_stops.fastest"]
    if intent == "season_history":
        if m == "team_changes":
            return ["season.team_changes"]
        if m in ("driver_count", "race_count"):
            return ["season.counts"]
        if m == "constructor_leader":
            return ["season.constructor_leader"]
        if m == "most_podiums":
            return ["season.most_podiums"]
        if m == "most_wins":
            return ["season.most_wins"]
        return ["season.points_leader"]
    return []


PARAM_SLOTS = ["driver", "driver_b", "constructor", "circuit", "race", "season", "year_from", "year_to"]


def params_for(v: dict, extra: dict | None = None) -> dict:
    p = {k: v.get(k) for k in PARAM_SLOTS}
    p["before"] = None
    p["non_start"] = NON_START
    if extra:
        p.update(extra)
    return p


def run_template(tid: str, params: dict) -> Retrieval:
    t = T[tid]
    cypher = t.cypher.strip()
    used = {k: v for k, v in params.items() if f"${k}" in cypher}
    try:
        rows = db.run(cypher, used)
    except db.GraphUnavailable as e:
        return Retrieval(template_id=tid, cypher=cypher, params=used, columns=[], rows=[],
                         error=f"knowledge graph unavailable ({e})")
    if tid.startswith("head_to_head.") and len(rows) > 1:      # deterministic total, labelled as such
        tot = {"Driver_A": rows[0]["Driver_A"], "Driver_B": rows[0]["Driver_B"], "Constructor": "ALL (sum of rows)",
               "Shared_Races": sum(r["Shared_Races"] for r in rows),
               "Driver_A_Ahead": sum(r["Driver_A_Ahead"] for r in rows),
               "Driver_B_Ahead": sum(r["Driver_B_Ahead"] for r in rows),
               "From_Season": min(r["From_Season"] for r in rows), "To_Season": max(r["To_Season"] for r in rows)}
        rows.append(tot)
    columns = [c for c in (rows[0].keys() if rows else []) if not c.startswith("_")]
    ret = Retrieval(template_id=tid, cypher=cypher, params=used, columns=columns, rows=rows)
    if rows and t.graph:
        try:
            ret.nodes, ret.edges = t.graph(rows)
            ret.is_graph = bool(ret.nodes)
        except (KeyError, TypeError):
            ret.is_graph = False
    return ret


def retrieve(intent: str, entities: Entities, extra_params: dict | None = None) -> Retrieval:
    ids = choose(intent, entities.values)
    if not ids:
        return Retrieval(template_id="none", cypher="", params={}, columns=[], rows=[],
                         error=f"no template for intent {intent}")
    params = params_for(entities.values, extra_params)
    ret = None
    for tid in ids:
        ret = run_template(tid, params)
        if ret.error or ret.rows:
            return ret
    return ret


def visible_rows(ret: Retrieval) -> list[dict]:
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in ret.rows]


def scope_of(ret: Retrieval) -> str:
    t = T.get(ret.template_id)
    note = t.scope if t else ""
    if t and t.limit_hint and len(ret.rows) >= t.limit_hint:
        note += f" The list is cut at {t.limit_hint} rows."
    return note
