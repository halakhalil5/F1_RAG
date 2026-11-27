"""
CSEN 903 - Milestone 2: Formula 1 Knowledge Graph
Builds the F1 knowledge graph in Neo4j from the Kaggle CSV files.

- Reads the 9 CSV files from the same directory as this script.
- Reads Neo4j credentials from config.txt (same directory) by key: URI, USERNAME, PASSWORD
  (and DATABASE if present; otherwise the server's default database is used).
- Follows the Milestone 2 schema exactly (labels, relationship types, property names, types).
- Missing values (\\N or empty) are never stored: the property is simply left out.
- Safe to re-run: uniqueness constraints + MERGE mean no duplicate nodes or relationships.
"""

import csv
import os
from datetime import date

from neo4j import GraphDatabase

HERE = os.path.dirname(os.path.abspath(__file__))
BATCH_SIZE = 2000


# ----------------------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------------------
def read_config(path):
    """Read KEY=VALUE lines by key (not by line number)."""
    cfg = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            cfg[key.strip().upper()] = value.strip()
    for key in ("URI", "USERNAME", "PASSWORD"):
        if key not in cfg:
            raise ValueError(f"config.txt is missing {key}")
    return cfg


# ----------------------------------------------------------------------------
# 2. Reading and typing CSV values
# ----------------------------------------------------------------------------
def is_missing(value):
    return value is None or value.strip() in ("", "\\N")


def to_int(v):
    return int(v)


def to_float(v):
    return float(v)


def to_str(v):
    return v


def to_date(v):
    return date.fromisoformat(v)          # sent to Neo4j as a native Date


def read_rows(filename):
    with open(os.path.join(HERE, filename), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_props(row, spec):
    """spec = list of (csv_column, property_name, converter).
    Returns a dict with only the non-missing values, converted to the right type."""
    props = {}
    for col, prop, conv in spec:
        value = row.get(col)
        if is_missing(value):
            continue                       # missing -> property omitted
        props[prop] = conv(value)
    return props


# Property specifications: (CSV column, property name in the graph, type)
DRIVER = [("driverId", "driverId", to_int), ("driverRef", "driverRef", to_str),
          ("number", "number", to_int), ("code", "code", to_str),
          ("forename", "forename", to_str), ("surname", "surname", to_str),
          ("dob", "dob", to_date), ("nationality", "nationality", to_str)]

CONSTRUCTOR = [("constructorId", "constructorId", to_int),
               ("constructorRef", "constructorRef", to_str),
               ("name", "constructor_name", to_str),
               ("nationality", "constructor_nationality", to_str)]

CIRCUIT = [("circuitId", "circuitId", to_int), ("circuitRef", "circuitRef", to_str),
           ("name", "circuit_name", to_str), ("location", "circuit_loc", to_str),
           ("country", "circuit_country", to_str), ("lat", "lat", to_float),
           ("lng", "lng", to_float), ("alt", "alt", to_int)]

SEASON = [("year", "year", to_int)]

STATUS = [("statusId", "statusId", to_int), ("status", "status", to_str)]

RACE = [("raceId", "raceId", to_int), ("year", "year", to_int), ("round", "round", to_int),
        ("name", "name", to_str), ("date", "date", to_date), ("time", "time", to_str)]

RESULT = [("resultId", "resultId", to_int), ("number", "number", to_int),
          ("grid", "grid", to_int), ("position", "position", to_int),
          ("positionText", "positionText", to_str), ("positionOrder", "positionOrder", to_int),
          ("points", "points", to_float), ("laps", "laps", to_int), ("time", "time", to_str),
          ("milliseconds", "milliseconds", to_int), ("fastestLap", "fastestLap", to_int),
          ("rank", "rank", to_int), ("fastestLapTime", "fastestLapTime", to_str),
          ("fastestLapSpeed", "fastestLapSpeed", to_float)]

QUALIFYING = [("qualifyId", "qualifyId", to_int), ("number", "number", to_int),
              ("position", "position", to_int), ("q1", "q1", to_str),
              ("q2", "q2", to_str), ("q3", "q3", to_str)]

PITSTOP = [("stop", "stop", to_int), ("lap", "lap", to_int), ("time", "time", to_str),
           ("duration", "duration", to_str), ("milliseconds", "milliseconds", to_int)]


def prepare(filename, spec, key, links=()):
    """Turn a CSV into rows for Cypher: {key: id, props: {...}, <foreign keys>...}.
    links = list of (csv_column, name) for the foreign keys used to create relationships."""
    out = []
    for row in read_rows(filename):
        props = build_props(row, spec)
        item = {"key": props[key], "props": props}
        for col, name in links:
            item[name] = int(row[col])
        out.append(item)
    return out


def prepare_pitstops():
    out = []
    for row in read_rows("pit_stops.csv"):
        props = build_props(row, PITSTOP)
        event_id = f"{row['raceId']}:{row['driverId']}:{row['stop']}"   # raceId:driverId:stop
        props["eventId"] = event_id
        out.append({"key": event_id, "props": props,
                    "raceId": int(row["raceId"]), "driverId": int(row["driverId"])})
    return out


# ----------------------------------------------------------------------------
# 3. Cypher statements
# ----------------------------------------------------------------------------
CONSTRAINTS = [
    "CREATE CONSTRAINT driver_id IF NOT EXISTS FOR (n:Driver) REQUIRE n.driverId IS UNIQUE",
    "CREATE CONSTRAINT constructor_id IF NOT EXISTS FOR (n:Constructor) REQUIRE n.constructorId IS UNIQUE",
    "CREATE CONSTRAINT circuit_id IF NOT EXISTS FOR (n:Circuit) REQUIRE n.circuitId IS UNIQUE",
    "CREATE CONSTRAINT season_year IF NOT EXISTS FOR (n:Season) REQUIRE n.year IS UNIQUE",
    "CREATE CONSTRAINT status_id IF NOT EXISTS FOR (n:Status) REQUIRE n.statusId IS UNIQUE",
    "CREATE CONSTRAINT race_id IF NOT EXISTS FOR (n:Race) REQUIRE n.raceId IS UNIQUE",
    "CREATE CONSTRAINT result_id IF NOT EXISTS FOR (n:Result) REQUIRE n.resultId IS UNIQUE",
    "CREATE CONSTRAINT qualifying_id IF NOT EXISTS FOR (n:Qualifying) REQUIRE n.qualifyId IS UNIQUE",
    "CREATE CONSTRAINT pitstop_id IF NOT EXISTS FOR (n:PitStop) REQUIRE n.eventId IS UNIQUE",
]

# Entity nodes (no relationships)
MERGE_DRIVER = """
UNWIND $rows AS row
MERGE (n:Driver {driverId: row.key})
SET n += row.props
"""

MERGE_CONSTRUCTOR = """
UNWIND $rows AS row
MERGE (n:Constructor {constructorId: row.key})
SET n += row.props
"""

MERGE_CIRCUIT = """
UNWIND $rows AS row
MERGE (n:Circuit {circuitId: row.key})
SET n += row.props
"""

MERGE_SEASON = """
UNWIND $rows AS row
MERGE (n:Season {year: row.key})
SET n += row.props
"""

MERGE_STATUS = """
UNWIND $rows AS row
MERGE (n:Status {statusId: row.key})
SET n += row.props
"""

# Race: entity node linked to its Circuit and Season (both created before)
MERGE_RACE = """
UNWIND $rows AS row
MERGE (n:Race {raceId: row.key})
SET n += row.props
WITH n, row
MATCH (c:Circuit {circuitId: row.circuitId})
MATCH (s:Season {year: row.year})
MERGE (n)-[:AT_CIRCUIT]->(c)
MERGE (n)-[:IN_SEASON]->(s)
"""

# Fact nodes: linked to the entity nodes they describe
MERGE_RESULT = """
UNWIND $rows AS row
MERGE (f:Result {resultId: row.key})
SET f += row.props
WITH f, row
MATCH (r:Race {raceId: row.raceId})
MATCH (d:Driver {driverId: row.driverId})
MATCH (c:Constructor {constructorId: row.constructorId})
MATCH (s:Status {statusId: row.statusId})
MERGE (f)-[:FOR_RACE]->(r)
MERGE (f)-[:BY_DRIVER]->(d)
MERGE (f)-[:FOR_CONSTRUCTOR]->(c)
MERGE (f)-[:HAS_STATUS]->(s)
"""

MERGE_QUALIFYING = """
UNWIND $rows AS row
MERGE (f:Qualifying {qualifyId: row.key})
SET f += row.props
WITH f, row
MATCH (r:Race {raceId: row.raceId})
MATCH (d:Driver {driverId: row.driverId})
MATCH (c:Constructor {constructorId: row.constructorId})
MERGE (f)-[:FOR_RACE]->(r)
MERGE (f)-[:BY_DRIVER]->(d)
MERGE (f)-[:FOR_CONSTRUCTOR]->(c)
"""

MERGE_PITSTOP = """
UNWIND $rows AS row
MERGE (f:PitStop {eventId: row.key})
SET f += row.props
WITH f, row
MATCH (r:Race {raceId: row.raceId})
MATCH (d:Driver {driverId: row.driverId})
MERGE (f)-[:FOR_RACE]->(r)
MERGE (f)-[:BY_DRIVER]->(d)
"""


# ----------------------------------------------------------------------------
# 4. Loading
# ----------------------------------------------------------------------------
def run_batches(driver, database, query, rows, label):
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i:i + BATCH_SIZE]
        driver.execute_query(query, rows=batch, database_=database)
    print(f"  {label:12s} {len(rows):>6} rows")


def main():
    cfg = read_config(os.path.join(HERE, "config.txt"))
    database = cfg.get("DATABASE") or None          # None -> server default database

    driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
    try:
        driver.verify_connectivity()
        print("Connected to", cfg["URI"])

        print("Creating constraints ...")
        for stmt in CONSTRAINTS:
            driver.execute_query(stmt, database_=database)

        print("Loading entity nodes ...")
        run_batches(driver, database, MERGE_SEASON, prepare("seasons.csv", SEASON, "year"), "Season")
        run_batches(driver, database, MERGE_CIRCUIT, prepare("circuits.csv", CIRCUIT, "circuitId"), "Circuit")
        run_batches(driver, database, MERGE_STATUS, prepare("status.csv", STATUS, "statusId"), "Status")
        run_batches(driver, database, MERGE_DRIVER, prepare("drivers.csv", DRIVER, "driverId"), "Driver")
        run_batches(driver, database, MERGE_CONSTRUCTOR,
                    prepare("constructors.csv", CONSTRUCTOR, "constructorId"), "Constructor")
        run_batches(driver, database, MERGE_RACE,
                    prepare("races.csv", RACE, "raceId", links=[("circuitId", "circuitId"), ("year", "year")]),
                    "Race")

        print("Loading fact nodes ...")
        run_batches(driver, database, MERGE_RESULT,
                    prepare("results.csv", RESULT, "resultId",
                            links=[("raceId", "raceId"), ("driverId", "driverId"),
                                   ("constructorId", "constructorId"), ("statusId", "statusId")]),
                    "Result")
        run_batches(driver, database, MERGE_QUALIFYING,
                    prepare("qualifying.csv", QUALIFYING, "qualifyId",
                            links=[("raceId", "raceId"), ("driverId", "driverId"),
                                   ("constructorId", "constructorId")]),
                    "Qualifying")
        run_batches(driver, database, MERGE_PITSTOP, prepare_pitstops(), "PitStop")

        nodes = driver.execute_query("MATCH (n) RETURN count(n) AS c", database_=database).records[0]["c"]
        rels = driver.execute_query("MATCH ()-[r]->() RETURN count(r) AS c", database_=database).records[0]["c"]
        print(f"Done. Nodes: {nodes} (expected 51113), Relationships: {rels} (expected 163510)")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
