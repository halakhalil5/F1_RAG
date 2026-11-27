"""Thin Neo4j wrapper. Every query is parameterised; values come back as plain Python types."""
from __future__ import annotations

import datetime as _dt
from typing import Any

from neo4j import GraphDatabase
from neo4j.time import Date, DateTime, Time

from .config import setting

_driver = None
import logging as _logging
_logging.getLogger("neo4j").setLevel(_logging.ERROR)     # no retry/routing noise in the console


class GraphUnavailable(RuntimeError):
    pass


def _get_driver():
    global _driver
    if _driver is None:
        uri, user, pwd = setting("URI"), setting("USERNAME"), setting("PASSWORD")
        if not (uri and user and pwd):
            raise GraphUnavailable("Neo4j credentials missing (config.txt: URI, USERNAME, PASSWORD)")
        for local in ("neo4j://localhost", "neo4j://127.0.0.1"):
            if uri.startswith(local):        # a single local instance has no routing table: talk bolt directly
                uri = "bolt://" + uri[len("neo4j://"):]
        # short timeouts: when the database is down the app should say so quickly, not hang
        _driver = GraphDatabase.driver(uri, auth=(user, pwd), connection_timeout=4,
                                       max_transaction_retry_time=2, connection_acquisition_timeout=6)
    return _driver


def _plain(v: Any) -> Any:
    if isinstance(v, (Date, DateTime, Time)):
        return v.iso_format()
    if isinstance(v, (_dt.date, _dt.datetime)):
        return v.isoformat()
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


def run(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    """Run a read query. Raises GraphUnavailable if the database cannot be reached."""
    try:
        records, _, _ = _get_driver().execute_query(
            cypher, parameters_=params, database_=setting("DATABASE") or None, routing_="r")
    except GraphUnavailable:
        raise
    except Exception as e:  # connection refused, auth error, routing failure ...
        if type(e).__name__ in ("CypherSyntaxError", "ClientError") and "Syntax" in str(e):
            raise
        raise GraphUnavailable(f"{type(e).__name__}: {e}") from e
    return [{k: _plain(v) for k, v in r.items()} for r in records]


def ping() -> bool:
    try:
        run("RETURN 1 AS ok", {})
        return True
    except Exception:
        return False
