"""
Member 3 - optional answer check: a deterministic post-check that runs after the model answers.

check_answer() lists the numbers and driver / constructor / circuit names in the answer that are not supported
by what the model was given. answer.answer() uses it (when the sidebar toggle is on) to retry once with the
unsupported values named, and, if the retry still fails, to show the direct reading of the rows instead.

Why this is SEPARATE from eval/metrics.py (faithfulness): the metric is the yardstick we report, the checker is a
component of the system being measured. If the checker imported the metric, "faithfulness with the check on"
would be the metric grading itself. The two are written independently (different allowed sets: this one is
built from the structured rows/entities, the metric from the prompt context text), so they only partly agree,
and the evaluation also reports retry rate, fallback rate, correctness and extra latency.

Allowed numbers
  * every number in the visible rows: numeric cells and digits inside string cells ("+1 Lap", race names, dates)
  * entity values that are years (season, year_from, year_to); ids (driver 844, race 1098 ...) are NOT allowed
  * every number inside entities.names ("2021 Abu Dhabi Grand Prix"), in the question and in the scope text
  * the row count shown in the prompt ("Results (3 rows)") and the data years 1950-2024 stated in the persona
Accepted forms of an allowed value v: v rounded to 2 / 1 / 0 decimals, |v| (e.g. -3 places -> "lost 3"),
a 0-1 rate as a percentage (0.931 -> 93.1% / 93%), ordinals (1st, 2nd), P1/P2 positions, number words.
Ignored digits: F1 / Formula 1 / Formula One, Q1 / Q2 / Q3.
Number words "one".."three" and "first".."third" are not checked: they are too often ordinary words
("one of", "second half", "the first race"); "four".."twenty" / "fourth".."twentieth" are.

Allowed names: driver / constructor / circuit names that appear in the row strings or in entities.names.
Names in the answer are found with the gazetteer (full name, surname, alias, constructor short name, full
circuit name) and the same common-word rule as entity extraction (entities._gated: "Hill", "May", "Force",
"Driver" count only when Capitalised mid-sentence). Single words must also be Capitalised, since model output
is well-cased ("the driver finished second" names nobody).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from contracts import Entities, Retrieval

from .config import DATA_YEARS
from .entities import _gated, _tokens
from .gazetteer import load, norm
from .templates import scope_of, visible_rows

IGNORE_RE = re.compile(r"\bFormula\s+(?:1|One)(?![0-9])|\bF1(?![0-9])|\bQ[1-3](?![0-9])", re.I)
POS_RE = re.compile(r"\bP(\d{1,2})\b")
NUM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\s?%|st\b|nd\b|rd\b|th\b)?")
WORDS = ["four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
         "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
ORDINALS = ["fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth",
            "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth",
            "twentieth"]
WORD_VALUE = {w: i for i, w in enumerate(WORDS, 4)} | {w: i for i, w in enumerate(ORDINALS, 4)}
WORD_RE = re.compile(r"\b(" + "|".join(WORDS + ORDINALS) + r")\b", re.I)
YEAR_SLOTS = ("season", "year_from", "year_to")


@dataclass
class CheckResult:
    passed: bool
    extra_numbers: list[str] = field(default_factory=list)    # as written in the answer, e.g. "14%", "P7"
    extra_names: list[str] = field(default_factory=list)      # as written in the answer, e.g. "Mercedes"

    @property
    def flags(self) -> list[str]:
        return self.extra_numbers + self.extra_names


# --------------------------------------------------------------------------- numbers
# A 0-1 value may be written as a percentage only when it is a rate (Reliability 0.905 -> 90.5%), never for a
# count: Points = 1 must not make "100 points" allowed.
RATE_KEYS = ("reliab", "rate", "share", "pct", "percent")


def is_rate(column: str) -> bool:
    c = str(column).lower()
    return any(k in c for k in RATE_KEYS)


def _forms(v: float, rate: bool = False) -> set[float]:
    out = set()
    for x in (v, abs(v)):
        out |= {round(x, 4), round(x, 2), round(x, 1), float(round(x))}
    if rate and 0 <= v <= 1:                                   # a 0-1 rate written as a percentage
        p = v * 100
        out |= {round(p, 4), round(p, 2), round(p, 1), float(round(p))}
    return out


def _nums_in(text: str) -> list[float]:
    return [float((m.group(1) + (m.group(2) or "")).replace(",", "")) for m in NUM_RE.finditer(str(text))]


def _cell_values(v) -> list:
    if isinstance(v, (list, tuple)):
        return [x for y in v for x in _cell_values(y)]
    return [v]


def allowed_numbers(retrieval: Retrieval, entities: Entities, question: str) -> set[float]:
    rows = visible_rows(retrieval)
    vals: list[float] = [float(len(rows)), *map(float, DATA_YEARS)]
    rates: list[float] = []                                    # numeric cells of rate columns
    for r in rows:
        for col, cell in r.items():
            for v in _cell_values(cell):
                if isinstance(v, bool) or v is None:
                    continue
                if isinstance(v, (int, float)):
                    if v == v:                                 # skip NaN
                        (rates if is_rate(col) else vals).append(float(v))
                else:
                    vals += _nums_in(v)
    for slot in YEAR_SLOTS:                                    # years only - ids are not allowed as text
        if isinstance(entities.values.get(slot), int):
            vals.append(float(entities.values[slot]))
    for name in entities.names.values():
        vals += _nums_in(name)
    vals += _nums_in(question) + _nums_in(scope_of(retrieval))
    allowed: set[float] = set()
    for v in vals:
        allowed |= _forms(v)
    for v in rates:
        allowed |= _forms(v, rate=True)
    return allowed


def answer_numbers(text: str) -> list[tuple[str, float]]:
    """(as written, value) for every number claim in the answer."""
    text = IGNORE_RE.sub(" ", text or "")
    out = []
    for m in POS_RE.finditer(text):
        out.append((m.group(0), float(m.group(1))))
    text = POS_RE.sub(" ", text)
    for m in NUM_RE.finditer(text):
        out.append((m.group(0).strip(), float((m.group(1) + (m.group(2) or "")).replace(",", ""))))
    for m in WORD_RE.finditer(text):
        out.append((m.group(0), float(WORD_VALUE[m.group(1).lower()])))
    return out


# --------------------------------------------------------------------------- names
@lru_cache(maxsize=1)
def _circuit_index() -> dict[str, frozenset]:
    g = load()
    idx: dict[str, set] = {}
    for i, c in g.circuits.items():
        idx.setdefault(norm(c["name"]), set()).add(i)
    return {k: frozenset(v) for k, v in idx.items() if len(k.split()) > 1}   # full multi-word names only


def detect_names(text: str, strict: bool = True) -> list[tuple[str, str, dict]]:
    """(as written, normalised phrase, {kind: ids}) for each name in the text, longest match first.
    strict=True applies the common-word / capitalisation rule (for model output); False for data strings."""
    g = load()
    circuits = _circuit_index()
    orig, toks = _tokens(text or "")
    spans = []
    for n in range(4, 0, -1):
        for i in range(len(toks) - n + 1):
            words = toks[i:i + n]
            if any(w.isdigit() for w in words):
                continue
            phrase, comp = " ".join(words), "".join(words)
            if strict and (not _gated(phrase, orig, i, n) or (n == 1 and not orig[i][:1].isupper())):
                continue
            hits = {}
            if len(phrase) > 2 and phrase in g.driver_index:
                hits["driver"] = frozenset(g.driver_index[phrase])
            if n <= 3 and len(comp) > 2 and comp in g.constructor_index:
                hits["constructor"] = frozenset(g.constructor_index[comp])
            if phrase in circuits:
                hits["circuit"] = circuits[phrase]
            if hits:
                spans.append((i, i + n, phrase, hits))
    taken = []
    for s in sorted(spans, key=lambda s: (-(s[1] - s[0]), s[0])):
        if all(s[1] <= t[0] or t[1] <= s[0] for t in taken):
            taken.append(s)
    return [(" ".join(orig[s[0]:s[1]]), s[2], s[3]) for s in sorted(taken, key=lambda s: s[0])]


def _allowed_name_text(retrieval: Retrieval, entities: Entities) -> list[str]:
    texts = [str(v) for v in entities.names.values()]
    for r in visible_rows(retrieval):
        for cell in r.values():
            texts += [v for v in _cell_values(cell) if isinstance(v, str)]
    return texts


# --------------------------------------------------------------------------- check
def check_answer(answer_text: str, retrieval: Retrieval, entities: Entities, question: str) -> CheckResult:
    allowed = allowed_numbers(retrieval, entities, question)
    extra_numbers = [raw for raw, v in answer_numbers(answer_text) if round(v, 4) not in allowed]

    texts = _allowed_name_text(retrieval, entities)
    allowed_norm = " | ".join(norm(t) for t in texts)
    allowed_ids: dict[str, set] = {"driver": set(), "constructor": set(), "circuit": set()}
    for t in texts:
        for _, _, hits in detect_names(t, strict=False):
            for kind, ids in hits.items():
                allowed_ids[kind] |= ids
    extra_names = []
    for raw, phrase, hits in detect_names(answer_text):
        if re.search(rf"\b{re.escape(phrase)}\b", allowed_norm):
            continue
        if any(ids & allowed_ids[kind] for kind, ids in hits.items()):
            continue
        extra_names.append(raw)
    extra_numbers = list(dict.fromkeys(extra_numbers))
    extra_names = list(dict.fromkeys(extra_names))
    return CheckResult(passed=not (extra_numbers or extra_names), extra_numbers=extra_numbers,
                       extra_names=extra_names)
