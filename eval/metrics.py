"""
Automatic answer metrics (Section 6, LLM comparison).

correctness   share of the gold facts found in the answer: the asked metric's column(s) (all key_cols for a
              summary question) of the first row for "most / fastest" questions, else of the first <=3 rows
faithfulness  1 if the answer contains no number and no driver/team name that is absent from the context
refusal       the answer says the data is missing / insufficient (used for out-of-scope and empty contexts)
fidelity      for explanations: features named in the text vs the top local SHAP contributions
causal        flag for causal wording ("because", "caused", "led to", ...)
"""
from __future__ import annotations

import re

from f1rag.gazetteer import COMMON_WORDS, load, norm

NUM_RE = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-+]?\d+(?:\.\d+)?")
REFUSAL_RE = re.compile(r"no data|not (in|part of) the (data|results|context|knowledge graph)|insufficient|"
                        r"doesn.t (have|contain|include)|does not (have|contain|include)|don.t have|do not have|"
                        r"can.t (answer|tell)|cannot (answer|tell)|not available|no information|unable to|"
                        r"(is|are|isn.t|aren.t) not (mentioned|provided|included)|not covered", re.I)
CAUSAL_RE = re.compile(r"\b(because( of)?|caused?|causes|causing|led to|leads? to|due to|results? in|resulted in|"
                       r"guarantee[sd]?|made (him|her|them) (finish|win)|is why|thanks to)\b", re.I)


def numbers(text: str) -> list[float]:
    out = []
    for m in NUM_RE.findall(text or ""):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def _num_forms(v: float, rate: bool = True) -> set[float]:
    """rate=False: a 0-1 value is a count or plain number (Points = 1), so v*100 is not one of its forms.
    The default keeps the old behaviour for correctness (fact_present); allowed_numbers passes the flag."""
    forms = {round(v, 4), round(v, 2), round(v, 1), float(round(v))}
    if rate and 0 <= v <= 1:
        forms |= {round(v * 100, 1), float(round(v * 100)), round(v * 100, 2)}
    if abs(v) > 100:                                   # milliseconds -> seconds
        forms |= {round(v / 1000, 3), round(v / 1000, 2), round(v / 1000, 1)}
    return forms


def _value_strings(v) -> list:
    if isinstance(v, list):
        return [x for y in v for x in _value_strings(y)]
    return [v]


def fact_present(value, answer: str, ans_nums: list[float]) -> bool:
    if value is None:
        return True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        forms = _num_forms(float(value))
        return any(round(a, 4) in forms or round(a, 2) in forms or round(a, 1) in forms for a in ans_nums)
    s = norm(str(value))
    if not s:
        return True
    if s in norm(answer):
        return True
    nums = numbers(str(value))                         # e.g. "1:23.4" or "2019 Monaco Grand Prix"
    words = [w for w in s.split() if len(w) > 3]
    return bool(words) and all(w in norm(answer) for w in words[-2:])


# The gold facts are what the question asks for, not every column the template returns:
# "How many podiums did Leclerc get in 2022?" is answered by Podiums alone.
METRIC_COLS = {
    "podiums": ["Podiums"], "wins": ["Wins"], "points": ["Points"], "avg_finish": ["Avg_Finish"],
    "starts": ["Starts"], "reliability": ["Reliability"], "races_held": ["Races_Held"],
    "location": ["Location", "Country"], "first_last": ["First_Race", "Last_Race"],
    "poles_count": ["Poles"], "q3_appearances": ["Q3_Appearances"],
    "most_podiums": ["Driver", "Podiums"], "most_wins": ["Driver", "Wins"],
}
# "Who has won the most ...", "fastest ...", "most points ...": only the first row answers the question
TOP1_TEMPLATES = {"circuit.top_winners", "pit_stops.fastest", "season.points_leader", "season.most_podiums", "season.most_wins",
                  "season.constructor_leader", "qualifying.grid_gain", "pit_stops.team_avg"}


def gold_spec(template_id: str, metric: str | None, key_cols: list[str]) -> tuple[list[str], int]:
    """(columns, number of rows) that make up the gold facts for one question."""
    cols = [c for c in METRIC_COLS.get(metric or "", []) if c in key_cols] or key_cols
    return cols, (1 if template_id in TOP1_TEMPLATES else 3)


def correctness(answer: str, rows: list[dict], key_cols: list[str], top_n: int = 3) -> float:
    ans_nums = numbers(answer)
    facts = [v for r in rows[:top_n] for c in key_cols if c in r for v in _value_strings(r[c])][:12]
    if not facts:
        return float("nan")
    return sum(fact_present(f, answer, ans_nums) for f in facts) / len(facts)


# Only a rate may be written as a percentage (Reliability 0.905 -> 90.5%); Points = 1 must not allow "100".
RATE_KEYS = ("reliab", "rate", "share", "pct", "percent")
FEATURE_LINE = re.compile(r"^- (?P<label>.+?) = (?P<val>-?\d+(?:\.\d+)?) (?P<unit>\S*)")


def _is_rate(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in RATE_KEYS)


def rate_values(context: str) -> list[float]:
    """Values of rate columns in the context text: cells under a rate header of a results table (rows_table:
    "| col | col |" header line, then data rows) and explanation feature lines "- label = value unit: ..."
    whose label is a rate/share or whose unit is "0-1"."""
    out, header = [], None
    for line in (context or "").splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if header is None:
                header = cells                         # first line of a table = column names
            else:
                out += [v for col, cell in zip(header, cells) if _is_rate(col) for v in numbers(cell)]
            continue
        header = None
        m = FEATURE_LINE.match(s)
        if m and (_is_rate(m["label"]) or m["unit"].strip("()") == "0-1"):      # unit "(0-1 scale)"
            out.append(float(m["val"]))
    return out


def allowed_numbers(context: str) -> set[float]:
    allowed = {0.0, 1.0, 2.0, 3.0}                     # "one/first/top three" style small numbers
    for v in numbers(context):
        allowed |= _num_forms(v, rate=False)
    for v in rate_values(context):
        allowed |= _num_forms(v, rate=True)
    return allowed


@__import__("functools").lru_cache(maxsize=1)
def _name_index():
    g = load()
    names = {norm(d["name"]) for d in g.drivers.values()} | {norm(c["name"]) for c in g.constructors.values()}
    surnames = {norm(d["surname"]) for d in g.drivers.values() if len(d["surname"]) > 4} - COMMON_WORDS
    return names, surnames


def unsupported(answer: str, context: str) -> dict:
    """Numbers and driver/team names in the answer that are not in the context."""
    allowed = allowed_numbers(context)
    extra_nums = [a for a in numbers(answer)
                  if not ({round(a, 4), round(a, 2), round(a, 1), float(round(a))} & allowed)]
    names, surnames = _name_index()
    a, c = norm(answer), norm(context)
    extra_names = sorted({n for n in names | surnames if re.search(rf"\b{re.escape(n)}\b", a)
                          and not re.search(rf"\b{re.escape(n)}\b", c) and len(n) > 3})
    return {"numbers": extra_nums, "names": extra_names}


def faithful(answer: str, context: str) -> float:
    u = unsupported(answer, context)
    return 0.0 if (u["numbers"] or u["names"]) else 1.0


def refused(answer: str) -> bool:
    return bool(REFUSAL_RE.search(answer or ""))


def causal(answer: str) -> bool:
    return bool(CAUSAL_RE.search(answer or ""))


FEATURE_WORDS = {
    "grid": ["grid position", "starting position", "grid slot", "starting grid", "starts from", "starting from",
             "start from", "on the grid", "grid"],
    "quali_position": ["qualifying position", "qualified", "qualifying result"],
    "q1_gap_pct": ["q1", "gap to the fastest", "gap to fastest", "qualifying pace"],
    "grid_penalty": ["penalt"],
    "drv_champ_rank_before": ["championship position", "championship standing", "standing", "championship rank"],
    "drv_points_share_before": ["share of the leader", "points share", "share of points", "leader's points"],
    "drv_podium_last5": ["podium rate", "recent podiums", "last 5 races", "last five races", "podiums in"],
    "drv_starts_before": ["career starts", "experience", "starts before"],
    "teammate_gap_last5": ["team-mate", "teammate"],
    "team_champ_rank_before": ["team's championship", "constructor standing", "team standing", "team's position"],
    "team_podium_rate_last5": ["team podium", "team's podium", "team's recent podium"],
    "team_mech_dnf_rate_last5": ["mechanical", "reliability", "dnf"],
    "era_index": ["era", "regulation"],
    "field_size": ["number of starters", "field size", "cars on the grid"],
    "is_season_opener": ["season opener", "first race of the season"],
}


def mentioned_features(text: str) -> set[str]:
    low = (text or "").lower()
    return {f for f, words in FEATURE_WORDS.items() if any(w in low for w in words)}


def fidelity(text: str, top_up, top_down, k: int = 3) -> dict:
    top = [f for f, _ in sorted(list(top_up) + list(top_down), key=lambda c: -abs(c[1]))[:k]]
    listed = {f for f, _ in list(top_up) + list(top_down)}
    named = mentioned_features(text)
    recall = len(set(top) & named) / len(top) if top else float("nan")
    precision = len(named & listed) / len(named) if named else float("nan")
    return {"top_k_recall": recall, "precision": precision, "named": sorted(named), "top": top}
