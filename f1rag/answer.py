"""
Member 3 - grounded answers (Section 3) and the prediction explanation (Section 4.c).

Prompt = PERSONA + CONTEXT (question, intent, entities, scope, retrieved rows) + TASK rules.
  * few_shot=True adds worked example answers (zero-shot vs few-shot comparison)
  * prompt_version selects the task rules ("v1" first run, "v2" after the before/after improvement)
  * no key / failed call -> Answer.api_error=True and the text is a direct reading of the rows
  * answer_check=True runs f1rag/answer_check.py after the model: on unsupported numbers/names it retries once
    with them named, then falls back to the direct reading of the rows (default off)
"""
from __future__ import annotations

import json

from contracts import Answer, Entities, Prediction, Retrieval
from intents import INTENTS

from .answer_check import check_answer
from .llm import LLMError, LLMReply, chat, has_key
from .templates import scope_of, visible_rows

PERSONA = ("You are \"Box Box\", the data analyst on a Formula 1 team's pit wall. Fans send you questions and "
           "your data engineer hands you the matching rows from the team's Formula 1 knowledge graph "
           "(world-championship seasons 1950-2024). You explain those numbers clearly and never go beyond them.")

TASK = {
    "v1": [
        "Answer the user's question using ONLY the retrieved results above.",
        "Quote numbers and names exactly as they appear in the results (decimals may be rounded to 2 places; "
        "a 0-1 reliability or rate may be written as a percentage).",
        "Do not add any count, name, date or fact that is not in the results.",
        "If the results do not contain what the question asks, say that the data is insufficient.",
        "State the scope of the figures in a short clause (what the data covers or excludes).",
        "Be conversational but precise: 1-3 sentences, no tables, no bullet lists.",
    ],
}
TASK["v2"] = TASK["v1"] + [
    "Start with the direct answer to the question, then the scope.",
    "Do not do any arithmetic yourself (no differences, sums, percentages of totals or averages) unless the "
    "value is already a column in the results; the only exception is writing a 0-1 rate as a percentage.",
    "Mention only the columns that answer the question (see 'Asked metric'); ignore the other columns.",
    "When several rows are returned, keep their order and do not merge them.",
]
DEFAULT_PROMPT_VERSION = "v2"

FEW_SHOT = """Worked examples (format only - their numbers are NOT part of the current data):

Example 1
Question: How many races did Sebastian Vettel win in 2013?
Asked metric: wins
Results (1 row):
| Driver | Starts | Points | Wins | Podiums |
| Sebastian Vettel | 19 | 397.0 | 13 | 16 |
Answer: Sebastian Vettel won 13 Grands Prix in 2013, from 19 starts. That counts Grand Prix wins only, as recorded in the knowledge graph.

Example 2
Question: Who was on the podium at the 2021 Abu Dhabi Grand Prix?
Asked metric: podium
Results (3 rows):
| Race | Position | Driver | Constructor |
| 2021 Abu Dhabi Grand Prix | 1 | Max Verstappen | Red Bull |
| 2021 Abu Dhabi Grand Prix | 2 | Lewis Hamilton | Mercedes |
| 2021 Abu Dhabi Grand Prix | 3 | Carlos Sainz | Ferrari |
Answer: The 2021 Abu Dhabi Grand Prix podium was Max Verstappen (Red Bull) in first, Lewis Hamilton (Mercedes) second and Carlos Sainz (Ferrari) third, based on the official finishing order.

Example 3
Question: How many fastest laps did this team set in 2019?
Asked metric: summary
Results (1 row):
| Constructor | Races | Points | Wins |
| Example Team | 21 | 100.0 | 0 |
Answer: The retrieved data doesn't include fastest laps, so I can't answer that from the knowledge graph. It only has the team's 21 races, 100 points and 0 wins in that season.
"""


# --------------------------------------------------------------------------- formatting
def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:g}" if abs(v) >= 1e-3 or v == 0 else f"{v:.4f}"
    if isinstance(v, list):
        return ", ".join(_fmt(x) for x in v)
    return str(v)


def rows_table(rows: list[dict]) -> str:
    if not rows:
        return "(no rows)"
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |"]
    lines += ["| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def entity_text(entities: Entities) -> str:
    items = [f"{k}={v}" for k, v in entities.names.items() if k not in ("metric", "gp")]
    return ", ".join(items) or "(none)"


def build_context(question: str, intent: str, entities: Entities, ret: Retrieval) -> str:
    rows = visible_rows(ret)
    spec = INTENTS.get(intent, {})
    return (f"Question: {question}\n"
            f"Detected intent: {intent} - {spec.get('description', '')}\n"
            f"Extracted entities: {entity_text(entities)}\n"
            f"Asked metric: {entities.values.get('metric', 'summary')}\n"
            f"Template: {ret.template_id}\n"
            f"Data scope: {scope_of(ret)}\n"
            f"Results ({len(rows)} row{'s' if len(rows) != 1 else ''}):\n{rows_table(rows)}")


def build_prompt(question: str, intent: str, entities: Entities, ret: Retrieval, few_shot: bool = False,
                 prompt_version: str = DEFAULT_PROMPT_VERSION) -> tuple[str, str]:
    system = PERSONA
    task = "\n".join(f"{i}. {r}" for i, r in enumerate(TASK[prompt_version], 1))
    user = ("### Context\n" + build_context(question, intent, entities, ret) +
            ("\n\n### Examples\n" + FEW_SHOT if few_shot else "") +
            "\n\n### Task\n" + task + "\n\nAnswer:")
    return system, user


def fallback_text(ret: Retrieval) -> str:
    """Direct reading of the retrieved rows (shown when the model call fails or no key is set)."""
    rows = visible_rows(ret)
    if not rows:
        return "The knowledge graph has no data for that question."
    head = "From the knowledge graph"
    if len(rows) == 1:
        return f"{head}: " + "; ".join(f"{k.replace('_', ' ')}: {_fmt(v)}" for k, v in rows[0].items()) + "."
    lines = [f"{head} ({len(rows)} rows):"]
    for i, r in enumerate(rows, 1):
        lines.append(f"{i}. " + "; ".join(f"{k.replace('_', ' ')}: {_fmt(v)}" for k, v in r.items()))
    return "\n".join(lines)


# --------------------------------------------------------------------------- grounded answer
RETRY_LINE = "These values are not in the results, remove them: "


def answer(question: str, intent: str, entities: Entities, retrieval: Retrieval, model: str,
           few_shot: bool = False, prompt_version: str = DEFAULT_PROMPT_VERSION, answer_check: bool = False,
           reuse_reply: LLMReply | None = None) -> Answer:
    """reuse_reply (evaluation only): a saved first reply used instead of calling the model, so the check can
    be applied to existing answers and only the retry costs a call."""
    fb = fallback_text(retrieval)
    system, user = build_prompt(question, intent, entities, retrieval, few_shot, prompt_version)
    prompt = system + "\n\n" + user
    base = dict(model=model, prompt=prompt, few_shot=few_shot, fallback_text=fb, check_enabled=answer_check)
    if reuse_reply is not None:
        r = reuse_reply
    else:
        if not has_key(model):
            return Answer(text=fb, api_error=True, **base)          # API failure: no check, as before
        try:
            r = chat(model, system, user)
        except LLMError:
            return Answer(text=fb, api_error=True, **base)
    a = Answer(text=r.text or fb, latency_s=r.latency_s, tokens_in=r.tokens_in, tokens_out=r.tokens_out,
               latency_total_s=r.latency_s, tokens_in_total=r.tokens_in, tokens_out_total=r.tokens_out, **base)
    if not answer_check:
        return a
    return _apply_check(a, question, entities, retrieval, system, user)


def _apply_check(a: Answer, question: str, entities: Entities, retrieval: Retrieval, system: str,
                 user: str) -> Answer:
    first = check_answer(a.text, retrieval, entities, question)
    a.check_flags = first.flags
    if first.passed:
        a.check_passed, a.check_action = True, "passed"
        return a
    line = RETRY_LINE + ", ".join(first.flags)
    retry_user = user.removesuffix("Answer:") + line + "\n\nAnswer:"
    a.prompt += "\n\n--- retry (answer check) ---\n" + line
    try:
        r = chat(a.model, system, retry_user)
    except LLMError:                                    # the retry call failed: show the facts, report the error
        a.text, a.api_error, a.check_passed, a.check_action = a.fallback_text, True, False, "fallback"
        return a
    a.latency_total_s = round(a.latency_total_s + r.latency_s, 3)
    a.tokens_in_total += r.tokens_in
    a.tokens_out_total += r.tokens_out
    if r.text and check_answer(r.text, retrieval, entities, question).passed:
        a.text, a.check_passed, a.check_action = r.text, True, "retried"
    else:
        a.text, a.check_passed, a.check_action = a.fallback_text, False, "fallback"
    return a


# --------------------------------------------------------------------------- prediction explanation
EXPLAIN_PERSONA = ("You are \"Box Box\", a friendly Formula 1 race engineer who explains the team's podium-prediction "
                   "model to fans with no technical background.")

EXPLAIN_TASK = [
    "Explain the prediction in 4-6 plain sentences for a non-technical Formula 1 fan.",
    "Say which features pushed the probability UP and which pushed it DOWN, and roughly by how much, using the "
    "percentage-point contributions given (e.g. 'about +9 points').",
    "A contribution shows what the model relies on; it is NOT a cause. Never say a feature caused, led to, "
    "made or guaranteed the result. Use wording like 'the model gave weight to' or 'counted in favour'.",
    "Only mention features, values and graph facts listed above. Do not invent any number, name or fact.",
    "If graph facts are given, you may cite one or two as supporting context (they are from races before this one).",
    "If the actual finish is given, you may mention it in one short sentence at the end.",
    "Read each value as its note in brackets says: a rate is a share, not a count; a negative team-mate gap "
    "means finishing AHEAD of the team-mate; a value marked 'default' is a placeholder, not a real result.",
]

_RATES = {"drv_podium_last5": "of the driver's last 5 starts were podiums", "team_podium_rate_last5":
          "of the team's last 5 races had a podium", "team_mech_dnf_rate_last5":
          "of the team's recent entries retired with a mechanical failure"}


def value_note(f: str, x: dict) -> str:
    """What a feature value means, so a language model cannot misread a rate as a count, flip the sign of the
    team-mate gap, or treat an M1 "no data" default as a real result (misreads found in the first run, §4)."""
    v = x.get(f)
    if v is None or v != v:
        return ""
    if f in _RATES:
        return f"{v * 100:.0f}% {_RATES[f]} (a share, not a count)"
    if f in ("drv_champ_rank_before", "drv_points_share_before") and x.get("no_standing_yet") == 1:
        return "default: no championship standing yet this season (first race), not a real position"
    if f == "team_champ_rank_before" and x.get("is_season_opener") == 1:
        return "default: no team standing yet at a season opener, not a real position"
    if f == "drv_points_share_before":
        return f"{v * 100:.0f}% of the championship leader's points"
    if f == "teammate_gap_last5":
        if x.get("teammate_gap_missing") == 1:
            return "default: no recent team-mate comparison available"
        if v < 0:
            return f"finished on average {abs(v):g} places AHEAD of the team-mate"
        return f"finished on average {v:g} places behind the team-mate" if v > 0 else "level with the team-mate"
    if f == "drv_starts_before" and v == 0:
        return "debut: no earlier starts"
    if f in ("pit_lane_start", "has_quali", "no_standing_yet", "drv_no_recent_history", "teammate_gap_missing",
             "team_no_recent_history", "is_season_opener"):
        return "yes" if v == 1 else "no"
    return ""


def _pp(v: float) -> str:
    return f"{v * 100:+.1f} pp"


def explain_context(p: Prediction) -> str:
    from .prediction import feature_info, global_findings
    info = feature_info()
    lines = [f"Driver: {p.driver}", f"Race: {p.race}",
             f"Podium probability: {p.probability * 100:.1f}% (decision threshold {p.threshold * 100:.1f}%)",
             f"Predicted class: {p.label}",
             f"Model baseline (average probability): {p.__dict__.get('base_value', 0) * 100:.1f}%"]
    if p.actual_finish is not None:
        lines.append(f"Actual finishing position: {p.actual_finish}")

    def val(f):
        v = p.features[f]
        return "unknown (imputed)" if v != v else _fmt(v)

    def unit(f):        # "= 0 0-1" read as "= 0-1": the 0-1 scale is written in brackets
        return "(0-1 scale)" if info[f].unit == "0-1" else info[f].unit

    def line(f, c):
        note = value_note(f, p.features)
        return f"- {info[f].label} = {val(f)} {unit(f)}".rstrip() + (f" [{note}]" if note else "") + f": {_pp(c)}"

    lines.append("\nFeatures that pushed the probability UP (local SHAP contribution):")
    lines += [line(f, c) for f, c in p.top_up] or ["- none"]
    lines.append("Features that pushed the probability DOWN:")
    lines += [line(f, c) for f, c in p.top_down] or ["- none"]
    if p.defaulted:
        lines.append("Values not given by the user (taken from data or defaults): " +
                     ", ".join(info[f].label for f in p.defaulted if f in info))
    lines.append("\nGlobal importance from Milestone 1 (mean |SHAP| over the training data):")
    lines += [f"- {g['label']}: {g['direction']}" for g in global_findings(6)]
    if p.graph_facts:
        lines.append("\nPre-race graph facts (only races before this one):")
        for r in p.graph_facts:
            if r.rows:
                lines.append(f"[{r.template_id}] {scope_of(r)}\n{rows_table(visible_rows(r))}")
    return "\n".join(lines)


def explanation_fallback(p: Prediction) -> str:
    from .prediction import feature_info
    info = feature_info()
    up = ", ".join(f"{info[f].label.lower()} ({_pp(c)})" for f, c in p.top_up[:3]) or "nothing notable"
    down = ", ".join(f"{info[f].label.lower()} ({_pp(c)})" for f, c in p.top_down[:3]) or "nothing notable"
    return (f"The model gives {p.driver} a {p.probability * 100:.1f}% podium probability at {p.race} "
            f"(threshold {p.threshold * 100:.1f}%), so it predicts '{p.label}'. The model relied most on "
            f"{up} in favour, and {down} against. These are the model's weights, not causes.")


def explain(p: Prediction, model: str) -> Answer:
    fb = explanation_fallback(p)
    task = "\n".join(f"{i}. {r}" for i, r in enumerate(EXPLAIN_TASK, 1))
    user = "### Context\n" + explain_context(p) + "\n\n### Task\n" + task + "\n\nExplanation:"
    prompt = EXPLAIN_PERSONA + "\n\n" + user
    if not has_key(model):
        return Answer(model=model, text=fb, prompt=prompt, api_error=True, fallback_text=fb)
    try:
        r = chat(model, EXPLAIN_PERSONA, user, max_tokens=800)
    except LLMError:
        return Answer(model=model, text=fb, prompt=prompt, api_error=True, fallback_text=fb)
    return Answer(model=model, text=r.text or fb, prompt=prompt, latency_s=r.latency_s, tokens_in=r.tokens_in,
                  tokens_out=r.tokens_out, fallback_text=fb, latency_total_s=r.latency_s,
                  tokens_in_total=r.tokens_in, tokens_out_total=r.tokens_out)
