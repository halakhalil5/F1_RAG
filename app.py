"""
Streamlit app - Graph-RAG Formula 1 assistant (Milestone 3, Section 5).

    streamlit run app.py

Two views:
  Chat        - grounded Q&A, two models side by side, retrieval trace, entity cache, clarifications
  Prediction  - podium probability from the saved Milestone 1 model, live SHAP, LLM explanation
"""
from __future__ import annotations

import math

import altair as alt
import pandas as pd
import streamlit as st

from contracts import Turn
from f1rag import db, prediction as P
from f1rag import ui_theme as UI
from f1rag.ui_theme import esc
from f1rag.answer import DEFAULT_PROMPT_VERSION, TASK, explain
from f1rag.config import intent_method, llm_models
from f1rag.gazetteer import load as load_gazetteer
from f1rag.llm import has_key
from f1rag.pipeline import Session, log_turn
from intents import INTENTS, TRACE_HIDDEN

st.set_page_config(page_title="F1 Graph-RAG assistant", page_icon=":material/sports_motorsports:", layout="wide")


# --------------------------------------------------------------------------- cached resources
@st.cache_resource
def warm_up():
    load_gazetteer()
    _ = (P.pipeline(), P.lookup(), P.tree_explainer())
    return True


@st.cache_data(ttl=30)
def graph_online() -> bool:
    return db.ping()


@st.cache_data
def race_catalog() -> pd.DataFrame:
    fl = P.lookup()
    return fl[["raceId", "year", "round", "race", "date", "driverId", "forename", "surname", "team"]].copy()


warm_up()

# --------------------------------------------------------------------------- session state (one place)
ss = st.session_state
ss.setdefault("session", Session())
ss.setdefault("view", "Chat")
ss.setdefault("pred_meta", {"driver": "manual input", "race": "manual input", "driver_id": None,
                            "race_id": None, "constructor_id": None})
ss.setdefault("pred_source", {f: "default" for f in P.features()})
ss.setdefault("pred_result", None)
if "_goto" in ss:                      # programmatic view switch (chat -> prediction) before widgets render
    ss.view = ss.pop("_goto")
session: Session = ss.session
MODELS = llm_models()


SOURCE_LABEL = {"user": "you", "data": "M1 feature row of this race", "estimate": "computed from earlier races",
                "derived": "follows the grid/qualifying slot you gave", "default": "M1 default",
                "ask": "not in the data - please enter it; leave blank if unknown and the M1 default is used"}


def form_value(f, v):
    """A model value as the form widget holds it: None for blank, int unless the feature is a float."""
    return None if (v is None or (isinstance(v, float) and math.isnan(v))) else (
        int(v) if P.feature_info()[f].kind != "float" else float(v))


def load_prefill(driver_id, race_id, supplied=None, driver=None, race=None, season=None, what_if=False):
    """Fill the form: P.prefill(), then P.complete() (as the submit did) for every field still blank, so every
    field starts with a value. Filled fields keep a non-user source (gray label, help says where it came from)."""
    pf = P.prefill(driver_id, race_id, supplied or {}, season, what_if)
    raw = {f: form_value(f, pf["values"][f]) for f in P.features()}
    src = dict(pf["source"])
    done = P.complete({**raw, "_q1_gap_unknown": bool(pf["values"].get("_q1_gap_unknown"))}, src, race_id, season,
                      driver_id)
    source = dict(pf["source"])
    for f in P.features():
        if raw[f] is None and form_value(f, done[f]) is not None:
            raw[f] = form_value(f, done[f])
            source[f] = src.get(f) if src.get(f) not in (None, "user") else "default"
    # the Q1 gap is the only field complete() leaves blank (the M1 GapImputer fills it): it is marked unknown
    q1_unknown = bool(pf["values"].get("_q1_gap_unknown")) or raw["q1_gap_pct"] is None
    ss.pred_fill = {"values": raw, "source": source, "q1_unknown": q1_unknown}   # for "Default values"
    ss.pred_meta = {"driver": driver or "manual input", "race": race or "manual input", "driver_id": driver_id,
                    "race_id": race_id, "constructor_id": pf["constructor_id"], "season": season,
                    "ask_user": pf["ask_user"], "notes": pf["notes"], "what_if": what_if}
    restore_fill()


def restore_fill():
    """Put the last fill back into the form ("Default values"): values, sources, Q1-unknown box; clear the result."""
    fill = ss.pred_fill
    for f in P.features():
        ss[f"f_{f}"] = fill["values"][f]
    ss["f_q1_unknown"] = fill["q1_unknown"]
    ss.pred_source = dict(fill["source"])
    ss.pred_result = None
    ss.pred_field_errors = {}                          # red marks go with Default values / Manual input / Load
    ss.pop("_q1_start", None)


# Rules that name more than one field (the message starts with at most one label): phrase -> the other fields
RULE_FIELDS = [("pit-lane starter", ["pit_lane_start", "grid"]),
               ("at a season opener", ["is_season_opener"]),
               ("championship position must equal", ["drv_champ_rank_before", "drv_points_share_before"]),
               ("podium rate must be 0 and", ["drv_podium_last5", "teammate_gap_missing"]),
               ("team-mate gap must be 0", ["teammate_gap_last5"]),
               ("both team rates", ["team_podium_rate_last5", "team_mech_dnf_rate_last5"]),
               ("qualifying position must equal the grid", ["quali_position", "grid", "grid_penalty"]),
               ("only available when qualifying", ["has_quali"])]


def field_errors(errors: list[str]) -> dict[str, list[str]]:
    """Each P.validate() message at its field(s): the feature label it starts with, plus RULE_FIELDS.
    The caption drops "<label>: " when the message is about that field alone."""
    info = P.feature_info()
    by_label = sorted(info, key=lambda f: -len(info[f].label))      # longest label first
    out: dict[str, list[str]] = {}
    for e in errors:
        fields = [f for f in by_label if e.startswith(info[f].label)][:1]
        fields += [f for phrase, fs in RULE_FIELDS if phrase in e for f in fs]
        for f in dict.fromkeys(fields):
            prefix = info[f].label + ": "
            out.setdefault(f, []).append(e[len(prefix):] if e.startswith(prefix) else e)
    return out


def q1_start_value() -> float:
    """Starting Q1 gap when "unknown" is unticked: what the M1 GapImputer (the prediction pipeline's own step)
    gives for the current form, i.e. from the qualifying position; else the middle of the typical range."""
    try:
        row = {f: ss.get(f"f_{f}") for f in P.features()}
        row["q1_gap_pct"] = None
        X = pd.DataFrame([[float("nan") if row[f] is None else row[f] for f in P.features()]], columns=P.features())
        v = float(P.pipeline().named_steps["impute_gap"].transform(X)["q1_gap_pct"].iloc[0])
        if not math.isnan(v):
            return round(v, 3)
    except Exception:
        pass
    lo, hi = P.feature_info()["q1_gap_pct"].typical
    return round((lo + hi) / 2, 3)


def on_q1_toggle():
    """Ticked: Q1 gap empty (the imputer fills it on Predict). Unticked: a starting value, still not "user"."""
    src = ss.pred_fill["source"].get("q1_gap_pct", "default")
    if ss.get("f_q1_unknown"):
        ss["f_q1_gap_pct"] = None
        ss.pop("_q1_start", None)
        ss.pred_source["q1_gap_pct"] = src if src != "user" else "default"
    elif ss.get("f_q1_gap_pct") is None:
        ss["f_q1_gap_pct"] = ss["_q1_start"] = q1_start_value()
        if ss.pred_source.get("q1_gap_pct") == "user":
            ss.pred_source["q1_gap_pct"] = "default"


def on_predict():
    """Predict button callback (runs before the form is drawn, so labels and red marks update at once):
    anything the user changed compared with the last fill is now "user"; then the form is checked."""
    meta, base = ss.pred_meta, ss.pred_fill["values"]
    if meta["race_id"] or meta.get("season"):                      # manual input: as before, nothing is marked
        for f in P.features():
            v = ss.get(f"f_{f}")
            if v is None or (f == "q1_gap_pct" and ss.get("f_q1_unknown")):
                continue
            was = ss.get("_q1_start", base.get(f)) if f == "q1_gap_pct" and base.get(f) is None else base.get(f)
            if was is None or float(v) != float(was):
                ss.pred_source[f] = "user"
    values = {f: ss.get(f"f_{f}") for f in P.features()}
    if ss.get("f_q1_unknown"):
        values["q1_gap_pct"] = float("nan")              # Q1 gap unknown: the M1 GapImputer fills it
        values["_q1_gap_unknown"] = True
    # every field starts with a value, so an empty field was cleared by the user: refused ("a value is
    # required"), nothing is filled in
    errors = P.validate(values)
    if not errors:
        # nothing is empty here; complete() only applies the M1 consistency rules (e.g. the grid penalty
        # follows an edited grid / qualifying slot), as before
        values = P.complete(values, ss.pred_source, meta["race_id"], meta.get("season"), meta["driver_id"])
        errors = P.validate(values)
    ss.pred_check = {"errors": errors, "values": values}
    ss.pred_field_errors = field_errors(errors)
    ss["_predict"] = True


if "f_grid" not in ss or "pred_fill" not in ss:
    load_prefill(None, None)

# --------------------------------------------------------------------------- theme (UI only)
ss.setdefault("theme", UI.LIGHT)
THEME = ss.theme
T = UI.THEMES[THEME]
if UI.apply_native(THEME) and ss.get("_theme_rerun") != THEME:   # the browser takes the theme at run start
    ss["_theme_rerun"] = THEME
    st.rerun()
# st.markdown, not st.html: st.html's sanitiser strips <style>
st.markdown(UI.css(THEME, [f"f_{f}" for f, s in ss.pred_source.items() if s != "user"],
                   [f"f_{f}" for f in ss.get("pred_field_errors", {})]), unsafe_allow_html=True)


def flip_theme():
    ss.theme = UI.DARK if ss.theme == UI.LIGHT else UI.LIGHT

# --------------------------------------------------------------------------- header bar
with st.container(key="bb_header"):
    h_left, h_right = st.columns([4, 1.5], vertical_alignment="center")
    if ss.view == "Chat":
        h_left.html(f'<div class="bb-head">{UI.car_img(THEME)}<div><div class="bb-title">Graph-RAG Formula 1 '
                    'assistant</div><div class="bb-sub">Answers only from the Milestone 2 knowledge graph · '
                    'seasons 1950-2024</div></div></div>')
    else:
        h_left.html(f'<div class="bb-head">{UI.car_img(THEME)}<div><div class="bb-title">Podium prediction</div>'
                    '</div></div>')
    with h_right:
        st.segmented_control("View", ["Chat", "Prediction"], key="view", required=True)

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.html(f'<div class="bb-cap">Theme · {esc(THEME)}</div>')
    other = UI.DARK if THEME == UI.LIGHT else UI.LIGHT
    st.button(f"Theme: {THEME} (switch to {other})", key="theme_toggle", on_click=flip_theme,
              help=f"Switch to {other}")
    st.title(":material/sports_motorsports: F1 Graph-RAG")
    with st.container(key="bb_panel_garage"):
        st.html('<div class="bb-strip">Garage settings</div>')
        st.subheader("Compare two models")
        model_a = st.selectbox("Model A", MODELS, index=0, key="model_a")
        model_b = st.selectbox("Model B", MODELS, index=min(1, len(MODELS) - 1), key="model_b")
        few_shot = st.toggle("Few-shot prompt", value=False, help="Add worked example answers to the prompt.")
        prompt_version = st.selectbox("Prompt version", list(TASK), index=list(TASK).index(DEFAULT_PROMPT_VERSION),
                                      help="v1 = first run, v2 = after the before/after improvement.")
        answer_check = st.toggle("Answer check (recheck numbers and names)", value=False,
                                 help="After each answer, look for numbers and names that are not in the retrieved "
                                      "results. If any: retry once with them named; if they are still there, show the "
                                      "direct reading of the results instead.")
        methods = ["hybrid", "rules", "embedding"]
        method = st.selectbox("Intent classifier", methods, index=methods.index(intent_method()))
    with st.container(key="bb_panel_status"):
        st.html('<div class="bb-strip">Status</div>')
        st.caption(f"Knowledge graph: {'online' if graph_online() else 'offline'}")
        for m in dict.fromkeys([model_a, model_b]):
            st.caption(f"{m}: {'key set' if has_key(m) else 'no API key (fallback wording only)'}")
    cache_slot = st.empty()        # filled by draw_cache() AFTER this run's question is processed
    if st.button("New conversation", icon=":material/restart_alt:", width="stretch"):
        session.reset()
        st.rerun()


def draw_cache():
    """Entity cache panel. Drawn once per run, after the message is processed, so a new question's slots show
    at once (the sidebar code runs before the chat input is handled)."""
    with cache_slot.container(key="bb_panel_cache"):
        st.html('<div class="bb-strip accent">Strategy board · Entity cache</div>')
        cache = session.cache_view()
        if cache:
            last = session.turns[-1].entities if session.turns else None
            reused = set(last.from_cache) if last else set()
            rows = "".join(f'<tr><td class="slot">{esc(k)}</td><td class="val">{esc(v)}'
                           + ('<span class="bb-tag">FROM CACHE</span>' if k in reused else "") + "</td></tr>"
                           for k, v in cache.items())
            st.html(f'<table class="bb-cache" aria-label="Entities kept from previous turns"><tr><th>slot</th>'
                    f'<th>value</th></tr>{rows}</table>')
        else:
            st.caption("Empty - follow-ups reuse the last driver, team, race and season.")


# --------------------------------------------------------------------------- chat helpers
def dot(nodes, edges) -> str:
    def q(s):
        return str(s).replace('"', "'")
    g = UI.graph_style(THEME)
    lines = ["digraph G {", "rankdir=LR;", f'bgcolor="{g["bg"]}";',
             'node [shape=box, style="filled", fontname="Titillium Web", fontsize=10, penwidth=1.6];',
             f'edge [fontname="Titillium Web", fontsize=9, color="{g["muted"]}", fontcolor="{g["muted"]}"];']
    for n in nodes:
        if n["label"] == "Result":
            style = f'fillcolor="{g["accent"]}", color="{g["accent"]}", fontcolor="#000000"'
        else:
            style = (f'fillcolor="{g["fill"]}", color="{g["outline"].get(n["label"], g["muted"])}", '
                     f'fontcolor="{g["text"]}"')
        lines.append(f'"{q(n["id"])}" [label="{q(n["label"])}\\n{q(n["name"])}", {style}];')
    for e in edges:
        lines.append(f'"{q(e["source"])}" -> "{q(e["target"])}" [label="{q(e["type"])}"];')
    lines.append("}")
    return "\n".join(lines)


POSITION_COLS = ("position", "pos", "p")


def timing_tower(rows: list[dict]) -> str:
    """Decorative 'timing tower' of a result with a position-like column ('' if there is none)."""
    if not rows:
        return ""
    cols = {c.lower(): c for c in rows[0] if not c.startswith("_")}
    pos = next((cols[c] for c in POSITION_COLS if c in cols), None)
    drv = cols.get("driver")
    if not pos or not drv:
        return ""
    team = cols.get("constructor") or cols.get("team")
    out = []
    for r in rows:
        try:
            n = int(r[pos])
        except (TypeError, ValueError):
            continue
        chip = f"p{n}" if n in (1, 2, 3) else ""
        out.append(f'<div class="row"><span class="bb-chip {chip}">P{n}</span><span class="drv">{esc(r[drv])}</span>'
                   + (f'<span class="team">{esc(r[team])}</span>' if team else "") + "</div>")
    return f'<div class="bb-tower" aria-label="Timing tower">{"".join(out)}</div>' if out else ""


def render_trace(turn: Turn, idx: int):
    ret, ents, it = turn.retrieval, turn.entities, turn.intent
    c_int, c_ent = st.columns([2, 3])
    with c_int, st.container(key=f"bb_intent_{idx}"):
        st.markdown(f"**Intent:** `{it.intent}` ({it.method}, score {it.score})"
                    + (" - follow-up, cached intent" if it.is_followup else ""))
    if ents:
        rows = [{"slot": k, "value": str(v), "id": str(ents.values.get(k, "")), "from cache": k in ents.from_cache}
                for k, v in ents.names.items()]
        c_ent.dataframe(pd.DataFrame(rows), hide_index=True, alt="Extracted entities")
        if getattr(ents, "corrections", None):
            c_ent.caption("Spelling corrected: " + ", ".join(f"“{a}” → {b}" for a, b in ents.corrections.items()))
    if ret is None:
        return
    st.markdown(f"**Template:** `{ret.template_id}`")
    st.code(ret.cypher, language="cypher")
    st.markdown("**Parameters**")
    st.json({k: v for k, v in ret.params.items()}, expanded=False)
    if ret.error:
        st.error(ret.error)
        return
    if ret.is_graph:
        st.markdown("**Retrieved subgraph**")
        st.graphviz_chart(dot(ret.nodes, ret.edges))
        c1, c2 = st.columns(2)
        names = {n["id"]: f'{n["label"]}: {n["name"]}' for n in ret.nodes}
        c1.dataframe(pd.DataFrame(ret.nodes), hide_index=True, alt="Subgraph nodes")
        c2.dataframe(pd.DataFrame([{"source": names[e["source"]], "type": e["type"], "target": names[e["target"]]}
                                   for e in ret.edges]), hide_index=True, alt="Subgraph edges")
        stmts = sorted({f'({names[e["source"]].split(":")[0]})-[:{e["type"]}]->({names[e["target"]].split(":")[0]})'
                        for e in ret.edges})
        st.markdown("**Relationship statements**")
        st.html('<div class="bb-stmts" role="list">' + "".join(f'<div role="listitem">{esc(s)}</div>' for s in stmts)
                + "</div>")
    elif len(ret.rows) == 1 and len(ret.columns) <= 8:
        st.markdown("**Retrieved values**")
        vis = {k: v for k, v in ret.rows[0].items() if not k.startswith("_")}
        cols = st.columns(min(4, len(vis)))
        for i, (k, v) in enumerate(vis.items()):
            cols[i % len(cols)].metric(k.replace("_", " "), ", ".join(map(str, v)) if isinstance(v, list) else v)
    st.markdown("**Raw results**")
    st.dataframe(pd.DataFrame(ret.rows), hide_index=True, alt="Raw query results")
    if tower := timing_tower(ret.rows):
        st.html(tower)


def check_status(a) -> str:
    """Status line of the optional answer check (empty when the check was off or did not run)."""
    if not a.check_enabled or a.check_action == "none":
        return ""
    flags = ", ".join(map(str, a.check_flags))
    return {"passed": "Check: passed",
            "retried": f"Check: retried (removed: {flags})",
            "fallback": f"Check: replaced by direct reading (extra: {flags})"}.get(a.check_action, "")


STATUS_COLOR = {"passed": "ok", "retried": "warn_text", "fallback": "accent_text"}


def driver_code(meta: dict) -> str:
    """3-letter code for the prediction banner: the driver's code, else the first letters of the surname."""
    did = meta.get("driver_id")
    g = load_gazetteer()
    if did is None or did not in g.drivers:
        return "—"
    code = next((c for c, ids in g.driver_codes.items() if did in ids), None)
    return code or str(g.drivers[did]["surname"])[:3].upper()


def render_turn(turn: Turn, idx: int):
    st.html('<span class="bb-badge">BOX BOX</span>')
    if turn.entities is not None and getattr(turn.entities, "corrections", None):
        st.caption("I read " + ", ".join(f"“{a}” as {b}" for a, b in turn.entities.corrections.items()) + ".")
    if turn.status in ("clarify", "rephrase"):
        st.markdown(turn.clarifying_question)
        return
    if turn.status == "out_of_scope":
        with st.container(key=f"bb_warnpanel_{idx}"):          # refusal, no retrieval trace
            st.html('<div class="bb-cap warn">Track limits · out of scope</div>')
            st.markdown(turn.note)
        return
    if turn.status == "prediction":
        st.info(turn.note, icon=":material/query_stats:")
        return
    if turn.status in ("no_data", "graph_error"):
        with st.container(key=f"bb_warnpanel_{idx}"):
            st.html('<div class="bb-cap warn">Red flag · ' + ("no data" if turn.status == "no_data" else "graph error")
                    + "</div>")
            st.markdown(turn.note)
    else:
        cols = st.columns(len(turn.answers))
        for j, (col, a) in enumerate(zip(cols, turn.answers)):
            with col, st.container(key=f"bb_card_{idx}_{j}"):
                letter = "AB"[j] if j < 2 else str(j + 1)
                st.html(f'<div class="bb-cardhead{" b" if j else ""}"><span class="bb-badge{" dark" if j else ""}">'
                        f'{letter}</span><span class="bb-mono">{esc(a.model)}</span>'
                        + (" - few-shot" if a.few_shot else "") + "</div>")
                left = right = ""
                if a.api_error:
                    st.html('<div class="bb-cap accent">Radio lost</div>')
                    st.error("API connection error")
                    st.markdown(a.fallback_text)
                else:
                    st.markdown(a.text)
                    retried = a.check_action in ("retried", "fallback")
                    lat, t_in, t_out = ((a.latency_total_s, a.tokens_in_total, a.tokens_out_total) if retried
                                        else (a.latency_s, a.tokens_in, a.tokens_out))
                    right = f"{lat:.2f}s - {t_in} in / {t_out} out tokens" + (" (incl. retry)" if retried else "")
                if status := check_status(a):
                    color = T[STATUS_COLOR.get(a.check_action, "muted")]
                    left = f'<span class="bb-status {esc(a.check_action)}">{UI.flag_svg(color)}{esc(status)}</span>'
                if left or right:
                    st.html(f'<div class="bb-cardfoot"><span>{left}</span><span class="bb-mono">{esc(right)}</span>'
                            "</div>")
    if turn.intent.intent not in TRACE_HIDDEN:
        with st.container(key=f"bb_trace_{idx}"):
            with st.expander("Retrieval trace", icon=":material/account_tree:"):
                render_trace(turn, idx)


# --------------------------------------------------------------------------- chat view
if ss.view == "Chat":
    st.header("Ask about Formula 1 (1950-2024)")
    if not session.turns:
        st.caption("Try: \"How many podiums did Leclerc get in 2022?\" then \"And in 2020?\"  -  "
                   "\"Who won the 2019 German Grand Prix?\"  -  \"Predict Norris at the 2024 Miami Grand Prix\"")
    for i, t in enumerate(session.turns):
        with st.chat_message("user"):
            st.html('<div class="bb-cap">You · radio</div>')
            st.markdown(t.message.split(" / ")[-1])
        with st.chat_message("assistant", avatar=":material/sports_motorsports:"):
            render_turn(t, i)
    if prompt := st.chat_input("Ask a question about drivers, teams, races, circuits, pit stops...", key="chat"):
        with st.chat_message("user"):
            st.html('<div class="bb-cap">You · radio</div>')
            st.markdown(prompt)
        with st.chat_message("assistant", avatar=":material/sports_motorsports:"):
            with st.spinner("Retrieving from the knowledge graph..."):
                turn = session.process(prompt, list(dict.fromkeys([model_a, model_b])), few_shot, prompt_version,
                                       method, answer_check=answer_check)
            draw_cache()                               # the new slots appear together with the answer
            render_turn(turn, len(session.turns) - 1)
        if turn.status == "prediction" and session.prediction_request:
            req = session.prediction_request
            load_prefill(req["driver_id"], req["race_id"], req["supplied"], req["driver"], req["race"],
                         req.get("season"), req.get("what_if", False))
            cat = race_catalog()                       # the Load selectors show the race that came from chat
            hit = cat[(cat.raceId == req["race_id"]) & (cat.driverId == req["driver_id"])]
            if len(hit):
                ss.ld_year, ss.ld_race, ss.ld_driver = int(hit.year.iloc[0]), int(req["race_id"]), int(req["driver_id"])
            session.prediction_request = None
            ss["_goto"] = "Prediction"
        st.rerun()

# --------------------------------------------------------------------------- prediction view
else:
    # the view title "Podium prediction" is shown in the header bar above
    st.caption("Saved Milestone 1 random forest - nothing is retrained. Gray labels = values you did not enter "
               "(computed from the data before the race, or a default). Edit any value, then press Predict.")
    cat = race_catalog()
    with st.expander("Load the pre-race features of a real race", icon=":material/download:",
                     expanded=ss.pred_meta["race_id"] is None):
        c1, c2, c3, c4, c5 = st.columns([1, 2, 2, 1, 1.3], vertical_alignment="bottom")
        years = sorted(cat.year.unique(), reverse=True)
        year = c1.selectbox("Season", years, key="ld_year")
        races = cat[cat.year == year].drop_duplicates("raceId").sort_values("round")
        race_id = c2.selectbox("Race", races.raceId, format_func=lambda r: races.set_index("raceId").race[r],
                               key="ld_race")
        drv = cat[cat.raceId == race_id].sort_values("surname")
        driver_id = c3.selectbox("Driver", drv.driverId,
                                 format_func=lambda d: " ".join(drv.set_index("driverId").loc[d, ["forename", "surname"]]),
                                 key="ld_driver")
        if c4.button("Load", width="stretch"):
            g = load_gazetteer()
            load_prefill(int(driver_id), int(race_id), {}, g.driver_name(int(driver_id)), g.race_name(int(race_id)))
            st.rerun()
        # manual input: race_id None, so the selection-changed warning below is not shown
        if c5.button("Manual input", width="stretch",
                     help="Forget the loaded race and start from the Milestone 1 defaults."):
            load_prefill(None, None)                   # M1 defaults in every box, gray labels, result cleared
            st.rerun()
        loaded = ss.pred_meta
        if loaded["race_id"] is not None and (race_id != loaded["race_id"] or driver_id != loaded["driver_id"]):
            g = load_gazetteer()
            st.caption(f":orange[:material/warning: Selection changed: press Load to use "
                       f"{g.race_name(int(race_id))} / {g.driver_name(int(driver_id))}.]")
    meta = ss.pred_meta
    st.html(f'<div class="bb-banner"><div class="code" aria-hidden="true">{esc(driver_code(meta))}</div>'
            f'<div class="who"><b>Driver:</b> {esc(meta["driver"])} &nbsp;-&nbsp; <b>Race:</b> {esc(meta["race"])}'
            "</div></div>")
    if meta.get("ask_user"):
        asked = ", ".join(info_.label.lower() for f, info_ in P.feature_info().items() if f in meta["ask_user"])
        if meta.get("season") or meta.get("race_id"):
            st.info(f"There is no Milestone 1 row for this driver and race, so these could not be fetched: "
                    f"**{asked}**. Enter them if you know them; any you leave blank get the Milestone 1 default "
                    "(no standing yet; grid = the driver's median of the last 5 grid slots) and the prediction "
                    "still runs. The Q1 gap can stay unknown. Everything else was computed from the driver's "
                    "and team's races before it.", icon=":material/edit:")
        else:
            st.info("Load a real race above, or enter the values you know. Every field starts with a value (gray = "
                    "default or from the data). Edit any value; an empty field is refused. The Q1 gap can stay "
                    "unknown.", icon=":material/edit:")
    elif meta.get("what_if") and meta.get("race_id") is None:
        st.info("What-if for a race that is not in the data: every value you did not give was filled with its "
                "default (gray). Change any of them before pressing Predict.", icon=":material/science:")
    info = P.feature_info()
    groups = P.meta()["feature_groups"]
    titles = {"grid": "Grid", "qualifying": "Qualifying", "driver_form": "Driver form before the race",
              "team_form": "Team form before the race", "context": "Context"}
    st.button("Default values", icon=":material/restart_alt:", on_click=restore_fill,
              help="Restore every field to the values it was filled with (the loaded race, the values from the chat "
                   "message, or the Milestone 1 defaults) and clear the result.")
    form_panel = st.container(key="bb_panel_form")
    form_panel.html('<div class="bb-strip">Race engineer sheet · pre-race features</div>'
                    )
    # a plain bordered container, not st.form: inside a form the "Q1 gap unknown" box could not enable/disable the
    # Q1 field until Predict. Edits still predict nothing until Predict is pressed.
    errs_at = ss.get("pred_field_errors", {})
    with form_panel, st.container(border=True, key="bb_pred_form"):
        for gname, feats in groups.items():
            fieldset = st.container(key=f"bb_fs_{gname}")
            fieldset.html(f'<div class="bb-legend">{esc(titles[gname])}</div>')
            cols = fieldset.columns(4)
            for i, f in enumerate(feats):
                fi = info[f]
                src = ss.pred_source.get(f, "default")
                label = fi.label + (f" ({fi.unit})" if fi.unit and fi.kind != "binary" else "")
                label = label if src == "user" else f":gray[{label}]"
                help_ = (f"{fi.help} Valid range {fi.lo:g}-{fi.hi:g}; typical {fi.typical[0]:g}-{fi.typical[1]:g}. "
                         f"Source: {SOURCE_LABEL.get(src, 'M1 default')}"
                         + (f" ({meta['notes'][f]})" if f in meta.get("notes", {}) else "") + ".")
                col = cols[i % 4]
                if fi.kind == "binary":
                    col.selectbox(label, [0, 1], format_func=lambda x: "Yes" if x else "No", key=f"f_{f}", help=help_)
                elif fi.kind == "era":
                    opts = P.era_options()
                    col.selectbox(label, [i for i, _ in opts], format_func=dict(opts).get, key=f"f_{f}", help=help_)
                elif fi.kind == "int":
                    # value=None: a cleared field stays empty (refused on Predict) instead of turning into 0
                    col.number_input(label, value=None, step=1, key=f"f_{f}", help=help_, placeholder="blank = default")
                else:
                    col.number_input(label, value=None, step=0.01, format="%.3f", key=f"f_{f}", help=help_,
                                     placeholder="blank = default",
                                     disabled=f == "q1_gap_pct" and bool(ss.get("f_q1_unknown")))
                for msg in errs_at.get(f, []):            # this field's message(s) from the last Predict
                    col.html(f'<div class="bb-ferr" role="alert">{esc(msg)}</div>')
                if f == "q1_gap_pct":
                    col.checkbox("Q1 gap unknown (impute from qualifying position)", key="f_q1_unknown",
                                 on_change=on_q1_toggle)
                    if ss.get("f_q1_unknown"):
                        col.caption("Estimated from the qualifying position when you press Predict.")
        # on_predict marks the edited fields as "user" and checks the form before it is drawn
        st.button("Predict", icon=":material/query_stats:", type="primary", on_click=on_predict)

    predict_now = ss.pop("_predict", False)
    if predict_now or ss.get("pred_field_errors"):
        # the summary stays while the red field marks do (edits rerun the page now that it is not a st.form)
        errors, values = ss.pred_check["errors"], ss.pred_check["values"]
        if errors:
            ss.pred_result = None
            with st.container(key="bb_stewards"):
                st.html('<div class="bb-cap warn">Stewards\' decision</div>')
                st.error("\n".join(f"- {e}" for e in errors), title="Some values are missing or out of range - "
                                                                      "no probability was computed")
        elif predict_now:
            with st.spinner("Scoring and explaining..."):
                pred = P.predict(values, meta["driver"], meta["race"],
                                 [f for f, s in ss.pred_source.items() if s != "user"], meta["driver_id"],
                                 meta["race_id"], meta["constructor_id"])
                exp = explain(pred, model_a)
            ss.pred_result = (pred, exp)
            t = Turn(message=f"[prediction view] {meta['driver']} @ {meta['race']}",
                     intent=session.turns[-1].intent if session.turns and session.turns[-1].status == "prediction"
                     else __import__("contracts").IntentResult(intent="podium_prediction", method="manual"),
                     prediction=pred, answers=[exp], status="prediction")
            log_turn(t, session.session_id)

    if ss.pred_result:
        pred, exp = ss.pred_result
        lit = round(pred.probability * 10)                      # rev lights: decorative, 1 light = 10%
        revs = "".join(f'<span class="{"on " + ("g" if i < 3 else "a" if i < 6 else "n") if i < lit else ""}">'
                       "</span>" for i in range(10))
        fin = pred.actual_finish
        finish = (f'<span class="bb-chip{f" p{fin}" if fin in (1, 2, 3) else ""}">P{fin}</span>' if fin
                  else "unknown")
        st.html(f'<div class="bb-tiles">'
                f'<div class="bb-tile"><div class="lab">Podium probability</div>'
                f'<div class="val">{pred.probability * 100:.1f}%</div><div class="bb-revs" aria-hidden="true">{revs}'
                f'</div></div>'
                f'<div class="bb-tile"><div class="lab">Predicted class</div>'
                f'<div class="bb-class{" podium" if pred.label == "podium" else ""}">{esc(pred.label)}</div></div>'
                f'<div class="bb-tile"><div class="lab">Threshold (M1)</div>'
                f'<div class="val">{pred.threshold * 100:.1f}%</div></div>'
                f'<div class="bb-tile"><div class="lab">Actual finish</div><div class="val">{finish}</div></div>'
                "</div>")
        # what-if: a value edited in the form (values given in the chat message are "user" in the fill already)
        fill_src = ss.pred_fill["source"]
        if meta.get("race_id") is not None and any(s == "user" and fill_src.get(f) != "user"
                                                   for f, s in ss.pred_source.items()):
            st.caption("Actual finish is the real result of this race; your edited values make this a what-if.")
        left, right = st.columns(2)
        with left, st.container(key="bb_panel_shap"):
            st.html('<div class="bb-strip">Local explanation (SHAP, live for this row)</div>')
            contrib = pd.DataFrame(pred.__dict__["all_contributions"], columns=["feature", "shap"])
            contrib["label"] = contrib.feature.map(lambda f: info[f].label)
            contrib["pp"] = contrib.shap * 100
            contrib = contrib.reindex(contrib.pp.abs().sort_values(ascending=False).index).head(10)
            contrib["direction"] = contrib.pp.map(lambda v: "pushes up" if v > 0 else "pushes down")
            chart = alt.Chart(contrib).mark_bar().encode(
                x=alt.X("pp:Q", title="Contribution (percentage points)"),
                y=alt.Y("label:N", sort=None, title=None),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["pushes up", "pushes down"],
                                                               range=[T["ok"], T["accent"]]), legend=None),
                tooltip=["label", alt.Tooltip("pp:Q", format="+.2f")])
            chart = chart.properties(background="transparent").configure_axis(
                labelColor=T["text"], titleColor=T["muted"], gridColor=T["border"], domainColor=T["strong"],
                tickColor=T["strong"], labelFont="Titillium Web", titleFont="Titillium Web",
                labelFontSize=12).configure_view(stroke=None)
            st.altair_chart(chart, alt="SHAP contributions of the top 10 features")
            st.caption(f"Baseline {pred.__dict__['base_value'] * 100:.1f}% + contributions = "
                       f"{pred.probability * 100:.1f}%. A contribution is what the model relies on, not a cause.")
            if st.toggle("Also show LIME"):
                lime = pd.DataFrame(P.lime_contributions(pred.features), columns=["condition", "weight"])
                st.altair_chart(alt.Chart(lime).mark_bar().encode(x="weight:Q", y=alt.Y("condition:N", sort=None)),
                                alt="LIME weights")
        with right, st.container(key="bb_panel_explain"):
            st.html(f'<div class="bb-strip">Explanation <span class="bb-mono bb-plain">- {esc(exp.model)}</span>'
                    "</div>")
            if exp.api_error:
                st.error("API connection error")
                st.markdown(exp.fallback_text)
            else:
                st.markdown(exp.text)
        if pred.graph_facts:
            with st.expander("Pre-race graph facts used in the explanation", icon=":material/account_tree:"):
                for r in pred.graph_facts:
                    st.markdown(f"`{r.template_id}`")
                    st.dataframe(pd.DataFrame([{k: v for k, v in row.items() if not k.startswith("_")}
                                               for row in r.rows]), hide_index=True, alt=r.template_id)

# --------------------------------------------------------------------------- entity cache (both views)
draw_cache()     # a run that handled a chat message drew it right after processing, then reran before this line
