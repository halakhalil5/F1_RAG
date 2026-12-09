# Member 4: Session state and integration

**Owns:** connecting the stages into one working system:
* the session cache from Section 1.b and follow-up handling;
* clarification turns, including two questions in one message;
* the log and the retrieval trace;
* the Streamlit application (Section 5), including validation of the manual feature input.

**Files:** `f1rag/pipeline.py`, `app.py`, `f1rag/ui_theme.py` (light and dark themes, styling), `contracts.py`,
`f1rag/config.py`, `f1rag/db.py`, and the prediction-form parts of `f1rag/prediction.py` (`feature_info`,
`validate`, `_rule_conflicts`; `complete` for the M1 consistency rules).

## The whole pipeline in one paragraph

A message is classified into one of 10 intents. Out-of-scope messages are refused at once. For the others,
the entities are extracted, and anything missing or ambiguous is asked back. A parameterised Cypher template
runs on the Milestone 2 graph and returns named rows, and two LLMs turn those rows into a sentence side by
side. A prediction message opens the prediction view: features are pre-filled, the saved M1 model scores
them, SHAP explains the score, and an LLM puts that into words. **This part is the glue:** one `Session`
object runs these stages in order, remembers the conversation, and the Streamlit app shows every step.

---

## 1. Logic

### The hand-offs are fixed dataclasses (`contracts.py`)

`IntentResult` → `Entities` → `Retrieval` → `Answer` (×2) → `Turn`. For the prediction path:
`Prediction`. Each member's code only has to produce or consume these. That is why the four parts could be
built separately and joined at the end.

### One turn (`Session.process`)

1. **If a clarification is open** (`pending`), treat the message as the answer to it (`_resume`):
   * **a clear new question:** if the rules are confident about a different intent (`confident_other`: top rule
     score ≥ 3.0 and not the pending question's intent), the open question is dropped and the message is
     processed fresh, whatever its length. Out of scope never counts here, so a reply such as "2025" to a
     prediction question stays an answer;
   * **ambiguous name:** "2" or "Michael" picks a candidate (`resolve_choice`) and the original question
     continues;
   * **missing slot:** the reply is merged into the pending entities like a follow-up and the original question
     continues;
   * **moving on (rules not confident):** a different recognised intent with more than 3 words (ambiguous case)
     or more than 4 words (missing case) also drops the open question;
   * **unclear reply** ("banana"): the question is asked again, starting "Sorry, I still need to know: ".
2. **Two questions in one message** (`split_question`): "Who won and who took pole at the 2019 German Grand
   Prix?"
   * The message is split at ", and / also / plus" followed by who / what / which / how / where / when, or after
     a question mark.
   * It splits only into exactly two parts, and only if the rule classifier recognises each part on its own as a
     graph question (score ≥ its minimum). Two parts of the same type are split only if they ask different
     things (the winner and the fastest lap). So "wins and podiums", "Norris and Ricciardo" or "between 2020
     and 2021" is never split.
   * Each part is answered as its own turn, in order; the second is shown as "↳ part 2 of your message: ...".
     Entities named once ("at the 2019 German GP") are taken from the whole message, so both parts share them.
   * If part 1 needs a clarification, part 2 waits in `multi_rest` and is answered after the reply, reusing the
     clarified slots from the cache. If the user moves on to a new question instead, the waiting part is
     dropped.
3. **Classify** with the previous intent passed in, so follow-ups can keep it.
   * Not sure → "could you rephrase?" with examples.
   * Out of scope → the fixed refusal. **The cache is not touched**, and no trace is shown.
4. **Extract** entities with the cache. A misspelt name is corrected ("Verstapen" → Max Verstappen); the reply
   starts with "I read “Verstapen” as Max Verstappen." and the trace shows "Spelling corrected: ...".
5. **Missing or ambiguous** → a clarifying question (`clarifying_question`), saved in `pending`:
   * "Which driver do you mean? 1) Ralf Schumacher (1997-2007); 2) Michael Schumacher (1991-2012); 3) Mick
     Schumacher (2021-2022)." (with each driver's active years);
   * "Which year's British Grand Prix do you mean?", "Which Grand Prix in 2021 do you mean?";
   * "Who should I compare Max Verstappen with?" (head-to-head with one driver);
   * "Who do you mean: Max Verstappen or Lewis Hamilton?" ("him" after a comparison, see below);
   * "Which season (year) do you mean?".
6. **Merge into the cache** and remember the intent.
7. **Prediction intent:** save a `prediction_request` (driver, race, season, values from the message, what-if
   flag) and switch the app to the prediction view.
8. **Otherwise**, `retrieve()`:
   * graph down → "The knowledge graph is unavailable right now, so I can't answer from the data.";
   * no rows → "The knowledge graph has no data for that question." plus the scope note; no LLM call;
   * rows → both models in parallel (`ThreadPoolExecutor`: the wait is the slower model, not the sum).
9. **Log** the turn as one JSON line.

### The session cache

* **What it stores:** `values` (slot → id or year), `names` (slot → display name), `last` (the slots the last
  turn named) and `values["_intent"]` (the intent that filled it).
* **How it is updated** (`merge_into_cache`, only after an answered or routed turn):
  * a slot the new question names replaces the cached one; other slots stay;
  * slots that belong together are replaced together: the **time group** (a season replaces a year range and
    back) and the **place group** (gp, circuit and race replace each other, so no Monaco circuit stays next to
    the British GP);
  * a question that names one driver and is not a head-to-head drops the old second driver (`driver_b`);
  * `metric` is kept only for the next question ("And in 2020?" asks the same thing);
  * refusals, rephrase requests and clarifying turns do not change the cache.
* **When is a message a follow-up?** (`classify.looks_like_followup`)
  * it starts with an opener: "and", "what about", "how about", "same for", "now", "ok and", "also"; or
  * it has 4 words or fewer and contains an entity, a year or a pronoun;
  * **but not** when it has 4 words or fewer and the rules are confident about a different intent
    (`confident_other`). Example: "Tell me about Spa" after a race question is circuit facts, not "who won at
    Spa".
  * A follow-up keeps the cached intent ("- follow-up, cached intent" in the trace).
* **Which slots are reused** (`entities.extract`):
  * follow-up: the intent's required slots, the slots named in the last turn, and gp;
  * not a follow-up: the required slots, except a driver or team when the new question names its own driver or
    team; a pronoun ("he", "his", "her", "they"...) reuses the cached driver;
  * so optional slots (e.g. a circuit) are reused only from the immediately previous turn;
  * **"him" in a head-to-head:** "Compare him with Räikkönen" takes the cached driver (Alonso vs Räikkönen) and
    keeps that turn's season. If the cache already holds two drivers from a comparison, the system asks "Who do
    you mean: X or Y?" (answer with the name or 1 / 2);
  * a cached race is reused only for the same Grand Prix: with a different gp or circuit it is dropped and the
    race is resolved again (or the season is asked).
* **The brief's example sequence** (tested):
  * "How many wins did Hamilton have in 2019?" → driver Hamilton, season 2019;
  * "And in 2020?" keeps the driver and replaces the season;
  * "What about Norris?" keeps the season and replaces the driver;
  * "2021?" → Norris, 2021;
  * "What is the capital of France?" → refusal, cache unchanged;
  * "How many points did he score in 2019?" reuses the cached driver (Norris).

---

## 2. Implementation

| Piece | Where | What it does |
|---|---|---|
| `Session` (cache, last_intent, pending, prediction_request, multi_rest, turns, session_id) | `pipeline.py` | one per browser session (`st.session_state`); `reset()` = "New conversation" |
| `process()` → `_resume()` / `_fresh()` → `_continue()` | `pipeline.py` | the turn logic above |
| `split_question()`, `_multi()`, `multi_rest` | `pipeline.py` | two questions in one message; the waiting part while part 1 is clarified |
| `confident_other()` | `classify.py` (Member 1) | used by `_resume` to drop an open clarification, and by `looks_like_followup` |
| `clarifying_question()`, `_clarify()` | `pipeline.py` | builds the question from `Entities.missing` / `ambiguous`, including the pronoun case "Who do you mean: X or Y?" |
| `_re_resolve_race()` | `pipeline.py` | finds the race once an ambiguous slot is chosen |
| `REFUSAL`, `REPHRASE` | `pipeline.py` | fixed texts |
| `log_turn()` | `pipeline.py` | appends `logs/turns-YYYYMMDD.jsonl` (git-ignored) |
| `cache_view()` | `pipeline.py` | what the Strategy board shows (cached intent + slot names) |
| `merge_into_cache()`, `extract()`, `resolve_choice()` | `entities.py` (Member 1) | cache update, slot reuse, numbered / named choice |
| `render_turn()`, `render_trace()`, `dot()`, `draw_cache()` | `app.py` | chat answers, trace, Graphviz drawing, sidebar **Strategy board · Entity cache** with a FROM CACHE tag on the slots the last turn reused |
| `load_prefill()`, `restore_fill()`, `on_predict()`, `field_errors()`, `on_q1_toggle()`, `q1_start_value()` | `app.py` | prediction view: fill, "Default values", validation on Predict, red marks per field, Q1 gap box |
| `feature_info()`, `validate()`, `_rule_conflicts()`, `complete()` | `prediction.py` | form design, refusal of bad input, consistency rules, M1 fill rules |
| `THEMES`, `css()`, `car_svg()` | `ui_theme.py` | light (default) and dark themes; the red border on refused fields and gray labels |

### What each logged line holds (`log_turn`)

Every turn writes one JSON line with:
* `ts`, `session`;
* the whole `Turn`: `message`, `intent` (label, score, method, follow-up flag), `entities` (values, names,
  missing, ambiguous, from_cache, corrections), `retrieval` (template id, Cypher, parameters, columns, rows,
  nodes, edges, error), `prediction`, `answers` (model id, text, prompt, few-shot flag, latency, input and output
  tokens, api_error, fallback text, check fields), `clarifying_question`, `status`, `note`;
* `template`, `cypher`, `models` (list of model ids);
* `answer_checks`: per model, check_enabled, check_passed, check_action, check_flags, latency_total_s,
  tokens_in_total, tokens_out_total;
* the settings `answer_check`, `prompt_version`, `few_shot`. The first part of a two-part message (and a part
  answered after a clarification) carries `multi_question` ("1/2") instead.

Prediction-view runs are logged too, with the message "[prediction view] Driver @ Race", the prediction
(probability, label, features, top SHAP contributions, graph facts) and the explanation as the answer. No API key or password is logged.

---

## 3. Requirements from the brief and how we met them

### Session and follow-ups (Section 1.b)

| Requirement | How | Why |
|---|---|---|
| Keep an entity cache; a follow-up replaces only the slot it names | `merge_into_cache` + `extract(..., cache, is_followup)`; contradicting slots (time group, place group, old `driver_b`) are replaced together | the brief's example sequence runs correctly (tested) |
| An out-of-domain question does not clear the cache | the out-of-scope branch returns before touching the cache | "What's the capital of France?" then "And in 2022?" still works |
| Show the cache in the interface | sidebar Strategy board (cached intent + slots, FROM CACHE tag on reused slots); the trace marks which entities came "from cache" | the brief asks that follow-ups be traceable |
| Ask instead of guessing (missing or ambiguous) | `pending` clarification turn, shown in the same thread; a clear new question drops it | |

### Logging (Section 3.b)

| Requirement | How |
|---|---|
| Log message, intent, entities, template, Cypher, results, prompt, answer, model, latency, tokens | `log_turn()`: one JSON line per turn (split parts and prediction runs included), plus answer-check results and settings |

### Chat view (Section 5)

| Requirement | How |
|---|---|
| Conversation history, including clarifying questions, in one thread | `st.chat_message` for every turn, clarifications and split parts included |
| Choose two models and compare; each answer labelled with the model id | sidebar Model A / B; two cards (A, B) headed with the model id, footed with latency and tokens |
| Missing key or failed call → both columns still show the wording from the results; error shown only as "API connection error" | `st.error("API connection error")` + `fallback_text` in that model's card |
| Retrieval trace: intent and entities | intent, method, score, follow-up flag; entity table with ids and "from cache"; spelling corrections |
| Graph results: drawing, node table, edge table, relationship statements | `st.graphviz_chart` + node table + edge table + statements like `(Result)-[:BY_DRIVER]->(Driver)` |
| Non-graph results (a max, an average) → just the value | a single row with 8 columns or fewer is shown as metric tiles |
| Cypher and parameters; raw results | `st.code(cypher)`, `st.json(params)`, raw rows table |
| Out-of-domain refusal with no trace | `TRACE_HIDDEN = {"out_of_scope"}` ("Track limits · out of scope" panel) |
| Show the entity cache | sidebar Strategy board |

Also in the sidebar (Garage settings):
* the few-shot toggle (off), the prompt version (v2), the answer check (off) and the intent classifier
  (rules / embeddings / hybrid, hybrid by default), for live comparisons;
* the light/dark theme switch;
* Status: "Knowledge graph: online/offline" and, per model, "key set" or "no API key (fallback wording only)".

### Prediction view (Sections 4.a and 5)

**Three ways in:**

| Way in | Driver and race | Starting values (gray unless given by the user) | "Default values" returns to | Actual finish |
|---|---|---|---|---|
| Chat ("Will Leclerc get a podium at the 2024 Monaco Grand Prix starting P3?") | from the message | the race's M1 row (or estimates for 2025+), plus the values the message gives (not gray) | that fill, chat values included | the real result if the race is in the data |
| Load (Season, Race, Driver, then Load) | picked in the selectors | that driver's real pre-race M1 row | that row | the real result |
| Manual input button | none | the Milestone 1 defaults (e.g. 20 starters, no standing yet) | the M1 defaults | "unknown" (no race to look up) |

* The chat can supply only qualifying-type values: "from pole", "starting P3" / "grid position N", "qualified
  PN", "took pole", "N-place grid penalty", "pit lane start". "What if / suppose" makes it a what-if.
* **Every field starts with a value.** Gray label = not given by the user; the help text names the source (you
  / M1 feature row of this race / computed from earlier races / follows your grid slot / M1 default). Every
  field is editable. On Predict, a value edited after a chat pre-fill or Load is marked as the user's and is no
  longer gray (in Manual input mode edits are not re-marked).
* **"Default values"** restores the current mode's starting values (the loaded race, the chat pre-fill or the M1
  defaults) and clears the result and the red marks.
* **"Manual input"** forgets the loaded race and starts from the M1 defaults.
* Changing the Season / Race / Driver selectors does nothing until Load; once a race is loaded, a warning
  "Selection changed: press Load to use ..." shows while the selection differs from it.
* **Predict validates the form as it is.** An empty field (the user cleared it) is refused with "a value is
  required"; nothing is filled in silently. Only when every value is present and valid does `P.complete()` run,
  and then only to apply the M1 consistency rules (e.g. the grid penalty follows an edited grid or qualifying
  slot); the result is validated again.
* **Refusal display:** each bad field gets a red border and its message under it, a summary list ("Some values
  are missing or out of range - no probability was computed") is shown, and no probability is computed.
* **Q1 gap:** "Q1 gap unknown" ticked → the box is disabled and the M1 GapImputer estimates it from the
  qualifying position on Predict. Unticked → the box gets a starting value (what the imputer would give) and is
  editable.
* **Result:** four tiles (podium probability, predicted class, M1 threshold, actual finish), the SHAP chart (top
  10, optional "Also show LIME") on the left and Model A's explanation on the right ("API connection error" plus
  a plain fallback on failure), and the pre-race graph facts in an expander. On a real race, if the user edited
  values, a caption says "Actual finish is the real result of this race; your edited values make this a
  what-if."

| Requirement | How | Why |
|---|---|---|
| Arrive from the chat with fields pre-filled; values the user did not give shown in gray | `load_prefill()` from `prediction_request`; label gray unless the source is "user"; help names the source | |
| Manual input: for each feature, the input type, a range justified from the data, labels, units, help text, limits | `feature_info()`: binary → yes/no select, era → named select, int → step-1 number, float → step 0.01. Hard limits = min-max in the M1 data (`feature_ranges.csv`); "typical" = 1%-99% in the help text | ranges come from the data, not guesses; outside them the random forest would extrapolate |
| Missing or out-of-range value refused with a clear message; no probability | `validate()` lists every problem ("Starting grid position: a value is required.", "... 35 is outside the valid range 1-34 slot."); red border + message per field + summary; nothing is scored | refusing (not clipping) shows the user why |
| Show the probability, the class and the actual finish when known | four tiles: probability, class, M1 threshold, actual finish | |
| Local explanation plot beside the LLM explanation | SHAP bar chart (Altair) left, explanation text right; optional LIME; pre-race graph facts in an expander | |

**Checks in `validate()`:**
* empty field → "a value is required" (the Q1 gap may stay empty only when "Q1 gap unknown" is ticked);
* yes/no not 0 or 1 → "must be yes (1) or no (0)"; a fraction where a whole number is needed → "must be a whole
  number";
* outside the training min / max → "outside the valid range";
* a Q1 gap above 0 when "Qualifying session data exists" is no;
* a pit-lane starter with a grid slot before the number of starters minus 5.

**Consistency rules (`_rule_conflicts`, combinations the M1 fill rules never produce):**
* a season opener must have "No standing yet" = yes;
* "No standing yet" = yes requires championship position = number of starters and points share 0;
* "Driver has no recent races" = yes requires podium rate 0 and "No team-mate comparison available" = yes;
* "No team-mate comparison available" = yes requires a team-mate gap of 0;
* "Team has no recent races" = yes requires both team rates to be 0;
* "Qualifying session data exists" = no requires qualifying position = grid slot and grid penalty 0.

**Races not in the data (2025+):** the values that can be computed are computed from earlier races; grid,
qualifying position, championship position and points share cannot be fetched. A note names them; they start
with their defaults in gray (grid = the driver's median of the last 5 grid slots; no standing yet), and the user
can change them. A what-if for such a race asks nothing: every unknown starts at its default.

**Note on `has_quali` (Member 2's rule, visible in the form):** when the qualifying position is copied from the
grid, M1's `predict_podium()` sets `has_quali = 0`. We keep it at 1 for seasons from 1994 (`apply_m1_fill_rules`),
so a 2025 race does not look like an old-era row to the model. In the M1 feature table
(`artifacts/feature_lookup.parquet`) every row before 1994 has `has_quali = 0`; from 1994 on 1,809 of 12,262 rows
do (mostly 1996-2002, and 22 rows from 2011-2021), so it is rare but not absent in the modern era. The user can
still set it to No.

### Testing

* **`python -m eval.test_system`** (`eval/results/system_test_report.md`, live graph, no LLM calls): the real
  `Session` runs every case.
  * Chat cases: **100/100 pass**, covering all 10 intents and **all 32 templates**, follow-ups, ambiguity,
    spelling, empty results, refusals, two-part questions and a Cypher-injection attempt.
  * Every graph answer is compared with an independent oracle recomputed from the CSVs in `data/` with pandas.
  * The trace is checked too: the Cypher is the library text unchanged, parameters are ids / years / dates only,
    hidden `_` columns are not sent to the LLM, and every subgraph edge is a real Milestone 2 relationship.
  * Prediction checks: **29/29 pass** (real races, chat → prediction, what-ifs, refused and accepted manual
    input).
* **`python -m eval.eval_qa`** (`eval/results/qa_error_analysis.md`): 40 QA items through the real pipeline,
  **40/40** correct for intent, entities, template and status.

### Robustness

* **Neo4j down:** short driver timeouts (connection 4 s), so the app answers "graph unavailable" quickly instead
  of freezing for about 15 seconds; the sidebar shows "offline".
* **Windows login:** the system variable `USERNAME` overrode the Neo4j user in `config.txt`. Neo4j settings
  are now read from `config.txt` first; override with `NEO4J_*`.
* **Start-up:** the gazetteer, the saved prediction pipeline, the feature lookup and the SHAP explainer are
  loaded once (`warm_up`, cached).
* **API failure:** a failed or keyless call shows "API connection error" plus the direct reading of the rows in
  that model's card; the other model's card is unaffected.

### Known limitations

* **A pronoun question after a race or team question (hybrid classifier), open, owned by the classifier
  (Member 1).** `HybridClassifier` keeps the previous intent for a pronoun ("How many points did he score in
  2012?") only when the rules agree with that intent. After a race or team question the rules do not, so the
  embedding model may pick the team intent and answer for a cached team. It works right after a driver question;
  in a demo, ask it there or name the driver.
* Two-part messages: at most two parts; a part the rules don't recognise keeps the message whole.
* The cache is per browser session (no database); restarting the app clears it. The logs keep the history.
* The chat can fill only qualifying-type features; the rest come from the data or defaults, shown in gray and
  editable.
