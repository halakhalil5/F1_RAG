# Member 2: Graph retrieval and podium prediction

**Owns:**
* brief Section 2 (question types, Cypher templates, empty-result handling);
* Section 4 (podium prediction and its explanation);
* the question-answering test set and the error analysis.

**Files:** `f1rag/templates.py`, `f1rag/prediction.py`, the explanation prompt in `f1rag/answer.py`
(`explain`, `explain_context`), `eval/qa_testset.py`, `eval/eval_qa.py`, `eval/gold.py`,
`eval/eval_explanations.py`, `artifacts/`.

## The whole pipeline in one paragraph

A message is classified into one of 10 intents. Out-of-scope messages are refused at once. For the others,
the entities are extracted, and anything missing or ambiguous is asked back. The intent and entities pick a
parameterised Cypher template, which runs on the Milestone 2 graph and returns named rows. Two LLMs turn the
same rows into a sentence. A prediction message opens the prediction view: features are pre-filled, the
saved M1 model scores them, SHAP explains the score, and an LLM puts that into words.

---

## Part A: Graph retrieval

### Logic

* **One template library, no LLM-written Cypher.** There are 26 templates in `templates.py`, each a fixed
  Cypher string with `$parameters`.
* `choose(intent, values)` picks the template from the intent and the asked metric. For example,
  `qualifying_grid` with a race and "most places gained" → `qualifying.grid_gain`.
* Some intents have a fallback. For example, a head-to-head with no team named tries "same team" first,
  then "any team".
* **Optional filters in one template:** `($season IS NULL OR ra.year = $season) AND ($year_from IS NULL OR …)`.
  One template covers "career", "in 2019" and "between 2014 and 2021".
* **Definitions copied from Milestone 2:**
  * a classified finish is `Finished` or `+N Laps` (M2 query 2);
  * non-starters are excluded (M2 query 4);
  * team changes compare each driver's primary team (M2 query 5).
* **Every template returns named columns** (`Driver`, `Points`, `Wins`…) and ends with `LIMIT` or an
  aggregation, so the context given to the LLM stays small.
* **Each template carries a scope note**, for example "Grand Prix points only, sprints excluded". It goes
  into the prompt so the LLM can state the scope of the figures.
* **Subgraph:** templates whose result is a set of nodes and edges (race results, head-to-heads, circuit
  winners, team changes) have a graph builder. The trace can then draw nodes and edges, not just JSON.
* **Head-to-head totals** are computed in Cypher and added as an "ALL (sum of rows)" row, so the LLM never
  does arithmetic.

### The 10 intents (Section 2.a)

| Intent | Table row | Multi-hop path | Entities |
|---|---|---|---|
| `driver_stats` | Driver performance | Driver ← Result → Race → Season / → Circuit | driver + season / range / circuit |
| `head_to_head` | Head-to-head | Driver ← Result → Race ← Result → Driver, both → Constructor | two drivers (+ team, season) |
| `constructor_performance` | Constructor performance | Constructor ← Result → Race → Season, → Status | team + season / range |
| `race_result` | Race and circuit facts | Result → Race, → Driver, → Constructor, → Status | race (+ driver) |
| `circuit_facts` | Race and circuit facts | Circuit ← Race ← Result → Driver | circuit |
| `qualifying_grid` | Qualifying and grid | Driver ← Qualifying → Race → Season | race or driver (+ season) |
| `pit_stops` | Pit stops and strategy | PitStop → Race, PitStop → Driver ← Result → Constructor | race (+ driver / team) |
| `season_history` | Season and history | Season ← Race ← Result → Driver / Constructor | season, or two seasons |
| `podium_prediction` | (required extra) | prediction path | driver (+ race, grid…) |
| `out_of_scope` | (required extra) | none: refusal | none |

The 10th intent comes from splitting the brief's row "Race and circuit facts" into `race_result` and
`circuit_facts`.

### Implementation

| Piece | What it does |
|---|---|
| `Template(id, cypher, scope, graph, key_cols)` + `_t()` | registers a template |
| `choose(intent, values)` | ordered list of template ids to try |
| `params_for(values, extra)` | builds the parameter dict: every slot present, `None` when not given |
| `run_template(tid, params)` | runs it through `db.run(cypher, params)`; returns `Retrieval(template_id, cypher, params, columns, rows, nodes, edges, error)` |
| `retrieve(intent, entities)` | tries the chosen templates in order and returns the first with rows |
| `scope_of(ret)` | the scope sentence for the prompt and the no-data message |

### Requirements and how we met them

| Brief requirement | How | Why |
|---|---|---|
| ≥ 10 intents, one per table row | 10 intents covering all 7 rows + prediction + out-of-scope | split "race and circuit facts" to reach 10 |
| ≥ 3 types cross two or more hops | 5 do: driver_stats, constructor_performance, circuit_facts, qualifying_grid, season_history (via Season or Circuit) | the paths walk `IN_SEASON` / `AT_CIRCUIT`, not just stored year properties |
| ≥ 2 types take more than one entity | 4: head_to_head, driver_stats (driver + circuit + years), race_result (race + driver), pit_stops (race + driver/team) | |
| ≥ 6 of 10 new compared with the 5 M2 queries | 7 tagged new: race_result, circuit_facts, qualifying_grid, pit_stops, season_history, podium_prediction, out_of_scope | driver_stats, head_to_head and constructor_performance extend M2 queries |
| Out-of-scope intent with a "no knowledge" message | refusal text in `pipeline.py`; no query, no trace | |
| Separate prediction intent | `podium_prediction` → prediction view | |
| Each intent handles 4 *different* questions | the `examples` in `intents.py` ask 4 different metrics per intent | the brief says not paraphrases |
| Parameterised templates, never concatenate user text | only `$params`; names become ids before the query | prevents Cypher injection and keeps queries deterministic |
| Respect M2 directions and conventions | e.g. `(Result)-[:FOR_RACE]->(Race)-[:AT_CIRCUIT]->(Circuit)`; schema unchanged | the brief forbids renaming or removing labels |
| Named columns; `LIMIT` or aggregation | every template | small context for the LLM |
| No rows → "the knowledge graph has no data", never filled by the LLM | `Turn.status="no_data"`, the LLM is not called, scope hint added | prevents hallucinated numbers |

---

## Part B: Podium prediction (Section 4)

### Logic: how a feature row is built (the order matches M1)

1. **Collect values.**
   * **Race in the data (1950-2024):** take the row from `artifacts/feature_lookup.parquet`, the M1
     export. It has all 21 features computed with M1's rules. **Nothing is recomputed from the graph**,
     because small definition differences (e.g. graph points leave out sprints) would give the model
     different numbers from what it learned.
   * **What-if on a real race:** "What if Norris started P1 at Miami 2024?" replaces only `grid`, and the
     grid penalty follows. Nothing else changes.
   * **Race not in the data (2025+), normal prediction:**
     * `estimate_from_history()` computes what can be fetched with M1's definitions, from the lookup rows
       and the official standings CSVs: starts before the race, last-5 podium rate (driver and team, current
       or previous season), standings after the previous round;
     * the team mechanical-DNF rate and the team-mate gap use the latest value in the data;
     * **the important features that cannot be fetched are asked from the user** (`ask_user`): grid,
       qualifying position, and the championship position and points share (standings are same-season only,
       and there is no 2025 table). They are blank in the form;
     * **if the user leaves them blank, the prediction continues with defaults** (`complete()`): "no
       standing yet", and grid = the driver's median of the last 5 grid slots (`grid_fallback()`; M1 has no
       grid default, so this one is ours).
   * **What-if on a race not in the data** ("What if Verstappen starts from pole at Monaco 2025?",
     detected by `is_what_if()`): nothing is asked; every unknown gets its default at once.
2. **M1 fill rules** (`apply_m1_fill_rules`) on whatever is still missing. Each default is set with its
   flag:
   * no standing → championship position = number of starters, points share 0;
   * no recent history → podium rate 0 and team-mate gap marked missing;
   * no team history → team rates 0;
   * no qualifying data → qualifying slot = grid, penalty 0;
   * no team standing / season opener → team rank = number of teams.
3. **Only `q1_gap_pct` may stay blank:** the saved pipeline's `GapImputer` fills it from the qualifying
   position, as in M1.
4. **`predict_proba`** on the saved pipeline (`GapImputer` → `StandardScaler` → `RandomForestClassifier`).
   It is loaded from `artifacts/podium_model.pkl` and never refitted. Class = podium if probability ≥
   0.4024 (the M1 threshold, from `model_meta.json`).

**Checks we ran:**
* All 24,588 M1 rows follow the fill rules.
* The history estimates reproduce the lookup exactly on 1,500 real races.
* Real-race rows pass through unchanged.

**One deliberate difference from M1:** we keep `has_quali = 1` from 1994 when the qualifying slot is copied
from the grid; M1 sets 0. A 2025 row with `has_quali = 0` would look like a pre-1994 row to the model.

### Explanation (Section 4.c)

* **SHAP:** `shap.TreeExplainer` on the forest, computed live on the imputed and scaled row, class-1
  (probability) values. The top 4 contributions pushing up and the top 4 pushing down are kept.
  LIME (`LimeTabularExplainer` on `lime_train.parquet`) is optional.
* **Prompt** (`explain_context`), with these parts:
  * the probability, threshold, class and baseline;
  * the feature values with their contributions in percentage points;
  * which values were defaulted;
  * the **M1 global SHAP findings** (`shap_global.csv`);
  * **pre-race graph facts**: three templates (driver at this circuit, driver this season, team over two
    seasons), restricted with `ra.date < date($before)`;
  * the actual finish, if known.
* **Rules for the LLM:**
  * up / down and roughly how much;
  * plain language;
  * a contribution is **not a cause** ("the model gave weight to…");
  * nothing invented.
* **Fallback** when the API fails: a templated sentence built from the same SHAP values.

### Requirements and how we met them

| Brief requirement | How | Why |
|---|---|---|
| Load the saved M1 model with full preprocessing; do not fit | `pickle.load(podium_model.pkl)` (cloudpickle for the custom `GapImputer`) | the brief forbids retraining |
| Probability + class with the M1 threshold | `predict_proba[0,1]`, threshold 0.4024 from `model_meta.json` | same decision rule as M1 |
| Local SHAP/LIME live, same explainer setup as M1 | TreeExplainer in probability space on the transformed row; LIME optional | per-row explanation, not a cached one |
| Features not in the M2 schema: don't extend the graph; compute from M1 CSVs with M1 leakage rules | lookup for real races; history + standings CSVs for 2025+; fill rules | graph unchanged, numbers match what the model learned |
| Explanation gets values, top +/- contributions, M1 global findings, pre-race graph facts (date strictly before) | `explain_context` + `graph_facts()` with `$before` | |
| Up/down and how much; readable by a fan; not causal; nothing invented | `EXPLAIN_TASK` rules; evaluation flags causal words | |
| ≥ 5 driver-and-race explanation cases, incl. a podium and a non-podium | 6 cases (3 podium, 3 non-podium) in `eval_explanations.py` | top-3 fidelity 0.889 for the three larger models |

---

## Part C: QA test set and error analysis

* **`eval/qa_testset.py`: 36 items**
  * 25 normal, 4 follow-ups, 2 ambiguous names, 2 empty results, 2 out-of-scope, 1 missing slot;
  * expected status: 31 answered, 2 no data, 2 out of scope, 1 clarify.
* **Gold facts** are the rows the correct template returns **at evaluation time** (`eval/gold.py`), not
  hand-written numbers, as the brief requires.
* **`eval_qa.py`** runs every item through the real pipeline and checks intent, entities, template and
  status: **36/36**.
  * The only first-run failure: "How many points did he score in 2012?" was classified as a team question.
    Fixed by the pronoun rule.
* **Error analysis by stage** (report §6):
  * intent: the pronoun case;
  * entity: Paddy Driver, Duncan Hamilton;
  * the model misread the rows: Monaco retirements, "Retired x2" vs Did_Not_Finish = 7;
  * hallucination: allam-2-7b's facts leaking from the few-shot examples, and its pole count invented on
    empty 1955 context;
  * prediction: Norris at Miami 2024, predicted 30.7% but he won; the model leans on grid and recent form.

## Open item to check

`intents.py` was edited: `season_history` now lists `most_wins` and `most_podiums` and no team changes.
* The templates still serve the points leader, the constructor leader, counts, and **team changes** (the
  brief's own example "Which drivers changed teams between 2020 and 2021?").
* **No template returns season podiums.** "Who got the most podiums in 2005?" would get the points-leader
  rows (Points, Wins).

Either restore the team-changes example and metric, or add a `season.most_podiums` template.
