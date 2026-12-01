# Member 4: Session state and integration

**Owns:** connecting the stages into one working system:
* the session cache from Section 1.b and follow-up handling;
* clarification turns;
* the log and the retrieval trace;
* the Streamlit application (Section 5), including validation of the manual feature input.

**Files:** `f1rag/pipeline.py`, `app.py`, `contracts.py`, `f1rag/config.py`, `f1rag/db.py`, and the form
design and validation in `f1rag/prediction.py` (`feature_info`, `validate`, `complete`).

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
   * **ambiguous name:** "2" or "Michael" picks a candidate;
   * **missing slot:** the reply is merged in like a follow-up.
   * If the user clearly moved on to a new question (a new intent, more than 3-4 words), drop the pending
     clarification and process the message fresh.
2. **Classify** with the previous intent passed in, so follow-ups can keep it.
   * Not sure → "could you rephrase?" with examples.
   * Out of scope → the fixed refusal. **The cache is not touched**, and no trace is shown.
3. **Extract** entities with the cache.
4. **Missing or ambiguous** → a clarifying question (`clarifying_question`), saved in `pending`:
   * "Which driver do you mean? 1) Michael Schumacher (1991-2012); 2) Ralf…";
   * "Which year's Monaco Grand Prix do you mean?".
5. **Merge into the cache** and remember the intent.
6. **Prediction intent:** save a `prediction_request` (driver, race, season, values from the message) and
   switch the app to the prediction view.
7. **Otherwise**, `retrieve()`:
   * graph down → "the graph is unavailable";
   * no rows → "the knowledge graph has no data for that question";
   * rows → both models in parallel.
8. **Log** the turn as one JSON line.

### The session cache

* **What it stores:** the last identified entities (`values` ids, `names` for display), plus the slots the
  last turn named.
* **How a follow-up uses it:** the follow-up reuses the cache and **replaces only the slot the new message
  names**:
  * "And in 2020?" keeps the driver or team and replaces the season;
  * "What about Norris?" keeps the season and replaces the driver;
  * "2021?" and "How many points did he score in 2019?" reuse the cached driver.
* **What clears it:** an out-of-domain question does **not**.
* **Optional slots** (e.g. a circuit) are reused only from the immediately previous turn. They used to leak
  from older, unrelated turns.

---

## 2. Implementation

| Piece | Where | What it does |
|---|---|---|
| `Session` (cache, last_intent, pending, prediction_request, turns, session_id) | `pipeline.py` | one per browser session (`st.session_state`) |
| `process()` → `_resume()` / `_fresh()` → `_continue()` | `pipeline.py` | the turn logic above |
| `clarifying_question()` | `pipeline.py` | builds the question from `Entities.missing` / `ambiguous` |
| `REFUSAL`, `REPHRASE` | `pipeline.py` | fixed texts |
| `log_turn()` | `pipeline.py` | appends `logs/turns-YYYYMMDD.jsonl` (git-ignored) |
| `cache_view()` | `pipeline.py` | what the sidebar shows |
| `render_turn()`, `render_trace()`, `dot()` | `app.py` | chat answers, trace, Graphviz drawing |
| prediction view | `app.py` | form, Predict button, metrics, SHAP chart, explanation |
| `feature_info()`, `validate()`, `complete()` | `prediction.py` | form design, refusal of bad input, M1 fill rules on blanks |

### What each logged line holds

Every turn writes one JSON line with:
* timestamp, session id;
* user message;
* intent (label, score, method);
* entities;
* template id and Cypher;
* parameters and retrieved rows;
* each model's prompt, answer, model id, latency, input and output tokens, and API-error flag.

---

## 3. Requirements from the brief and how we met them

### Session and follow-ups (Section 1.b)

| Requirement | How | Why |
|---|---|---|
| Keep an entity cache; a follow-up replaces only the slot it names | `merge_into_cache` + `extract(..., cache, is_followup)` | the four example sequences in the brief run correctly (tested) |
| An out-of-domain question does not clear the cache | the out-of-scope branch returns before touching the cache | "What's the capital of France?" then "And in 2022?" still works |
| Show the cache in the interface | sidebar "Entity cache" table (cached intent + slots); the trace marks which entities came "from cache" | the brief asks that follow-ups be traceable |
| Ask instead of guessing (missing or ambiguous) | `pending` clarification turn, shown in the same thread | |

### Logging (Section 3.b)

| Requirement | How |
|---|---|
| Log message, intent, entities, template, Cypher, results, prompt, answer, model, latency, tokens | `log_turn()`: one JSON line per turn, prediction turns included |

### Chat view (Section 5)

| Requirement | How |
|---|---|
| Conversation history, including clarifying questions, in one thread | `st.chat_message` for every turn, clarifications included |
| Choose two models and compare; each answer labelled with the model id | sidebar Model A / B; two bordered columns captioned with the model id, latency and tokens |
| Missing key or failed call → both columns still show the wording from the results; error shown only as "API connection error" | `st.error("API connection error")` + `fallback_text` |
| Retrieval trace: intent and entities | intent, method, score, follow-up flag; entity table with ids and "from cache" |
| Graph results: drawing, node table, edge table, relationship statements | `st.graphviz_chart` + node table + edge table + statements like `(Result)-[:BY_DRIVER]->(Driver)` |
| Non-graph results (a max, an average) → just the value | single-row results shown as metric tiles |
| Cypher and parameters; raw results | `st.code(cypher)`, `st.json(params)`, raw rows table |
| Out-of-domain refusal with no trace | `TRACE_HIDDEN = {"out_of_scope"}` |
| Show the entity cache | sidebar |

Also in the sidebar:
* the few-shot toggle, the prompt version and the intent classifier (rules / embeddings / hybrid), for live
  comparisons;
* a Neo4j status light.

### Prediction view (Sections 4.a and 5)

| Requirement | How | Why |
|---|---|---|
| Arrive from the chat with fields pre-filled; values the user did not give shown in gray | `load_prefill()` from `prediction_request`; label gray unless the source is "user"; tooltip names the source (you / M1 row of this race / computed from earlier races / M1 default) | |
| Manual input: for each feature, the input type, a range justified from the data, labels, units, help text, limits | `feature_info()`: binary → yes/no select, era → named select, int → step-1 number, float → 0.01. Hard limits = min-max in the M1 data (`feature_ranges.csv`); "typical" = 1%-99% in the help text | ranges come from the data, not guesses |
| Missing or out-of-range value refused with a clear message; no probability | `validate()` lists every problem ("Starting grid position: 25 is outside the valid range 1-…"), and nothing is scored | |
| Show the probability, the class and the actual finish when known | four metric tiles: probability, class, M1 threshold, actual finish | |
| Local explanation plot beside the LLM explanation | SHAP bar chart (Altair) in the left column, explanation text in the right; optional LIME chart; pre-race graph facts in an expander | |

Extra validation beyond range checks (our design):
* `complete()` runs the M1 fill rules on blanks before validating, so typing only a grid slot for a 2025
  race fills the qualifying slot and penalty.
* Combinations the M1 rules never produce are refused, with the reason. Example: "no recent races = yes"
  with a non-zero podium rate.
* A pit-lane starter must have a grid slot near the back of the field.
* For a race not in the data, a note lists the features that could not be fetched (grid, qualifying
  position, championship position and points share). They are blank (placeholder "blank = default"); left
  blank, they get the defaults and the prediction still runs.
* A what-if for a race not in the data asks nothing: the unknowns are filled with defaults and shown in gray.

### Robustness

* **Neo4j down:** short driver timeouts, so the app answers "graph unavailable" in about a second instead of
  freezing for about 15 seconds.
* **Windows login:** the system variable `USERNAME` overrode the Neo4j user in `config.txt`. Neo4j settings
  are now read from `config.txt` first; override with `NEO4J_*`.
* **Start-up:** the embedding model and the gazetteer are warmed up once (`warm_up`, cached).
