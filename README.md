# Graph-RAG Formula 1 assistant (CSEN 903, Milestone 3)

An end-to-end assistant that answers Formula 1 questions **only from the Milestone 2 Neo4j knowledge graph**
and runs the **saved Milestone 1 podium model** with a live SHAP explanation. The knowledge graph and the
podium model supply the facts; the language model only turns those facts into sentences.

```
message ─► intent (rules / embeddings / hybrid) ─► entities + session cache ─► Cypher template (parameters only)
        ─► rows ─► two LLMs side by side (grounded prompt)            ─► Streamlit chat + retrieval trace
podium_prediction ─► prediction view (pre-filled) ─► saved M1 pipeline ─► SHAP ─► LLM explanation (+ pre-race graph facts)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
copy config.example.txt config.txt   # then fill in Neo4j credentials and GROQ_API_KEY
```

* **Neo4j**: start the database that holds the Milestone 2 graph (`m2/create_kg.py` builds it from `data/`).
* **API key**: `config.txt` and `.env` are git-ignored. Environment variables with the same names override them.
  Without a key the app still works and shows the direct reading of the retrieved rows, labelled
  "API connection error".
* Models are listed in `LLM_MODELS` (default: `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`,
  `allam-2-7b` on the Groq free tier - three families, 7B to 120B; the app compares the first two). OpenRouter and
  Ollama work too (`openrouter:<model>`, `ollama:<model>`).

## Run

```bash
streamlit run app.py
```

## Using the app

**Chat view**
* Ask a question; clarifying questions and answers stay in the thread.
* Sidebar (Garage settings): Model A and Model B (compared side by side, each answer labelled with its model
  id), Few-shot prompt (off by default), Prompt version (v2 by default), Answer check (off by default),
  Intent classifier (hybrid by default), and the light/dark theme switch.
* Status: whether the knowledge graph is online and whether each model's key is set. Without a key or when a
  call fails, the answer shows "API connection error" and the direct reading of the retrieved rows.
* Strategy board: the entity cache; FROM CACHE marks the slots a follow-up reused. "New conversation"
  clears it.
* Retrieval trace under each answer: intent and entities, Cypher and parameters, the subgraph (drawing, node
  and edge tables, relationship statements) or the values, and the raw results. Out-of-scope questions are
  refused with no trace.

**Prediction view**
* Arrive from the chat (a podium question pre-fills the form), load a real race (Season, Race, Driver, then
  Load), or start from Manual input (Milestone 1 defaults).
* Gray labels = values the user did not give; every field can be edited. "Default values" restores the
  starting values of the current mode.
* Predict shows the podium probability, the predicted class, the Milestone 1 threshold and the actual finish
  ("unknown" unless a real race is loaded), with the SHAP plot ("Also show LIME" adds LIME) beside the
  language-model explanation.
* Empty or out-of-range values are refused with a red mark on the field and no probability.

## Evaluation (writes to `eval/results/`)

| Command | What it produces |
|---|---|
| `python -m eval.eval_intents` | accuracy + confusion matrix: rules vs embeddings vs hybrid (70 labelled questions + follow-ups) |
| `python -m eval.tune_embedding` | embedding min-score / margin chosen by leave-one-out on the example bank |
| `python -m eval.eval_qa` | 40 QA items through the real pipeline; error analysis by stage |
| `python -m eval.test_system` | 100 chat cases (all 32 templates, follow-ups, ambiguity, empty results, refusals, two-part questions) and 29 prediction checks; every graph answer compared with an oracle recomputed from the CSVs, plus retrieval-trace checks (`system_test_report.md`) |
| `python -m eval.eval_llm` | all models x zero/few-shot x prompt v1/v2 on the same gold rows: correctness, faithfulness, refusal, latency, tokens |
| `python -m eval.eval_llm --rescore` | re-grades the saved answers with the current metrics, no API calls (`llm_summary.md`) |
| `python -m eval.eval_llm --check-eval` | answer check (post-generation) off vs on for prompt v1/v2 zero-shot, all models (+ v1 few-shot for allam), reusing the saved answers: `llm_summary_check.md` |
| `python -m eval.eval_explanations` | 6 driver-and-race explanation cases: fidelity (top-3 recall, precision), faithfulness, causal-language flag |
| `python -m eval.eval_explanations --rescore` | re-grades the saved explanations, no API calls (`explanations_summary.md`) |
| `python -m eval.qualitative_sheet` | the 40-item sheet (4 questions x 10 intents x each model) for two raters |
| `python -m eval.test_answer_check` | unit tests for the answer check and the faithfulness rate rule (no graph, no API key) |

Run them from the repo root as modules (`python -m eval.eval_llm`, not `python -m eval_llm`).
On Windows, Neo4j credentials are read from `config.txt` first: the system variable `USERNAME` is ignored
(override with `NEO4J_USERNAME` etc. if needed).

Gold facts are the rows returned by the correct template at evaluation time (`eval/gold.py`), not hand-written numbers.

## Report

* The final report is `report/REPORT.md`. Open it on GitHub (or in VS Code's Markdown preview) to see the
  tables, the architecture diagram (Mermaid) and the confusion-matrix images.
* It reads its numbers from `eval/results/`; to reproduce them run the commands in the Evaluation table
  (graph-only scripts need Neo4j; LLM scripts need GROQ_API_KEY; `--rescore` options make no API calls).
* The filled qualitative sheet is `eval/results/qualitative_sheet.csv`; running `python -m eval.qualitative_sheet`
  again regenerates the sheet and overwrites the scores, so keep a copy.

## How the pre-race features are computed

The podium model needs standings and recent form, which are **not** in the graph. The graph is **not**
extended for them. The features come from the Milestone 1 feature pipeline, computed from the Milestone 1
CSVs (`data/`) with the same leakage rules: only information known before the race (grid, qualifying,
standings after the previous round, form over the previous 5 races). The export
`artifacts/feature_lookup.parquet` holds one row per (race, driver) for 1950-2024. Each feature is
handled in one of three ways:
* **Real row (race in the lookup):** nothing is recomputed or asked: all 21 values come from M1's row,
  including the values M1 itself defaulted. A what-if on a real race ("What if Norris started P1 at Miami
  2024?") replaces only what it names (the grid; the grid penalty follows).
* **Race outside the data (2025+), normal prediction:** what can be fetched is computed from the lookup rows
  and the official standings tables with the M1 definitions (starts, driver and team last-5 podium rates
  within the current or previous season, standings after the previous round, a season opener has no
  standing; checked to match the lookup exactly on 1,500 real rows). The important features that cannot be
  fetched are **asked from the user**: grid and qualifying position, and the championship position and
  points share (there is no same-season 2025 standings table, and last season's table is never used). They
  are filled with their defaults and shown in gray (no standing yet; grid = the driver's median of the last
  5 grid slots, as M1 has no grid default), and the user can change any of them. An empty or out-of-range
  field is refused with a message and no probability is returned.
* **What-if on a race outside the data** ("What if Verstappen starts from pole at Monaco 2025?"): nothing is
  asked; every value not given or fetched gets its default at once, shown in gray so the user can change it.

One deliberate difference from M1: `has_quali` stays 1 from 1994 when the qualifying position is copied from
the grid (M1 sets 0), so a 2025 row does not look like a pre-1994 row. The team mechanical DNF rate and the
team-mate gap use the latest value in the data. The order is the same as
in M1: (1) collect values - given by the user, looked up, or estimated from history; (2) run the M1
`predict_podium()` fill rules on whatever is still missing, which set each default together with its flag
(no standing yet -> position = number of starters, share 0; no recent history -> rates 0 and team-mate gap
missing; no qualifying -> qualifying = grid, penalty 0); (3) only `q1_gap_pct` may stay blank, the
pipeline's GapImputer fills it; (4) `predict_proba`. See `apply_m1_fill_rules` in `f1rag/prediction.py`. The model and its preprocessing are loaded from
`artifacts/podium_model.pkl` and never refitted. The threshold comes from `artifacts/model_meta.json`.

## Graph schema

Unchanged from Milestone 2. No label, relationship or property was renamed, removed or added. The
application only reads the graph. All Cypher is in `f1rag/templates.py`, parameterised (user text is never
concatenated into a query). Every template ends with `LIMIT` or an aggregation.

## Questions that are refused

* Anything outside Formula 1 ("What's the capital of France?").
* Opinions and rankings by taste ("Who is the best driver of all time?").
* Data the graph does not hold: lap-by-lap times / all-time lap records, tyres, weather, salaries and
  personal facts, sprint results, standings tables, seasons after 2024.
* Questions the graph covers but has no rows for (e.g. pit stops before 2011, qualifying before 1994, fastest laps before 2004) get
  "The knowledge graph has no data for that question." The language model is never asked to fill the gap.

## Repository layout

```
app.py                  Streamlit app (chat view + prediction view)
contracts.py            hand-off dataclasses between the four parts
intents.py              the agreed intent list (10 intents)
f1rag/
  classify.py           M1  rule-based, embedding and hybrid intent classifiers
  intent_bank.py        M1  example phrasings used to build the classifiers
  entities.py           M1  entity extraction, ambiguity, session-cache merge
  gazetteer.py          M1  name/alias tables from the CSVs
  templates.py          M2  Cypher template library + subgraph builder
  prediction.py         M2  saved M1 model, pre-fill, validation, SHAP/LIME, pre-race graph facts
  answer.py, llm.py     M3  grounded prompt (persona/context/task), zero/few-shot, providers, fallback
  answer_check.py       M3  optional post-generation check of numbers and names (retry once, then direct reading)
  pipeline.py           M4  session state, follow-ups, clarifications, logging
  ui_theme.py           M4  light/dark themes and styling for the Streamlit app
  db.py, config.py          Neo4j access, settings
eval/                   test sets and evaluation scripts
  intent_testset.py     M1  labelled intent questions, follow-ups and the held-out set
  eval_intents.py       M1  rules vs embeddings vs hybrid: accuracy and confusion matrices
  tune_embedding.py     M1  embedding min-score / margin by leave-one-out on the example bank
  qa_testset.py         M2  QA items for the full pipeline
  eval_qa.py            M2  QA items through the real pipeline, error analysis by stage
  gold.py               M2  gold rows: runs the correct template at evaluation time
  eval_explanations.py  M2  prediction explanation cases
  eval_llm.py           M3  LLM comparison, answer-check comparison, rescore
  metrics.py            M3  correctness, faithfulness, refusal, fidelity, causal flag
  qualitative_sheet.py  M3  sheet for the two raters
  test_answer_check.py  M3  tests for the answer check and the faithfulness rate rule
  test_system.py        all 100 chat cases and 29 prediction checks against a pandas oracle; writes system_test_report.md
artifacts/              saved Milestone 1 model + metadata
data/                   Kaggle CSVs (Milestones 1 and 2)
m2/                     Milestone 2 graph builder (unchanged)
report/REPORT.md        final report
logs/                   one JSON line per turn (git-ignored)
```

## Team ownership

| Member | Part | Main files |
|---|---|---|
| 1 | Intent classification and entity extraction | `f1rag/classify.py`, `intent_bank.py`, `entities.py`, `gazetteer.py`, `eval/intent_testset.py`, `eval/eval_intents.py`, `eval/tune_embedding.py` |
| 2 | Graph retrieval + podium prediction | `f1rag/templates.py`, `prediction.py`, `eval/qa_testset.py`, `eval/eval_qa.py`, `eval/gold.py`, `eval/eval_explanations.py` |
| 3 | LLM layer | `f1rag/answer.py`, `llm.py`, `answer_check.py`, `eval/eval_llm.py`, `eval/metrics.py`, `eval/qualitative_sheet.py`, `eval/test_answer_check.py` |
| 4 | Session state and integration | `f1rag/pipeline.py`, `ui_theme.py`, `app.py`, `contracts.py` |
| All | End-to-end system test (shared) | `eval/test_system.py` |
