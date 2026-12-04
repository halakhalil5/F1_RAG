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

## Evaluation (writes to `eval/results/`)

| Command | What it produces |
|---|---|
| `python -m eval.eval_intents` | accuracy + confusion matrix: rules vs embeddings vs hybrid (70 labelled questions + follow-ups) |
| `python -m eval.tune_embedding` | embedding min-score / margin chosen by leave-one-out on the example bank |
| `python -m eval.eval_qa` | 36 QA items through the real pipeline; error analysis by stage |
| `python -m eval.eval_llm` | all models x zero/few-shot x prompt v1/v2 on the same gold rows: correctness, faithfulness, refusal, latency, tokens |
| `python -m eval.eval_llm --check-eval` | answer check (post-generation) off vs on for prompt v1/v2 zero-shot, all models (+ v1 few-shot for allam), reusing the saved answers: `llm_summary_check.md` |
| `python -m eval.eval_explanations` | 6 driver-and-race explanation cases: fidelity, causal-language flag |
| `python -m eval.qualitative_sheet` | the 40-item sheet (4 questions x 10 intents x each model) for two raters |

Run them from the repo root as modules (`python -m eval.eval_llm`, not `python -m eval_llm`).
On Windows, Neo4j credentials are read from `config.txt` first: the system variable `USERNAME` is ignored
(override with `NEO4J_USERNAME` etc. if needed).

Gold facts are the rows returned by the correct template at evaluation time (`eval/gold.py`), not hand-written numbers.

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
  are blank in the form; any the user leaves blank get the default (no standing yet; grid = the driver's
  median of the last 5 grid slots, as M1 has no grid default) and the prediction still runs.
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
* Data the graph does not hold: lap times / fastest laps / lap records, tyres, weather, salaries and
  personal facts, sprint results, standings tables, seasons after 2024.
* Questions the graph covers but has no rows for (e.g. pit stops before 2011, qualifying before 1994) get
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
  pipeline.py           M4  session state, follow-ups, clarifications, logging
  db.py, config.py          Neo4j access, settings
eval/                   test sets and evaluation scripts
artifacts/              saved Milestone 1 model + metadata
data/                   Kaggle CSVs (Milestones 1 and 2)
m2/                     Milestone 2 graph builder (unchanged)
report/REPORT.md        final report
logs/                   one JSON line per turn (git-ignored)
```

## Team ownership

| Member | Part | Main files |
|---|---|---|
| 1 | Intent classification and entity extraction | `f1rag/classify.py`, `intent_bank.py`, `entities.py`, `gazetteer.py`, `eval/intent_testset.py`, `eval/eval_intents.py` |
| 2 | Graph retrieval + podium prediction | `f1rag/templates.py`, `prediction.py`, `eval/qa_testset.py`, `eval/eval_qa.py`, `eval/eval_explanations.py` |
| 3 | LLM layer | `f1rag/answer.py`, `llm.py`, `eval/eval_llm.py`, `eval/metrics.py`, `eval/qualitative_sheet.py` |
| 4 | Session state and integration | `f1rag/pipeline.py`, `app.py`, `contracts.py` |
