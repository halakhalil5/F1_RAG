# Member 3: LLM layer

**Owns:** brief Section 3:
* the grounded-answer prompt;
* the model comparison;
* zero-shot vs few-shot;
* the evaluation metrics;
* the before-and-after improvement.

Also the qualitative sheet.

**Files:** `f1rag/answer.py`, `f1rag/llm.py`, `f1rag/config.py` (models, providers, keys), `eval/eval_llm.py`,
`eval/metrics.py`, `eval/qualitative_sheet.py`, `eval/results/llm_*`.

## The whole pipeline in one paragraph

A message is classified into one of 10 intents. Out-of-scope messages are refused at once. For the others,
the entities are extracted, and anything missing or ambiguous is asked back. A parameterised Cypher template
runs on the Milestone 2 graph and returns named rows. **This part starts here:** two LLMs turn the same rows
into a sentence, side by side, using only those rows. A prediction message instead opens the prediction
view, where an LLM explains the SHAP output.

---

## 1. Logic

### The model only phrases facts; it never supplies them

The knowledge graph supplies the facts. The prompt gives the model the retrieved rows and strict rules. If
the call fails, the user still sees the facts, read directly from the rows.

### Prompt in three parts (`build_prompt`)

1. **Persona** (system message): "Box Box", the data analyst on an F1 team's pit wall. The rows come from
   the team's knowledge graph (1950-2024), and Box Box never goes beyond them. A specific persona sets the
   tone (fan-friendly) and the boundary (only the data engineer's rows).
2. **Context** (`build_context`):
   * the question;
   * the detected intent and its description;
   * the extracted entities;
   * the **asked metric**;
   * the template id;
   * the **data scope** sentence from the template, e.g. "Grand Prix points only, sprints excluded";
   * the rows as a small table.
3. **Task**: numbered rules.
   * **v1:** answer only from the results; quote numbers and names exactly; add no count, name, date or
     fact; say when data is insufficient; state the scope; 1-3 conversational sentences.
   * **v2** = v1 plus:
     * answer first;
     * **no arithmetic of your own**;
     * mention only the asked metric's columns;
     * keep the row order and don't merge rows.

**Few-shot** (toggle) adds two worked examples between context and task. Each is labelled "format only:
their numbers are NOT part of the current data".

### Providers and fallback (`llm.py`)

* **One OpenAI-compatible client** for Groq, OpenRouter and Ollama. Model ids look like
  `groq:openai/gpt-oss-120b`.
* **Settings:** temperature 0. gpt-oss models run with `reasoning_effort="low"`, and `<think>` blocks are
  stripped.
* **Recorded per call:** latency and token counts.
* **Fallback:** if the key is missing or the call raises (network, auth, rate limit, unknown model), the
  `Answer` gets `api_error=True` and the text becomes `fallback_text()`, a direct reading of the rows. The UI
  then shows only **"API connection error"** plus that text.
* **API key:** in `config.txt` (git-ignored) or an environment variable, never in the repo.

### Models (Groq free tier, three families, 7B-120B)

* `openai/gpt-oss-120b`
* `qwen/qwen3.8-27b`
* `openai/gpt-oss-20b`
* `allam-2-7b`

The app compares the first two by default. Llama was planned, but Groq retired it during the project
(`model_not_found`), so we switched.

---

## 2. Implementation

| Piece | Where | What it does |
|---|---|---|
| `PERSONA`, `TASK["v1"/"v2"]`, `FEW_SHOT` | `answer.py` | the prompt parts |
| `build_context()` / `build_prompt()` | `answer.py` | assembles persona / context (+ examples) / task |
| `answer(question, intent, entities, retrieval, model, few_shot, prompt_version)` | `answer.py` | one `Answer` per model; fallback on any failure |
| `fallback_text(ret)` | `answer.py` | "From the knowledge graph: Driver: …; Wins: …" |
| `chat(model_id, system, user)` | `llm.py` | returns `LLMReply(text, latency_s, tokens_in, tokens_out)` or raises `LLMError` |
| `DEFAULT_MODELS`, `PROVIDERS`, `setting()` | `config.py` | model list, base URLs, key lookup |
| `eval_llm.py` | `eval/` | every model × zero/few-shot × v1/v2 on the same gold rows; `--rescore` recomputes metrics without new calls |
| `metrics.py` | `eval/` | correctness, faithfulness, refusal, causal-language flag |
| `qualitative_sheet.py` | `eval/` | prints 40 questions × every model for two raters |

Pipeline calls `answer()` for model A and model B **in parallel** (thread pool), with the same rows.

---

## 3. Requirements from the brief and how we met them

| Brief requirement | How we did it | Why |
|---|---|---|
| Model uses only the retrieved context | rows-only context + rules "do not add any count, name, date or fact" | the graph is the source of truth |
| Persona (more meaningful than "helpful assistant") | "Box Box", F1 pit-wall data analyst | sets tone and the "only these rows" boundary |
| Context = question, intent, entities, results | `build_context` (+ asked metric, template, scope) | the asked metric stops answers listing every column; the scope lets the model state coverage |
| Task: only context, exact numbers, say when insufficient, state the scope, no extra count or name | the v1 rules, one per requirement | |
| Conversational but precise; follow-ups via the entity cache | 1-3 sentences; the cache is resolved before the prompt (Member 4) | |
| Compare ≥ 3 models, mixed families and sizes, same prompts and same context | 4 models, 3 families, 7B-120B; `eval_llm.py` builds the context once per case and sends it to every model | same input → fair comparison |
| Zero-shot vs few-shot on the same model and rows | every case run both ways | |
| API key out of the repo | `config.txt` / env, git-ignored; `config.example.txt` committed | |
| Failed call → only "API connection error" + direct reading of results | `api_error=True` + `fallback_text` | the user still sees the facts |
| Chat compares two chosen models side by side | sidebar Model A / Model B; two columns labelled with the model id | |
| Metrics: correctness, faithfulness, out-of-scope refusal, explanation fidelity, latency, tokens | `metrics.py`, `eval_llm.py`, `eval_explanations.py` | |
| Qualitative sheet: 1-5 fluency for two raters, causal flag, 40 questions × each model | `qualitative_sheet.py` → CSV with rater columns and a suggested causal flag | scores filled by hand |

### How the metrics are defined

* **Correctness:** share of the gold facts found in the answer.
  * Gold = the asked metric's column(s) of the correct template's rows: Podiums for "How many podiums…?".
  * For "most / fastest" questions, only the first row counts.
* **Faithfulness:** 1 if the answer contains no number or driver/team name that is missing from the
  context. Small numbers 0-3 are allowed.
* **Refusal:** out-of-scope and empty-result probes answered with "no data".
* **Explanation fidelity:** share of the top-3 SHAP features named in the explanation (recall), and share of
  named features that are in the SHAP list (precision).

## 4. Results (35 cases × 4 models × 2 × 2 = 560 calls, 0 API errors)

Deployed configuration (v2, zero-shot):

| Model | Correctness | Faithfulness | Refusal | Latency | Tokens in / out |
|---|---|---|---|---|---|
| gpt-oss-120b | 0.919 | 1.000 | 1.00 | 1.93 s | 560 / 88 |
| qwen3.8-27b | 0.935 | 0.971 | 1.00 | 1.90 s | 548 / 38 |
| gpt-oss-20b | 0.887 | 1.000 | 1.00 | 1.98 s | 560 / 78 |
| allam-2-7b | 0.860 | 0.857 | 0.75 | 3.93 s | 597 / 76 |

### Zero-shot vs few-shot

**Few-shot never helped:**
* Correctness was equal or lower for every model.
* It cost about 1.8× the input tokens and 2-3× the latency.
* For the 7B model, facts from the examples leaked into the answers (faithfulness 0.857 → 0.229).

**Decision:** zero-shot by default; few-shot stays a toggle.

### Before-and-after (prompt v1 → v2)

* **Weakest metric in the first run:** faithfulness for the deployed model (gpt-oss-120b, 0.943).
* **The change:** v2 adds "answer first", "no arithmetic", "only the asked metric" and "keep row order".
* **Result:** faithfulness 0.943 → 1.000; allam few-shot 0.229 → 0.486.
* **The cost:** correctness 1.000 → 0.919, mostly shorter answers that drop the team name.
* **Kept v2**, because an omitted detail is a smaller failure for a grounded assistant than an unsupported
  number.

### A correction we made to our own metric

* **The problem:** the first correctness metric required every key column of the first 3 rows. It scored
  "Leclerc recorded 11 podiums in 2022" at 0.2, which penalised exactly the focused answers v2 asks for.
* **The fix:** we changed it to the asked metric's columns and rescored the saved answers with `--rescore`,
  with no new calls.
* **The old numbers are kept** in `llm_summary_metric_v1.md`.
