# Member 3: LLM layer

**Owns:** brief Section 3:
* the grounded-answer prompt;
* the model comparison;
* zero-shot vs few-shot;
* the evaluation metrics;
* the before-and-after improvement.

Also the optional answer check, the prediction explanation prompt (`explain()`) and the qualitative sheet.

**Files:**
* code: `f1rag/answer.py`, `f1rag/answer_check.py`, `f1rag/llm.py`, `f1rag/config.py` (models, providers, keys);
* evaluation: `eval/eval_llm.py`, `eval/metrics.py`, `eval/qualitative_sheet.py`, `eval/test_answer_check.py`;
* `eval/eval_explanations.py` is Member 2's script; it calls Member 3's `explain()` and `explain_context()`
  and is graded with Member 3's metrics;
* results in `eval/results/`:
  * chat answers: `llm_answers.csv`, `llm_summary.md` (current numbers), `llm_summary_metric_v1.md` (first
    correctness metric), `llm_summary_metric_v2.md` (before the rate-column fix);
  * answer check: `llm_answers_check.csv`, `llm_summary_check.md`, `llm_summary_check_metric_v2.md` (before the
    rate-column fix);
  * explanations: `explanations_summary.md` (current), `explanations_summary_v1_baseline.md` (first run, before
    the value notes), `explanations_summary_metric_v2.md` (first run, before the rate-column fix);
  * `qualitative_sheet.csv` (for the two raters).

## The whole pipeline in one paragraph

A message is classified into one of 10 intents. Out-of-scope messages are refused at once. For the others,
the entities are extracted, and anything missing or ambiguous is asked back. A parameterised Cypher template
runs on the Milestone 2 graph and returns named rows. **This part starts here:** two LLMs turn the same rows
into a sentence, side by side, using only those rows (with an optional check of the numbers and names
afterwards). If the template returns no rows, the LLM is not called. A prediction message instead opens the
prediction view, where an LLM explains the SHAP output.

---

## 1. Logic

### The model only phrases facts; it never supplies them

The knowledge graph supplies the facts. The prompt gives the model the retrieved rows and strict rules. If
the call fails, the user still sees the facts, read directly from the rows.

### Prompt in three parts (`build_prompt`)

1. **Persona** (system message): "Box Box", the data analyst on an F1 team's pit wall. The data engineer hands
   over the rows from the team's knowledge graph (seasons 1950-2024), and Box Box explains them and never goes
   beyond them. A specific persona sets the tone (fan-friendly) and the boundary (only the data engineer's
   rows). We did not measure the persona on its own (no persona vs "helpful assistant" run).
2. **Context** (`build_context`):
   * the question;
   * the detected intent and its description;
   * the extracted entities;
   * the **asked metric**;
   * the template id;
   * the **data scope** sentence from the template, e.g. "Grand Prix points only, sprints excluded";
   * the rows as a small table (the hidden `_` id columns are left out).
3. **Task**: numbered rules.
   * **v1** (6 rules): answer only from the results; quote numbers and names exactly (decimals may be rounded
     to 2 places, a 0-1 rate may be written as a percentage); add no count, name, date or fact; say when the
     data is insufficient; state the scope; 1-3 conversational sentences, no tables or lists.
   * **v2** (the default, `DEFAULT_PROMPT_VERSION = "v2"`) = v1 plus 4 rules:
     * answer first, then the scope;
     * **no arithmetic of your own** (no differences, sums, percentages of totals or averages unless the value
       is already a column; the only exception is a 0-1 rate written as a percentage);
     * mention only the asked metric's columns;
     * keep the row order and don't merge rows.

**Few-shot** (toggle, off by default) adds three worked examples between context and task, labelled "format
only - their numbers are NOT part of the current data":
1. Vettel's wins in 2013;
2. the 2021 Abu Dhabi Grand Prix podium;
3. a fastest-laps question that the rows cannot answer, which teaches the "data insufficient" answer.

### Providers and fallback (`llm.py`)

* **One OpenAI-compatible client** for Groq, OpenRouter and Ollama. Model ids look like
  `groq:openai/gpt-oss-120b`.
* **Settings:** temperature 0. gpt-oss models run with `reasoning_effort="low"`, and `<think>` blocks are
  stripped. Client timeout 60 s; the SDK retries brief failures twice (`max_retries=2`).
* **Recorded per call:** latency and token counts, shown under each answer as "1.93s - 560 in / 88 out tokens".
* **Fallback:** if the key is missing or the call raises (network, auth, rate limit, unknown model), the
  `Answer` gets `api_error=True` and the text becomes `fallback_text()`, a direct reading of the rows. The UI
  then shows only **"API connection error"** plus that text, in that model's card; the other card is
  unaffected.
* **API key:** in `config.txt` (git-ignored) or an environment variable, never in the repo.

### Models (Groq free tier, three families, 7B-120B)

* `openai/gpt-oss-120b`: Model A by default, also writes the prediction explanation;
* `qwen/qwen3.8-27b`: Model B by default;
* `openai/gpt-oss-20b`;
* `allam-2-7b`.

The app compares the first two by default (`DEFAULT_MODELS` is ordered best first; `LLM_MODELS` in
`config.txt` overrides it). Llama was planned, but Groq retired it during the project (`model_not_found`), so we
switched.

**Why A = gpt-oss-120b and B = qwen3.8-27b:** with v2 zero-shot, gpt-oss-120b never added an unsupported value
(faithfulness 1.000) and refused every probe correctly, and it is more correct than the other fully faithful
model (0.919 vs 0.887 for gpt-oss-20b). Qwen has the highest correctness (0.935) and the shortest answers (38
output tokens), but added an unsupported value in 1 of 35 answers (0.971). We put faithfulness first; the gap is
small, which is why both are shown side by side.

---

## 2. Implementation

| Piece | Where | What it does |
|---|---|---|
| `PERSONA`, `TASK["v1"/"v2"]`, `DEFAULT_PROMPT_VERSION`, `FEW_SHOT` | `answer.py` | the prompt parts (6 / 10 rules, 3 examples) |
| `build_context()` / `build_prompt()` | `answer.py` | assembles persona / context (+ examples) / task; returns (system, user) |
| `answer(question, intent, entities, retrieval, model, few_shot=False, prompt_version="v2", answer_check=False, reuse_reply=None)` | `answer.py` | one `Answer` per model; fallback on any failure; with `answer_check=True` runs the check; `reuse_reply` (evaluation only) re-checks a saved first reply without calling the model |
| `_apply_check()`, `RETRY_LINE` | `answer.py` | the check, the one retry ("These values are not in the results, remove them: ...") and the fallback |
| `fallback_text(ret)` | `answer.py` | "From the knowledge graph: Driver: ...; Wins: ..." |
| `EXPLAIN_PERSONA`, `EXPLAIN_TASK` | `answer.py` | prediction explanation prompt: "Box Box" as a race engineer for fans; 7 rules (4-6 plain sentences, up/down with pp contributions, a contribution is not a cause, nothing invented, follow the value notes) |
| `value_note(f, x)` | `answer.py` | the meaning of a feature value in brackets (rate = share, sign of the team-mate gap, M1 defaults, yes/no flags) |
| `explain_context(p)` | `answer.py` | probability, threshold, class, baseline, actual finish, top up/down SHAP features with value notes, defaulted values, M1 global SHAP findings, pre-race graph facts |
| `explain(p, model)`, `explanation_fallback(p)` | `answer.py` | one explanation (max 800 tokens); fallback text on failure |
| `check_answer(answer_text, retrieval, entities, question)` | `answer_check.py` | returns `CheckResult(passed, extra_numbers, extra_names)`; helpers `allowed_numbers()`, `answer_numbers()`, `detect_names()`, `is_rate()` |
| `chat(model_id, system, user, max_tokens=700, temperature=0.0)`, `has_key()` | `llm.py` | returns `LLMReply(text, latency_s, tokens_in, tokens_out)` or raises `LLMError` |
| `DEFAULT_MODELS`, `PROVIDERS`, `setting()`, `llm_models()` | `config.py` | model list, base URLs, key lookup |
| `eval_llm.py` | `eval/` | every model × zero/few-shot × v1/v2 on the same gold rows; `--rescore` re-grades the saved answers (no calls); `--check-eval` runs the answer-check comparison (reuses saved first answers, only retries call the API); `--check off/on/both` adds the check to a normal run |
| `eval_explanations.py` (Member 2) | `eval/` | 6 cases × every model with `explain()`; `--rescore` re-grades the saved explanations (no calls) |
| `metrics.py` | `eval/` | correctness, faithfulness, refusal, explanation fidelity, causal-language flag |
| `qualitative_sheet.py` | `eval/` | 40 questions × every model through the full pipeline → CSV for two raters |
| `test_answer_check.py` | `eval/` | 28 tests for the checker and the faithfulness rate rule (`python -m eval.test_answer_check`, all pass) |

The pipeline calls `answer()` for model A and model B **in parallel** (thread pool), with the same rows.

---

## 3. Requirements from the brief and how we met them

| Brief requirement | How we did it | Why |
|---|---|---|
| Model uses only the retrieved context | rows-only context + rules "do not add any count, name, date or fact"; no rows → no LLM call | the graph is the source of truth |
| Persona (more meaningful than "helpful assistant") | "Box Box", F1 pit-wall data analyst | sets tone and the "only these rows" boundary |
| Context = question, intent, entities, results | `build_context` (+ asked metric, template, scope) | the asked metric stops answers listing every column; the scope lets the model state coverage |
| Task: only context, exact numbers, say when insufficient, state the scope, no extra count or name | the v1 rules, one per requirement; v2 adds four rules from our own errors | |
| Conversational but precise; follow-ups via the entity cache | 1-3 sentences; the cache is resolved before the prompt (Member 4) | |
| Compare ≥ 3 models, mixed families and sizes, same prompts and same context | 4 models, 3 families, 7B-120B; `eval_llm.py` builds the context once per case from the gold rows and sends it to every model | same input → fair comparison |
| Zero-shot vs few-shot on the same model and rows | every case run both ways, for v1 and v2 (560 calls) | |
| API key out of the repo | `config.txt` / env, git-ignored; `config.example.txt` committed | |
| Failed call → only "API connection error" + direct reading of results | `api_error=True` + `fallback_text`, per model card | the user still sees the facts |
| Chat compares two chosen models side by side | sidebar Model A / Model B; two cards labelled with the model id, latency and tokens | |
| Metrics: correctness, faithfulness, out-of-scope refusal, explanation fidelity, latency, tokens | `metrics.py`, `eval_llm.py`, `eval_explanations.py` | |
| Qualitative sheet: 1-5 fluency for two raters, causal flag, 40 questions × each model | `qualitative_sheet.py` → CSV with two rater columns, a suggested causal flag and the raters' causal flag | scores filled by hand by two raters (section 9) |
| Before-and-after: weakest metric, one change, rerun, both numbers | prompt v1 → v2 for chat answers; value notes for explanations (section 8) | |

### How the metrics are defined (`eval/metrics.py`)

* **Correctness:** share of the gold facts found in the answer.
  * Gold = the asked metric's column(s) of the rows the correct template returns at evaluation time
    (`eval/gold.py`): Podiums for "How many podiums...?"; every key column for a summary question.
  * The first 3 rows count; for "most / fastest" templates only the first row.
  * A number counts if the answer has it in a rounded form; a name counts if it appears in the answer.
* **Faithfulness:** 1 if the answer contains no number and no driver/team name that is missing from the
  context the model was given, else 0; averaged over the answers.
  * Small-number exception: 0, 1, 2 and 3 are always allowed ("one of", "top three").
  * Every number in the context is allowed in its rounded forms; milliseconds may be written as seconds.
  * Rate-column rule: v × 100 (a percentage) is allowed only for values of rate columns, i.e. a column whose
    name contains reliab, rate, share, pct or percent, or an explanation feature line that is a rate/share or
    has the unit "(0-1 scale)". A count of 1 does not allow "100".
  * Names: full driver and team names, and driver surnames longer than 4 letters that are not common words.
* **Refusal:** the 4 refusal probes (2 out-of-scope, 2 empty results) answered with "no data",
  "insufficient", "can't answer" and similar phrases.
* **Explanation fidelity:** the top 3 local SHAP features by size; recall = share of them named in the
  explanation; precision = share of the named features that are in the SHAP list. Features are found by keyword
  lists ("grid position", "team-mate", ...).
* **Causal flag:** keyword match ("because", "due to", "led to", "is why", ...). It over-counts disclaimers;
  the raters' flag decides.

## 4. Results (35 cases × 4 models × 2 × 2 = 560 calls, 0 API errors)

35 cases: 31 answerable, 4 refusal probes (2 out of scope, 2 empty results). From `llm_summary.md`.

Deployed configuration (v2, zero-shot):

| Model | Correctness | Faithfulness | Refusal | Latency | Tokens in / out |
|---|---|---|---|---|---|
| gpt-oss-120b | 0.919 | 1.000 | 1.00 | 1.93 s | 560 / 88 |
| qwen3.8-27b | 0.935 | 0.971 | 1.00 | 1.90 s | 548 / 38 |
| gpt-oss-20b | 0.887 | 1.000 | 1.00 | 1.98 s | 560 / 78 |
| allam-2-7b | 0.860 | 0.857 | 0.75 | 3.93 s | 597 / 76 |

How to read faithfulness over 35 answers: 1.000 = none unfaithful, 0.971 = 1, 0.943 = 2, 0.857 = 5,
0.429 = 20, 0.200 = 28.

### Zero-shot vs few-shot

| Model | Prompt | Correctness zero → few | Faithfulness zero → few | Latency zero → few | Tokens in zero → few |
|---|---|---|---|---|---|
| gpt-oss-120b | v1 | 1.000 → 0.984 | 0.943 → 0.943 | 1.36 → 3.90 s | 461 → 807 |
| gpt-oss-120b | v2 | 0.919 → 0.935 | 1.000 → 0.943 | 1.93 → 4.55 s | 560 → 906 |
| qwen3.8-27b | v2 | 0.935 → 0.919 | 0.971 → 0.971 | 1.90 → 5.40 s | 548 → 948 |
| gpt-oss-20b | v2 | 0.887 → 0.892 | 1.000 → 1.000 | 1.98 → 4.34 s | 560 → 906 |
| allam-2-7b | v1 | 0.871 → 0.425 | 0.857 → 0.200 | 3.04 → 7.70 s | 486 → 951 |

**Few-shot barely helped and always cost more:**
* With prompt v2 it raised correctness slightly for gpt-oss-120b (+0.016) and gpt-oss-20b (+0.005), but lowered
  gpt-oss-120b's faithfulness (1.000 → 0.943). With v1, correctness was equal or lower for every model.
* It cost 1.6-2.0× the input tokens (about 1.8× on average) and 2.2-4.4× the latency.
* For the 7B model, facts from the examples leaked into the answers (v1 faithfulness 0.857 → 0.200, 28 of 35
  answers unfaithful), e.g. "...while Charles Leclerc secured 2 podiums" in a Norris answer.

**Decision:** zero-shot by default; few-shot stays a toggle.

## 5. Answer check (optional, off by default)

**How it works** (`f1rag/answer_check.py`, sidebar toggle "Answer check (recheck numbers and names)"):
1. After the model answers, `check_answer()` lists the numbers and driver / constructor / circuit names in the
   answer that are not in the retrieved rows, the entities, the question or the scope text.
2. If it finds any, the model is asked once more with the line "These values are not in the results, remove
   them: ...".
3. If the retry still fails, the answer is replaced by the direct reading of the rows.
4. Latency and tokens shown and logged include the retry ("(incl. retry)"); the card shows "Check: passed",
   "Check: retried (removed: ...)" or "Check: replaced by direct reading (extra: ...)".

It is kept separate from `metrics.py` on purpose (different code, different allowed sets), so faithfulness is
still measured independently. It reuses the name rules of entity extraction ("the driver" is not Paddy Driver)
and ignores F1 / Formula 1 / Q1-Q3.

**Results** (`llm_summary_check.md`, zero-shot unless stated; check off reuses the saved answers, check on
re-checks the same first answers, so only retries called the API: 48 calls):

| Model, config | Correctness off → on | Faithfulness off → on | Retry rate | Fallback rate | Latency off → on (s) |
|---|---|---|---|---|---|
| gpt-oss-120b v1 | 1.000 → 0.984 | 0.943 → 1.000 | 0.086 | 0.057 | 1.36 → 1.49 |
| gpt-oss-120b v2 | 0.919 → 0.919 | 1.000 → 1.000 | 0.057 | 0.057 | 1.93 → 1.95 |
| qwen3.8-27b v1 | 0.984 → 0.984 | 0.971 → 0.971 | 0 | 0 | 1.01 → 1.01 |
| qwen3.8-27b v2 | 0.935 → 0.935 | 0.971 → 0.971 | 0 | 0 | 1.90 → 1.90 |
| gpt-oss-20b v1 | 0.919 → 0.952 | 1.000 → 1.000 | 0.057 | 0.029 | 1.35 → 1.38 |
| gpt-oss-20b v2 | 0.887 → 0.919 | 1.000 → 1.000 | 0.057 | 0.057 | 1.98 → 2.00 |
| allam-2-7b v1 | 0.871 → 0.919 | 0.857 → 0.886 | 0.143 | 0.143 | 3.04 → 3.08 |
| allam-2-7b v2 | 0.860 → 0.925 | 0.857 → 0.886 | 0.143 | 0.143 | 3.93 → 3.98 |
| allam-2-7b v1 few-shot | 0.425 → 0.935 | 0.200 → 0.829 | 0.829 | 0.714 | 7.70 → 14.90 |

**What it shows:**
* **Large models: small effect.** With v2 the check only adds latency; prompt v2 and the check fix the same
  problem, so with v2 it is a safety net.
* **Small model: large effect, mostly by replacing answers.** allam few-shot faithfulness rose 0.200 → 0.829,
  but 83% of its answers needed a retry and 71% were replaced by the direct reading, and latency doubled. The
  check hides those answers rather than making few-shot usable.
* Correctness can rise with the check partly because the fallback text repeats every column, so it contains
  the gold facts by construction.
* Checker and metric disagree on a few answers: qwen's one unfaithful answer was never flagged (retry rate 0),
  and gpt-oss-120b v2 had 2 answers replaced although the metric scored them faithful.
* Refusal is unchanged: the check only removes values; it cannot turn an answer into a refusal.

**Limits:** it ignores signs (a -6.2 gap read as "behind" passes); it checks whether a number is in the rows,
not whether it belongs to the right driver or column; it does not check the number words up to three ("one",
"two", "three", "first" ... "third"), which are too often ordinary words.

**Repeatability:** the rerun after the rate-column fix changed 4 check outcomes compared with the earlier run
(`llm_summary_check_metric_v2.md`). 2 come from the fix: two allam few-shot answers (q12, Ferrari points; q28)
now have "100" flagged. 2 come from retries that gave different text (gpt-oss-20b q36, allam q31: same flags,
different retry result), because temperature 0 makes output nearly, not exactly, repeatable. Latency
differences between runs are Groq speed, not the code.

**Decision:** stays optional and off by default.

## 6. Fixes to our own evaluation

These change how answers are graded, not the system. They are not "the improvement".

### (a) The correctness metric

* **The problem:** the first correctness metric required every key column of the first 3 rows. It scored
  "Charles Leclerc recorded 11 podiums in 2022" at 0.2, which penalised exactly the focused answers v2 asks for.
* **The fix:** gold = the asked metric's column(s), first row only for "most / fastest" questions. The saved
  answers were rescored with `python -m eval.eval_llm --rescore`, with no new calls.
* **The old numbers are kept** in `llm_summary_metric_v1.md`.

### (b) The rate-column rule

* **The problem:** both the checker (`answer_check._forms`) and the faithfulness metric (`metrics._num_forms`)
  accepted v × 100 for any value between 0 and 1, so a count of 1 made "100" allowed. Real case: allam
  few-shot answered "How many points did Ferrari score in 2019?" with "Ferrari scored 100 points" (copied from
  few-shot example 3), and the check passed it.
* **The fix:** the percentage form is allowed only for rate columns (name contains reliab, rate, share, pct or
  percent). 5 new tests, 28 in total, all pass.
* **Rescored without new calls:** 3 of 560 chat answers changed, all allam few-shot (faithfulness v1 0.229 →
  0.200, v2 0.486 → 0.429); 2 of 24 explanations changed, both allam (faithfulness 0.667 → 0.333 in the first
  run). Correctness unchanged. The old numbers are kept in `llm_summary_metric_v2.md`,
  `llm_summary_check_metric_v2.md` and `explanations_summary_metric_v2.md`.
* **Known leftover:** correctness still accepts "100" for a gold value of 1 (`fact_present` keeps the old
  forms). It can only flatter a wrong answer slightly and changed no score in the rescore.

## 7. Prediction explanations

6 cases × 4 models (`eval_explanations.py`, Member 2's script using `explain()`): Verstappen 2023 Bahrain
(0.635, podium, actual 1), Piastri 2024 Italy (0.607, podium, 2), Norris 2024 Miami (0.307, no podium, actual 1),
Albon 2023 Britain (0.053, 8), Sargeant 2024 Bahrain (0.014, 20), Leclerc 2024 Monaco (0.693, podium, 1). The
app explains with Model A.

**Misreads in the first run** (gpt-oss-120b, faithfulness 0.667):
* a 0-1 rate read as a count: "8 podiums in the last 5 races" for a podium rate of 0.8;
* a negative team-mate gap read the wrong way: -6.2 (finished ahead) became "6.2 places behind";
* season-opener defaults read as real standings: "being 20th in the championship".

**The fix (`value_note()`):** every feature in the explanation context carries its meaning in brackets, and one
task rule tells the model to follow these notes:
* a rate: "80% of the driver's last 5 starts were podiums (a share, not a count)";
* the gap: "finished on average 6.2 places AHEAD of the team-mate";
* a default: "default: no championship standing yet this season (first race), not a real position";
* flags as yes/no.

**Before and after** (same 6 cases, same 4 models; before `explanations_summary_v1_baseline.md`, after
`explanations_summary.md`):

| Model | Top-3 recall | Precision | Faithfulness | Causal flag | Latency (s) |
|---|---|---|---|---|---|
| gpt-oss-120b (used) | 0.889 → 0.889 | 0.808 → 0.815 | 0.667 → 1.000 | 0.000 → 0.333 | 1.13 → 1.51 |
| gpt-oss-20b | 0.889 → 0.889 | 0.815 → 0.837 | 1.000 → 1.000 | 0.167 → 0.333 | 0.59 → 0.69 |
| qwen3.8-27b | 0.889 → 0.889 | 0.806 → 0.763 | 1.000 → 1.000 | 0.333 → 0.167 | 3.03 → 5.44 |
| allam-2-7b | 0.167 → 0.500 | 0.306 → 0.546 | 0.333 → 0.167 | 0.167 → 0.333 | 0.87 → 0.60 |

* gpt-oss-120b is now fully faithful and both misreads are gone ("80% of his last five starts", "6.2 places
  ahead", "placeholder championship position (20th)").
* The two other larger models stay faithful; top-3 recall stays 0.889 for all three.
* allam is still unreliable: it ignores the notes and invents statistics (one case moves its score by 0.167).
* **Causal flag:** the rise for the gpt-oss models is keyword false positives. "because he started from 8th"
  describes what the model relies on, and "not what actually caused the result" is a disclaimer. Only allam's
  "which is why..." is truly causal. The keyword flag needs negation handling; until then the raters' causal flag
  decides (section 9: 3 of 144 answers flagged).
* Input tokens rose by 107-115 per explanation (the notes). Latency changes are mostly Groq speed.

## 8. Before-and-after: two improvements

Both follow the same recipe: a problem found in our own results, one targeted change, the same cases rerun,
both numbers recorded.

**1. Chat answers, prompt v1 → v2** (gpt-oss-120b, zero-shot):

| | v1 (first run) | v2 |
|---|---|---|
| Faithfulness | 0.943 (weakest, 2 of 35 unfaithful) | 1.000 |
| Correctness | 1.000 | 0.919 |

* **The change:** the four v2 rules ("answer first", "no arithmetic", "only the asked metric", "keep row
  order").
* **The cost:** correctness 1.000 → 0.919, mostly shorter answers that drop the team name. Correctness is now
  the weakest chat metric; a v3 rule ("when the answer is a driver, also give the team if it is in the results")
  would target it.
* It also helped the weak model: allam few-shot faithfulness 0.200 → 0.429.
* **Kept v2**, because an omitted detail is a smaller failure for a grounded assistant than an unsupported
  number.
* "Weakest" is per model: for gpt-oss-20b in v1, faithfulness was already 1.000 and correctness (0.919) was the
  weakest.

**2. Prediction explanations, value notes** (gpt-oss-120b): faithfulness 0.667 → 1.000 on the same 6 cases
(section 7).

## 9. Qualitative sheet

**Status: rated.** `eval/results/qualitative_sheet.csv` has 160 rows (the 40 example questions, 4 per intent,
× 4 models) with the columns `rater1_fluency`, `rater2_fluency`, `causal_flag_suggested`, `causal_flag` and
`notes`. Two raters scored fluency, and the causal flag was set by hand. Full write-up: report section 5.

**Fluency rubric (1-5, wording only, not correctness):** 5 = natural and concise; 4 = clear with minor issues;
3 = understandable but clumsy or robotic wording; 2 = awkward and hard to follow; 1 = broken or unreadable.
**Causal flag** = 1 if the answer presents a correlation or a model weight as a cause.

The 16 out-of-scope answers are the fixed refusal text (no model call), so they were not scored; 144 answers
were (36 per model: 32 chat answers and 4 prediction explanations).

| Model | Rater 1 | Rater 2 | Mean | Chat answers | Explanations | Causal flags (of 36) |
|---|---|---|---|---|---|---|
| qwen3.8-27b | 4.75 | 4.64 | **4.69** | 4.80 | 3.88 | 0 |
| gpt-oss-20b | 4.22 | 4.08 | 4.15 | 4.16 | 4.13 | 1 |
| gpt-oss-120b | 4.14 | 4.03 | 4.08 | 4.11 | 3.88 | 1 |
| allam-2-7b | 2.83 | 2.94 | 2.89 | 3.06 | 1.50 | 1 |

* **Agreement:** same score on 88.2% of the answers, within one point on all of them (quadratic-weighted
  Cohen's kappa 0.92).
* **qwen reads best** in chat; its explanations score lower (a chatty "Hello, I'm Box Box" opening, long text).
* **gpt-oss is clear but technical:** scope sentences in brackets, column names ("Classified_Position = 1").
* **allam is robotic** ("The data provided covers…", "Scope:" labels), and its explanations break down: the
  Piastri one repeats paragraphs until it is cut off and invents a team-mate ("Alvaro Peralta").
* **Causal flags:** 3 of 144. Only allam's "This is because Max starts from the 2nd position…" is genuinely
  causal; gpt-oss-20b's flagged sentence is a disclaimer, which confirms the keyword check over-counts.
