# Milestone 3 report: Graph-RAG Formula 1 assistant

> All numbers in this report were produced by the scripts in `eval/`, run against the live graph; the raw
> outputs are in `eval/results/`.

## 1. System architecture

```mermaid
flowchart LR
    U[User message] --> IC[Intent classification<br/>rules / embeddings / hybrid]
    IC -->|out_of_scope| R[Refusal<br/>no retrieval]
    IC -->|follow-up| C[(Entity cache)]
    IC --> EE[Entity extraction<br/>names, aliases, years]
    C <--> EE
    EE -->|missing / ambiguous| Q[Clarifying question]
    EE -->|graph intents| T[Cypher template<br/>parameters only]
    T --> KG[(Neo4j knowledge graph<br/>Milestone 2 schema)]
    KG --> ROWS[Named rows + subgraph]
    ROWS -->|empty| ND[No-data message]
    ROWS --> LLM[Grounded prompt<br/>persona / context / task]
    LLM --> A1[Model A answer]
    LLM --> A2[Model B answer]
    A1 & A2 --> UI[Streamlit chat<br/>+ retrieval trace + cache]
    EE -->|podium_prediction| PV[Prediction view<br/>pre-filled features]
    PV --> M[Saved M1 pipeline<br/>imputer + scaler + RF]
    M --> SH[Live SHAP / LIME]
    KG -->|pre-race facts, date < race| EX
    SH --> EX[Explanation prompt] --> UI2[Prediction view:<br/>probability, class, plot, explanation]
```

Questions and predictions share one knowledge graph: the explanation prompt receives pre-race graph facts
(driver at the circuit, season so far, team reliability) filtered to `Race.date < scored race date`.

### 1.1 Session state: entity cache, follow-ups and clarification

Each browser session keeps a `Session` object (`f1rag/pipeline.py`) with the entity cache, the last intent,
any open clarifying question and the turn history.

**Entity cache.** After every answered question the resolved slots (driver, driver_b, constructor, circuit,
gp, race, season / year range, metric) are merged into the cache (`entities.merge_into_cache`):
* a slot the new question names replaces the cached one; other slots stay;
* slots that belong together are replaced together: a season replaces a year range (and back), and gp,
  circuit and race replace each other, so the cache never shows a circuit of a different Grand Prix;
* a second driver from a comparison is dropped when a later non-comparison question names a driver;
* the metric is kept only for the next question;
* refusals, rephrase requests and clarifying turns do not change the cache.

**Follow-ups.** A message is a follow-up when it starts with "and", "what about", "how about", "same
for"… or is very short (4 words or fewer) and names an entity, a year or a pronoun, unless the rule
classifier is confident about a different intent. A follow-up keeps the cached intent and reuses the cached
slots it does not name; a pronoun (he, his, him…) reuses the cached driver. In a head-to-head, "him" takes the
cached driver, and the system asks which driver is meant if the cache holds two.

| Message | Result |
|---|---|
| How many wins did Hamilton have in 2019? | driver Hamilton, season 2019 |
| And in 2020? | season replaced; driver from the cache |
| What about Norris? | driver replaced; season 2020 kept |
| What is the capital of France? | refusal; cache unchanged |
| How many points did he score in 2019? | driver Norris from the cache |

**Clarification.** A missing required slot ("Who won the Monaco Grand Prix?") or an ambiguous name
("Schumacher") opens a clarifying question; the reply (a year, a name or a number from the list) completes
the original question. A clearly new question instead of a reply drops the open question; an unclear reply
repeats it.

**Traceability.** The sidebar's Strategy board shows the cache after every turn with a FROM CACHE tag on the
slots the last answer reused, and the retrieval trace marks each entity's source. Every turn is logged to
`logs/turns-YYYYMMDD.jsonl` (message, intent, entities, template, Cypher, rows, prompt, answers, model,
latency, tokens, settings).

### 1.2 Prediction input (form design and validation)

The form has one field per Milestone 1 feature (21), grouped as in M1: grid, qualifying, driver form before the
race, team form before the race, and context. Every field has a label, a unit, help text with its meaning, its
valid range, its typical range and where its current value came from.

| Way in | How | Starting values (gray = not given by the user) | Actual finish |
|---|---|---|---|
| From chat | a podium question in the chat opens the prediction view | values named in the message as user values; the rest from that race's data (for a race after 2024, computed from earlier races) | shown if the race is in the data (1950-2024) |
| Load a real race | choose Season, Race and Driver, press "Load" | the driver's real pre-race row for that race | shown |
| Manual input | press "Manual input" | the Milestone 1 defaults | "unknown" (no race chosen) |

In every mode all fields are editable, "Default values" restores that mode's starting values, and "Predict"
validates the form as it is.

**Input types.**
* Whole numbers (positions, counts): number input with step 1.
* Rates and shares (0-1) and gaps: number input with step 0.01, shown with 3 decimals.
* Yes/no flags: a Yes/No list, so no other value can be entered.
* Regulation era: a list of the M1 era names, so only eras the model was trained on can be chosen.

**Valid ranges.** The hard limits are the minimum and maximum of each feature in the M1 training data
(`artifacts/feature_ranges.csv`). The random forest never saw values outside them, so a probability there would
be an extrapolation we cannot trust; such values are refused instead of clipped, so the user sees why. The help
text also shows the 1%-99% range as the typical values.

| Group | Feature (form label) | Input | Valid range | Typical (1-99%) | Unit |
|---|---|---|---|---|---|
| Grid | Starting grid position | whole number | 1-34 | 1-26 | slot |
| Grid | Starts from the pit lane | yes/no | 0/1 | | |
| Grid | Number of starters | whole number | 6-34 | 15-30 | cars |
| Qualifying | Qualifying position | whole number | 1-34 | 1-26 | place |
| Qualifying | Qualifying session data exists | yes/no | 0/1 | | |
| Qualifying | Gap to fastest Q1 time | decimal, or "unknown" | 0-44.78 | 0-8.65 | % |
| Qualifying | Grid places lost to penalties | whole number | 0-23 | 0-4 | places |
| Driver form | Driver's championship position before the race | whole number | 1-102 | 1-38 | place |
| Driver form | Driver's share of the leader's points | decimal | 0-1 | 0-1 | 0-1 |
| Driver form | No standing yet this season | yes/no | 0/1 | | |
| Driver form | Driver podium rate, last 5 races | decimal | 0-1 | 0-1 | 0-1 |
| Driver form | Driver has no recent races | yes/no | 0/1 | | |
| Driver form | Career starts before this race | whole number | 0-402 | 0-300 | races |
| Driver form | Average finish gap to team-mate, last 5 | decimal | -24 to 24 | -10.3 to 10 | places (negative = ahead) |
| Driver form | No team-mate comparison available | yes/no | 0/1 | | |
| Team form | Team's championship position before the race | whole number | 1-20 | 1-16 | place |
| Team form | Team podium rate, last 5 races | decimal | 0-1 | 0-0.8 | 0-1 |
| Team form | Team mechanical DNF rate, last 5 races | decimal | 0-1 | 0-0.83 | 0-1 |
| Team form | Team has no recent races | yes/no | 0/1 | | |
| Context | Season opener | yes/no | 0/1 | | |
| Context | Regulation era | era list | 1950-57 ... 2022-25 (index 0-8) | | |

**Consistency rules** (combinations the M1 fill rules never produce, so the model never saw them):
* the Q1 gap needs "Qualifying session data exists" = yes;
* a pit-lane starter needs a grid slot near the back (at least the number of starters minus 5);
* a season opener must have "No standing yet" = yes;
* "No standing yet" = yes requires championship position = number of starters and points share 0;
* "Driver has no recent races" = yes requires podium rate 0 and "No team-mate comparison" = yes;
* "No team-mate comparison" = yes requires a team-mate gap of 0 (and the similar team rule).

**Where values come from (gray = not given by the user).**
* From chat: the user values are the grid, pole, qualifying position, grid penalty and pit-lane start named
  in the message. For a race after 2024 the rest is computed from earlier races with the M1 definitions; what
  cannot be computed gets its default (no standing yet; grid = the driver's median of the last 5 grid slots).
* Load a real race: the row comes from the M1 feature table, so the selectors list only races from 1950-2024.
* Manual input: no standing yet, 20 starters, the M1 fill rules for the rest.
* After Predict, a value changed from a chat or loaded fill is no longer gray (a user value). In Manual input
  edits are not marked, so the labels stay gray.

**Refusal.** Pressing Predict validates the form as it is: an empty field (the user cleared it), a value
outside its range, a non-whole number where one is required, or a rule conflict is refused. The field gets a
red border and a short message under it, a summary list is shown, and no probability is computed. The only
field that may stay empty is the Q1 gap when "Q1 gap unknown" is ticked; the M1 imputer then estimates it
from the qualifying position.

**Helpers.** "Manual input" forgets the loaded race. Changing the race selectors without pressing Load shows a
warning. When the actual finish is shown and the user edited values, a caption says it is the real result and
the edited values make a what-if.

## 2. Question types and examples

| Intent | Entities needed | Example | Template(s) | Hops | Result of the template |
|---|---|---|---|---|---|
| driver_stats | driver (+ season / range / circuit) | How many podiums did Leclerc get in 2022? | `driver_stats.summary`, `driver_stats.at_circuit`, `driver_stats.by_season`, `driver_stats.fastest_laps` | Result→Race→Season / Result→Race→Circuit | Leclerc 2022: Podiums = 11 |
| head_to_head | driver, driver_b (+ team, season) | Who finished ahead more often, Norris or Ricciardo at McLaren? | `head_to_head.race`, `.qualifying`, `.any_team` | Driver←Result→Race←Result→Driver, both →Constructor | McLaren 2021-2022, 44 shared races: Norris ahead 32, Ricciardo 12 |
| constructor_performance | constructor (+ season / range) | How reliable was Williams between 2014 and 2021? | `constructor.summary`, `constructor.drivers` | Result→Race→Season, →Status, →Driver | Williams 2014-2021: Reliability = 0.831 (266 of 320 entries classified) |
| race_result | race (GP + year) (+ driver) | Who won the 2019 German Grand Prix? | `race_result.winner/podium/driver_finish/retirements/fastest_lap/driver_fastest_lap` | Result→Race, →Driver, →Constructor, →Status | 2019 German GP: Max Verstappen (Red Bull) |
| circuit_facts | circuit | Who has won the most races at Interlagos? | `circuit.info`, `circuit.top_winners` | Result→Race→Circuit | Michael Schumacher, 4 wins |
| qualifying_grid | race or driver (+ season) | Which driver gained the most places from the grid at Monza in 2021? | `qualifying.pole/driver_position/driver_summary/grid_gain`, `pole_from_grid` | Qualifying→Race, →Driver, →Constructor | Valtteri Bottas (Mercedes): grid 19 to 3rd, +16 |
| pit_stops | race (+ driver / team) | What was the fastest pit stop at the 2023 Qatar Grand Prix? | `pit_stops.fastest/driver_stops/avg_stops/team_avg` | PitStop→Race, PitStop→Driver←Result→Constructor | Oscar Piastri (McLaren): 27.489 s |
| season_history | season or two seasons | Which drivers changed teams between 2020 and 2021? | `season.most_podiums/most_wins/counts/points_leader/constructor_leader/team_changes` | Result→Race→Season, →Constructor | 6 drivers, e.g. Sainz McLaren to Ferrari |
| podium_prediction | driver (+ race, grid, qualifying) | Predict Norris at the 2024 Miami Grand Prix | prediction path | pre-race facts only | Norris 2024 Miami: 0.307, no podium |
| out_of_scope | none | What's the capital of France? | none (refusal) | none | refusal, no retrieval |

Requirements met: 10 intents, every table row covered. Multi-hop types: driver_stats, head_to_head,
circuit_facts, pit_stops, season_history. Multi-entity types: head_to_head, race_result (race + driver),
pit_stops (race + driver), driver_stats (driver + circuit). New compared with the five M2 verification queries
(strict count: no M2 query asks any of their question types): race_result, circuit_facts, qualifying_grid,
pit_stops, podium_prediction, out_of_scope (6). driver_stats, head_to_head, constructor_performance and
season_history each extend one M2 query: 3 of the 4 question types in each are new (`python intents.py`
checks these counts). Each intent's 4 example questions ask different things, not paraphrases. For example,
head-to-head covers finishing ahead in a team, finishing ahead in one season, qualifying ahead, and shared races.

All 32 templates were run against the live graph by `python -m eval.eval_qa`: 40/40 items return the right intent,
entities, template and status (`eval/results/qa_pipeline.csv`).

## 3. Intent classification comparison

70 labelled questions (7 per intent, phrased differently from the classifier bank) + 6 follow-ups, plus a
20-question held-out set written after all tuning and never used to change the classifiers.
Results from `eval/results/intent_summary*.md`.

| Method | First run (main set) | After improvement (main set) | Follow-ups (after) | Held-out (20) |
|---|---|---|---|---|
| Rule-based | 0.757 | 0.943 | 1.000 | 0.550 |
| Embedding similarity (all-MiniLM-L6-v2, masked names) | 0.757 | 0.657 | 0.833 | 0.600 |
| Hybrid (rules if confident, else embeddings) | 0.871 | **0.986** | 1.000 | **0.750** |

![Confusion matrix: rule-based](../eval/results/intent_confusion_rules.png)
![Confusion matrix: embedding similarity](../eval/results/intent_confusion_embedding.png)
![Confusion matrix: hybrid (deployed)](../eval/results/intent_confusion_hybrid.png)

On the 70-question main set, the rules' only errors are 4 driver_stats questions answered with a rephrase
request. The embedding model misses 24: 21 are rephrase requests (most often for race_result 5, circuit_facts 4,
driver_stats 3 and constructor_performance 3), and its 3 wrong routes all go to race_result (from
constructor_performance, pit_stops and out_of_scope). The hybrid misses one question, a constructor_performance
question routed to race_result.

**Deployed: hybrid.** It has the highest accuracy on every set, including the held-out one, and asks for a
rephrase least often. When neither part is sure (the embedding abstains and the rules have no clear winner),
it asks the user to rephrase instead of guessing. Out-of-scope is never
decided by embedding similarity alone: a lexical check (out-of-scope patterns or no Formula 1 cue at all)
must agree.

**Embedding model choice**: `sentence-transformers/all-MiniLM-L6-v2`.
* It is trained for sentence similarity, which is what nearest-intent matching needs.
* It is small (22M parameters, 384-dimensional vectors), so it runs on a laptop CPU. The 106 bank phrasings
  are embedded once (on the first question, then kept in memory) and a message takes milliseconds.
* Names are masked before embedding (DRIVER, TEAM, CIRCUIT, GP, YEAR). The model therefore compares the shape
  of the question and is not distracted by which driver or team is named.

Embedding thresholds (MIN_SCORE 0.55, MARGIN 0.04) were chosen by leave-one-out on the example bank
(`eval/tune_embedding.py`), not on the test set. The embedding score drop after the change (0.757 → 0.700)
comes from the stricter, bank-tuned threshold and a masking fix (0.700), and later from rewording four test
questions that were too close to bank phrasings (0.657). Caveat: the rule patterns were extended after
looking at main-set errors, so the "after" main-set numbers for rules and hybrid are optimistic. The
held-out set measures generalisation honestly: the hybrid gets 15/20. Of its 5 misses, 4 are rephrase
requests (the safe failure) and 1 is a wrong route ("What engine does Mercedes use?" → constructor).

## 4. LLM comparison

Four Groq models from three families (OpenAI gpt-oss 20B and 120B, Alibaba Qwen3.8 27B, SDAIA ALLaM 7B).
Every model gets the same prompts and the same retrieved rows: 35 cases (31 answerable, 4 refusal probes:
2 out-of-scope, 2 empty results), each run zero/few-shot × prompt v1/v2, 560 calls with 0 API errors.
Full table: `eval/results/llm_summary.md`; every answer: `llm_answers.csv`.

Metrics:
* **correctness**: share of the gold facts found in the answer. Gold facts are the asked metric's column(s)
  of the rows the correct template returns: Podiums for "How many podiums…?", the first row only for
  "most / fastest" questions.
* **faithfulness**: 1 if the answer has no number or driver/team name missing from the context.
* **refusal**: out-of-scope and empty-result probes answered with "no data".

Deployed configuration (prompt v2, zero-shot):

| Model | Correctness | Faithfulness | Refusal | Latency (s) | Tokens in / out |
|---|---|---|---|---|---|
| gpt-oss-120b | 0.919 | **1.000** | 1.00 | 1.93 | 560 / 88 |
| qwen3.8-27b | **0.935** | 0.971 | 1.00 | 1.90 | 548 / **38** |
| gpt-oss-20b | 0.887 | **1.000** | 1.00 | 1.98 | 560 / 78 |
| allam-2-7b | 0.860 | 0.857 | 0.75 | 3.93 | 597 / 76 |

* The three larger models are close: about 0.9 correctness and 0.97–1.0 faithfulness. Qwen gives the
  shortest answers (half the output tokens). The app compares gpt-oss-120b and qwen3.8-27b by default.
* allam-2-7b is clearly weakest. On the empty 1955 qualifying query it invented a pole count instead of
  refusing.
* **Correction to our own metric.** The first version required every key column of the first 3 rows. That
  scored "Charles Leclerc recorded 11 podiums in 2022" at 0.2, because starts, points, wins and the average
  finish were not repeated, and it penalised the "answer only the asked metric" instruction in v2. The
  first-run numbers under that metric are kept in `llm_summary_metric_v1.md`. The answers were rescored
  without new calls (`python -m eval.eval_llm --rescore`).

**Prediction explanations** (`python -m eval.eval_explanations`): 6 cases (3 predicted podiums, 3 predicted
non-podiums) × 4 models, 0 API errors. The metrics:
* Fidelity recall: share of the top-3 local SHAP features the explanation names.
* Precision: share of the named features that are in the SHAP list.
* Faithfulness: as above, no number missing from the context.
* Causal rate: keyword flag.

| Model | Top-3 recall | Precision | Faithfulness | Causal flag | Latency (s) | Tokens out |
|---|---|---|---|---|---|---|
| gpt-oss-120b | 0.889 | 0.808 | 0.667 | 0.000 | 1.13 | 344 |
| gpt-oss-20b | 0.889 | 0.815 | **1.000** | 0.167 | 0.59 | 260 |
| qwen3.8-27b | 0.889 | 0.806 | **1.000** | 0.333 | 3.03 | 305 |
| allam-2-7b | 0.167 | 0.306 | 0.333 | 0.167 | 0.87 | 389 |

Reading the flagged answers by hand:
* **allam-2-7b does not explain the model.** It names features outside the SHAP list and invents statistics
  (Leclerc at Monaco "4 wins, 16 podiums"; Verstappen "3 podiums in the last 5 races (80%)").
* **gpt-oss-120b's two unfaithful answers are real misreads:**
  * Verstappen: "8 podiums in the last 5 races, i.e. 0.8". The 0–1 rate was turned into a count.
  * Albon: the context says "average finish gap to team-mate = -6.2 places" and it wrote "6.2 places behind
    his teammate". The sign was read the wrong way round.
* **The causal-keyword flag over-counts.**
  * gpt-oss-20b was flagged for "rather than any single cause", which is a disclaimer.
  * qwen's flags ("driven by", "due to his total career starts") describe the model's weights, not
    real-world causes. They are borderline; the raters did not flag any qwen answer (§5).
  * allam's "that is why he…" is genuinely causal.
* **Context problem found:** for a season opener the standings features hold their "no standing yet" values
  (championship position 20, points share 0). gpt-oss-120b explained these literally ("being 20th in the
  championship… took about −1.5 pp"). The explanation context should say what these defaults mean, and the
  team-mate gap should state its sign convention (negative = finished ahead).
  *Fixed afterwards (§9 item 1): with each value's meaning in the context, gpt-oss-120b's faithfulness on these
  6 cases rose to 1.000. The table above is the first run (`explanations_summary_v1_baseline.md`).*

The app explains with Model A (gpt-oss-120b by default). On these 6 cases gpt-oss-20b did as well or better:
the same fidelity, fully faithful, and the fastest. With only 6 cases the difference is two answers, so we
report it rather than switch models.

| Driver | Race | Probability | Predicted | Actual |
|---|---|---|---|---|
| Max Verstappen | 2023 Bahrain GP | 0.635 | podium | 1 |
| Oscar Piastri | 2024 Italian GP | 0.607 | podium | 2 |
| Lando Norris | 2024 Miami GP | 0.307 | no podium | 1 |
| Alexander Albon | 2023 British GP | 0.053 | no podium | 8 |
| Logan Sargeant | 2024 Bahrain GP | 0.014 | no podium | 20 |
| Charles Leclerc | 2024 Monaco GP | 0.693 | podium | 1 |

## 5. Qualitative sheet

`python -m eval.qualitative_sheet` runs the 4 example questions of each intent (40 questions) through the full
pipeline for every compared model (4), giving 160 answers in `eval/results/qualitative_sheet.csv`. Two raters
scored the fluency of every answer, and the causal flag was set by hand.

Rubric (fluency 1-5): 5 = natural and concise; 4 = clear with minor issues; 3 = understandable but clumsy or
robotic wording; 2 = awkward and hard to follow; 1 = broken or unreadable. Fluency is judged on the wording
only, not on correctness. Causal flag = 1 if the answer presents a correlation or a model weight as a cause.

The 16 out-of-scope answers are the app's fixed refusal text (no model call, identical for every model), so
they were not scored. The table covers the other 144 answers (36 per model: 32 chat answers and
4 prediction explanations).

| Model | Rater 1 | Rater 2 | Mean | Chat answers | Explanations | Causal flags (of 36) |
|---|---|---|---|---|---|---|
| qwen3.8-27b | 4.75 | 4.64 | **4.69** | 4.80 | 3.88 | 0 |
| gpt-oss-20b | 4.22 | 4.08 | 4.15 | 4.16 | 4.13 | 1 |
| gpt-oss-120b | 4.14 | 4.03 | 4.08 | 4.11 | 3.88 | 1 |
| allam-2-7b | 2.83 | 2.94 | 2.89 | 3.06 | 1.50 | 1 |

(Chat and explanation columns: mean of both raters.)

The full sheet (160 answers, both raters' scores, the causal flag and notes) is in
`eval/results/qualitative_sheet.csv`.

Mean fluency per intent (both raters, 16 answers per intent, 4 per model; out_of_scope not scored):

| Intent | qwen3.8-27b | gpt-oss-20b | gpt-oss-120b | allam-2-7b |
|---|---|---|---|---|
| driver_stats | 4.88 | 4.13 | 3.88 | 3.25 |
| head_to_head | 4.75 | 4.13 | 4.63 | 3.25 |
| constructor_performance | 5.00 | 4.00 | 4.50 | 2.63 |
| race_result | 4.38 | 4.25 | 3.63 | 3.00 |
| circuit_facts | 5.00 | 4.50 | 4.00 | 3.63 |
| qualifying_grid | 4.75 | 3.75 | 4.00 | 3.00 |
| pit_stops | 5.00 | 4.50 | 4.25 | 2.75 |
| season_history | 4.63 | 4.00 | 4.00 | 3.00 |
| podium_prediction | 3.88 | 4.13 | 3.88 | 1.50 |

Agreement: the raters gave the same score on 88.2% of the answers and were within one point on all of them
(quadratic-weighted Cohen's kappa 0.92).

* **qwen3.8-27b reads best** in chat: one natural sentence that puts the scope in a short clause. Its
  explanations score lower because they open with a chatty greeting and run long.
* **The gpt-oss models are clear but technical**: scope sentences in brackets, column names
  ("Classified_Position = 1"), emoji numbering on one podium answer.
* **allam-2-7b is understandable in chat but robotic** ("The data provided covers…", "Scope:" labels), and its
  explanations break down: the Piastri explanation repeats the same paragraphs until it is cut off mid-sentence
  and invents a team-mate ("Alvaro Peralta"); the Verstappen explanation repeats its summary three times.
* **Causal language is rare**: 3 of 144 answers were flagged. allam's Verstappen explanation ("This is because
  Max starts from the 2nd position…") is genuinely causal; gpt-oss-120b's Norris explanation says a pre-race
  fact "helps explain why the model kept the probability modest"; gpt-oss-20b's flagged Piastri sentence
  ("…not what actually caused the result") is a disclaimer, so the keyword check over-counts.
* Fluency agrees with the automatic metrics: the model with the highest correctness (qwen) also reads best, and
  allam is weakest on every measure.

## 6. Error analysis

Failures are grouped by stage (intent, entity, query, model misread the rows, hallucination).
`eval/results/qa_error_analysis.md` covers the pipeline stages. Misreads and hallucinations come from
`llm_answers.csv` (`extra_numbers`, `extra_names`).

Pipeline stages (`python -m eval.eval_qa`, 40 items through the real pipeline against the live graph): **40/40
correct** for intent, entities, template and status. The only failure in the first run was an intent error: the
follow-up "How many points did he score in 2012?" was moved to constructor_performance by the embedding model.
It was fixed by keeping the previous intent when the message uses a pronoun and the rules agree with that intent.
A later test found the same failure when "How many points did he score?" came after a race or team question
(after a Williams question it answered with Williams' points), because the previous intent was then not a driver
intent. It was fixed by trusting the rules' driver intent whenever the message has he, him, his, she or her
(system test cases D21 and D22).

Language-model errors (from `llm_answers.csv`):
* **Misread the rows**: "How many cars retired from the 2016 Monaco GP?" → "Two cars". The row says
  Did_Not_Finish = 7, but gpt-oss-120b (v2) took the status label "Retired x2" because it matched the
  question's wording.
* **Hallucination from the few-shot examples**: allam-2-7b with few-shot answered a Norris question with
  "…while Charles Leclerc secured 2 podiums" and added "Mercedes" to a Monaco answer. These facts come from
  the worked examples, not the context. 28 of its 35 v1 few-shot answers were unfaithful.
* **Hallucination on empty context**: allam-2-7b gave Fangio "3 pole positions" (v1 few-shot) and "1 pole
  position" (v2 zero-shot) in 1955, where the graph has no qualifying rows.
* **Omission**: v2 answers to "Who won…?" sometimes drop the team (correctness 0.5). The fact is right but
  shorter than the gold.

Known examples found during development:
* Entity: "driver" in "Which driver gained the most places…" matched the 1950s driver Paddy Driver.
* Entity: "Hamilton" matched Lewis and Duncan Hamilton, which forced a clarifying question on every Hamilton
  question.
* Model (prediction): Norris at the 2024 Miami GP is predicted "no podium" (30.7%) but he won. The model
  relies mostly on grid, qualifying and recent podium rate.

## 7. Before-and-after notes

* **Zero-shot vs few-shot**: Few-shot gave at most a tiny correctness gain for two models with prompt v2 (+0.016 and +0.005), but cost about 1.8× the input tokens and 2.2-4.4× the latency, lowered gpt-oss-120b's faithfulness (1.000 → 0.943), and made the 7B model copy facts from the examples.
  * Correctness was equal or lower with few-shot (prompt v1: gpt-oss-120b 1.000 → 0.984, gpt-oss-20b
    0.919 → 0.855, allam 0.871 → 0.425).
  * For the 7B model it was harmful: facts from the examples leaked into its answers (faithfulness
    0.857 → 0.200).
  * Decision: zero-shot by default. Few-shot stays a toggle in the app.
* **Prompt v1 → v2**: v2 adds "answer first", "no arithmetic of your own", "only the asked metric's columns"
  and "keep row order".
  * In the first run (v1, zero-shot), faithfulness was the weakest metric for the deployed model
    (gpt-oss-120b: correctness 1.000, faithfulness 0.943).
  * v2 raised it to 1.000 (gpt-oss-120b) and lifted allam few-shot from 0.200 to 0.429.
  * The cost was correctness 1.000 → 0.919 for gpt-oss-120b, mostly shorter answers that drop the team
    name, plus the one misread above.
  * We keep v2 as the default: an omitted detail is a smaller failure for a grounded assistant than an
    unsupported number. The trade-off is stated rather than hidden.
* **Intent classifier**: first run hybrid 0.871, after paraphrase patterns + bank-tuned thresholds 0.986 (see §3).

### Answer check (post-generation)

An optional deterministic check (`f1rag/answer_check.py`, sidebar toggle "Answer check", off by default) runs
after the model answers. It lists numbers and driver/constructor/circuit names in the answer that are not in
the retrieved rows, the entities, the question or the scope text. If it finds any, the model is asked once
more with the line "These values are not in the results, remove them: …". If the retry still fails, the answer
is replaced by the direct reading of the rows. Retry latency and tokens are counted in the totals.

Same models, same gold rows (35 cases); check-off reuses the saved answers and only retries call the API
(`python -m eval.eval_llm --check-eval`, 48 calls; results in `eval/results/llm_summary_check.md`).

| Model | Config | Correctness | Faithfulness | Refusal | Retry rate | Fallback rate | Mean latency incl. retry (s) | Mean tokens in / out |
|---|---|---|---|---|---|---|---|---|
| gpt-oss-120b | v1 zero, off | 1.000 | 0.943 | 1.00 | 0 | 0 | 1.36 | 461 / 87 |
| gpt-oss-120b | v1 zero, on | 0.984 | 1.000 | 1.00 | 0.086 | 0.057 | 1.49 | 504 / 95 |
| gpt-oss-120b | v2 zero, off | 0.919 | 1.000 | 1.00 | 0 | 0 | 1.93 | 560 / 88 |
| gpt-oss-120b | v2 zero, on | 0.919 | 1.000 | 1.00 | 0.057 | 0.057 | 1.95 | 591 / 92 |
| qwen3.8-27b | v1 zero, off | 0.984 | 0.971 | 1.00 | 0 | 0 | 1.01 | 444 / 46 |
| qwen3.8-27b | v1 zero, on | 0.984 | 0.971 | 1.00 | 0 | 0 | 1.01 | 444 / 46 |
| qwen3.8-27b | v2 zero, off | 0.935 | 0.971 | 1.00 | 0 | 0 | 1.90 | 548 / 38 |
| qwen3.8-27b | v2 zero, on | 0.935 | 0.971 | 1.00 | 0 | 0 | 1.90 | 548 / 38 |
| gpt-oss-20b | v1 zero, off | 0.919 | 1.000 | 1.00 | 0 | 0 | 1.35 | 461 / 89 |
| gpt-oss-20b | v1 zero, on | 0.952 | 1.000 | 1.00 | 0.057 | 0.029 | 1.38 | 487 / 92 |
| gpt-oss-20b | v2 zero, off | 0.887 | 1.000 | 1.00 | 0 | 0 | 1.98 | 560 / 78 |
| gpt-oss-20b | v2 zero, on | 0.919 | 1.000 | 1.00 | 0.057 | 0.057 | 2.00 | 591 / 81 |
| allam-2-7b | v1 zero, off | 0.871 | 0.857 | 1.00 | 0 | 0 | 3.04 | 486 / 92 |
| allam-2-7b | v1 zero, on | 0.919 | 0.886 | 1.00 | 0.143 | 0.143 | 3.08 | 558 / 107 |
| allam-2-7b | v2 zero, off | 0.860 | 0.857 | 0.75 | 0 | 0 | 3.93 | 597 / 76 |
| allam-2-7b | v2 zero, on | 0.925 | 0.886 | 0.75 | 0.143 | 0.143 | 3.98 | 691 / 89 |
| allam-2-7b | v1 few, off | 0.425 | 0.200 | 0.75 | 0 | 0 | 7.70 | 951 / 98 |
| allam-2-7b | v1 few, on | 0.935 | 0.829 | 0.75 | 0.829 | 0.714 | 14.90 | 1761 / 185 |

Because the checker and the faithfulness metric look for similar things, faithfulness with the check on is
expected to be high by construction, so we also report retry rate, fallback rate, correctness and extra
latency as the real cost/benefit.

What the table shows:
* **Large models: small effect.** gpt-oss-120b v1 reached faithfulness 1.000 (from 0.943) at a cost of one
  correctness point and +0.13 s per answer on average; with v2 it was already 1.000, so the check only added
  latency. Prompt v2 and the check fix the same problem; with v2 the check is a safety net.
* **Small model: large effect.** allam-2-7b few-shot went from faithfulness 0.200→0.829 and correctness
  0.425→0.935, but 83% of answers needed a retry, 71% were replaced by the direct reading, and latency
  doubled (7.7 s to 14.9 s). The check does not make allam few-shot usable: it mostly hides its answers.
* **Correctness can rise with the check** (gpt-oss-20b 0.887 to 0.919) partly because the fallback text
  repeats every column of the rows, so it contains the gold facts by construction.
* **The checker and the metric disagree on a few answers.** qwen's one unfaithful answer (0.971) was never
  flagged by the checker (retry rate 0), and gpt-oss-120b v2 had 2 answers flagged and replaced although the
  metric already scored them faithful. The checker misses wrong values that do appear in the rows (a
  misassigned or sign-flipped number) and number words up to "three", and can flag correct wording the
  metric accepts.
* **Refusal is unchanged** by the check (allam v2 stays at 0.75): the check only removes values, it cannot
  turn an answer into a refusal.
* **Decision:** the check stays optional (off by default). For the default models it adds latency without
  changing faithfulness; it is useful as a safeguard if a weaker model is selected.

## 8. Improvements made

| Issue found | Fix |
|---|---|
| Common-word surnames (Driver, Hill, May, Force…) matched as drivers | such names match only when capitalised mid-sentence; added a common-word list |
| A famous driver's namesake made every question ambiguous ("Hamilton") | candidates narrowed by the years in the question, then a dominance rule (a namesake with < 10% of the leader's starts is dropped). Michael/Ralf/Mick Schumacher still get a clarifying question. |
| "2021 Brazilian Grand Prix" not found (renamed São Paulo GP) | if the GP name has no race that year, fall back to the circuit(s) that event used |
| Follow-ups reused optional slots from older, unrelated turns | optional slots are reused only from the immediately previous turn |
| Embedding classifier confused by names | names masked as DRIVER / TEAM / CIRCUIT / GP / YEAR before embedding |
| Head-to-head totals left to the LLM (arithmetic errors) | deterministic "ALL (sum of rows)" row added to the retrieved rows |
| App froze ~15 s when Neo4j was down | short driver timeouts; bolt:// for a local single instance |
| Neo4j login failed on Windows: the system variable `USERNAME` (the login name) overrode the user in config.txt | Neo4j settings read from config.txt first; overrides only via `NEO4J_*` variables |
| Groq retired the Llama models (`model_not_found`) | switched to the chat models Groq still serves; app defaults to the two best by our evaluation |
| Follow-up "How many points did he score…?" sent to the team intent, first after a driver question, later also after a race or team question | keep the previous intent when a pronoun refers back and the rules agree; and trust the rules' driver intent whenever the message has he, him, his, she or her |
| Correctness metric demanded every column, penalising focused answers | gold facts = the asked metric's column(s); first row only for "most / fastest" questions |
| Prediction pre-fill started from training medians with every "no data" flag at 0 (a debutant got median form; a season opener kept last year's standing) | same order as M1: collect values (user; lookup row for 1950-2024, never recomputed; for 2025+ computed from earlier races with the M1 definitions; what cannot be fetched (grid, qualifying, standing) is asked from the user and defaulted if left blank; a what-if is defaulted without asking), then the M1 fill rules set each default with its flag, only the Q1 gap is left to the pipeline's GapImputer, then `predict_proba`. Rules hold on all 24,588 M1 rows; the history estimates match the lookup on 1,500 real rows; contradictory edits in the form are refused |
| The cache showed slots from different questions (the 2020 British GP next to circuit Monaco; an old second driver) | gp, circuit and race are replaced together; driver_b is dropped after a non-comparison question |
| A short new question was taken as a follow-up ("Tell me about Spa" answered "who won the 2020 Belgian GP") | a short message is a follow-up only if the rules are not confident about a different intent |
| A new question typed during a clarification reused an old race from the cache | a cached race is reused only for the same Grand Prix; a clearly new question drops the open clarification |
| "Compare him with Räikkönen" asked for a second driver | "him" takes the cached driver; ambiguous after a head-to-head, so the system asks which one |
| The answer check and the faithfulness metric accepted v × 100 for every value between 0 and 1, so a count of 1 let a leaked "100 points" pass (allam's Williams answer showed "Check: passed") | the percentage form is allowed only for rate columns (reliability, rates, shares); 5 new tests; saved answers and explanations rescored without new calls (3 of 560 answers and 2 of 24 explanations changed, all allam) |

| Explanations misread values (0.8 podium rate read as "8 podiums", a −6.2 team-mate gap read as "behind", season-opener defaults read as real standings) | each feature value carries its meaning in the explanation context (`value_note()`); gpt-oss-120b faithfulness 0.667 → 1.000 on the 6 cases (§9 item 1) |
| A message with two questions answered only one part | the message is split into its questions, each answered as its own turn with shared entities; a part waiting on a clarification is answered after it (§9 item 2) |
| Fastest-lap questions were refused as out of scope, although every Result node stores the fastest lap | three templates (`race_result.fastest_lap`, `race_result.driver_fastest_lap`, `driver_stats.fastest_laps`, data from 2004); 4 QA items added (40/40) |
| "Did Leclerc finish the 2019 Monaco GP?" returned the race winner: a race question naming a driver but no metric word defaulted to "winner"; "How did Alonso do at the 2023 Monaco GP?" got a rephrase request (found by `eval/test_system.py`) | a race question that names a driver now defaults to that driver's result (also after a "which Schumacher?" clarification); a rule and an example phrasing added for "how did X do at the … GP". System test: 100/100 chat cases and 29/29 prediction checks, every graph answer equal to a pandas oracle on the CSVs |
| The most-podiums / most-wins leaderboards drew no subgraph (the drawing code expected a Points column) | the Result node is labelled with the column the leaderboard ranks by |

## 9. Remaining limitations

Each limitation found during the work, how the system handles it now, and what is still not possible. Items 1
and 2 were fixed in code; items 3-8 come from the data or from the brief's rules (no new labels, no
retraining), so they cannot be removed, only handled openly.

**1. Explanations misread some feature values: fixed.**
* *Problem (§4, first run):* gpt-oss-120b turned the 0–1 podium rate 0.8 into "8 podiums in the last 5 races",
  read a team-mate gap of −6.2 as "6.2 places behind" (negative means ahead), and explained season-opener
  defaults literally ("being 20th in the championship…").
* *Fix:* every feature in the explanation context now carries its meaning in brackets (`value_note()` in
  `f1rag/answer.py`). A rate reads "80% of the driver's last 5 starts were podiums (a share, not a count)"; the
  gap reads "finished on average 6.2 places AHEAD of the team-mate"; a no-data default reads "default: no
  championship standing yet this season, not a real position"; flags read yes/no. One task rule tells the model
  to follow these notes.
* *Result (same 6 cases, same 4 models; before: `explanations_summary_v1_baseline.md`, after:
  `explanations_summary.md`):* gpt-oss-120b faithfulness 0.667 → **1.000**, and both misreads are gone (it now
  writes "80% of his last five starts", "6.2 places ahead", "placeholder championship position (20th)").
  gpt-oss-20b and qwen stay at 1.000; top-3 fidelity stays 0.889 for the three larger models. allam-2-7b is
  still unreliable (faithfulness 0.333 → 0.167; it ignores the notes and invents statistics).
* *Still open:* the causal-keyword flag rose for the gpt-oss models (0.333), but reading the flagged sentences
  shows false positives: "**because** he started from 8th" describes the model's weighting, and "not what
  actually **caused** the result" is a disclaimer. Only allam's "which is why…" is truly causal. The keyword
  flag needs negation handling; until then the raters' causal flag decides (3 of 144 answers, §5).

**2. One question per message: fixed.**
* *Problem:* "Who won and who took pole at the 2019 German GP?" answered only one part.
* *Fix:* `split_question()` in `f1rag/pipeline.py` splits a message at "and who / what / which / how…" or at a
  second question mark, but only if the rule classifier recognises each part on its own as a different
  question type (or the same type asked about two different things, e.g. the winner and the fastest lap). Each
  part is answered as its own turn in the thread (the second is shown as "↳ part 2 of your message"). Entities
  named once ("at the 2019 German GP", "where did **he** qualify") are shared by both parts. If the first part
  needs a clarification ("Who won and who took pole?" → "Which race?"), the second part waits and is answered
  after the reply; if the user moves on to a new question, it is dropped.
* *Checked:* none of the 293 existing questions (intent test sets, QA test set, intent examples, embedding
  bank) is split, single questions that merely contain "and" ("wins and podiums", "between 2020 and 2021") are
  not split, and the QA test set stays at 40/40.
* *Still open:* at most two parts; a part the rules do not recognise (or an out-of-scope part) keeps the
  message whole, so only its main question is answered.

**3. Races after 2024 have no same-season standings.**
* *Why:* M1's standings features are same-season only and the data ends in 2024; last season's final table
  means something else, so it is never used.
* *Handled:* the app asks for the championship position and points share, together with the grid and
  qualifying position. Left blank, they get the M1 defaults ("no standing yet": position = number of starters,
  share 0); the grid gets the driver's median of the last 5 grid slots (M1 has no grid default; this is our
  assumption). Defaulted fields are shown in gray; the explanation context lists every value the user did not
  give, and a defaulted standing is marked "default … not a real position" (item 1).
  A what-if for such a race asks nothing and fills every unknown with its default. The team mechanical-DNF rate
  and team-mate gap are the latest values in the data (M1's mechanical-status mapping is not in this repo).

**4. Deliberate difference from M1's `predict_podium()`.**
* When the qualifying position is copied from the grid, M1 sets `has_quali = 0`; we keep `has_quali = 1` for
  seasons from 1994. Every modern training row has qualifying data, so `has_quali = 0` for a 2025 race would
  make it look like a pre-1994 row to the model. Users can still set it to "no" in the form.

**5. Points are Grand Prix points only.**
* *Why:* sprint results are not in the M2 schema, and the brief forbids extending the graph. Older seasons'
  dropped-score rules are not applied either, so the "points leader" is not always the champion.
* *Handled:* every points template carries a scope note ("Grand Prix points only, sprints excluded; not the
  official championship order"), which goes into the prompt, so answers state what the figure covers.

**6. Data that starts late or means something specific.**
* Qualifying data starts in 1994, pit stops in 2011, fastest laps in 2004; pit-stop durations are pit-lane
  times, not stationary times.
* *Handled:* each template's scope note states its coverage; a question before the coverage gets "The
  knowledge graph has no data for that question" with the scope note, and the language model is not called.
  Pole positions before 1994 fall back to the driver who started from grid slot 1, and say so.

**7. Team rebrands count as team changes.**
* "Which drivers changed teams between 2020 and 2021?" lists Ocon (Renault → Alpine) and Stroll (Racing
  Point → Aston Martin), whose teams were renamed. The data gives a renamed team a new constructor id, and we
  kept Milestone 2's query 5 definition so both milestones agree (its expected answer lists the same six).

**8. Unusual wording.**
* The rule classifier is tuned on our phrasing; unusual wording falls to the embedding model (held-out
  accuracy 0.75 for the deployed hybrid). We did not tune on the held-out set, which would hide the problem.
* *Handled:* as the brief asks, an unsure classification gets a rephrase request instead of a guess, and
  out-of-scope is never decided by embedding similarity alone.
