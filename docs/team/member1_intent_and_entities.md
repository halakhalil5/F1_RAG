# Member 1: Intent classification and entity extraction

**Owns:** brief Section 1.a (both intent classifiers, the labelled intent set, accuracy and confusion
matrices) and the extraction part of Section 1.b (entities, missing and ambiguous names).

**Files:** `f1rag/classify.py`, `f1rag/intent_bank.py`, `f1rag/entities.py`, `f1rag/gazetteer.py`,
`eval/intent_testset.py`, `eval/eval_intents.py`, `eval/tune_embedding.py`, and the agreed list in `intents.py`.

## The whole pipeline in one paragraph (every member must be able to say this)

A message is classified into one of 10 intents. Out-of-scope messages are refused at once. For the other
intents, the entities (driver, team, circuit, race, season, year range) are extracted, and a missing or
ambiguous name produces a clarifying question. The intent and entities pick a parameterised Cypher
template, which runs on the Milestone 2 graph and returns named rows. Two language models turn the same
rows into a sentence, side by side. A `podium_prediction` message instead opens the prediction view: the
features are pre-filled, the saved M1 model scores them, SHAP explains the score, and an LLM puts that into
words.

---

## 1. Logic

### Intent classification: three classifiers on one label set

The label set is the 10 keys of `intents.py`:

* the 8 graph intents: `driver_stats`, `head_to_head`, `constructor_performance`, `race_result`,
  `circuit_facts`, `qualifying_grid`, `pit_stops`, `season_history`;
* `podium_prediction`;
* `out_of_scope`.

1. **Rule-based** (`RuleClassifier`). Every intent has weighted regex patterns, including paraphrase
   patterns such as "out-qualified", "beat his team-mate" and "came out on top". The weights are added up,
   and **entity cues** adjust the scores. For example, two drivers named adds +2.5 to head-to-head, and an
   explicit "Grand Prix" pushes toward race-level intents and away from season ones. The best intent wins
   if it scores at least 2.0.
2. **Neural: embedding similarity** (`EmbeddingClassifier`).
   * The 104 example phrasings in `intent_bank.py` are embedded once with
     `sentence-transformers/all-MiniLM-L6-v2`.
   * A message goes to the nearest intent by cosine similarity, with a **minimum score of 0.55** and a
     **margin of 0.04** over the second-best intent. Below either, the app asks the user to rephrase instead
     of guessing.
   * Before embedding, names are **masked** (`DRIVER`, `TEAM`, `CIRCUIT`, `GP`, `YEAR`), so the model
     compares the shape of the question, not which driver is named.
3. **Hybrid (deployed)** (`HybridClassifier`).
   * Trust the rules when they are confident: top score ≥ 3.0 and at least 1.0 ahead of the second intent.
   * Otherwise ask the embedding model.
   * If the embedding model abstains, fall back to the rules' answer.

**Why the hybrid:** the rules are precise on the phrasings they know, and the embeddings catch rewordings
the rules miss. Together they score highest (0.986) and ask for a rephrase least often.

### Follow-ups

A follow-up that does not name a new intent keeps the cached intent (`method="cached"`):
* a message starting with "and…", "what about…" or "how about…";
* a short message (4 words or fewer) that gives only a name, a year or a pronoun, such as "2021?" or
  "What about Norris?".

Pronoun rule: "How many points did **he** score in 2019?" keeps the previous intent when the rules agree
with it. The embedding model had moved this question to the team intent.

### Out-of-scope is never decided by similarity alone

Out-of-scope comes from **lexical evidence**:
* explicit patterns: non-F1 topics, opinions ("best driver of all time"), lap times, tyres, weather,
  salaries, sprints, standings tables, years 2025+ (unless it is a prediction request);
* or no Formula 1 cue and no recognised entity at all.

An embedding vote for out-of-scope is accepted only when this lexical check agrees, as the brief requires.

### Entity extraction

* **Gazetteer** (`gazetteer.py`): built once from the Milestone 1/2 CSVs. It holds every driver (full name,
  surname, code), every constructor plus hand-written aliases ("redbull", "red bull racing",
  "mercedes amg"), every circuit by name, short name and city ("Monza", "Sao Paulo", "Interlagos"), and every
  Grand Prix name per year.
* **Scanning** (`entities.scan`): matches the longest phrases first over normalised tokens (accents
  removed, so "Pérez" = "Perez").
* **Years** (`parse_years`):
  * "in 2019" gives a season;
  * "between 2014 and 2021" and "from 2005 to 2006" give a range;
  * "before 2020" gives 1950-2019;
  * "since 2015" gives 2015-2024.
* **Races**: Grand Prix name + year → `raceId` (`resolve_race`). If the GP name has no race that year
  (Brazilian → São Paulo GP in 2021), fall back to the circuit the event used.
* **Prediction values**: "starting P5" becomes `grid = 5` and "qualified 3rd" becomes
  `quali_position = 3`, as pre-filled features (`parse_prediction_features`). Other values are entered in
  the form. `is_what_if` marks hypothetical questions ("What if…", "Suppose…"), whose unknowns are filled
  with defaults instead of being asked.
* **Seasons after the data:** for a 2025 question, a name is narrowed to drivers who raced in 2024, so
  "Verstappen" means Max, not Jos.
* **Ambiguity**:
  * candidates are first narrowed by the years in the question;
  * a namesake with less than 10% of the leader's starts is then dropped, so "Hamilton" means Lewis, not
    Duncan;
  * real ambiguity remains: "Schumacher" (Michael / Ralf / Mick) gets a clarifying question that lists
    each with their years.
* **Missing required slot**: listed in `Entities.missing`, and the pipeline asks for it ("Which year's
  Monaco Grand Prix do you mean?").
* **Common words**: surnames that are also ordinary words ("Driver", "Hill", "May", "Force") match only
  when capitalised mid-sentence or given as a full name.

---

## 2. Implementation

| Piece | Where | What it does |
|---|---|---|
| `classify(message, last_intent, method)` | `classify.py` | entry point; method `rules`, `embedding` or `hybrid` (default from config) |
| `RuleClassifier.scores()` | `classify.py` | weighted regex patterns + entity cues → a score per intent |
| `EmbeddingClassifier` | `classify.py` | masked message → MiniLM vector → cosine against the bank, with min score / margin |
| `HybridClassifier` | `classify.py` | confident rules → else pronoun rule → else embeddings → else rules |
| `mask()` | `classify.py` | replaces names with DRIVER / TEAM / CIRCUIT / GP / YEAR |
| `BANK` | `intent_bank.py` | 104 example phrasings (10-12 per intent) used to build the classifiers |
| `extract(message, intent, cache, is_followup)` | `entities.py` | returns `Entities(values, names, missing, ambiguous, from_cache)` |
| `merge_into_cache()` | `entities.py` | the new cache after a turn (Member 4 calls it) |
| `detect_metric()` | `entities.py` | which question inside the intent ("podiums", "wins", "pole"...) picks the template |
| `Gazetteer` | `gazetteer.py` | name and alias tables, built from `data/*.csv` |
| `INTENT_TESTSET`, `FOLLOWUP_TESTSET` | `eval/intent_testset.py` | 70 labelled questions (7 per intent) + 6 follow-up sequences |
| `eval_intents.py` | `eval/` | accuracy + confusion matrix for each method → `eval/results/intent_*` |
| `tune_embedding.py` | `eval/` | picks MIN_SCORE / MARGIN by leave-one-out on the bank (not the test set) |

Output contract (`contracts.py`):
* `IntentResult(intent, score, method, needs_rephrase, is_followup)`;
* `Entities(values={"driver": 1, "season": 2019, "metric": "podiums"}, names={"driver": "Lewis Hamilton"}, …)`.

---

## 3. Requirements from the brief and how we met them

| Brief requirement | How we did it | Why |
|---|---|---|
| Rule-based classifier with keywords, patterns and paraphrase patterns | `RuleClassifier`: weighted regexes per intent, including paraphrases ("out-qualified", "came out on top", "gained places"), plus entity cues | Weights let several weak clues add up; entity cues settle cases where wording is shared (e.g. "points" for a driver vs a team) |
| Neural approach (embedding similarity) with a minimum score and a margin; ask to rephrase instead of guessing | `EmbeddingClassifier`, MiniLM, MIN_SCORE 0.55, MARGIN 0.04 → `needs_rephrase=True` | Thresholds chosen by leave-one-out on the bank, so they are not tuned on the test set |
| Choose an appropriate embedding model | `all-MiniLM-L6-v2` | Trained for sentence similarity, small (22M parameters, 384 dimensions), fast on a laptop CPU; masking keeps it on question shape |
| Compare both on the same label set | `eval_intents.py` runs rules, embeddings and hybrid on the same 70 questions | Same data → fair comparison |
| Follow-ups keep the cached intent | `looks_like_followup` + opener regex + pronoun rule → `method="cached"` | "And in 2020?" names no intent, so the previous intent is the only sensible reading |
| Not out of scope by similarity alone | out-of-scope needs lexical evidence (patterns, or no F1 cue and no entity) | A low similarity often means an unusual phrasing, not an off-topic question |
| ≥ 50 labelled questions, ≥ 4 per intent, including out-of-scope, phrased differently from the classifier examples | 70 questions, 7 per intent, + 6 follow-up sequences; checked: none equals a bank or `intents.py` phrasing | More than the minimum, so one error moves accuracy by 1.4 points, not 2 |
| Accuracy and confusion matrix for each approach; justify the deployed one | rules 0.929, embeddings 0.700, **hybrid 0.986** (follow-ups 1.0 / 0.833 / 1.0); PNG matrices in `eval/results/` | Hybrid deployed: highest accuracy, fewest rephrase requests |
| Entity types: drivers, constructors, circuits, races (GP + year), seasons or year ranges | `extract()` fills `driver`, `driver_b`, `constructor`, `circuit`, `race`, `season`, `year_from`, `year_to` | These are exactly the Cypher parameters (`ENTITY_SLOTS` in `intents.py`) |
| Full name or surname; constructor alias ("redbull", "mercedes amg"); circuit name or city | gazetteer aliases + city/short names; accent-free matching | Users type informally |
| Missing entity or several matching drivers → ask, don't guess | `Entities.missing` / `Entities.ambiguous` → clarifying question listing candidates with years | A wrong guess gives a confident wrong answer |

### Improvements we made (for the report's "before and after")

* **First run → after:** hybrid 0.871 → 0.986. This came from paraphrase patterns, bank-tuned thresholds and
  name masking.
* **Names inside questions:** "driver" in "Which driver gained…" matched Paddy Driver. Fixed with the
  common-word rule.
* **Namesakes:** every "Hamilton" question was ambiguous. Fixed with year narrowing and the 10% dominance
  rule.
* **The pronoun follow-up:** the embedding model sent "he" questions to the team intent. Fixed with the
  pronoun rule.

**Honest caveat:** the rule patterns were extended after seeing the first-run errors, so the "after" numbers
are optimistic. A small held-out set written by another member would confirm them.
