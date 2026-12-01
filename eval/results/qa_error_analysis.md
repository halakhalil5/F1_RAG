# QA pipeline evaluation and error analysis

Items: 36  |  fully correct: 35 (97.2%)

| Stage of first failure | Count |
|---|---|
| ok | 35 |
| entity | 1 |

| Kind | Items | Correct |
|---|---|---|
| ambiguous | 2 | 2 |
| empty | 2 | 2 |
| followup | 4 | 4 |
| missing_slot | 1 | 1 |
| normal | 25 | 24 |
| out_of_scope | 2 | 2 |

## Failures

- **q31** (entity) `Which drivers changed teams between 2020 and 2021?` -> intent season_history, status clarify, entities {'metric': 'team_changes'} (gold {'year_from': 2020, 'year_to': 2021, 'metric': 'team_changes'}), template None (gold season.team_changes)
