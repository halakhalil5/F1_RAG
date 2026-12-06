# Prediction explanation cases

| driver | race | probability | label | actual_finish |
|---|---|---|---|---|
| Max Verstappen | 2023 Bahrain Grand Prix | 0.6353 | podium | 1 |
| Oscar Piastri | 2024 Italian Grand Prix | 0.6068 | podium | 2 |
| Lando Norris | 2024 Miami Grand Prix | 0.3067 | no podium | 1 |
| Alexander Albon | 2023 British Grand Prix | 0.0529 | no podium | 8 |
| Logan Sargeant | 2024 Bahrain Grand Prix | 0.014 | no podium | 20 |
| Charles Leclerc | 2024 Monaco Grand Prix | 0.693 | podium | 1 |

| model | cases | fidelity_top3_recall | fidelity_precision | faithfulness | causal_rate | mean_latency_s | mean_tokens_in | mean_tokens_out |
|---|---|---|---|---|---|---|---|---|
| groq:allam-2-7b | 6 | 0.167 | 0.306 | 0.333 | 0.167 | 0.866 | 1213.333 | 389.167 |
| groq:openai/gpt-oss-120b | 6 | 0.889 | 0.808 | 0.667 | 0.0 | 1.133 | 1111.5 | 344.333 |
| groq:openai/gpt-oss-20b | 6 | 0.889 | 0.815 | 1.0 | 0.167 | 0.594 | 1111.5 | 260.0 |
| groq:qwen/qwen3.8-27b | 6 | 0.889 | 0.806 | 1.0 | 0.333 | 3.027 | 1110.167 | 305.167 |
