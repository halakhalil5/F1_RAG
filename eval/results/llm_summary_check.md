# Answer check (post-generation): same models, same gold rows

35 cases (31 answerable, 4 refusal probes). Zero-shot unless stated.
check-off rows reuse the saved answers of llm_answers.csv; check-on applies the checker to the same first answers, so only retries called the API (48 calls in this run).
Faithfulness is eval/metrics.py (independent of the checker); with the check on it is expected to be high by construction, so read it together with retry_rate, fallback_rate, correctness and latency.

## groq:allam-2-7b

| config | answers | correctness | faithfulness | refusal | retry_rate | fallback_rate | mean_latency_s_incl_retry | mean_tokens_in | mean_tokens_out | api_errors |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 zero-shot check-off | 35 | 0.871 | 0.857 | 1.0 | 0.0 | 0.0 | 3.037 | 485.857 | 92.114 | 0 |
| v1 zero-shot check-on | 35 | 0.919 | 0.886 | 1.0 | 0.143 | 0.143 | 3.084 | 557.6 | 107.143 | 0 |
| v2 zero-shot check-off | 35 | 0.86 | 0.857 | 0.75 | 0.0 | 0.0 | 3.932 | 596.857 | 75.943 | 0 |
| v2 zero-shot check-on | 35 | 0.925 | 0.886 | 0.75 | 0.143 | 0.143 | 3.984 | 691.286 | 89.486 | 0 |
| v1 few-shot check-off | 35 | 0.425 | 0.2 | 0.75 | 0.0 | 0.0 | 7.696 | 950.857 | 97.8 | 0 |
| v1 few-shot check-on | 35 | 0.935 | 0.829 | 0.75 | 0.829 | 0.714 | 14.902 | 1760.657 | 185.229 | 0 |

## groq:openai/gpt-oss-120b

| config | answers | correctness | faithfulness | refusal | retry_rate | fallback_rate | mean_latency_s_incl_retry | mean_tokens_in | mean_tokens_out | api_errors |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 zero-shot check-off | 35 | 1.0 | 0.943 | 1.0 | 0.0 | 0.0 | 1.362 | 461.486 | 87.143 | 0 |
| v1 zero-shot check-on | 35 | 0.984 | 1.0 | 1.0 | 0.086 | 0.057 | 1.49 | 503.657 | 94.8 | 0 |
| v2 zero-shot check-off | 35 | 0.919 | 1.0 | 1.0 | 0.0 | 0.0 | 1.93 | 560.486 | 87.514 | 0 |
| v2 zero-shot check-on | 35 | 0.919 | 1.0 | 1.0 | 0.057 | 0.057 | 1.953 | 591.171 | 91.686 | 0 |

## groq:openai/gpt-oss-20b

| config | answers | correctness | faithfulness | refusal | retry_rate | fallback_rate | mean_latency_s_incl_retry | mean_tokens_in | mean_tokens_out | api_errors |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 zero-shot check-off | 35 | 0.919 | 1.0 | 1.0 | 0.0 | 0.0 | 1.354 | 461.486 | 88.686 | 0 |
| v1 zero-shot check-on | 35 | 0.952 | 1.0 | 1.0 | 0.057 | 0.029 | 1.383 | 486.514 | 91.943 | 0 |
| v2 zero-shot check-off | 35 | 0.887 | 1.0 | 1.0 | 0.0 | 0.0 | 1.984 | 560.486 | 77.857 | 0 |
| v2 zero-shot check-on | 35 | 0.919 | 1.0 | 1.0 | 0.057 | 0.057 | 2.001 | 591.171 | 80.914 | 0 |

## groq:qwen/qwen3.8-27b

| config | answers | correctness | faithfulness | refusal | retry_rate | fallback_rate | mean_latency_s_incl_retry | mean_tokens_in | mean_tokens_out | api_errors |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 zero-shot check-off | 35 | 0.984 | 0.971 | 1.0 | 0.0 | 0.0 | 1.007 | 443.514 | 46.2 | 0 |
| v1 zero-shot check-on | 35 | 0.984 | 0.971 | 1.0 | 0.0 | 0.0 | 1.007 | 443.514 | 46.2 | 0 |
| v2 zero-shot check-off | 35 | 0.935 | 0.971 | 1.0 | 0.0 | 0.0 | 1.899 | 547.514 | 38.171 | 0 |
| v2 zero-shot check-on | 35 | 0.935 | 0.971 | 1.0 | 0.0 | 0.0 | 1.899 | 547.514 | 38.171 | 0 |

