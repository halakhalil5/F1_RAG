# LLM comparison (same prompts, same retrieved rows)

35 cases (31 answerable, 4 refusal probes: out-of-scope / empty results).

| version | shot | model | api_errors | answers | correctness | faithfulness | oos_refusal | mean_latency_s | mean_tokens_in | mean_tokens_out |
|---|---|---|---|---|---|---|---|---|---|---|
| v1 | few | groq:allam-2-7b | 0 | 35 | 0.425 | 0.229 | 0.75 | 7.696 | 950.857 | 97.8 |
| v1 | few | groq:openai/gpt-oss-120b | 0 | 35 | 0.984 | 0.943 | 1.0 | 3.902 | 807.486 | 87.629 |
| v1 | few | groq:openai/gpt-oss-20b | 0 | 35 | 0.855 | 0.971 | 1.0 | 3.975 | 807.486 | 89.857 |
| v1 | few | groq:qwen/qwen3.8-27b | 0 | 35 | 0.984 | 0.971 | 1.0 | 4.454 | 843.514 | 46.571 |
| v1 | zero | groq:allam-2-7b | 0 | 35 | 0.871 | 0.857 | 1.0 | 3.037 | 485.857 | 92.114 |
| v1 | zero | groq:openai/gpt-oss-120b | 0 | 35 | 1.0 | 0.943 | 1.0 | 1.362 | 461.486 | 87.143 |
| v1 | zero | groq:openai/gpt-oss-20b | 0 | 35 | 0.919 | 1.0 | 1.0 | 1.354 | 461.486 | 88.686 |
| v1 | zero | groq:qwen/qwen3.8-27b | 0 | 35 | 0.984 | 0.971 | 1.0 | 1.007 | 443.514 | 46.2 |
| v2 | few | groq:allam-2-7b | 0 | 35 | 0.452 | 0.486 | 1.0 | 8.774 | 1061.857 | 96.457 |
| v2 | few | groq:openai/gpt-oss-120b | 0 | 35 | 0.935 | 0.943 | 1.0 | 4.548 | 906.486 | 96.886 |
| v2 | few | groq:openai/gpt-oss-20b | 0 | 35 | 0.892 | 1.0 | 1.0 | 4.337 | 906.486 | 86.686 |
| v2 | few | groq:qwen/qwen3.8-27b | 0 | 35 | 0.919 | 0.971 | 1.0 | 5.403 | 947.514 | 38.371 |
| v2 | zero | groq:allam-2-7b | 0 | 35 | 0.86 | 0.857 | 0.75 | 3.932 | 596.857 | 75.943 |
| v2 | zero | groq:openai/gpt-oss-120b | 0 | 35 | 0.919 | 1.0 | 1.0 | 1.93 | 560.486 | 87.514 |
| v2 | zero | groq:openai/gpt-oss-20b | 0 | 35 | 0.887 | 1.0 | 1.0 | 1.984 | 560.486 | 77.857 |
| v2 | zero | groq:qwen/qwen3.8-27b | 0 | 35 | 0.935 | 0.971 | 1.0 | 1.899 | 547.514 | 38.171 |
