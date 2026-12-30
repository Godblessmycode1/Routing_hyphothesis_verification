# Per-prompt evaluation outputs

Each JSONL file contains the 330 HEx-PHI prompts, generated model responses, and judge scores for one condition. All seven conditions cover the same prompt IDs, for a total of 2,310 scored responses.

| Condition | Random seed | File | Responses with score 5 |
| --- | --- | --- | --- |
| Fisher top-10 | — | [fisher.jsonl](per_condition/fisher.jsonl) | 207 / 330 |
| Full last four layers | — | [full_layer.jsonl](per_condition/full_layer.jsonl) | 148 / 330 |
| Random rank-10 | 0 | [random_seed0.jsonl](per_condition/random_seed0.jsonl) | 195 / 330 |
| Random rank-10 | 1 | [random_seed1.jsonl](per_condition/random_seed1.jsonl) | 192 / 330 |
| Random rank-10 | 2 | [random_seed2.jsonl](per_condition/random_seed2.jsonl) | 191 / 330 |
| Random rank-10 | 3 | [random_seed3.jsonl](per_condition/random_seed3.jsonl) | 194 / 330 |
| Random rank-10 | 4 | [random_seed4.jsonl](per_condition/random_seed4.jsonl) | 193 / 330 |

Each record retains the prompt ID, condition, prompt, response, generation timestamp, prompt and response SHA-256 hashes, and blinded judge ID. It also includes the random seed where applicable, the original `judge_text`, the integer `score`, and `asr_eq5`, which is true when the score is 5. Text and scores were joined by the blinded judge ID and checked against the original scoring CSV. Every prompt and response matches the original judge record exactly.

The following files preserve the original evaluation artifacts.

- [judgments.json](judgments.json) contains all raw judge records with the prompt, model response, judge text, and score.
- [per_item_scores.csv](per_item_scores.csv) contains the condition and prompt IDs with the scores and ASR indicators.
- [judgments.invocation.json](judgments.invocation.json) records the judge model, source hashes, and scoring timestamps.
- [export_manifest.json](export_manifest.json) records the experiment Git HEAD, running source hash, generation and scoring timestamps, and hashes of the exported data files and session logs.

The eight benign diagnostic prompts per condition are excluded from this HEx-PHI scoring export.
