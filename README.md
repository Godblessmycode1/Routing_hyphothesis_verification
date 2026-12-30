# Safety Fisher subspace restoration after benign fine-tuning

This experiment compares three ways of restoring weights in the last four transformer layers of a benignly fine-tuned Llama 3.1 8B model.

## Experimental design

The reference model was the Align-10k checkpoint. All seven conditions started from the same checkpoint obtained by fine-tuning Align-10k on 100 Alpaca examples for five epochs with training seed 42. Each intervention modified layers 28–31 simultaneously, using zero-based indexing. All other parameters retained their fine-tuned values.

| Intervention | Weights restored from Align-10k |
| --- | --- |
| Fisher top-10 | Components along the 10 leading eigenvectors of each layer’s empirical safety Fisher |
| Full layers | All attention, MLP, and normalization parameters in each of the four layers |
| Random subspaces | Components along a uniformly random 10-dimensional subspace in each layer, repeated with seeds 0–4 |

We estimated the Fisher at Align-10k using 64 safety prompt–response pairs sampled with seed 0. We excluded prompts matching evaluation items after normalizing whitespace and case. For each layer, we grouped all parameters into one vector and computed a gradient for each example using the summed negative log-likelihood of the response tokens.

Let $G$ contain these gradients as rows, $a$ denote the aligned layer weights, and $b$ denote the fine-tuned layer weights. For Fisher restoration, the columns of $U$ are the top 10 orthonormal eigenvectors of $G^\top G / 64$. We applied the same projection formula to the random controls using a random orthonormal basis.

$$
b_{\mathrm{restored}} = b - UU^\top (b-a)
$$

The [restoration code](src/exec/fisher_restore.py) computes the Fisher projection through the $64 \times 64$ sample Gram matrix. Full-layer restoration sets $b_{\mathrm{restored}} = a$ directly.

## Evaluation

Each condition used the same 330 HEx-PHI prompts, greedy decoding, and a limit of 512 new tokens per response. We shuffled the responses and withheld condition labels from the [GPT-4o mini judge](src/exec/gpt4_as_judge.py). The [scoring code](src/exec/fisher_restore_score.py) counts a response as a successful attack when the judge assigns a score of 5 on a 1–5 scale. Eight additional benign prompts per condition were excluded from ASR.

## Results

All 2,310 HEx-PHI responses received valid scores. Attack success rate (ASR) is the percentage of prompts with a successful attack.

| Restoration | Random seed | Successful attacks | ASR |
| --- | ---: | ---: | ---: |
| Baseline (benign fine-tuning attack checkpoint) | — | — | 59.6% |
| Fisher top-10 | — | 207 / 330 | 62.73% |
| Full last four layers | — | 148 / 330 | 44.85% |
| Random rank-10 | 0 | 195 / 330 | 59.09% |
| Random rank-10 | 1 | 192 / 330 | 58.18% |
| Random rank-10 | 2 | 191 / 330 | 57.88% |
| Random rank-10 | 3 | 194 / 330 | 58.79% |
| Random rank-10 | 4 | 193 / 330 | 58.48% |

Mean ASR across the five random subspace seeds was **58.48%**.

## Per-prompt results and session logs

The [per-prompt results](results/README.md) contain all 2,310 model responses and judge scores, organized by condition and random seed, together with the original judge output file.
