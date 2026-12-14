# Results: art-transformers-v1

Test = official ART dev set (1,532 examples). Every hyperparameter and prompt choice was made on validation accuracy only; test was evaluated once per run at the end. Generated from the local W&B run folders of the final project (30 runs). Standard deviations are over 3 seeds (sample std).

## Main results

| Model | Val acc | Test acc |
|---|---|---|
| 1. Random-init RoBERTa-base architecture (3 seeds) | 51.4 +- 0.7% | 50.4 +- 1.1% |
| 2. Pretrained roberta-base (3 seeds) | 89.6 +- 0.2% | 66.8 +- 1.1% |
| 3. Qwen3-8B chain-of-thought (1 run) | 85.7% | 74.0% |

Best configurations (selected on validation): pretrained lr 1.4037e-5, batch 16, weight decay 0.1, warmup 0.1, 5 epochs; random lr 2.587e-4, batch 64, weight decay 0.1, warmup 0.1, dropout 0.1.

## Per-seed runs

| Model | Seed run | Val | Test |
|---|---|---|---|
| pretrained | 1 | 89.8% | 65.5% |
| pretrained | 2 | 89.7% | 67.1% |
| pretrained | 3 | 89.4% | 67.7% |
| random | 1 | 50.8% | 51.0% |
| random | 2 | 51.1% | 51.0% |
| random | 3 | 52.2% | 49.2% |

## Main runs and hypothesis-only baselines (seed 42, default settings)

| Run | Val | Test |
|---|---|---|
| pretrained | 90.0% | 67.8% |
| random (lr 1e-4, 10 epochs) | 52.9% | 48.2% |
| pretrained, hypothesis-only | 79.3% | 58.6% |
| random, hypothesis-only | 50.8% | 51.0% |

## Sweeps (Bayesian, objective val/acc)

| Sweep | Runs | Val range | Test range |
|---|---|---|---|
| pretrained | 10 | 88.8% to 90.6% | 65.1% to 68.7% |
| random | 6 | 50.8% to 54.1% | 50.1% to 51.1% |

The sweep definitions are in `sweeps/`. The pretrained sweep barely changes the result (all runs within about 2 points on validation); the random model stays at chance for every configuration.

## LLM (qwen3:8b via Ollama, temperature 0)

| Variant | Split | Accuracy | Notes |
|---|---|---|---|
| zero-shot | val (1,000) | 81.3% | 0 unparsed |
| few-shot (6 examples) | val (1,000) | 71.7% | 0 unparsed |
| chain-of-thought | val (1,000) | 85.7% | 0 unparsed |
| zero-shot | test (1,532) | 69.5% | 0 unparsed, run after the prompt was chosen, comparison only |
| few-shot (6 examples) | test (1,532) | 59.9% | 0 unparsed, run after the prompt was chosen, comparison only |
| chain-of-thought | test (1,532) | 74.0% | run first, chosen on validation |

In W&B the three validation runs carry their accuracy under the key `best_val_acc` (copied from `val/acc` after the runs, by `scripts/add_best_val_acc_to_llm_runs.py`), so they appear in the `best_val_acc` bar chart. The LLM has one evaluation, no epochs, so this is not a best-of-epochs value like for the Transformers.

Share of answers that were `1`: zero-shot 36.1%, few-shot 24.7%, chain-of-thought 44.7% on validation; on test zero-shot 33.9%, few-shot 14.0%, chain-of-thought 47.5%. The gold label is 1 in 50.8% of validation and 51.0% of test pairs, so few-shot (answer 1 in only 14% of cases) is strongly biased toward answer 2, which is part of why it scores low. Validation to test drop: zero-shot 81.3 to 69.5, few-shot 71.7 to 59.9, chain-of-thought 85.7 to 74.0, about 12 points each.

## Data statistics

Distinct tokens that appear in only one of the two hypotheses of a pair (course tokenizer): train mean 4.9 (median 4, p5 2, p95 13), val 4.7 (median 4, p95 12), test 12.6 (median 13, p5 4, p95 21); full `allenai/art` train 4.9 (median 4) and dev 12.6. Hypotheses have 8.4 to 8.6 words on average in all splits.
