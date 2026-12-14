# Abductive Commonsense Reasoning on ART with Transformers

Project 2 of the HSLU NLP module. Given two observations O1 and O2, pick the more
plausible of two hypotheses h1 and h2 that explains what happened in between
([ART / alpha-NLI](https://huggingface.co/datasets/allenai/art)). The data is the course version,
[`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26)
(train 16,801 / val 1,000 / test 1,532; the test set is the official ART dev set). Chance is 50%.

Experiment tracking: W&B project `art-transformers-v1` (team `nicolas-salathe-hochschule-luzern`),
saved view `final-results-transformers`: https://forge.coreweave.com/wandb/nicolas-salathe-hochschule-luzern/art-transformers-v1/workspace?nw=eu4efyviha5
Expectations written before the experiments: [`EXPECTATIONS.md`](EXPECTATIONS.md).
All numbers and settings: [`RESULTS_art-transformers-v1.md`](RESULTS_art-transformers-v1.md).

## Models

1. **Randomly initialized Transformer** (`--init random`): the RoBERTa-base architecture
   (12 layers, 768 hidden, 12 heads, 124.6M parameters) built from its config with random weights.
   The RoBERTa tokenizer is used, since a tokenizer is not a trained model component.
2. **Pretrained Transformer** (`--init pretrained`): `roberta-base` with its pretrained weights, finetuned on ART.
   It has the same hyperparameters (layers, hidden size, heads) as model 1, so the two differ only in initialization.
   RoBERTa-base was not trained on ART (plain checkpoint, no NLI/ANLI finetuning).
3. **LLM, 8B+** (`art2/llm_eval.py`): `qwen3:8b` served by Ollama (8.2B parameters, Q4_K_M quantization), not trained,
   prompt engineering only, temperature 0. Three prompt variants: zero-shot, few-shot (6 balanced training examples)
   and chain-of-thought (short reasoning, then `Answer: 1|2`).

### Input and output

Models 1 and 2 use `AutoModelForMultipleChoice`: each hypothesis is encoded as one sentence pair,
first segment `O1`, second segment `h </s> O2` (max 128 tokens), the model gives one score per hypothesis and the two scores go
through a 2-way softmax with cross-entropy loss. `--hypothesis-only` drops O1 and O2 as a baseline for annotation artifacts.
The LLM gets O1, O2 and both hypotheses in the prompt and must answer `1` or `2`; unparsable answers count as wrong.

### Training

AdamW with linear warmup and decay, bf16 autocast, early stopping on validation accuracy, best weights kept in memory.
The test set is evaluated once at the end of each run. Hyperparameters and prompt variants were chosen on validation
accuracy only. The best configuration of each sweep was rerun with 3 seeds.

## Results (test = official ART dev set, 1,532 examples)

| Model | Val acc | Test acc |
|---|---|---|
| 1. Random-init Transformer (3 seeds) | 51.4 +- 0.7% | 50.4 +- 1.1% |
| 2. Pretrained RoBERTa-base (3 seeds) | 89.6 +- 0.2% | 66.8 +- 1.1% |
| 3. Qwen3-8B, chain-of-thought (1 deterministic run) | 85.7% | 74.0% |

Qwen3-8B, all three prompt variants (val / test): zero-shot 81.3% / 69.5%, few-shot 71.7% / 59.9%,
chain-of-thought 85.7% / 74.0%. Chain-of-thought was chosen on validation and run on test first; zero-shot and
few-shot were run on test afterwards for comparison only, and nothing was selected from those numbers. Hypothesis-only baselines (seed 42): pretrained 79.3% val / 58.6% test, random 50.8% / 51.0%.

Main observations:
- The random Transformer does not learn on 17k examples (chance on val and test).
- The pretrained model reaches ~90% on validation but only ~67% on test, a gap of about 23 points. The LLM has a gap of about 12 points.
- Hypothesis pairs differ by about 5 tokens in train and val (median 4) and by about 13 in test (median 13),
  also in the full 169k training set (4.9). Val resembles train, test does not. This is consistent with the large val/test gaps;
  it was measured, but not tested as the cause.

## Running it

```
uv sync
copy .env.example .env        # then add WANDB_API_KEY and WANDB_ENTITY
uv run python scripts/run_all.py --project art-transformers-v1     # models 1 and 2, baselines, sweeps, seeds (resumable)
```

`run_all.py` does **not** include the LLM (model 3). That part needs [Ollama](https://ollama.com) and is run separately
(roughly 40 to 90 minutes per run on the RTX 3060, chain-of-thought being the slowest):

```
ollama pull qwen3:8b
# validation: used to choose the prompt variant
uv run python -m art2.llm_eval --variant zero-shot --split val --run-name llm-qwen3-8b-zero-shot-val
uv run python -m art2.llm_eval --variant few-shot  --split val --run-name llm-qwen3-8b-few-shot-val
uv run python -m art2.llm_eval --variant cot       --split val --run-name llm-qwen3-8b-cot-val
# test: chain-of-thought was run first (chosen on validation); zero-shot and few-shot afterwards, for comparison only
uv run python -m art2.llm_eval --variant cot       --split test --run-name llm-qwen3-8b-cot-test
uv run python -m art2.llm_eval --variant zero-shot --split test --run-name llm-qwen3-8b-zero-shot-test
uv run python -m art2.llm_eval --variant few-shot  --split test --run-name llm-qwen3-8b-few-shot-test
```

Single runs: `uv run python -m art2.train --init pretrained|random [--hypothesis-only] --no-wandb`.
Sweep definitions are in `sweeps/`. Everything was run on one RTX 3060 (12 GB).

## Limitations

- The LLM result is one deterministic run; it was quantized to 4 bit.
- Each prompt variant has one wording only; I compared three prompt styles, not many wordings of each.
- The hypothesis-only baselines have a single seed.
- No per-example predictions were stored, so there is no error-overlap analysis between the models.

## Tools and sources

- ART dataset: Bhagavatula et al., "Abductive Commonsense Reasoning", ICLR 2020; course version `amarfurt/art-nlp-hs26`.
- RoBERTa: Liu et al., 2019, via Hugging Face Transformers, PyTorch, Datasets; Qwen3-8B via Ollama.
- Experiment tracking with Weights & Biases.
- Code was written with the help of an AI coding assistant (Claude); all experiments were run on my own PC.
