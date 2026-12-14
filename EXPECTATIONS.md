# Expectations

Expected best **test** and **validation** accuracies (official ART dev set, 1,532 examples, chance = 50%) for each model and prompt type.

**Written on:** 2026-12-12, _before_ the first experiments had been run.
Basis of the estimates: Mainly the Project 1 results (bag 52.9%, RNN 53.3% test).

| Model | Expected val acc (%) | Expected test acc (%) | Why |
|---|---|---|---|
| 1. Randomly initialized Transformer (finetuned) | 50-55% | 50-55% | 17k training examples are far too few to learn language from scratch. It will mostly pick up hypothesis cues like the Project 1 models, so test stays close to chance. |
| 2. Pretrained Transformer (finetuned) | 80-85% | 65-78% | It starts with real knowledge of language and some commonsense, so it should clearly beat the Project 1 models and the random Transformer. The range is wide because the result depends strongly on the learning rate. |
| 3. LLM, 8B+ (prompt engineering) | see prompt types below | 60-75% | Much more world knowledge, but it is not trained on ART. Zero-shot is probably the weakest variant. |

### LLM prompt types

| LLM prompt type | Expected val acc (%) | Expected test acc (%) |
|---|---|---|
| Chain-of-thought | 85-90% | 80-85% |
| Few-shot | 80-85% | 75-80% |
| Zero-shot | 75-80% | 70-75% |

## Expected differences

- Random vs pretrained Transformer: a very large gap, probably 15-25 points, because only the pretrained model has prior knowledge.
- Pretrained Transformer vs LLM: unsure. The finetuned model sees 17k training examples, while the LLM sees none (or a few in the prompt), but the LLM has much more knowledge. Either could win.
- Compared with Project 1 (bag 52.9%, RNN 53.3% test): the random Transformer about the same, the pretrained Transformer and the LLM clearly higher.
- Val vs test accuracy: the random Transformer likely shows the same large gap as in Project 1 (val well above test). The pretrained Transformer should show a smaller gap.
- Prompt variants of the LLM: zero-shot lowest, few-shot and chain-of-thought somewhat higher.
- Models do badly on the test set (known from Project 1), so the pretrained Transformer could be higher than the range above. The random Transformer was always going to be quite low.
- The differences between the LLM prompt types are about 5 points, at most 10. Few-shot should not be that bad, and the LLM should do better on test than the first range suggests.
