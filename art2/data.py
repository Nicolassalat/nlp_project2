"""Loading the course version of ART and batching it for (multiple-choice) Transformers."""

import random
from dataclasses import dataclass

import torch
from datasets import load_dataset

DATASET = "amarfurt/art-nlp-hs26"  # course version of ART (same as in Project 1)


def load_splits() -> dict[str, list[dict]]:
    """train 16,801 / val 1,000 / test 1,532 (test = official ART dev set).

    Hyperparameters and models are selected on val only; test is evaluated once per run at the end.
    """
    raw = load_dataset(DATASET)
    return {"train": list(raw["train"]), "val": list(raw["validation"]), "test": list(raw["test"])}


@dataclass
class Collator:
    """Turns a batch of examples into multiple-choice inputs of shape (batch, 2, seq_len).

    Each of the two hypotheses becomes one sequence "O1 <sep> h <sep> O2" (as a sentence pair,
    O1 and "h <sep> O2"), the same order as in Project 1. With hypothesis_only, only h is used.
    """

    tokenizer: object
    max_length: int = 128
    hypothesis_only: bool = False

    def __call__(self, batch):
        sep = self.tokenizer.sep_token
        first, second = [], []
        for ex in batch:
            for h in (ex["hypothesis_1"], ex["hypothesis_2"]):
                if self.hypothesis_only:
                    first.append(h)
                    second.append(None)
                else:
                    first.append(ex["observation_1"])
                    second.append(f"{h} {sep} {ex['observation_2']}")
        if self.hypothesis_only:
            enc = self.tokenizer(first, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
        else:
            enc = self.tokenizer(first, second, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
        out = {k: v.view(len(batch), 2, -1) for k, v in enc.items()}
        out["labels"] = torch.tensor([ex["label"] - 1 for ex in batch])  # raw labels are 1/2
        return out


def split_test_halves(test: list[dict], seed: int = 0):
    """Splits the test set into two halves A and B of about equal size (extra analysis only).

    Examples that share an O1 or an O2 are kept together (union-find), so the same observation never ends up
    in both halves. The split depends only on `seed`, not on the training seed.
    Returns (half_a, half_b, number_of_groups).
    """
    parent = list(range(len(test)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for i, ex in enumerate(test):
        for key in (("o1", ex["observation_1"].strip().lower()), ("o2", ex["observation_2"].strip().lower())):
            if key in owner:
                parent[find(i)] = find(owner[key])
            else:
                owner[key] = i
    groups = {}
    for i in range(len(test)):
        groups.setdefault(find(i), []).append(i)
    order = list(groups.values())
    random.Random(seed).shuffle(order)
    a, b = [], []
    for g in order:
        (a if len(a) <= len(b) else b).extend(g)
    return [test[i] for i in sorted(a)], [test[i] for i in sorted(b)], len(order)
