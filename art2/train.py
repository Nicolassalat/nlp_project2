"""Finetune one Transformer on ART (multiple choice: the two hypotheses are scored and compared).

Examples:
    uv run python -m art2.train --init pretrained --model-name roberta-base
    uv run python -m art2.train --init random --model-name roberta-base --epochs 20
    uv run python -m art2.train --init pretrained --hypothesis-only --no-wandb --max-train 500 --epochs 1

--init random builds the model from the *same config* as the pretrained one (same layers, hidden size, vocab)
but with random weights, so models 1 and 2 of the project differ only in the initialization.
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import wandb
from dotenv import load_dotenv
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForMultipleChoice, AutoTokenizer, get_linear_schedule_with_warmup

from art2.data import Collator, load_splits, split_test_halves

load_dotenv()  # WANDB_API_KEY from .env


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", choices=["random", "pretrained"], default="pretrained")
    p.add_argument("--model-name", default="roberta-base", help="HF model id: tokenizer and config come from here")
    p.add_argument("--hypothesis-only", action="store_true", help="ignore the observations (bias baseline)")
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=None, help="override hidden/attention dropout (default: model config)")
    p.add_argument("--patience", type=int, default=3, help="epochs without val improvement before stopping")
    p.add_argument("--max-train", type=int, default=None, help="subsample train for quick runs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-half", choices=["off", "baseline", "mix"], default="off",
                   help="extra analysis: split test into halves A and B; baseline = train only, evaluate on A and B; "
                        "mix = train + A (repeated --mix-repeat times), evaluate on B only")
    p.add_argument("--mix-repeat", type=int, default=1, help="how often half A is added to the training set (mix)")
    p.add_argument("--half-seed", type=int, default=0, help="seed of the test split (independent of --seed)")
    p.add_argument("--device", default=None)
    p.add_argument("--project", default="art-transformers")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--run-name", default=None)
    return p.parse_args(argv)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(**batch)
        total_loss += out.loss.item() * len(batch["labels"])
        correct += (out.logits.argmax(-1) == batch["labels"]).sum().item()
        n += len(batch["labels"])
    return total_loss / n, correct / n


def build_model(args):
    config = AutoConfig.from_pretrained(args.model_name)
    if args.dropout is not None:
        for key in ("hidden_dropout_prob", "attention_probs_dropout_prob"):
            if hasattr(config, key):
                setattr(config, key, args.dropout)
    if args.init == "pretrained":
        return AutoModelForMultipleChoice.from_pretrained(args.model_name, config=config, dtype=torch.float32)
    return AutoModelForMultipleChoice.from_config(config, dtype=torch.float32)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)

    run = wandb.init(
        project=args.project,
        name=args.run_name,
        config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        mode="disabled" if args.no_wandb else None,
    )
    # A sweep agent overrides hyperparameters through wandb.config.
    for key, value in run.config.items():
        if hasattr(args, key):
            setattr(args, key, value)

    splits = load_splits()
    if args.max_train:
        splits["train"] = random.Random(args.seed).sample(splits["train"], args.max_train)

    if args.test_half != "off":
        half_a, half_b, n_groups = split_test_halves(splits["test"], args.half_seed)
        print(f"test halves: A={len(half_a)} B={len(half_b)} ({n_groups} groups of pairs sharing an observation)")
        if args.test_half == "mix":
            splits["train"] = splits["train"] + half_a * args.mix_repeat
        else:
            splits["testA"] = half_a
        splits["test"] = half_b

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collate = Collator(tokenizer, args.max_length, args.hypothesis_only)
    loaders = {
        name: DataLoader(
            examples,
            batch_size=args.batch_size if name == "train" else 64,
            shuffle=name == "train",
            collate_fn=collate,
            pin_memory=device.type == "cuda",
        )
        for name, examples in splits.items()
    }
    print({name: len(loader.dataset) for name, loader in loaders.items()})

    model = build_model(args).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"init={args.init} model={args.model_name} trainable parameters: {n_params:,}")
    run.summary["trainable_params"] = n_params

    no_decay = ("bias", "LayerNorm.weight", "layer_norm", "LayerNorm.bias")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr)
    total_steps = args.epochs * len(loaders["train"])
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)

    best_val, best_state, bad_epochs, step = -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.time()
        for batch in loaders["train"]:
            batch = to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(**batch)
            optimizer.zero_grad()
            out.loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            if step % 50 == 0:
                acc = (out.logits.argmax(-1) == batch["labels"]).float().mean().item()
                run.log({"train/loss": out.loss.item(), "train/acc": acc, "epoch": epoch, "lr": scheduler.get_last_lr()[0]}, step=step)

        val_loss, val_acc = evaluate(model, loaders["val"], device)
        run.log({"val/loss": val_loss, "val/acc": val_acc, "epoch": epoch, "epoch_time_s": time.time() - start}, step=step)
        print(f"epoch {epoch}: val loss {val_loss:.4f} acc {val_acc:.4f} ({time.time() - start:.0f}s)", flush=True)

        if val_acc > best_val:  # best weights are kept in memory (no checkpoint files on disk)
            best_val, bad_epochs = val_acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("early stopping")
                break

    model.load_state_dict(best_state)
    if args.test_half == "off":
        test_loss, test_acc = evaluate(model, loaders["test"], device)
        print(f"best val acc {best_val:.4f}, test (official dev) acc {test_acc:.4f}")
        run.summary.update({"best_val_acc": best_val, "test/acc": test_acc, "test/loss": test_loss})
    else:  # extra analysis: results on the test halves, never mixed up with the normal test/acc
        summary = {"best_val_acc": best_val, "n_train": len(loaders["train"].dataset)}
        for name, key in (("test", "halfB"), ("testA", "halfA")):
            if name in loaders:
                loss, acc = evaluate(model, loaders[name], device)
                summary.update({f"{key}/acc": acc, f"{key}/loss": loss})
                print(f"best val acc {best_val:.4f}, {key} acc {acc:.4f}")
        run.summary.update(summary)
    run.finish()


if __name__ == "__main__":
    main()
