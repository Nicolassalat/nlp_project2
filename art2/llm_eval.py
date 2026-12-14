"""Prompt an 8B+ LLM (served by Ollama) on ART and measure accuracy. No training: only the prompt changes.

Variants:
    zero-shot  the task description, answer with 1 or 2
    few-shot   the same plus K labelled training examples (fixed by --seed, balanced labels)
    cot        short step-by-step reasoning, then "Answer: 1" or "Answer: 2"

Examples:
    uv run python -m art2.llm_eval --variant zero-shot --split val --n 200 --no-wandb
    uv run python -m art2.llm_eval --variant few-shot --split val
    uv run python -m art2.llm_eval --variant zero-shot --split test      # only for the final chosen prompt
"""

import argparse
import json
import random
import re
import time
import urllib.request

import wandb
from dotenv import load_dotenv

from art2.data import load_splits

load_dotenv()

INSTRUCTION = (
    "You are given two observations: O1 (what happened first) and O2 (what happened later). "
    "Two hypotheses (1 and 2) are proposed for what happened in between. "
    "Choose the hypothesis that is the more plausible explanation connecting O1 to O2."
)


def format_example(ex, with_answer=False):
    text = f"O1: {ex['observation_1']}\nO2: {ex['observation_2']}\nHypothesis 1: {ex['hypothesis_1']}\nHypothesis 2: {ex['hypothesis_2']}\n"
    return text + (f"Answer: {ex['label']}\n" if with_answer else "")


def build_prompt(ex, variant, shots):
    if variant == "cot":
        ask = "Think step by step in at most three short sentences, then finish with a line 'Answer: 1' or 'Answer: 2'."
    else:
        ask = "Reply with only the number 1 or 2."
    parts = [INSTRUCTION, ask, ""]
    if variant == "few-shot":
        parts.append("Examples:\n")
        parts += [format_example(s, with_answer=True) for s in shots]
        parts.append("Now the real question:\n")
    parts.append(format_example(ex))
    return "\n".join(parts)


def chat(args, prompt):
    if args.model.startswith("qwen3") and not args.think:
        prompt += "\n/no_think"  # Qwen3 soft switch against its long thinking phase
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": args.think,
        "options": {"temperature": 0, "seed": args.seed, "num_predict": 400 if args.variant == "cot" or args.think else 8},
    }
    req = urllib.request.Request(args.host + "/api/chat", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["message"]["content"]


def parse(reply, variant):
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()
    if variant == "cot" or "Answer" in reply:
        m = re.findall(r"Answer:\s*\**\s*([12])", reply)
        return int(m[-1]) if m else None
    m = re.match(r"\W*([12])\b", reply)
    return int(m.group(1)) if m else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=["zero-shot", "few-shot", "cot"], default="zero-shot")
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--n", type=int, default=None, help="evaluate only a random subset of n examples (default: all)")
    p.add_argument("--shots", type=int, default=6, help="few-shot examples (balanced between labels)")
    p.add_argument("--think", action="store_true", help="let the model use its built-in thinking mode")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--project", default="art-transformers-v1")
    p.add_argument("--run-name", default=None)
    p.add_argument("--no-wandb", action="store_true")
    args = p.parse_args(argv)

    run = wandb.init(project=args.project, name=args.run_name or f"llm-{args.model}-{args.variant}-{args.split}",
                     config=vars(args), group="llm", mode="disabled" if args.no_wandb else None)
    splits = load_splits()
    data = splits[args.split]
    if args.n:
        data = random.Random(args.seed).sample(data, args.n)
    rng = random.Random(args.seed)
    train = splits["train"]
    shots = []
    if args.variant == "few-shot":  # fixed, label-balanced examples from train only
        for label in (1, 2):
            shots += rng.sample([e for e in train if e["label"] == label], args.shots // 2)
        rng.shuffle(shots)

    correct = failed = pred1 = 0
    start = time.time()
    for i, ex in enumerate(data, 1):
        reply = chat(args, build_prompt(ex, args.variant, shots))
        pred = parse(reply, args.variant)
        failed += pred is None
        pred1 += pred == 1
        correct += pred == ex["label"]  # an unparseable answer counts as wrong
        if i % 50 == 0 or i == len(data):
            print(f"{i}/{len(data)} acc {correct / i:.4f} unparsed {failed} ({time.time() - start:.0f}s)", flush=True)
            run.log({"progress/acc": correct / i, "progress/n": i})
    n = len(data)
    print(f"{args.model} {args.variant} on {args.split} (n={n}): acc {correct / n:.4f}, unparsed {failed}, predicted '1' in {pred1 / n:.1%}")
    # validation uses the same key as the Transformer runs, so the W&B bar chart best_val_acc shows the LLM too
    # (the LLM has a single evaluation, no epochs, so "best" is just this value); test stays test/acc
    acc_key = "best_val_acc" if args.split == "val" else f"{args.split}/acc"
    run.summary.update({acc_key: correct / n, "n_evaluated": n, "unparsed": failed,
                        "share_pred_1": pred1 / n, "seconds": time.time() - start})
    run.finish()


if __name__ == "__main__":
    main()
