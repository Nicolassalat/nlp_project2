"""Extra analysis: does adding half of the test set (A) to the training data help on the other half (B)?

Uses the best pretrained configuration of the main experiments. Three settings, 3 seeds each:
  baseline : train only, evaluate on A and B (B is the reference for the other two)
  mix1     : train + A,     evaluate on B
  mix5     : train + 5 x A, evaluate on B
Results go to a separate W&B project (keys halfA/acc, halfB/acc), never to test/acc.

    uv run python scripts/run_halfsplit.py

Resumable: a finished run leaves logs/<project>/<name>.done and is skipped on the next call.
"""

import argparse
import subprocess
import sys
from pathlib import Path

SEEDS = [1, 2, 3]
SETTINGS = {
    "baseline": ["--test-half", "baseline"],
    "mix1": ["--test-half", "mix", "--mix-repeat", "1"],
    "mix5": ["--test-half", "mix", "--mix-repeat", "5"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="art-transformers-halfsplit")
    ap.add_argument("--best-file", default="logs/art-transformers-v1/best_pretrained.txt")
    args = ap.parse_args()
    best = Path(args.best_file).read_text(encoding="utf-8").split()[1:]  # first word is the sweep run name
    logdir = Path("logs") / args.project
    logdir.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for setting, extra in SETTINGS.items():
            name = f"half-{setting}-seed{seed}"
            done = logdir / f"{name}.done"
            if done.exists():
                print(f"skip {name} (done)", flush=True)
                continue
            cmd = ["uv", "run", "python", "-m", "art2.train", "--project", args.project] + best
            cmd += ["--seed", str(seed), "--run-name", name] + extra
            print("$", " ".join(cmd), flush=True)
            with open(logdir / f"{name}.log", "w", encoding="utf-8") as f:
                code = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT).wait()
            if code != 0:
                sys.exit(f"{name} failed with exit code {code}, see {logdir / (name + '.log')}")
            done.write_text("ok")
    print("half-split analysis finished", flush=True)


if __name__ == "__main__":
    main()
