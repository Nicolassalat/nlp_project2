"""Run all Transformer experiments into one W&B project: main runs, hypothesis-only baselines,
both sweeps, then 3 seeds of the best config of each sweep.

    uv run python scripts/run_all.py --project art-transformers

Resumable: a finished step leaves logs/<tag>/<step>.done and is skipped on the next call.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import wandb
import yaml
from dotenv import load_dotenv

load_dotenv()  # WANDB_API_KEY / WANDB_ENTITY from .env

ENTITY = os.environ["WANDB_ENTITY"]
MAIN_RUNS = {  # step -> train arguments (seed 42)
    "01_pretrained": ["--init", "pretrained", "--run-name", "pretrained"],
    "02_random": ["--init", "random", "--epochs", "10", "--lr", "1e-4", "--patience", "3", "--run-name", "random"],
    "03a_pretrained_hyp": ["--init", "pretrained", "--hypothesis-only", "--run-name", "pretrained-hyp-only"],
    "03b_random_hyp": ["--init", "random", "--hypothesis-only", "--epochs", "10", "--lr", "1e-4", "--patience", "3", "--run-name", "random-hyp-only"],
}
SWEEPS = {"pretrained": 10, "random": 6}  # runs per sweep
BEST_KEYS = ["lr", "batch_size", "weight_decay", "warmup_ratio", "dropout", "epochs", "patience"]
SEEDS = [1, 2, 3]


def run(cmd, log: Path):
    print("$", " ".join(map(str, cmd)), flush=True)
    with open(log, "w", encoding="utf-8") as f:
        return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT).wait()


def step(name, logdir, fn):
    done = logdir / f"{name}.done"
    if done.exists():
        print(f"skip {name} (done)", flush=True)
        return
    fn()
    done.write_text("ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    args = ap.parse_args()
    logdir = Path("logs") / args.project
    logdir.mkdir(parents=True, exist_ok=True)
    train = ["uv", "run", "python", "-m", "art2.train", "--project", args.project]
    uv_wandb = ["uv", "run", "--env-file", ".env", "wandb"]

    def train_step(name, extra):
        def go():
            code = run(train + extra, logdir / f"{name}.log")
            if code != 0:
                sys.exit(f"{name} failed with exit code {code}, see {logdir / (name + '.log')}")
        step(name, logdir, go)

    for name, extra in MAIN_RUNS.items():
        train_step(name, extra)

    sweep_ids = {}
    for kind, count in SWEEPS.items():
        idfile = logdir / f"sweep_{kind}.id"

        def sweep(kind=kind, count=count, idfile=idfile):
            if not idfile.exists():
                log = logdir / f"sweep_{kind}_create.log"
                if run(uv_wandb + ["sweep", "--project", args.project, f"sweeps/{kind}.yaml"], log) != 0:
                    sys.exit(f"creating the {kind} sweep failed, see {log}")
                idfile.write_text(re.search(r"wandb agent (\S+)", log.read_text(encoding="utf-8")).group(1))
            code = run(uv_wandb + ["agent", "--count", str(count), idfile.read_text()], logdir / f"sweep_{kind}_agent.log")
            if code != 0:
                sys.exit(f"{kind} sweep agent exited with {code}")

        step(f"sweep_{kind}", logdir, sweep)
        sweep_ids[kind] = idfile.read_text().split("/")[-1]

    project_runs = list(wandb.Api().runs(f"{ENTITY}/{args.project}"))
    for kind in SWEEPS:
        runs = [r for r in project_runs if r.sweep and r.sweep.id == sweep_ids[kind] and r.state == "finished"]
        print(f"{kind} sweep {sweep_ids[kind]}: {len(runs)} finished runs", flush=True)
        best = max(runs, key=lambda r: r.summary["best_val_acc"])
        extra = ["--init", kind]
        for k in BEST_KEYS:
            if k in best.config and best.config[k] is not None:
                extra += [f"--{k.replace('_', '-')}", str(best.config[k])]
        print(f"best {kind} sweep run: {best.name} val={best.summary['best_val_acc']:.4f}", flush=True)
        (logdir / f"best_{kind}.txt").write_text(f"{best.name} {' '.join(extra)}\n")
        for seed in SEEDS:
            train_step(f"seed_{kind}_{seed}", extra + ["--seed", str(seed), "--run-name", f"{kind}-best-seed{seed}"])

    print("all experiments finished", flush=True)


if __name__ == "__main__":
    main()
