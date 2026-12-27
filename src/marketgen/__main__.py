"""Command-line entry point for the reference experiment."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CONFIG = Path("configs/four.json")
RUNS = Path("runs/four")
STAGES = ("data", "train", "evaluate", "metrics", "noise", "figures", "verify")


def run(module, *args, log=None):
    cmd = [sys.executable, "-u", "-m", f"marketgen.{module}", *args]
    print("+", *cmd, flush=True)
    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT if log else None)


def train(mode):
    log = RUNS / f"{mode}.log"
    with log.open("w") as out:
        try:
            run("training", "--mode", mode, log=out)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"{mode} training failed. See {log}") from exc


def main():
    p = argparse.ArgumentParser(
        description="Reproduce the annual market event study from the repository root."
    )
    p.add_argument("stage", choices=(*STAGES, "reproduce"))
    p.add_argument("--workers", type=int, default=4, help="Concurrent archive downloads")
    p.add_argument("--jobs", type=int, default=2, help="Concurrent training processes")
    args = p.parse_args()
    if not CONFIG.is_file():
        p.error(f"Run from the repository root containing {CONFIG}.")
    if min(args.jobs, args.workers) < 1:
        p.error("--jobs and --workers must be positive")
    modes = json.loads(CONFIG.read_text())["models"]
    os.environ.setdefault("MPLCONFIGDIR", str(Path("reports/.mpl").resolve()))
    todo = STAGES if args.stage == "reproduce" else (args.stage,)
    if "train" in todo:
        exists = [m for m in modes if (RUNS / m).exists()]
        if exists:
            p.error(
                f"Existing fits in {RUNS}: {', '.join(exists)}. Use a fresh checkout for a new fit."
            )
    for stage in todo:
        if stage == "data":
            run("fetch", "--workers", str(args.workers))
            run("prepare")
            run("audit")
        elif stage == "train":
            from .training import date_split

            if list(map(len, date_split("data/cm_year"))) != [256, 55, 55]:
                p.error("Missing daily inputs. Run python -m marketgen data first.")
            RUNS.mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(train, modes))
        elif stage == "evaluate":
            for mode in modes:
                run("evaluate", mode)
        else:
            run("charts" if stage == "figures" else stage)


if __name__ == "__main__":
    main()
