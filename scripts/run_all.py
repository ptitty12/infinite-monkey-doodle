"""Reproduce everything, in order. Each stage skips work that is already done
where the underlying script supports it (downloads, run chunks).

  python scripts/run_all.py                 # full pipeline
  python scripts/run_all.py --from experiments --runs baseline

Stages: fetch, prepare, train, test, calibrate, benchmark, experiments, analyze,
review, clip, robustness. Outputs of each stage go to logs/<stage>*.log.

Blinding note: `review` builds unlabeled grids. If a human (or model) reviewer
is going to do the blind review, do it before reading logs/analyze_*.log,
results/*/summary.json or any gallery, since those reveal labels.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
STAGES = ["fetch", "prepare", "train", "test", "calibrate", "benchmark", "experiments", "analyze", "review",
          "clip", "robustness"]


def sh(args, log):
    (ROOT / "logs").mkdir(exist_ok=True)
    print(">", " ".join(args), f"(log: logs/{log})", flush=True)
    with open(ROOT / "logs" / log, "w") as f:
        r = subprocess.run([PY, *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"stage failed, see logs/{log}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="fetch", choices=STAGES)
    ap.add_argument("--to", dest="stop", default="robustness", choices=STAGES)
    ap.add_argument("--runs", nargs="+", default=["baseline", "short", "persistent", "smooth"])
    ap.add_argument("--n", type=int, default=1_000_000)
    a = ap.parse_args()
    todo = STAGES[STAGES.index(a.start): STAGES.index(a.stop) + 1]
    for st in todo:
        if st == "fetch":
            sh(["scripts/fetch_quickdraw.py"], "fetch.log")
        elif st == "prepare":
            sh(["scripts/prepare_quickdraw.py"], "prepare.log")
        elif st == "train":
            sh(["scripts/train_classifier.py", "--epochs", "6"], "train.log")
        elif st == "test":
            sh(["-m", "pytest", "-q", "tests"], "test.log")
        elif st == "calibrate":
            sh(["scripts/calibrate.py"], "calibrate.log")
        elif st == "benchmark":
            sh(["scripts/benchmark.py"], "benchmark.log")
        elif st == "experiments":
            for r in a.runs:
                sh(["scripts/run_experiment.py", "--config", r, "--n", str(a.n)], f"run_{r}.log")
        elif st == "analyze":
            for r in a.runs:
                sh(["scripts/analyze.py", "--run", r], f"analyze_{r}.log")
        elif st == "review":
            sh(["scripts/review.py", "make", "--runs", *a.runs, "--per-run", "20", "--random-per-run", "6",
                "--real", "20"], "review_make.log")
            # round 2: more uniformly sampled >= 0.9 walks, never reusing round-1 tiles
            sh(["scripts/review.py", "make", "--tag", "review2", "--runs", "baseline", "short", "--per-run", "0",
                "--stratum-per-run", "28", "--random-per-run", "4", "--real", "8", "--seed", "100",
                "--exclude-key", "results/review/key.json"], "review2_make.log")
        elif st == "clip":
            for r in a.runs:
                sh(["scripts/clip_check.py", "--run", r], f"clip_{r}.log")
        elif st == "robustness":
            for r in a.runs:
                sh(["scripts/robustness.py", "--run", r], f"robustness_{r}.log")


if __name__ == "__main__":
    main()
