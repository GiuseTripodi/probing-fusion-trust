#!/usr/bin/env python
"""Split conformal prediction on top of trained models (paper Section 5).

For every run directory under --runs_root (as written by scripts/train.py):
  * calibration set = cal_predictions.csv if the task has a `cal` split,
    otherwise val_predictions.csv;
  * evaluation set  = test_predictions.csv.
Only the saved softmax probabilities are used, so this works for any model.

Writes, per run, conformal.json (+ per-case prediction sets with --save_sets),
and in --out_dir:
  conformal_runs.csv          one row per (run, alpha)
  conformal_by_task.csv       mean over all runs of a task         (paper Table 2)
  conformal_by_method.csv     mean over encoders per task & method (paper Tables 3 and 6)

Example:
    python scripts/run_conformal.py --runs_root outputs/runs --alphas 0.05 0.1 0.2
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pft import conformal

METRICS = ["coverage", "coverage_gap", "avg_set_size", "singleton_rate", "rescue_rate",
           "accuracy", "ece", "brier"]


def read_predictions(path):
    df = pd.read_csv(path)
    probs = df[[c for c in df.columns if c.startswith("prob_")]].to_numpy(float)
    return df, probs, df["y_true"].to_numpy(int)


def process_run(run_dir: Path, alphas, save_sets: bool):
    cfg = json.loads((run_dir / "config.json").read_text())
    cal_file = run_dir / "cal_predictions.csv"
    if not cal_file.exists():
        cal_file = run_dir / "val_predictions.csv"
    _, cal_p, cal_y = read_predictions(cal_file)
    test_df, test_p, test_y = read_predictions(run_dir / "test_predictions.csv")

    calibration = {"accuracy": float((test_p.argmax(1) == test_y).mean()),
                   "ece": conformal.expected_calibration_error(test_p, test_y),
                   "brier": conformal.brier_score(test_p, test_y)}
    rows = []
    for alpha in alphas:
        res = conformal.evaluate(cal_p, cal_y, test_p, test_y, alpha)
        rows.append({"method": cfg["method"], "task": cfg["task"],
                     "image_encoder": cfg["image_encoder"], "omics_encoder": cfg["omics_encoder"],
                     "calibration_split": cal_file.stem.replace("_predictions", ""),
                     **res, **calibration, "run_dir": str(run_dir)})
        if save_sets:
            sets = conformal.prediction_sets(test_p, res["q_hat"])
            out = test_df[["case_id", "y_true", "y_pred"]].copy()
            out["set"] = [";".join(map(str, np.flatnonzero(s))) for s in sets]
            out["set_size"] = sets.sum(1)
            out["covered"] = sets[np.arange(len(test_y)), test_y]
            out.to_csv(run_dir / f"prediction_sets_alpha{alpha}.csv", index=False)
    (run_dir / "conformal.json").write_text(json.dumps(rows, indent=2))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs_root", default="outputs/runs")
    p.add_argument("--out_dir", default="outputs/conformal")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    p.add_argument("--save_sets", action="store_true", help="also write per-case prediction sets")
    args = p.parse_args()

    run_dirs = sorted(f.parent for f in Path(args.runs_root).rglob("test_predictions.csv"))
    if not run_dirs:
        raise SystemExit(f"no runs with test_predictions.csv under {args.runs_root}")
    rows = [r for d in run_dirs for r in process_run(d, args.alphas, args.save_sets)]
    df = pd.DataFrame(rows)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "conformal_runs.csv", index=False)
    df.groupby(["task", "alpha"])[METRICS].mean().reset_index().to_csv(
        out / "conformal_by_task.csv", index=False, float_format="%.4f")
    df.groupby(["task", "method", "alpha"])[METRICS].mean().reset_index().to_csv(
        out / "conformal_by_method.csv", index=False, float_format="%.4f")

    print(f"{len(run_dirs)} runs -> {out}")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(df.groupby(["task", "alpha"])[METRICS].mean().round(3))


if __name__ == "__main__":
    main()
