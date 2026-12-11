#!/usr/bin/env python
"""Collect test-set ACC / AUC of all runs into tables, and plot ROC curves.

Writes to --out_dir:
  results_long.csv     one row per run
  results_table.csv    task x (method, image encoder, omics encoder): "ACC / AUC"
  roc_<task>.png       (with --roc) macro one-vs-rest ROC curve of every run of a task

Example:
    python scripts/summarize_results.py --runs_root outputs/runs --roc
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


def macro_roc(y_true, probs, grid=np.linspace(0, 1, 201)):
    """Binary: ROC of the positive class. Multi-class: mean of one-vs-rest TPR on a common FPR grid."""
    classes = [1] if probs.shape[1] == 2 else range(probs.shape[1])
    tprs = []
    for c in classes:
        if len(np.unique(y_true == c)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true == c, probs[:, c])
        tprs.append(np.interp(grid, fpr, tpr))
    return grid, np.mean(tprs, axis=0) if tprs else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs_root", default="outputs/runs")
    p.add_argument("--out_dir", default="outputs/summary")
    p.add_argument("--roc", action="store_true")
    args = p.parse_args()

    rows = []
    for mfile in sorted(Path(args.runs_root).rglob("metrics.json")):
        cfg = json.loads((mfile.parent / "config.json").read_text())
        test = json.loads(mfile.read_text()).get("test", {})
        rows.append({"task": cfg["task"], "method": cfg["method"],
                     "image_encoder": cfg["image_encoder"], "omics_encoder": cfg["omics_encoder"],
                     "accuracy": test.get("accuracy"), "auc": test.get("auc"),
                     "f1_macro": test.get("f1_macro"), "n_test": test.get("n"),
                     "run_dir": str(mfile.parent)})
    if not rows:
        raise SystemExit(f"no finished runs under {args.runs_root}")
    df = pd.DataFrame(rows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "results_long.csv", index=False)

    df["acc / auc"] = df.apply(lambda r: f"{r.accuracy:.4f} / {r.auc:.4f}", axis=1)
    table = df.pivot_table(index="task", columns=["method", "image_encoder", "omics_encoder"],
                           values="acc / auc", aggfunc="first")
    table.to_csv(out / "results_table.csv")
    print(table.T.to_string())

    if args.roc:
        for task, g in df.groupby("task"):
            fig, ax = plt.subplots(figsize=(5, 5))
            for _, r in g.iterrows():
                pred = pd.read_csv(Path(r.run_dir) / "test_predictions.csv")
                probs = pred[[c for c in pred.columns if c.startswith("prob_")]].to_numpy()
                fpr, tpr = macro_roc(pred["y_true"].to_numpy(), probs)
                if tpr is None:
                    continue
                enc = "+".join(e for e in (r.image_encoder, r.omics_encoder) if e != "none")
                ax.plot(fpr, tpr, lw=1.5, label=f"{r.method}({enc}) AUC={r.auc:.3f}")
            ax.plot([0, 1], [0, 1], "k--", lw=0.8)
            ax.set(xlabel="FPR", ylabel="TPR", title=task)
            ax.legend(fontsize=6, loc="lower right")
            fig.tight_layout()
            fig.savefig(out / f"roc_{task}.png", dpi=200)
            plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
