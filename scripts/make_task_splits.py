#!/usr/bin/env python
"""Build per-task label files (train/val/[cal]/test) from a case-level label table.

Input: a CSV with a `case_id` column and one column per task (the class label
of that case, empty if unknown). For each task column this script
  1. drops cases without a label,
  2. drops classes making up less than --min_class_ratio of the cases
     (the paper uses 8%),
  3. makes a stratified split with fixed seed,
and writes <out_dir>/<prefix><task>.json in the format read by pft/data.py.

Split sizes are given as absolute counts (>= 1) or fractions (< 1). The paper
used 300 validation and 300 test cases per cohort. Pass --cal to hold out a
separate conformal calibration split; without it, scripts/run_conformal.py
calibrates on the validation split.

Example:
    python scripts/make_task_splits.py --labels data/bc_labels.csv \
        --out_dir data/tasks --prefix bc_ --val 300 --test 300
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def _count(x, n):
    return int(round(x * n)) if x < 1 else int(x)


def split_task(df, col, args):
    d = df[["case_id", col]].dropna()
    d = d[d[col].astype(str).str.strip() != ""]
    d[col] = d[col].astype(str)
    freq = d[col].value_counts(normalize=True)
    kept = sorted(freq[freq >= args.min_class_ratio].index)
    dropped = sorted(set(freq.index) - set(kept))
    d = d[d[col].isin(kept)].reset_index(drop=True)
    if len(kept) < 2:
        print(f"[skip] {col}: fewer than two classes left")
        return None

    n = len(d)
    parts, rest = {}, d
    for name in ("test", "val", "cal"):
        k = _count(getattr(args, name), n)
        if k <= 0:
            continue
        rest, parts[name] = train_test_split(rest, test_size=k, stratify=rest[col],
                                             random_state=args.seed)
    parts["train"] = rest

    label2id = {c: i for i, c in enumerate(kept)}

    def entries(part):
        return [{"case_id": r.case_id, "label_id": label2id[r[col]], "label_name": r[col]}
                for _, r in part.sort_values("case_id").iterrows()]

    out = {"label2id": label2id}
    out.update({s: entries(parts[s]) for s in ("train", "val", "cal", "test") if s in parts})
    print(f"[ok] {col}: n={n} classes={kept}" + (f" dropped={dropped}" if dropped else "")
          + " | " + " ".join(f"{s}={len(out[s])}" for s in ("train", "val", "cal", "test") if s in out))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", required=True, help="CSV with case_id + one column per task")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--tasks", nargs="*", help="task columns to use (default: all but case_id)")
    p.add_argument("--prefix", default="")
    p.add_argument("--val", type=float, default=300)
    p.add_argument("--test", type=float, default=300)
    p.add_argument("--cal", type=float, default=0)
    p.add_argument("--min_class_ratio", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(args.labels, dtype={"case_id": str})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for col in args.tasks or [c for c in df.columns if c != "case_id"]:
        task = split_task(df, col, args)
        if task:
            (out_dir / f"{args.prefix}{col}.json").write_text(json.dumps(task, indent=1))


if __name__ == "__main__":
    main()
