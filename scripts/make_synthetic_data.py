#!/usr/bin/env python
"""Generate a small synthetic dataset with the same layout as the real inputs.

Use it to check the installation and run the whole pipeline end-to-end
without access to the licensed data. Labels are weakly encoded in both
modalities, so models learn something but the numbers are meaningless.

Creates under --out (default data/synthetic):
  labels.csv                     case_id + two task columns
  tasks/<task>.json              written by make_task_splits.py
  embeddings/image/toy_fm/*.pt   one tile-embedding bag per slide
  embeddings/omics/toy_tpm.parquet
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n_cases", type=int, default=400)
    p.add_argument("--img_dim", type=int, default=64)
    p.add_argument("--n_genes", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    img_dir = out / "embeddings" / "image" / "toy_fm"
    om_dir = out / "embeddings" / "omics"
    img_dir.mkdir(parents=True, exist_ok=True)
    om_dir.mkdir(parents=True, exist_ok=True)

    case_ids = [f"case{i:04d}" for i in range(args.n_cases)]
    binary = rng.integers(0, 2, args.n_cases)          # e.g. a biomarker status
    three = rng.integers(0, 3, args.n_cases)           # e.g. a subtype
    pd.DataFrame({"case_id": case_ids,
                  "biomarker": np.where(binary == 1, "Positive", "Negative"),
                  "subtype": np.array(["A", "B", "C"])[three]}).to_csv(out / "labels.csv", index=False)

    img_proto = rng.normal(size=(2 + 3, args.img_dim))
    gene_proto = rng.normal(size=(2 + 3, args.n_genes))
    tpm = []
    for i, cid in enumerate(case_ids):
        for s in range(rng.integers(1, 3)):             # 1-2 slides per case
            n_tiles = rng.integers(20, 60)
            tiles = rng.normal(size=(n_tiles, args.img_dim))
            tiles[: n_tiles // 4] += 0.35 * (img_proto[binary[i]] + img_proto[2 + three[i]])
            torch.save(torch.tensor(tiles, dtype=torch.float32), img_dir / f"{cid}_slide{s}.pt")
        signal = 0.15 * (gene_proto[binary[i]] + gene_proto[2 + three[i]]) + rng.normal(size=args.n_genes)
        tpm.append(np.exp(signal + 2.0))
    df = pd.DataFrame(np.array(tpm), columns=[f"GENE{j}" for j in range(args.n_genes)])
    df.insert(0, "case_id", case_ids)
    df.to_parquet(om_dir / "toy_tpm.parquet", index=False)

    scripts = Path(__file__).parent
    subprocess.run([sys.executable, scripts / "make_task_splits.py", "--labels", out / "labels.csv",
                    "--out_dir", out / "tasks", "--val", "0.15", "--test", "0.2"], check=True)
    subprocess.run([sys.executable, scripts / "embed_omics_pca.py", "--tpm", om_dir / "toy_tpm.parquet",
                    "--fit_on", out / "tasks" / "biomarker.json", "--n_components", "32",
                    "--out", om_dir / "toy_pca_32.parquet"], check=True)
    print(f"synthetic data in {out}")


if __name__ == "__main__":
    main()
