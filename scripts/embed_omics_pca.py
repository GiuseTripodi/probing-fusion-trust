#!/usr/bin/env python
"""PCA embedding of bulk RNA-seq (the "PCA" omics representation in the paper).

Input: a table (.parquet or .csv) with a `case_id` column and one column per
gene holding TPM values. The transform is log1p -> standardise -> PCA, fitted
on training cases only when --fit_on is given (a task label file whose
`train` split is used) and applied to every case.

Output: <out> with columns case_id, pca_0 ... pca_{k-1}.

Example:
    python scripts/embed_omics_pca.py --tpm data/bc_tpm.parquet \
        --fit_on data/tasks/bc_loh.json --n_components 2000 \
        --out data/embeddings/omics/bc_pca_2000.parquet

The scVI and UCE representations were produced with the official tools
(scvi-tools, https://scvi-tools.org; UCE, https://github.com/snap-stanford/UCE);
save their outputs in the same case_id + numeric-columns format.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tpm", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n_components", type=int, default=2000)
    p.add_argument("--fit_on", help="task label file; PCA is fitted on its train cases")
    p.add_argument("--no_log1p", action="store_true")
    args = p.parse_args()

    df = pd.read_parquet(args.tpm) if args.tpm.endswith(".parquet") else pd.read_csv(args.tpm)
    case_ids = df["case_id"].astype(str).to_numpy()
    x = df.drop(columns=["case_id"]).select_dtypes("number").to_numpy(np.float32)
    if not args.no_log1p:
        x = np.log1p(np.clip(x, 0, None))

    fit_mask = np.ones(len(x), bool)
    if args.fit_on:
        train = {e["case_id"] for e in json.load(open(args.fit_on))["train"]}
        fit_mask = np.isin(case_ids, list(train))
    k = min(args.n_components, int(fit_mask.sum()), x.shape[1])

    scaler = StandardScaler().fit(x[fit_mask])
    pca = PCA(n_components=k, random_state=42).fit(scaler.transform(x[fit_mask]))
    z = pca.transform(scaler.transform(x))
    out = pd.DataFrame(z, columns=[f"pca_{i}" for i in range(k)])
    out.insert(0, "case_id", case_ids)
    out.to_parquet(args.out, index=False) if args.out.endswith(".parquet") else out.to_csv(args.out, index=False)
    print(f"{len(out)} cases, {k} components "
          f"({pca.explained_variance_ratio_.sum():.1%} variance, fitted on {fit_mask.sum()} cases) -> {args.out}")


if __name__ == "__main__":
    main()
