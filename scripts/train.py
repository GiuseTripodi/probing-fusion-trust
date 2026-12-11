#!/usr/bin/env python
"""Train and evaluate one method on one task.

Examples
--------
Image only (HEMIL):
    python scripts/train.py --method hemil --label_json data/tasks/bc_loh.json \
        --image_dir data/embeddings/image/conch_v1.5

Omics only (GeneMLP):
    python scripts/train.py --method genemlp --label_json data/tasks/bc_loh.json \
        --omics data/embeddings/omics/bc_pca_2000.parquet

Fusion (contact | mcat | latemil):
    python scripts/train.py --method latemil --label_json data/tasks/bc_loh.json \
        --image_dir data/embeddings/image/conch_v1.5 \
        --omics data/embeddings/omics/bc_pca_2000.parquet

Outputs go to <out_root>/<method>/<image encoder>/<omics encoder>/<task>/ unless
--out_dir is given: best.pt, config.json, history.csv, curves.png, metrics.json
and {val,cal,test}_predictions.csv (per-case softmax probabilities, used by
scripts/run_conformal.py).
"""
import argparse
import os
from pathlib import Path

from pft.data import DEFAULT_CASE_ID_REGEX
from pft.training import PRESETS, USES_IMAGE, USES_OMICS, config_for, run


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=sorted(PRESETS))
    p.add_argument("--label_json", required=True, help="task label file (see pft/data.py)")
    p.add_argument("--image_dir", help="directory of per-slide tile-embedding .pt files")
    p.add_argument("--omics", help="omics embedding table (.parquet or .csv) with a case_id column")
    p.add_argument("--case_id_regex", default=DEFAULT_CASE_ID_REGEX,
                   help="regex whose first group extracts the case id from a slide file name")
    p.add_argument("--out_root", default="outputs/runs")
    p.add_argument("--out_dir", help="explicit output directory (overrides --out_root)")
    p.add_argument("--overwrite", action="store_true", help="retrain even if outputs exist")
    p.add_argument("--device")
    # Optional overrides of the paper presets (pft/training.py)
    for name, typ in [("epochs", int), ("lr", float), ("lr_omics", float), ("weight_decay", float),
                      ("dropout", float), ("patience", int), ("batch_size", int), ("grad_accum", int),
                      ("num_workers", int), ("seed", int), ("label_smoothing", float),
                      ("omics_feature_dropout", float), ("fusion_weight", float)]:
        p.add_argument(f"--{name}", type=typ)
    p.add_argument("--monitor", choices=["val_acc", "val_loss", "val_auc"])
    return p.parse_args()


def main():
    args = parse_args()
    if args.method in USES_IMAGE and not args.image_dir:
        raise SystemExit(f"--image_dir is required for {args.method}")
    if args.method in USES_OMICS and not args.omics:
        raise SystemExit(f"--omics is required for {args.method}")

    img_name = Path(args.image_dir).name if args.method in USES_IMAGE else "none"
    om_name = Path(args.omics).stem if args.method in USES_OMICS else "none"
    task = Path(args.label_json).stem
    out_dir = args.out_dir or os.path.join(args.out_root, args.method, img_name, om_name, task)

    cfg = config_for(args.method, {k: v for k, v in vars(args).items()
                                   if k not in ("method", "out_root")})
    cfg.update(out_dir=out_dir, task=task, image_encoder=img_name, omics_encoder=om_name)
    if args.method not in USES_IMAGE:
        cfg["image_dir"] = None
    if args.method not in USES_OMICS:
        cfg["omics"] = None
    run(cfg)


if __name__ == "__main__":
    main()
