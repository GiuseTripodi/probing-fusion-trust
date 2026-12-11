#!/usr/bin/env bash
# Train every method on every task, then run conformal prediction and summarise.
#
# Usage: bash scripts/run_benchmark.sh <tasks_dir> <image_emb_root> <omics_emb_dir>
#   tasks_dir       directory of task label files (*.json)
#   image_emb_root  one sub-directory of .pt tile embeddings per image foundation model
#   omics_emb_dir   one .parquet per omics representation (e.g. pca, scvi, uce)
#
# Each training run is independent; on a cluster, submit the lines of the
# loops below as separate jobs instead.
set -euo pipefail
TASKS=$1; IMG_ROOT=$2; OMICS_DIR=$3
OUT=${OUT:-outputs}

for task in "$TASKS"/*.json; do
  for img in "$IMG_ROOT"/*/; do
    python scripts/train.py --method hemil --label_json "$task" --image_dir "$img" --out_root "$OUT/runs"
  done
  for om in "$OMICS_DIR"/*.parquet; do
    python scripts/train.py --method genemlp --label_json "$task" --omics "$om" --out_root "$OUT/runs"
    for img in "$IMG_ROOT"/*/; do
      for method in contact mcat latemil; do
        python scripts/train.py --method $method --label_json "$task" \
          --image_dir "$img" --omics "$om" --out_root "$OUT/runs"
      done
    done
  done
done

python scripts/run_conformal.py --runs_root "$OUT/runs" --out_dir "$OUT/conformal" --alphas 0.05 0.1 0.2
python scripts/summarize_results.py --runs_root "$OUT/runs" --out_dir "$OUT/summary" --roc
