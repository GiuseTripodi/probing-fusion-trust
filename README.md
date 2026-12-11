# Probing, Fusion, and Trustworthiness

**A Systematic Evaluation of Foundation Model Representations for Multimodal Cancer Analysis**

Jingyu Hu, Giuseppe Tripodi, Reed Naidoo, Sarah F. McGough, Tapabrata Chakraborti

*ICML 2026 Workshop on Multi-modal Foundation Models and LLMs for Life Sciences* · [arXiv:2606.17115](https://arxiv.org/abs/2606.17115)

<p align="center">
  <img src="assets/framework.png" width="520" alt="Overview of the experimental setup">
</p>

We evaluate frozen foundation-model (FM) representations of H&E whole-slide images (CONCH, UNI, Virchow, MUSK) and transcriptomics (UCE, scVI, PCA) on two real-world cancer cohorts. We study three things: **unimodal probing**, **image–omics fusion** (CONTACT, MCAT, LateMIL), and **trustworthiness** through split conformal prediction.

## Main findings

- Image FMs transfer well and perform similarly to each other. The task matters more than the FM.
- A simple PCA of gene expression matches or beats transcriptomic FMs.
- Fusion helps only when no single modality dominates the signal.
- Conformal prediction meets its coverage target on all tasks, and recovers the true label in 72–87% of wrong top-1 predictions.

## Results

Unimodal probing, test ACC / AUC (full tables in [`results/`](results/)):

| Cohort | Task | CONCH | UNI | MUSK | Virchow | UCE | scVI | PCA |
|---|---|---|---|---|---|---|---|---|
| BC | Biopsy Site | 0.878 / 0.911 | 0.881 / 0.934 | 0.851 / 0.919 | **0.892 / 0.941** | 0.614 / 0.700 | 0.712 / 0.759 | 0.780 / 0.847 |
| BC | LOH | 0.657 / 0.741 | 0.613 / 0.733 | 0.643 / 0.742 | 0.623 / 0.724 | 0.525 / 0.642 | 0.488 / 0.729 | **0.667 / 0.779** |
| BC | PR | 0.693 / 0.729 | 0.713 / 0.714 | 0.690 / 0.745 | 0.727 / 0.729 | 0.620 / 0.630 | 0.733 / 0.763 | **0.770 / 0.816** |
| BC | PIK3CA | 0.750 / 0.736 | 0.743 / 0.730 | 0.753 / 0.697 | 0.750 / 0.709 | 0.697 / 0.610 | 0.703 / 0.772 | **0.793 / 0.792** |
| BC | Subtype | 0.582 / 0.801 | 0.571 / 0.816 | 0.579 / 0.799 | 0.568 / 0.797 | 0.531 / 0.756 | 0.652 / 0.865 | **0.711 / 0.896** |
| NSCLC | Biopsy Site | 0.460 / 0.638 | **0.506 / 0.648** | 0.483 / 0.648 | 0.472 / 0.633 | 0.438 / 0.505 | 0.330 / 0.521 | 0.398 / 0.559 |
| NSCLC | TMB | 0.643 / 0.669 | 0.683 / 0.708 | 0.663 / 0.621 | 0.650 / 0.677 | 0.643 / 0.636 | 0.597 / 0.654 | **0.697 / 0.728** |
| NSCLC | Tumor Site | 0.498 / 0.628 | 0.491 / 0.652 | 0.484 / 0.618 | 0.498 / **0.658** | 0.466 / 0.610 | 0.463 / 0.601 | 0.435 / 0.592 |

Conformal prediction at α = 0.10 (target coverage 0.90), averaged over models:

| Task | Coverage | Avg. set size | Rescue rate |
|---|---|---|---|
| BC LOH | 0.902 | 1.99 | 75.7% |
| BC Subtype | 0.902 | 2.00 | 72.6% |
| NSCLC Biopsy Site | 0.931 | 2.55 | 87.3% |
| NSCLC Tumor Site | 0.915 | 2.51 | 84.8% |

## Data

The study uses a licensed, de-identified commercial oncology database with paired H&E slides and bulk RNA-seq, split into a breast cancer cohort (IH-BC, 3,747 cases) and a lung cancer cohort (IH-NSCLC, 3,887 cases). **The data cannot be shared, and this repository contains no patient-level data.** See the paper's Data Availability statement for access requests. The code works with any dataset in this format:

```
data/
├── tasks/<task>.json             {"label2id", "train", "val", "test"[, "cal"]}, entries {"case_id", "label_id"}
└── embeddings/
    ├── image/<fm>/<case>_*.pt    one tensor [n_tiles, dim] per slide
    └── omics/<encoder>.parquet   case_id + one column per dimension
```

`scripts/make_task_splits.py` builds the task files from a CSV of labels, and `scripts/embed_omics_pca.py` computes the PCA representation.

## Installation

```bash
pip install -e .    # Python >= 3.9, PyTorch >= 2.0
```

## Quick start on synthetic data

```bash
python scripts/make_synthetic_data.py --out data/synthetic
D=data/synthetic
for m in hemil genemlp contact mcat latemil; do
  python scripts/train.py --method $m --label_json $D/tasks/subtype.json \
      --image_dir $D/embeddings/image/toy_fm --omics $D/embeddings/omics/toy_pca_32.parquet --epochs 15
done
python scripts/run_conformal.py --runs_root outputs/runs
python scripts/summarize_results.py --runs_root outputs/runs --roc
```

## Usage

```bash
# 1. train one method on one task (defaults = paper hyperparameters)
python scripts/train.py --method {hemil,genemlp,contact,mcat,latemil} \
    --label_json data/tasks/bc_loh.json --image_dir data/embeddings/image/conch \
    --omics data/embeddings/omics/bc_pca_2000.parquet
# 2. conformal prediction on all trained runs
python scripts/run_conformal.py --runs_root outputs/runs --alphas 0.05 0.1 0.2
# 3. result tables and ROC curves
python scripts/summarize_results.py --runs_root outputs/runs --roc
```

`scripts/run_benchmark.sh` runs the full grid of methods, encoders and tasks.

| Method | Input | Description |
|---|---|---|
| `hemil` | image | Gated-attention MIL |
| `genemlp` | omics | MLP |
| `contact` | both | Omics concatenated to each tile, then MIL |
| `mcat` | both | Co-attention transformer, then MIL ([Chen et al., 2021](https://arxiv.org/abs/2109.03229)) |
| `latemil` | both | DS-MIL and omics MLP logits averaged ([Naidoo et al., 2024](https://proceedings.mlr.press/v254/naidoo24a.html)) |

## Repository structure

```
pft/        data loading, models, training loop, metrics, conformal prediction
scripts/    data preparation, training, conformal evaluation, summaries
results/    paper result tables (CSV)
assets/     figures
```

## Citation

```bibtex
@inproceedings{hu2026probing,
  title     = {Probing, Fusion, and Trustworthiness: A Systematic Evaluation of Foundation
               Model Representations for Multimodal Cancer Analysis},
  author    = {Hu, Jingyu and Tripodi, Giuseppe and Naidoo, Reed and McGough, Sarah F. and
               Chakraborti, Tapabrata},
  booktitle = {ICML 2026 Workshop on Multi-modal Foundation Models and Large Language
               Models for Life Sciences},
  year      = {2026},
  eprint    = {2606.17115},
  archivePrefix = {arXiv}
}
```

## License

[MIT](LICENSE).
