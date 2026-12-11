# Probing, Fusion, and Trustworthiness

**A Systematic Evaluation of Foundation Model Representations for Multimodal Cancer Analysis**

Jingyu Hu, Giuseppe Tripodi, Reed Naidoo, Sarah F. McGough, Tapabrata Chakraborti

*ICML 2026 3rd Workshop on Multi-modal Foundation Models and Large Language Models for Life Sciences (FM4LS), Seoul*

[[Paper (arXiv:2606.17115)]](https://arxiv.org/abs/2606.17115)

<p align="center">
  <img src="assets/framework.png" width="560" alt="Overview of the experimental setup">
</p>

This repository holds the code for the paper. We study frozen foundation-model (FM) representations of two modalities, H&E whole-slide images and bulk transcriptomic profiles, on two real-world oncology cohorts that sit outside the FMs' pre-training distribution. We ask three questions:

1. **Probing:** do FM representations transfer to out-of-distribution data? We train light-weight probes on image embeddings from CONCH, UNI, Virchow and MUSK, and on omics representations from UCE, scVI and PCA.
2. **Fusion:** does combining image and omics representations help? We compare early (CONTACT), mid (MCAT) and late (LateMIL) fusion against unimodal baselines.
3. **Trustworthiness:** how reliable are these pipelines? We wrap every trained classifier with **split conformal prediction**, which outputs prediction sets with a coverage guarantee.

## Main findings

- Image FMs transfer reasonably well and perform similarly to each other. Task difficulty matters far more than the choice of image FM.
- For omics, a classical **PCA baseline matches or beats** the transcriptomic FM (UCE) and scVI on most tasks.
- **Fusion helps only when no single modality dominates** the signal. When one modality carries most of the information, fusion can hurt.
- Conformal prediction reaches the nominal coverage for every task and model family. Coverage and set size depend on the task, not the architecture. **In 72–87% of the cases where the top-1 prediction is wrong, the true label is still in the prediction set.**

## Results

All numbers are on the held-out test split (300 cases per cohort, seed 42). The full tables are in [`results/`](results/) as CSV files.

**Unimodal probing (ACC / AUC)**: HEMIL on image embeddings, GeneMLP on omics embeddings (paper Table 1; [`results/table1_unimodal_probing.csv`](results/table1_unimodal_probing.csv)).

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

**Multimodal fusion.** The results for all 3 fusion methods × 3 image FMs × 3 omics encoders × 8 tasks are in [`results/table5_multimodal_fusion.csv`](results/table5_multimodal_fusion.csv) (paper Table 5). For example, on BC-LOH LateMIL (CONCH + PCA) reaches an AUC of 0.823, against 0.779 for the best unimodal model. On NSCLC-TMB, GeneMLP (PCA) alone has the highest accuracy.

**Conformal prediction at α = 0.10 (target coverage 0.90)**, averaged over models (paper Table 2):

| Cohort | Task | Coverage | Cov. gap | Avg. set size | Singleton rate | Accuracy | Rescue rate |
|---|---|---|---|---|---|---|---|
| BC | LOH (3 classes) | 0.902 | +0.002 | 1.99 | 0.236 | 0.596 | 75.7% |
| BC | Subtype (4 classes) | 0.902 | +0.002 | 2.00 | 0.310 | 0.641 | 72.6% |
| NSCLC | Biopsy Site (3 classes) | 0.931 | +0.031 | 2.55 | 0.014 | 0.456 | 87.3% |
| NSCLC | Tumor Site (3 classes) | 0.915 | +0.015 | 2.51 | 0.033 | 0.444 | 84.8% |

*Rescue rate*: the share of cases with a wrong top-1 prediction whose prediction set still contains the true label. Results per model family, for α ∈ {0.05, 0.10, 0.20}, with ECE and Brier score, are in [`results/table6_conformal_by_method.csv`](results/table6_conformal_by_method.csv).

<p align="center">
  <img src="assets/conformal_coverage.png" width="900" alt="Empirical coverage per model and task at three target levels"><br>
  <em>Empirical coverage across model families and target coverage levels (dashed line: target).</em>
</p>

## Data

The study uses a licensed, de-identified, real-world commercial oncology database with paired H&E whole-slide images and bulk RNA-seq (TPM). From it we built two cohorts, called **IH-BC** (breast cancer, 3,747 cases) and **IH-NSCLC** (non-small cell lung cancer, 3,887 cases). **The data cannot be redistributed, and this repository contains no patient-level data, embeddings, model weights or per-case predictions.** The paper's Data Availability statement (Appendix B.1) explains how to request access for replication.

Downstream tasks (classes below 8% of a cohort are removed):

| Cohort | Task | Classes |
|---|---|---|
| IH-BC | Biopsy Site | Metastatic / Primary |
| IH-BC | Subtype | HR+ HER2-Low / HR+ HER2-Negative / Indeterminate / Triple Negative |
| IH-BC | PR status | False / True |
| IH-BC | PIK3CA status | False / True |
| IH-BC | LOH | Equivocal / High / Low |
| IH-NSCLC | Biopsy Site | Lower lobe / Lung, NOS / Upper lobe |
| IH-NSCLC | Tumor Site | Lower lobe / Lung, NOS / Upper lobe |
| IH-NSCLC | TMB | TMB-High / TMB-Low |

Each cohort is split per task with stratification and a fixed seed (42), holding out 300 validation and 300 test cases. The code runs on any dataset in the format below, so you can use your own cohort.

### Input format

```
data/
├── tasks/                       one label file per task
│   └── bc_loh.json
└── embeddings/
    ├── image/<fm_name>/          one .pt per slide: tensor [n_tiles, dim]
    │   ├── case-001_slideA.pt
    │   └── ...
    └── omics/<encoder>.parquet   columns: case_id, f_0, f_1, ...
```

- **Task label file**: `{"label2id": {...}, "train": [...], "val": [...], "test": [...]}`, where each entry is `{"case_id": ..., "label_id": ...}`. An optional `"cal"` split is used as the conformal calibration set. [`scripts/make_task_splits.py`](scripts/make_task_splits.py) builds these files from a CSV of case labels.
- **Image embeddings**: tile-level features from a frozen pathology FM, saved as one `.pt` file per slide. We used [CONCH v1.5](https://github.com/mahmoodlab/CONCH), [UNI2](https://github.com/mahmoodlab/UNI), [Virchow](https://huggingface.co/paige-ai/Virchow) and [MUSK](https://github.com/lilab-stanford/MUSK). The case ID is taken from the file name with `--case_id_regex` (default: the text before the first `_`), or from a `manifest.csv` (`case_id,file`) in that folder. Cases with several slides use all of them as separate bags in training, and the first one at evaluation.
- **Omics embeddings**: one row per case. [`scripts/embed_omics_pca.py`](scripts/embed_omics_pca.py) computes the PCA representation (log1p → standardise → 2,000 components, fitted on the training cases). The scVI (1,000-dimensional latent, 3,000 highly variable genes) and [UCE](https://github.com/snap-stanford/UCE) (1,280-dimensional) representations come from the official tools and are saved in the same format.

## Installation

```bash
git clone <this repository>
cd probing-fusion-trust
pip install -e .          # Python >= 3.9, PyTorch >= 2.0
```

## Quick start on synthetic data

This generates a small fake dataset in the expected format and runs the whole pipeline on CPU in a few minutes:

```bash
python scripts/make_synthetic_data.py --out data/synthetic
D=data/synthetic
for m in hemil genemlp contact mcat latemil; do
  python scripts/train.py --method $m --label_json $D/tasks/subtype.json \
      --image_dir $D/embeddings/image/toy_fm --omics $D/embeddings/omics/toy_pca_32.parquet \
      --epochs 15
done
python scripts/run_conformal.py --runs_root outputs/runs --save_sets
python scripts/summarize_results.py --runs_root outputs/runs --roc
```

## Usage

**1. Train a model.** There is one command for all five methods. The defaults are the paper's hyperparameters for each method (see [`pft/training.py`](pft/training.py)), and any of them can be overridden from the command line:

```bash
python scripts/train.py --method {hemil,genemlp,contact,mcat,latemil} \
    --label_json data/tasks/bc_loh.json \
    --image_dir data/embeddings/image/conch_v1.5 \
    --omics data/embeddings/omics/bc_pca_2000.parquet
```

Each run writes `outputs/runs/<method>/<image FM>/<omics encoder>/<task>/`, containing the best checkpoint, the training curves, `metrics.json` (accuracy, AUC, macro-F1), and the per-case softmax probabilities for the validation, calibration and test splits.

**2. Conformal prediction**: see the next section.

```bash
python scripts/run_conformal.py --runs_root outputs/runs --alphas 0.05 0.1 0.2
```

**3. Summary tables and ROC curves:**

```bash
python scripts/summarize_results.py --runs_root outputs/runs --roc
```

[`scripts/run_benchmark.sh`](scripts/run_benchmark.sh) runs the full grid (every method × FM × omics encoder × task) followed by steps 2 and 3.

| Method | Input | Description | Key settings |
|---|---|---|---|
| `hemil` | image | Gated-attention MIL ([Ilse et al., 2018](https://arxiv.org/abs/1802.04712)) | lr 1e-4, wd 1e-3, dropout 0.4, best val. accuracy |
| `genemlp` | omics | MLP 512-256-128 | lr 1e-4, wd 1e-4, 200 epochs, batch 32 |
| `contact` | both | Omics vector concatenated to every tile, MLP, gated-attention MIL | lr 1e-5, wd 1e-2, label smoothing 0.1, best val. loss |
| `mcat` | both | Co-attention transformer between tiles and omics tokens ([Chen et al., 2021](https://arxiv.org/abs/2109.03229)), then MIL | lr 3e-5, wd 1e-2, 2 layers, 8 heads, 8 omics tokens |
| `latemil` | both | DS-MIL image logits + omics MLP logits, weighted 0.5/0.5 ([Naidoo et al., 2024](https://proceedings.mlr.press/v254/naidoo24a.html)) | lr 2e-4 (image) / 2e-3 (omics), best val. AUC |

## Conformal prediction

A classifier's top-1 label gives no indication of when it might be wrong. **Split conformal prediction** ([Vovk et al., 2005](https://link.springer.com/book/10.1007/b106715); see [Angelopoulos & Bates, 2021](https://arxiv.org/abs/2107.07511) for an introduction) wraps any trained classifier and outputs a *set* of labels $\mathcal{C}(x)$ with the finite-sample guarantee

$$P\big(y \in \mathcal{C}(x)\big) \ge 1 - \alpha,$$

which holds without assumptions about the model or the data distribution, as long as calibration and test cases are exchangeable. The implementation is [`pft/conformal.py`](pft/conformal.py):

1. **Nonconformity score** on each calibration case: $s_i = 1 - \hat p(y_i \mid x_i)$, one minus the softmax probability of the true class.
2. **Threshold**: $\hat q$ is the $\lceil (n+1)(1-\alpha) \rceil / n$ empirical quantile of the $n$ calibration scores. The $(n+1)$ correction is what makes the guarantee hold for a finite $n$.
3. **Prediction set** for a test case: $\mathcal{C}(x) = \{c : 1 - \hat p(c \mid x) \le \hat q\}$, which is every class with probability at least $1-\hat q$.

The method uses only predicted probabilities, so [`scripts/run_conformal.py`](scripts/run_conformal.py) works on the `*_predictions.csv` files of any run, and no model needs to be loaded again. The calibration set is the task's `cal` split if there is one, and otherwise the validation split. The script reports:

- **coverage** and **coverage gap**: the fraction of test cases whose set contains the true label, and its difference from $1-\alpha$;
- **average set size** and **singleton rate**: how informative the sets are (small sets and many singletons are better);
- **rescue rate**: among wrong top-1 predictions, the fraction whose set still contains the truth;
- **ECE** (15 equal-width bins) and the multi-class **Brier score**, which measure how well calibrated the probabilities are and do not depend on α.

Large sets do not mean the method has failed: they show how hard the task is. In the paper, the NSCLC site tasks give sets of about 2.5 labels out of 3, which tells a clinician that the model cannot separate lung sub-regions reliably.

## Repository structure

```
pft/                      library
  data.py                 label files, tile-embedding bags, omics tables
  models.py               HEMIL, GeneMLP, CONTACT, MCAT, LateMIL
  training.py             shared training loop and the paper's hyperparameter presets
  metrics.py              accuracy, AUC (binary / macro one-vs-rest), F1
  conformal.py            split conformal prediction, ECE, Brier score
scripts/
  make_task_splits.py     case-label CSV -> per-task split files
  embed_omics_pca.py      PCA omics representation
  train.py                train and evaluate one method on one task
  run_conformal.py        conformal prediction over all runs
  summarize_results.py    result tables and ROC curves
  run_benchmark.sh        full experiment grid
  make_synthetic_data.py  toy dataset for testing
results/                  paper result tables (CSV)
assets/                   figures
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

Code released under the [MIT License](LICENSE). The pretrained foundation models used to extract embeddings are distributed by their authors under their own licenses.
