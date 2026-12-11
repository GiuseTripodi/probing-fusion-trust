"""Shared training / evaluation loop for all five methods.

Hyperparameter presets reproduce the settings used for the paper (Appendix
B.2.2). Any of them can be overridden from the command line.
"""
from __future__ import annotations

import csv
import json
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import CaseDataset, collate, index_slides, load_omics, load_task
from .metrics import auc_score, classification_metrics
from .models import build_model

USES_IMAGE = {"hemil", "contact", "mcat", "latemil"}
USES_OMICS = {"genemlp", "contact", "mcat", "latemil"}

_COMMON = dict(epochs=100, batch_size=1, grad_accum=1, num_workers=4, seed=42,
               label_smoothing=0.0, max_grad_norm=0.0, omics_feature_dropout=0.0,
               min_delta=0.0, eta_min_ratio=0.0, class_weighted=True,
               lr_omics=None, hidden_dims=(512, 256, 128), fusion_hidden=512,
               mcat_layers=2, mcat_heads=8, omics_tokens=8, attn_dropout=0.1,
               fusion_weight=0.5)

PRESETS = {
    "hemil": dict(lr=1e-4, weight_decay=1e-3, dropout=0.4, patience=20,
                  grad_accum=8, monitor="val_acc"),
    "genemlp": dict(lr=1e-4, weight_decay=1e-4, dropout=0.2, patience=20, epochs=200,
                    batch_size=32, num_workers=0, monitor="val_acc"),
    "contact": dict(lr=1e-5, weight_decay=1e-2, dropout=0.5, patience=8, grad_accum=8,
                    label_smoothing=0.1, max_grad_norm=1.0, omics_feature_dropout=0.3,
                    monitor="val_loss", min_delta=1e-4),
    "mcat": dict(lr=3e-5, weight_decay=1e-2, dropout=0.5, patience=8, grad_accum=8,
                 label_smoothing=0.05, max_grad_norm=1.0, omics_feature_dropout=0.2,
                 monitor="val_loss", min_delta=1e-4),
    "latemil": dict(lr=2e-4, lr_omics=2e-3, weight_decay=1e-4, dropout=0.2,
                    patience=100, monitor="val_auc", min_delta=1e-4,
                    eta_min_ratio=1 / 50, class_weighted=False),
}


def config_for(method: str, overrides: dict | None = None) -> dict:
    cfg = {**_COMMON, **PRESETS[method], "method": method}
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return cfg


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# One pass over a loader
# --------------------------------------------------------------------------- #
def _forward_chunks(model, batch, device, omics_dropout=0.0):
    """Yield (outputs, labels, n) per bag, or once for a whole omics-only batch."""
    imgs, omics, labels, _ = batch
    if omics is not None:
        omics = omics.to(device)
        if omics_dropout > 0:
            omics = F.dropout(omics, p=omics_dropout, training=True)
    labels = labels.to(device)
    if imgs is None:
        yield model(None, omics), labels, len(labels)
        return
    for i, img in enumerate(imgs):
        om = omics[i] if omics is not None else None
        yield model(img.to(device), om), labels[i:i + 1], 1


def train_epoch(model, loader, criterion, optim, device, cfg):
    model.train()
    optim.zero_grad()
    total_loss, n_seen, pending = 0.0, 0, False

    def step():
        if cfg["max_grad_norm"] > 0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
        optim.step()
        optim.zero_grad()

    for it, batch in enumerate(loader):
        n_batch = len(batch[2])
        for out, y, n in _forward_chunks(model, batch, device, cfg["omics_feature_dropout"]):
            loss = model.loss(out, y, criterion)
            (loss * n / n_batch / cfg["grad_accum"]).backward()
            total_loss += loss.item() * n
            pending = True
        n_seen += n_batch
        if (it + 1) % cfg["grad_accum"] == 0:
            step()
            pending = False
    if pending:
        step()
    return total_loss / max(n_seen, 1)


@torch.no_grad()
def predict(model, loader, criterion, device):
    """Return mean loss, labels, softmax probabilities and case ids."""
    model.eval()
    total_loss, labels, probs, case_ids = 0.0, [], [], []
    for batch in loader:
        for out, y, n in _forward_chunks(model, batch, device):
            total_loss += model.loss(out, y, criterion).item() * n
            probs.append(torch.softmax(out["logits"], dim=-1).cpu().numpy())
            labels.append(y.cpu().numpy())
        case_ids += batch[3]
    labels = np.concatenate(labels) if labels else np.zeros(0, int)
    probs = np.concatenate(probs) if probs else np.zeros((0, 0))
    return total_loss / max(len(labels), 1), labels, probs, case_ids


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #
def save_predictions(path, case_ids, labels, probs, id2label):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "y_true", "y_pred"] + [f"prob_{i}" for i in range(probs.shape[1])])
        for cid, y, p in zip(case_ids, labels, probs):
            w.writerow([cid, int(y), int(p.argmax())] + [f"{v:.6f}" for v in p])


def save_history(hist, out_dir):
    keys = list(hist)
    with open(os.path.join(out_dir, "history.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch"] + keys)
        for i, row in enumerate(zip(*hist.values()), 1):
            w.writerow([i] + list(row))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["train_loss"], label="train")
    ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title("loss")
    ax[1].plot(hist["val_acc"], label="val acc")
    ax[1].plot(hist["val_auc"], label="val AUC")
    ax[1].set_title("validation")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "curves.png"), dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #
def run(cfg: dict) -> dict:
    """Train one (method, task, embeddings) configuration and write its outputs."""
    method, out_dir = cfg["method"], cfg["out_dir"]
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    if os.path.exists(os.path.join(out_dir, "metrics.json")) and not cfg.get("overwrite"):
        print(f"[skip] finished run found in {out_dir} (use --overwrite to retrain)")
        return json.load(open(os.path.join(out_dir, "metrics.json")))
    os.makedirs(out_dir, exist_ok=True)
    set_seed(cfg["seed"])

    task = load_task(cfg["label_json"])
    label2id = task["label2id"]
    id2label = {v: k for k, v in label2id.items()}
    n_classes = len(label2id)

    slides = index_slides(cfg["image_dir"], cfg["case_id_regex"]) if method in USES_IMAGE else None
    omics, _ = load_omics(cfg["omics"]) if method in USES_OMICS else (None, None)
    datasets = {s: CaseDataset(task[s], s, slides, omics)
                for s in ("train", "val", "cal", "test") if task[s]}
    print("[data] " + " | ".join(f"{s}: {len(d)}" for s, d in datasets.items()))
    if not len(datasets["train"]):
        raise RuntimeError("no training cases matched the embeddings; check case ids")

    img0, om0, _, _ = datasets["train"][0]
    img_dim = img0.shape[-1] if img0 is not None else None
    omics_dim = om0.shape[-1] if om0 is not None else None

    loaders = {s: DataLoader(d, batch_size=cfg["batch_size"], shuffle=(s == "train"),
                             num_workers=cfg["num_workers"], collate_fn=collate)
               for s, d in datasets.items()}

    model = build_model(method, n_classes, img_dim, omics_dim, cfg).to(device)
    weights = None
    if cfg["class_weighted"]:
        counts = datasets["train"].case_label_counts(n_classes)
        weights = torch.tensor(counts.sum() / (n_classes * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg["label_smoothing"])
    optim = torch.optim.AdamW(model.param_groups(cfg["lr"], lr_omics=cfg["lr_omics"]),
                              weight_decay=cfg["weight_decay"])
    eta_min = cfg["eta_min_ratio"] * min(g["lr"] for g in optim.param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=cfg["epochs"], eta_min=eta_min)

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**cfg, "img_dim": img_dim, "omics_dim": omics_dim,
                   "label2id": label2id, "device": device}, f, indent=2, default=str)

    # ---- training with early stopping on the monitored validation metric ----
    hist = {k: [] for k in ("train_loss", "val_loss", "val_acc", "val_auc")}
    best_score, best_epoch, bad_epochs = -float("inf"), 0, 0
    ckpt = os.path.join(out_dir, "best.pt")
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        tr_loss = train_epoch(model, loaders["train"], criterion, optim, device, cfg)
        va_loss, y, p, _ = predict(model, loaders["val"], criterion, device)
        va_acc, va_auc = float((p.argmax(1) == y).mean()), auc_score(y, p)
        sched.step()
        for k, v in zip(hist, (tr_loss, va_loss, va_acc, va_auc)):
            hist[k].append(v)
        print(f"[ep {epoch:03d}] train_loss {tr_loss:.4f} | val_loss {va_loss:.4f} "
              f"acc {va_acc:.4f} auc {va_auc:.4f} | {time.time() - t0:.1f}s")

        score = {"val_acc": va_acc, "val_loss": -va_loss,
                 "val_auc": va_auc if not np.isnan(va_auc) else -va_loss}[cfg["monitor"]]
        if score > best_score + cfg["min_delta"]:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                        "label2id": label2id, "img_dim": img_dim, "omics_dim": omics_dim,
                        "config": {k: v for k, v in cfg.items() if k != "device"}}, ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print(f"[early stop] no {cfg['monitor']} improvement for {cfg['patience']} epochs")
                break
    save_history(hist, out_dir)

    # ---- evaluate the best checkpoint; probabilities feed conformal prediction ----
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"])
    results = {"method": method, "best_epoch": best_epoch, "monitor": cfg["monitor"]}
    for split in ("val", "cal", "test"):
        if split not in loaders:
            continue
        _, y, p, cids = predict(model, loaders[split], criterion, device)
        save_predictions(os.path.join(out_dir, f"{split}_predictions.csv"), cids, y, p, id2label)
        results[split] = classification_metrics(y, p)
        print(f"[{split}] " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                         for k, v in results[split].items()))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[done] outputs in {out_dir}")
    return results
