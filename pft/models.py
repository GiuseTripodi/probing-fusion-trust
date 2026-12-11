"""The five learning methods compared in the paper.

Unimodal
    HEMIL    gated-attention MIL over tile embeddings            (image only)
    GeneMLP  MLP over a case-level omics embedding               (omics only)
Multimodal
    CONTACT  omics vector concatenated to every tile -> MIL      (early fusion)
    MCAT     image/omics co-attention transformer -> MIL         (mid fusion)
    LateMIL  DS-MIL image logits + omics MLP logits, averaged    (late fusion)

Every model takes ``(img_tiles, omics)`` and returns a dict with ``logits``.
Bag-based models process one bag (``img_tiles: [n_tiles, dim]``) per call and
return ``[1, n_classes]``; GeneMLP takes a batch ``omics: [B, dim]``.
``model.loss(outputs, labels, criterion)`` gives the training loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Method(nn.Module):
    def loss(self, out, labels, criterion):
        return criterion(out["logits"], labels)

    def param_groups(self, lr, **_):
        return [{"params": self.parameters(), "lr": lr}]


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class GatedAttentionMIL(nn.Module):
    """Gated attention MIL pooling + classifier (Ilse et al., 2018)."""

    def __init__(self, in_dim, n_classes, hidden=256, attn_dim=256, dropout=0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.attn_V = nn.Linear(hidden, attn_dim)
        self.attn_U = nn.Linear(hidden, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, tiles):                       # [N, in_dim] -> [1, n_classes]
        h = self.proj(tiles)
        a = self.attn_w(torch.tanh(self.attn_V(h)) * torch.sigmoid(self.attn_U(h)))
        a = F.softmax(a, dim=0)
        return self.head((a * h).sum(dim=0, keepdim=True))


def mlp(in_dim, out_dim, hidden_dims=(512, 256, 128), dropout=0.2):
    layers, prev = [], in_dim
    for h in hidden_dims:
        layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


def _as_row(omics, ref):
    omics = omics.unsqueeze(0) if omics.dim() == 1 else omics
    return omics.to(device=ref.device, dtype=ref.dtype)


# --------------------------------------------------------------------------- #
# Unimodal
# --------------------------------------------------------------------------- #
class HEMIL(Method):
    def __init__(self, img_dim, n_classes, dropout=0.4):
        super().__init__()
        self.mil = GatedAttentionMIL(img_dim, n_classes, dropout=dropout)

    def forward(self, img, omics=None):
        return {"logits": self.mil(img)}


class GeneMLP(Method):
    def __init__(self, omics_dim, n_classes, hidden_dims=(512, 256, 128), dropout=0.2):
        super().__init__()
        self.net = mlp(omics_dim, n_classes, hidden_dims, dropout)

    def forward(self, img, omics):
        return {"logits": self.net(omics)}


# --------------------------------------------------------------------------- #
# Early / mid fusion: an encoder produces fused tile embeddings, then MIL
# --------------------------------------------------------------------------- #
class ConcatEncoder(nn.Module):
    """CONTACT: concat(tile, case omics) for each tile, then a 2-layer MLP."""

    def __init__(self, img_dim, omics_dim, out_dim, hidden=512, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim + omics_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim), nn.LayerNorm(out_dim), nn.GELU(), nn.Dropout(dropout),
        )

    def forward(self, tiles, omics):
        omics = _as_row(omics, tiles).expand(tiles.size(0), -1)
        return self.net(torch.cat([tiles, omics], dim=-1))


class _CoAttentionBlock(nn.Module):
    """Pre-norm block: tiles attend to omics tokens, omics tokens attend back, then FFNs."""

    def __init__(self, dim, heads, ffn_mult, dropout, attn_dropout):
        super().__init__()
        self.ln_img_q, self.ln_om_kv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.img_to_omics = nn.MultiheadAttention(dim, heads, dropout=attn_dropout, batch_first=True)
        self.ln_om_q, self.ln_img_kv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.omics_to_img = nn.MultiheadAttention(dim, heads, dropout=attn_dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        ffn = int(dim * ffn_mult)

        def ffn_block():
            return nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ffn, dim), nn.Dropout(dropout))

        self.ln_img_ffn, self.img_ffn = nn.LayerNorm(dim), ffn_block()
        self.ln_om_ffn, self.om_ffn = nn.LayerNorm(dim), ffn_block()

    def forward(self, img, om):
        kv = self.ln_om_kv(om)
        img = img + self.drop(self.img_to_omics(self.ln_img_q(img), kv, kv, need_weights=False)[0])
        kv = self.ln_img_kv(img)
        om = om + self.drop(self.omics_to_img(self.ln_om_q(om), kv, kv, need_weights=False)[0])
        img = img + self.img_ffn(self.ln_img_ffn(img))
        om = om + self.om_ffn(self.ln_om_ffn(om))
        return img, om


class MCATEncoder(nn.Module):
    """MCAT-style co-attention between tile tokens and learned omics tokens
    (Chen et al., ICCV 2021). Outputs one fused embedding per tile."""

    def __init__(self, img_dim, omics_dim, out_dim, dim=512, layers=2, heads=8,
                 omics_tokens=8, ffn_mult=4.0, dropout=0.5, attn_dropout=0.1):
        super().__init__()
        self.dim, self.omics_tokens = dim, omics_tokens
        self.img_in = nn.Sequential(nn.Linear(img_dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout))
        self.omics_in = nn.Sequential(nn.Linear(omics_dim, omics_tokens * dim), nn.GELU(), nn.Dropout(dropout))
        self.img_mod = nn.Parameter(torch.zeros(1, 1, dim))       # modality embeddings
        self.omics_mod = nn.Parameter(torch.zeros(1, 1, dim))
        self.omics_pos = nn.Parameter(torch.zeros(1, omics_tokens, dim))  # token positions
        for p in (self.img_mod, self.omics_mod, self.omics_pos):
            nn.init.trunc_normal_(p, std=0.02)
        self.blocks = nn.ModuleList(
            _CoAttentionBlock(dim, heads, ffn_mult, dropout, attn_dropout) for _ in range(layers))
        self.out_norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(), nn.Dropout(dropout))

    def forward(self, tiles, omics):
        img = self.img_in(tiles).unsqueeze(0) + self.img_mod                     # [1, N, dim]
        om = self.omics_in(_as_row(omics, tiles)).view(1, self.omics_tokens, self.dim)
        om = om + self.omics_mod + self.omics_pos                                 # [1, T, dim]
        for blk in self.blocks:
            img, om = blk(img, om)
        return self.out(self.out_norm(img)).squeeze(0)                           # [N, out_dim]


class FusionMIL(Method):
    """Fusion encoder (CONTACT or MCAT) followed by gated-attention MIL."""

    def __init__(self, encoder, fused_dim, n_classes, dropout=0.5):
        super().__init__()
        self.encoder = encoder
        self.mil = GatedAttentionMIL(fused_dim, n_classes, dropout=dropout)

    def forward(self, img, omics):
        return {"logits": self.mil(self.encoder(img, omics))}


# --------------------------------------------------------------------------- #
# Late fusion
# --------------------------------------------------------------------------- #
class DSMIL(nn.Module):
    """Dual-stream MIL (Li et al., CVPR 2021) as used in SurvivMIL."""

    def __init__(self, img_dim, n_classes):
        super().__init__()
        self.instance_fc = nn.Linear(img_dim, n_classes)
        self.q = nn.Sequential(nn.Linear(img_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.Tanh())
        self.bag_conv = nn.Conv1d(n_classes, n_classes, kernel_size=img_dim)

    def forward(self, tiles):
        inst = self.instance_fc(tiles)                                   # [N, C]
        crit = tiles[inst.argmax(dim=0)]                                  # critical tile per class
        q, q_crit = self.q(tiles), self.q(crit)
        attn = F.softmax(q @ q_crit.T / q.shape[1] ** 0.5, dim=0)       # [N, C]
        bag = (attn.T @ tiles).unsqueeze(0)                              # [1, C, dim]
        return inst, self.bag_conv(bag).view(1, -1)


class LateMIL(Method):
    """SurvivMIL-style late fusion (Naidoo et al., 2024):
    logits = w * DS-MIL(image) + (1 - w) * MLP(omics)."""

    def __init__(self, img_dim, omics_dim, n_classes, fusion_weight=0.5,
                 omics_hidden_dims=(512, 256, 128), dropout=0.2):
        super().__init__()
        self.w = float(fusion_weight)
        self.wsi = DSMIL(img_dim, n_classes)
        self.omics = mlp(omics_dim, n_classes, omics_hidden_dims, dropout)

    def forward(self, img, omics):
        inst, wsi_logits = self.wsi(img)
        om_logits = self.omics(_as_row(omics, img))
        return {"logits": self.w * wsi_logits + (1 - self.w) * om_logits,
                "instance_logits": inst, "wsi_logits": wsi_logits, "omics_logits": om_logits}

    def loss(self, out, labels, criterion):
        """0.5 * (CE(bag) + CE(max-instance)) + CE(omics), as in SurvivMIL."""
        max_inst = out["instance_logits"].max(dim=0).values.unsqueeze(0)
        return (0.5 * (criterion(out["wsi_logits"], labels) + criterion(max_inst, labels))
                + criterion(out["omics_logits"], labels))

    def param_groups(self, lr, lr_omics=None, **_):
        return [{"params": self.wsi.parameters(), "lr": lr},
                {"params": self.omics.parameters(), "lr": lr_omics or lr}]


# --------------------------------------------------------------------------- #
def build_model(method, n_classes, img_dim=None, omics_dim=None, cfg=None):
    cfg = cfg or {}
    if method == "hemil":
        return HEMIL(img_dim, n_classes, dropout=cfg["dropout"])
    if method == "genemlp":
        return GeneMLP(omics_dim, n_classes, cfg["hidden_dims"], cfg["dropout"])
    if method == "contact":
        out_dim = img_dim + omics_dim
        enc = ConcatEncoder(img_dim, omics_dim, out_dim, cfg["fusion_hidden"], cfg["dropout"])
        return FusionMIL(enc, out_dim, n_classes, cfg["dropout"])
    if method == "mcat":
        out_dim = max(img_dim, omics_dim)
        enc = MCATEncoder(img_dim, omics_dim, out_dim, dim=cfg["fusion_hidden"],
                          layers=cfg["mcat_layers"], heads=cfg["mcat_heads"],
                          omics_tokens=cfg["omics_tokens"], dropout=cfg["dropout"],
                          attn_dropout=cfg["attn_dropout"])
        return FusionMIL(enc, out_dim, n_classes, cfg["dropout"])
    if method == "latemil":
        return LateMIL(img_dim, omics_dim, n_classes, cfg["fusion_weight"],
                       cfg["hidden_dims"], cfg["dropout"])
    raise ValueError(f"unknown method: {method}")
