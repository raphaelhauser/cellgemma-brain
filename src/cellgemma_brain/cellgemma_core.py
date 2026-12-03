"""Shared CellGemma prompt construction, DEG token parsing, Stage 2 decoder, and evaluation metrics."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import safetensors.torch
import torch
from scipy import stats
from torch import nn

MODEL_ID = "google/cellgemma-e4b"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

MEAN_GLOBAL_TASK_ONE_HOT = [0.0] * 7 + [1.0]

HOMEOSTATIC_MARKERS = [
    "P2RY12",
    "TMEM119",
    "CX3CR1",
    "SALL1",
    "CSF1R",
    "HEXB",
    "TREM2",
    "C1QA",
    "C1QB",
    "C1QC",
    "AIF1",
    "ITGAM",
    "SLC2A5",
    "GPR34",
    "OLFML3",
]


class ExpressionDecoder(nn.Module):
    """Official CellGemma Stage 2 MLP decoder predicting expression change relative to baseline."""

    def __init__(self, input_dim: int, hidden_dims: List[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: List[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder_from_dir(assets_dir: Path, name: str) -> Tuple[ExpressionDecoder, Dict[str, float]]:
    """Load ExpressionDecoder weights and global mean deltas from local assets directory."""
    dec_dir = assets_dir / "decoders" / name
    with open(dec_dir / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    state = safetensors.torch.load_file(str(dec_dir / "model.safetensors"))
    decoder.load_state_dict(state)
    decoder.eval()
    with open(dec_dir / "mean_delta_global.json", encoding="utf-8") as f:
        mean_deltas = {k.upper(): float(v) for k, v in json.load(f).items()}
    return decoder, mean_deltas


def compute_mean_shift_baseline(
    genes: Sequence[str], ctrl_expr: np.ndarray, mean_deltas: Dict[str, float]
) -> np.ndarray:
    """Compute non-negative mean-shift baseline expression vector."""
    mean_vec = np.array([mean_deltas.get(g, 0.0) for g in genes], dtype=np.float32)
    return np.maximum(0.0, ctrl_expr + mean_vec)


def top_genes(v: np.ndarray, genes: Sequence[str], k: int = 1000) -> str:
    """Format the top-k expressed genes (>0), highest first, as a space-separated string."""
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(
    perturbation_text: str, genes: Sequence[str], ctrl_expr: np.ndarray, baseline: np.ndarray
) -> str:
    """Build exact CellGemma Stage 1 user prompt."""
    return (
        f"{PREAMBLE}\n\n{perturbation_text.strip()}\n\n"
        f"Source: {top_genes(ctrl_expr, genes)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes)}\n"
        "Target: "
    )


def wrap_gemma4_turn(prompt: str) -> str:
    """Wrap prompt in exact Gemma 4 user/model turn tags without thinking mode."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def format_crispri_perturbation_text(
    target_gene: str,
    kg_sentences: Dict[str, str],
    cell_context: str = "",
    modality: str = "CRISPRi knockdown",
) -> str:
    """Format the official google/cellgemma-e4b genetic perturbation block.

    CRISPRi -> "Gene knockdown: <kg sentence>", CRISPRa -> "Gene activation: <kg sentence>".
    Falls back to the raw target name (e.g. "Non-Targeting") when no KG sentence exists.
    ``cell_context`` is accepted for backward compatibility but not emitted (not in the official format).
    """
    prefix = "Gene activation" if "crispra" in modality.lower() or "activation" in modality.lower() else "Gene knockdown"
    desc = kg_sentences.get(target_gene.upper(), "").strip()
    return f"{prefix}: {desc}" if desc else f"{prefix}: {target_gene}"


def parse_genes(text: str, gene_to_idx: Dict[str, int]) -> Tuple[List[str], List[str], int]:
    """Split generated text into valid ordered (up_genes, down_genes, n_invalid_tokens)."""
    tokens = text.strip().split()
    up: List[str] = []
    down: List[str] = []
    seen_up = set()
    seen_down = set()
    n_invalid = 0
    for tok in tokens:
        if tok.startswith("+") and len(tok) > 1:
            g = tok[1:].upper()
            if g in gene_to_idx:
                if g not in seen_up:
                    up.append(g)
                    seen_up.add(g)
            else:
                n_invalid += 1
        elif tok.startswith("-") and len(tok) > 1:
            g = tok[1:].upper()
            if g in gene_to_idx:
                if g not in seen_down:
                    down.append(g)
                    seen_down.add(g)
            else:
                n_invalid += 1
        else:
            n_invalid += 1
    return up, down, n_invalid


def reconstruct_expression(
    up: Sequence[str],
    down: Sequence[str],
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Stage 2 ExpressionDecoder to get (predicted_expr, total_delta, residual_vec)."""
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    if up or down:
        features = []
        ctrl_vals = []
        indices = []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx.get(g)
                if idx is None:
                    continue
                features.append(
                    [is_up, float(rank), float(len(up)), float(len(down))] + MEAN_GLOBAL_TASK_ONE_HOT
                )
                ctrl_vals.append(float(baseline[idx]))
                indices.append(idx)
        if features:
            with torch.no_grad():
                deltas = decoder(
                    torch.tensor(features, dtype=torch.float32),
                    torch.tensor(ctrl_vals, dtype=torch.float32),
                )
            residual_vec[indices] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    total_delta = predicted_expr - ctrl_expr
    return predicted_expr, total_delta, residual_vec


def compute_signed_score(
    up: Sequence[str], down: Sequence[str], gt_up: Iterable[str], gt_dn: Iterable[str]
) -> float:
    """Rank-weighted signed agreement score between predicted (+/-) genes and ground-truth DEGs."""
    gu = set(gt_up)
    gd = set(gt_dn)
    score = 0.0
    for r, g in enumerate(up):
        w = 1.0 / math.log2(r + 2.0)
        if g in gu:
            score += w
        elif g in gd:
            score -= w
    for r, g in enumerate(down):
        w = 1.0 / math.log2(r + 2.0)
        if g in gd:
            score += w
        elif g in gu:
            score -= w
    return float(score)


def perm_z(
    obs: float,
    n_up: int,
    n_dn: int,
    vocab: np.ndarray,
    gt_up: Iterable[str],
    gt_dn: Iterable[str],
    cache: Optional[dict] = None,
    rng: Optional[np.random.Generator] = None,
    n_perm: int = 1000,
) -> Tuple[float, float]:
    """Calibration Z-score and empirical p-value via length-matched random gene permutations."""
    if n_up + n_dn == 0 or len(vocab) < max(1, n_up + n_dn):
        return 0.0, 1.0
    if rng is None:
        rng = np.random.default_rng(42)
    gu = set(gt_up)
    gd = set(gt_dn)
    key = (n_up, n_dn, len(vocab), id(gt_up), id(gt_dn))
    if cache is not None and key in cache:
        null = cache[key]
    else:
        w_up = 1.0 / np.log2(np.arange(n_up) + 2.0) if n_up > 0 else np.array([])
        w_dn = 1.0 / np.log2(np.arange(n_dn) + 2.0) if n_dn > 0 else np.array([])
        sign_vec = np.array([1 if g in gu else (-1 if g in gd else 0) for g in vocab], dtype=np.float64)
        null = np.empty(n_perm, dtype=np.float64)
        total = n_up + n_dn
        for p in range(n_perm):
            idx = rng.choice(len(vocab), size=total, replace=False)
            vals = sign_vec[idx]
            s = float(np.dot(vals[:n_up], w_up)) if n_up > 0 else 0.0
            if n_dn > 0:
                s -= float(np.dot(vals[n_up:], w_dn))
            null[p] = s
        if cache is not None:
            cache[key] = null
    sd = float(np.std(null))
    z = (obs - float(np.mean(null))) / (sd if sd > 1e-12 else 1.0)
    pval = float((np.sum(null >= obs) + 1.0) / (len(null) + 1.0))
    return float(z), pval


def directional_sign_accuracy(up: Sequence[str], down: Sequence[str], lfc_map: Dict[str, float]) -> float:
    """Fraction of predicted DEGs matching ground-truth log2FC sign (among non-zero targets)."""
    n_match, n_eval = 0, 0
    for g in up:
        val = lfc_map.get(g, 0.0)
        if val != 0.0:
            n_eval += 1
            n_match += int(val > 0.0)
    for g in down:
        val = lfc_map.get(g, 0.0)
        if val != 0.0:
            n_eval += 1
            n_match += int(val < 0.0)
    return float(n_match / max(1, n_eval))


def residual_metrics(
    pred_delta: np.ndarray, true_lfc: np.ndarray, mean_delta: np.ndarray
) -> Dict[str, float]:
    """Compute Stage 2 total correlation and residual correlation above mean-shift prior."""
    def _safe_corr(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return 0.0, 0.0
        sp = float(stats.spearmanr(a, b).statistic)
        pe = float(stats.pearsonr(a, b).statistic)
        return (0.0 if np.isnan(sp) else sp), (0.0 if np.isnan(pe) else pe)

    s2_sp, s2_pe = _safe_corr(pred_delta, true_lfc)
    res_sp, res_pe = _safe_corr(pred_delta - mean_delta, true_lfc - mean_delta)
    ms_sp, ms_pe = _safe_corr(mean_delta, true_lfc)
    return {
        "stage2_spearman": s2_sp,
        "stage2_pearson": s2_pe,
        "residual_spearman": res_sp,
        "residual_pearson": res_pe,
        "mean_shift_spearman": ms_sp,
        "mean_shift_pearson": ms_pe,
    }


def zero_expr_leakage(up: Sequence[str], down: Sequence[str], ctrl_map: Dict[str, float]) -> float:
    """Fraction of predicted DEGs whose baseline expression in the target cell state is zero."""
    degs = list(up) + list(down)
    if not degs:
        return 0.0
    zeros = sum(1 for g in degs if ctrl_map.get(g, 0.0) <= 0.0)
    return float(zeros / len(degs))


def homeostatic_hit_rate(up: Sequence[str], down: Sequence[str]) -> float:
    """Fraction of canonical microglial homeostatic markers present in predicted DEGs."""
    degs = set(up) | set(down)
    hits = sum(1 for m in HOMEOSTATIC_MARKERS if m in degs)
    return float(hits / len(HOMEOSTATIC_MARKERS))
