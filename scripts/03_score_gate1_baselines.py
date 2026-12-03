"""Score Gate 1 baselines (Mean-Shift, 5-fold CV Ridge, Zero-Shot CellGemma, NTC-Calibrated CellGemma).

Every model is graded twice, without target leakage:
  * total:    predicted log2FC vs. true_lfc
  * residual: (prediction - ref) vs. (true_lfc - ref), where ref is the strictly out-of-fold cohort
              mean shift for the scored target (its own log2FC is excluded), clipped exactly as in
              the oof_cohort_baseline prompt: ref = max(0, ntc + oof_mean) - ntc.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from scipy import stats
from sklearn.model_selection import KFold, LeaveOneOut

from cellgemma_brain.cellgemma_core import (
    compute_mean_shift_baseline,
    compute_signed_score,
    directional_sign_accuracy,
    homeostatic_hit_rate,
    load_decoder_from_dir,
    perm_z,
    reconstruct_expression,
    zero_expr_leakage,
)


def build_target_features(targets: List[str], kg_sentences: Dict[str, str], ntc_expr: np.ndarray, gene_to_idx: Dict[str, int]) -> np.ndarray:
    """Build non-leaking target representations from KG text + NTC baseline expression stats."""
    docs = [kg_sentences.get(t.upper(), t) for t in targets]
    n_comp = max(2, min(64, len(targets) - 1))
    vec = TfidfVectorizer(max_features=2048, stop_words="english")
    tfidf = vec.fit_transform(docs)
    if tfidf.shape[1] > 2 and n_comp >= 2:
        svd = TruncatedSVD(n_components=min(n_comp, tfidf.shape[1] - 1), random_state=42)
        text_feats = svd.fit_transform(tfidf)
    else:
        text_feats = tfidf.toarray()
    expr_feat = np.array([[float(ntc_expr[gene_to_idx[t]]) if t in gene_to_idx else 0.0] for t in targets], dtype=np.float32)
    return np.hstack([text_feats, expr_feat])


def run_cv_ridge(x_feats: np.ndarray, y_lfc: np.ndarray) -> np.ndarray:
    """Predict held-out perturbation log2FC vectors via strict perturbation-level cross-validation."""
    n = len(x_feats)
    oof = np.zeros_like(y_lfc, dtype=np.float32)
    if n < 3:
        return oof
    splitter = KFold(n_splits=5, shuffle=True, random_state=42) if n >= 10 else LeaveOneOut()
    alphas = np.logspace(0, 4, 9)
    for tr, te in splitter.split(x_feats):
        model = RidgeCV(alphas=alphas)
        model.fit(x_feats[tr], y_lfc[tr])
        oof[te] = model.predict(x_feats[te]).astype(np.float32)
    return oof


MODEL_ORDER = [
    "Mean-Shift Baseline",
    "Ridge/Linear (Perturb-CV)",
    "CellGemma Zero-Shot (k562_baseline)",
    "CellGemma Calibrated (k562_baseline)",
    "CellGemma Zero-Shot (oof_cohort_baseline)",
    "CellGemma Calibrated (oof_cohort_baseline)",
]
BASELINE_MODES = ("k562_baseline", "oof_cohort_baseline")
ACTIVE_MIN_SIG = 100
METRIC_COLS = [
    "n_deg",
    "total_concordance_z",
    "total_sign_accuracy",
    "stage2_spearman",
    "stage2_pearson",
    "residual_concordance_z",
    "residual_sign_accuracy",
    "residual_spearman",
    "residual_pearson",
    "zero_expr_leakage",
    "homeostatic_hit_rate",
]
# Validated categorical palette (dataviz reference instance, light mode), fixed order by model.
PALETTE = dict(zip(MODEL_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))


def safe_corr(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """Spearman / Pearson that return 0.0 when either vector is constant (e.g. a zero residual)."""
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0, 0.0
    sp = float(stats.spearmanr(a, b).statistic)
    pe = float(stats.pearsonr(a, b).statistic)
    return (0.0 if np.isnan(sp) else sp), (0.0 if np.isnan(pe) else pe)


def top_lists(vec: np.ndarray, genes: Sequence[str], k: int = 150) -> Tuple[List[str], List[str]]:
    """Top-k positive (up) and top-k negative (down) genes of a signed vector."""
    order = np.argsort(vec)
    up = [genes[i] for i in order[::-1][:k] if vec[i] > 0]
    dn = [genes[i] for i in order[:k] if vec[i] < 0]
    return up, dn


def oof_reference(lfc_mat: np.ndarray, idx_t: int, ntc_expr: np.ndarray, genes: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (oof_mean, ref, bvec) for target idx_t.

    bvec is the exact oof_cohort_baseline prompt baseline; ref = bvec - ntc_expr is its clipped mean-shift delta.
    """
    n_tgt = lfc_mat.shape[0]
    oof_mean = (np.sum(lfc_mat, axis=0) - lfc_mat[idx_t]) / float(max(1, n_tgt - 1))
    oof_map = {g: float(v) for g, v in zip(genes, oof_mean)}
    bvec = compute_mean_shift_baseline(genes, ntc_expr, oof_map)
    return oof_mean.astype(np.float32), (bvec - ntc_expr).astype(np.float32), bvec


def target_truth(true_lfc: np.ndarray, ref: np.ndarray, genes: Sequence[str]) -> dict:
    """Per-target ground truth for total and residual grading.

    Built once per target and kept alive while that target is scored, because perm_z caches its null
    distribution keyed on id() of the GT collections (transient lists could get recycled ids).
    """
    true_res = true_lfc - ref
    gt_up, gt_dn = top_lists(true_lfc, genes)
    rgt_up, rgt_dn = top_lists(true_res, genes)
    return {
        "true_lfc": true_lfc,
        "true_res": true_res,
        "gt": (gt_up, gt_dn),
        "rgt": (rgt_up, rgt_dn),
        "lfc_map": {g: float(v) for g, v in zip(genes, true_lfc)},
        "res_map": {g: float(v) for g, v in zip(genes, true_res)},
        "caches": ({}, {}),
    }


def score_model(
    up: Sequence[str],
    dn: Sequence[str],
    pred_total: np.ndarray,
    true_lfc: np.ndarray,
    ref: np.ndarray,
    genes: Sequence[str],
    ctrl_map: Dict[str, float],
    res_lists: Optional[Tuple[Sequence[str], Sequence[str]]] = None,
    zero_residual: bool = False,
    rng: Optional[np.random.Generator] = None,
    truth: Optional[dict] = None,
) -> Dict[str, float]:
    """Separated total vs. leak-free residual metrics for one (model, target).

    up/dn: the model's Stage 1 gene lists (graded against top-150 of true_lfc and of true_lfc - ref).
    res_lists: optional separate lists for residual grading (Ridge: top-150 of its pred - ref).
    zero_residual: the model carries no perturbation-specific signal (Mean-Shift) -> residual metrics 0.
    """
    rng = rng if rng is not None else np.random.default_rng(42)
    tt = truth if truth is not None else target_truth(true_lfc, ref, genes)
    c_tot, c_res = tt["caches"]
    gene_arr = np.asarray(genes)
    true_res = tt["true_res"]
    gt_up, gt_dn = tt["gt"]
    rgt_up, rgt_dn = tt["rgt"]
    lfc_map, res_map = tt["lfc_map"], tt["res_map"]

    sc = compute_signed_score(up, dn, gt_up, gt_dn)
    tz, _ = perm_z(sc, len(up), len(dn), gene_arr, gt_up, gt_dn, c_tot, rng)
    s2_sp, s2_pe = safe_corr(pred_total, true_lfc)
    out = {
        "n_deg": len(up) + len(dn),
        "total_concordance_z": tz,
        "total_sign_accuracy": directional_sign_accuracy(up, dn, lfc_map),
        "stage2_spearman": s2_sp,
        "stage2_pearson": s2_pe,
        "zero_expr_leakage": zero_expr_leakage(up, dn, ctrl_map),
        "homeostatic_hit_rate": homeostatic_hit_rate(up, dn),
    }
    if zero_residual:
        out.update(residual_concordance_z=0.0, residual_sign_accuracy=np.nan, residual_spearman=0.0, residual_pearson=0.0)
        return out
    ru, rd = res_lists if res_lists is not None else (up, dn)
    rsc = compute_signed_score(ru, rd, rgt_up, rgt_dn)
    rz, _ = perm_z(rsc, len(ru), len(rd), gene_arr, rgt_up, rgt_dn, c_res, rng)
    r_sp, r_pe = safe_corr(pred_total - ref, true_res)
    out.update(
        residual_concordance_z=rz,
        residual_sign_accuracy=(directional_sign_accuracy(ru, rd, res_map) if ru or rd else np.nan),
        residual_spearman=r_sp,
        residual_pearson=r_pe,
    )
    return out


def aggregate(df: pd.DataFrame, by: List[str]) -> pd.DataFrame:
    agg = {"n_targets": ("target", "count"), "mean_n_sig_fdr05": ("n_sig_fdr05", "mean")}
    agg.update({c: (c, "mean") for c in METRIC_COLS})
    out = df.groupby(by, as_index=False).agg(**agg)
    out["model"] = pd.Categorical(out["model"], MODEL_ORDER, ordered=True)
    return out.sort_values(by).reset_index(drop=True).round(4)


def plot_scoreboard(sb: pd.DataFrame, fig_dir: Path, title_suffix: str = "") -> None:
    sns.set_theme(style="whitegrid", font_scale=0.92)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    models = [m for m in MODEL_ORDER if m in set(sb["model"].astype(str))]
    data = sb.assign(model=sb["model"].astype(str))
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=300)
    panels = [
        ("residual_spearman", "A. Perturbation-Specific Residual Spearman\n(Pred - OOF mean vs. True - OOF mean)", "Mean Residual Spearman rho", 0.0, "--"),
        ("residual_sign_accuracy", "B. Residual DEG Sign Accuracy (chance = 0.50)\n(Mean-Shift has no residual DEGs: no bar)", "Mean Residual Sign Accuracy", 0.5, ":"),
    ]
    for ax, (col, title, ylabel, ref_y, ls) in zip(axes, panels):
        sns.barplot(data=data, x="cohort_id", y=col, hue="model", hue_order=models, palette=PALETTE,
                    ax=ax, errorbar=None, saturation=1.0, edgecolor="white", linewidth=1.0)
        ax.axhline(ref_y, color="#222222", linestyle=ls, lw=0.9)
        ax.set_title(title + title_suffix, fontweight="bold", loc="left")
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=20)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    axes[1].set_ylim(0.0, 1.0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[m]) for m in models]
    fig.legend(handles, models, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(fig_dir / "fig1_gate1_scoreboard.png", bbox_inches="tight", dpi=300)
    fig.savefig(fig_dir / "fig1_gate1_scoreboard.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    default_root = Path(os.environ.get("SCRATCH", ".")) / "cellgemma-brain" / "data" if os.environ.get("SCRATCH") else Path("data")
    parser = argparse.ArgumentParser(description="Score BrainPerturbBench Gate 1 baselines and plot scoreboard.")
    parser.add_argument("--data-root", type=Path, default=default_root)
    parser.add_argument("--predictions", type=Path, default=Path("results/gate1_predictions.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)

    assets_dir = args.data_root / "cellgemma_assets"
    proc_dir = args.data_root / "processed"

    with open(assets_dir / "kg_sentences.json", encoding="utf-8") as f:
        kg_sentences = {k.upper(): v for k, v in json.load(f).items()}
    dec_k562, k562_md = load_decoder_from_dir(assets_dir, "k562")
    cohort_index = json.loads((proc_dir / "cohort_index.json").read_text(encoding="utf-8"))

    qc_path = proc_dir / "qc_summary.csv"
    qc_df = pd.read_csv(qc_path) if qc_path.exists() else pd.DataFrame()
    if not qc_df.empty:
        qc_df.to_csv(args.out_dir / "qc_summary.csv", index=False)
    qc_sig = {(r.cohort_id, r.target): int(r.n_sig_fdr05) for r in qc_df.itertuples()} if not qc_df.empty else {}

    preds_raw = [json.loads(l) for l in open(args.predictions, encoding="utf-8") if l.strip()]
    pred_map = {(r["cohort_id"], r["baseline_mode"], r["target"]): r for r in preds_raw}

    rng = np.random.default_rng(42)
    rows: List[dict] = []
    ntc_audit: List[dict] = []
    clip_stats: List[dict] = []

    for cmeta in cohort_index:
        cid = cmeta["cohort_id"]
        cdir = Path(cmeta["path"])
        npz = np.load(cdir / "pseudobulks.npz")
        gt = json.loads((cdir / "ground_truth.json").read_text(encoding="utf-8"))

        genes = [str(g) for g in npz["genes"]]
        targets = [str(t) for t in npz["targets"]]
        ntc_expr = npz["ntc_expr"].astype(np.float32)
        lfc_mat = npz["lfc_matrix"].astype(np.float32)
        n_tgt = len(targets)
        if n_tgt < 2:
            continue

        gene_to_idx = {g: i for i, g in enumerate(genes)}
        ctrl_map = {g: float(v) for g, v in zip(genes, ntc_expr)}
        full_mean_map = {g: float(v) for g, v in zip(genes, np.mean(lfc_mat, axis=0))}

        x_feats = build_target_features(targets, kg_sentences, ntc_expr, gene_to_idx)
        ridge_oof = run_cv_ridge(x_feats, lfc_mat)

        k562_bvec = compute_mean_shift_baseline(genes, ntc_expr, k562_md)
        ntc_bvecs = {
            "k562_baseline": k562_bvec,
            "oof_cohort_baseline": compute_mean_shift_baseline(genes, ntc_expr, full_mean_map),
        }
        ntc_preds = {}
        for bmode, bvec in ntc_bvecs.items():
            nr = pred_map.get((cid, bmode, "Non-Targeting"))
            if nr is None:
                continue
            _, _, n_res = reconstruct_expression(nr["up_genes"], nr["down_genes"], genes, ntc_expr, bvec, dec_k562)
            ntc_preds[bmode] = (set(nr["up_genes"]), set(nr["down_genes"]), n_res)
            ntc_audit.append(
                {
                    "cohort_id": cid,
                    "baseline_mode": bmode,
                    "ntc_n_deg": len(nr["up_genes"]) + len(nr["down_genes"]),
                    "ntc_zero_expr_leakage": round(zero_expr_leakage(nr["up_genes"], nr["down_genes"], ctrl_map), 4),
                    "ntc_homeostatic_hit_rate": round(homeostatic_hit_rate(nr["up_genes"], nr["down_genes"]), 4),
                }
            )

        n_clip = 0
        for idx_t, tgt in enumerate(targets):
            true_lfc = lfc_mat[idx_t]
            oof_mean, ref, oof_bvec = oof_reference(lfc_mat, idx_t, ntc_expr, genes)
            n_clip += int(np.sum(np.abs(ref - oof_mean) > 1e-7))
            n_sig = gt["degs"].get(tgt, {}).get("n_sig_fdr05", qc_sig.get((cid, tgt), np.nan))
            truth = target_truth(true_lfc, ref, genes)
            base = {"cohort_id": cid, "target": tgt, "n_sig_fdr05": n_sig}

            def add(model: str, **kw) -> None:
                rows.append({**base, "model": model, **score_model(true_lfc=true_lfc, ref=ref, genes=genes,
                                                                   ctrl_map=ctrl_map, rng=rng, truth=truth, **kw)})

            # 1. Mean-Shift (strict OOF): prediction == ref, so its perturbation-specific residual is 0.
            ms_up, ms_dn = top_lists(ref, genes)
            add("Mean-Shift Baseline", up=ms_up, dn=ms_dn, pred_total=ref, zero_residual=True)

            # 2. Ridge (perturbation-level CV)
            rp = ridge_oof[idx_t]
            rg_up, rg_dn = top_lists(rp, genes)
            add("Ridge/Linear (Perturb-CV)", up=rg_up, dn=rg_dn, pred_total=rp, res_lists=top_lists(rp - ref, genes))

            # 3-6. CellGemma zero-shot and NTC-calibrated, per prompt baseline
            for bmode in BASELINE_MODES:
                r = pred_map.get((cid, bmode, tgt))
                if r is None:
                    continue
                bvec = k562_bvec if bmode == "k562_baseline" else oof_bvec
                up, dn = r["up_genes"], r["down_genes"]
                _, total_delta, _ = reconstruct_expression(up, dn, genes, ntc_expr, bvec, dec_k562)
                add(f"CellGemma Zero-Shot ({bmode})", up=up, dn=dn, pred_total=total_delta)

                if bmode in ntc_preds:
                    nu, nd, n_res = ntc_preds[bmode]
                    cu = [g for g in up if g not in nu]
                    cd = [g for g in dn if g not in nd]
                    # Subtract the NTC prompt's hallucinated residual; keep this target's prompt baseline.
                    add(f"CellGemma Calibrated ({bmode})", up=cu, dn=cd, pred_total=total_delta - n_res)
        clip_stats.append({"cohort_id": cid, "mean_genes_clipped_per_target": round(n_clip / n_tgt, 2), "n_genes": len(genes)})

    per_df = pd.DataFrame(rows)
    per_df.to_csv(args.out_dir / "gate1_per_perturbation.csv", index=False)
    active_df = per_df[per_df["n_sig_fdr05"] >= ACTIVE_MIN_SIG]

    sb = aggregate(per_df, ["cohort_id", "model"])
    sb.to_csv(args.out_dir / "gate1_scoreboard.csv", index=False)
    sb_act = aggregate(active_df, ["cohort_id", "model"]) if not active_df.empty else sb.iloc[0:0]
    sb_act.to_csv(args.out_dir / "gate1_scoreboard_active.csv", index=False)

    def overall(df: pd.DataFrame) -> list:
        if df.empty:
            return []
        o = aggregate(df.assign(_all="all"), ["_all", "model"]).drop(columns="_all")
        o["model"] = o["model"].astype(str)
        return json.loads(o.to_json(orient="records"))

    summary = {
        "residual_reference": "ref = max(0, ntc_expr + oof_mean) - ntc_expr; oof_mean excludes the scored target",
        "active_definition": f"n_sig_fdr05 >= {ACTIVE_MIN_SIG}",
        "n_targets_all": int(per_df[["cohort_id", "target"]].drop_duplicates().shape[0]),
        "n_targets_active": int(active_df[["cohort_id", "target"]].drop_duplicates().shape[0]),
        "oof_reference_clipping": clip_stats,
        "ntc_hallucination_audit": ntc_audit,
        "overall_by_model_all": overall(per_df),
        "overall_by_model_active": overall(active_df),
    }
    with open(args.out_dir / "gate1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if not sb.empty:
        plot_scoreboard(sb, args.fig_dir)

    print("[done] Gate 1 scoreboard saved:")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(sb.to_string(index=False))


if __name__ == "__main__":
    main()
