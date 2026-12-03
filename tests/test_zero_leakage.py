"""Synthetic checks: oof_cohort_baseline residual metrics carry zero in-sample target leakage."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cellgemma_brain.cellgemma_core import (  # noqa: E402
    ExpressionDecoder,
    format_crispri_perturbation_text,
    reconstruct_expression,
)

spec = importlib.util.spec_from_file_location("score03", ROOT / "scripts" / "03_score_gate1_baselines.py")
score03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score03)


def _cohort(seed=0, n_t=8, n_g=400):
    rng = np.random.default_rng(seed)
    genes = [f"G{i}" for i in range(n_g)]
    ntc = rng.gamma(1.0, 0.5, n_g).astype(np.float32)
    ntc[:40] = 0.0  # force clipping of the mean-shift baseline on some genes
    lfc = rng.normal(0, 0.4, (n_t, n_g)).astype(np.float32)
    lfc[:, :40] -= 0.5
    return genes, ntc, lfc


def test_empty_prediction_has_zero_residual_under_oof():
    genes, ntc, lfc = _cohort()
    ctrl_map = dict(zip(genes, ntc.tolist()))
    dec = ExpressionDecoder(12, [8]).eval()
    for idx_t in range(lfc.shape[0]):
        oof_mean, ref, bvec = score03.oof_reference(lfc, idx_t, ntc, genes)
        assert np.any(np.abs(ref - oof_mean) > 0), "synthetic cohort should exercise clipping"
        _, total_delta, residual_vec = reconstruct_expression([], [], genes, ntc, bvec, dec)
        assert np.all(residual_vec == 0)
        m = score03.score_model([], [], total_delta, lfc[idx_t], ref, genes, ctrl_map)
        assert m["residual_spearman"] == 0.0 and m["residual_pearson"] == 0.0
        assert m["residual_concordance_z"] == 0.0
        # Mean-Shift is defined as having no residual.
        ms = score03.score_model(*score03.top_lists(ref, genes), ref, lfc[idx_t], ref, genes, ctrl_map, zero_residual=True)
        assert ms["residual_spearman"] == 0.0 and np.isnan(ms["residual_sign_accuracy"])


def test_oof_mean_excludes_target():
    genes, ntc, lfc = _cohort(seed=1)
    lfc_spiked = lfc.copy()
    lfc_spiked[3] += 100.0  # changing the scored target must not move its own reference
    a, _, _ = score03.oof_reference(lfc, 3, ntc, genes)
    b, _, _ = score03.oof_reference(lfc_spiked, 3, ntc, genes)
    assert np.allclose(a, b, atol=1e-5)
    expected = np.delete(lfc, 3, axis=0).mean(axis=0)
    assert np.allclose(a, expected, atol=1e-5)


def test_official_prompt_format():
    kg = {"TREM2": "  TREM2 encodes a microglial receptor.  "}
    assert format_crispri_perturbation_text("trem2", kg) == "Gene knockdown: TREM2 encodes a microglial receptor."
    assert format_crispri_perturbation_text("Non-Targeting", kg) == "Gene knockdown: Non-Targeting"
    assert format_crispri_perturbation_text("TREM2", kg, modality="CRISPRa activation").startswith("Gene activation: ")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
