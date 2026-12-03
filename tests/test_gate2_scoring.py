"""Gate 2 scoring tests: reference definitions, oracle zero residual, constant predictors, target shuffles, signed
lists, chance credit, macro aggregation, seeded permutations and exact threshold boundaries (Section 3)."""

from __future__ import annotations

import itertools

import json

import numpy as np
import pytest

from gate2_fixtures import ROOT, G, load_script


def test_heldout_reference_is_clipped_leave_one_target_out():
    lfc = np.array([[1.0, -1.0, 0.0], [3.0, -3.0, 2.0], [5.0, -5.0, -4.0]], np.float32)
    ctrl = np.array([1.0, 1.0, 0.0], np.float32)
    h = G.heldout_reference(lfc, 0, ctrl)
    mbar = np.array([4.0, -4.0, -1.0])
    exp = (np.maximum(0, ctrl + G.LN2 * mbar) - ctrl) / G.LN2
    assert np.allclose(h, exp, atol=1e-6)
    assert h[1] == -1.0 / G.LN2 * 1.0  # clipped at zero native expression
    lfc2 = lfc.copy()
    lfc2[0] = 99.0  # mutating the scored target leaves its own reference unchanged
    assert np.array_equal(G.heldout_reference(lfc2, 0, ctrl), h)


def test_transfer_prior_vs_reference_are_distinct_quantities():
    ctrl = np.array([1.0, 0.2], np.float32)
    b, m = G.clip_prior(ctrl, np.array([0.5, -1.0], np.float32))
    assert np.isclose(b[0], 1.0 + G.LN2 * 0.5) and b[1] == 0.0 and np.isclose(m[1], -0.2 / G.LN2)


def _panel(n=200, seed=0):
    rng = np.random.default_rng(seed)
    genes = [f"G{i:03d}" for i in range(n)]
    return genes, {g: i for i, g in enumerate(genes)}, np.array(genes), rng


def test_oracle_residual_is_exactly_zero():
    genes, gidx, vocab, rng = _panel()
    h = rng.normal(0, 1, len(genes))
    y = h + rng.normal(0, 1, len(genes))
    vm = G.view_metrics(h - h, y - h, genes, gidx, vocab, ["c", "t", "heldout"], raw_up=[], raw_down=[])
    assert vm["spearman"] == 0.0 and vm["z"] == 0.0 and vm["n_pred_genes"] == 0 and vm["sign_acc"] is None
    assert vm["raw_z"] == 0.0 and vm["raw_sign_acc"] is None


def test_constant_predictor_scores_zero_correlation():
    genes, gidx, vocab, rng = _panel()
    y = rng.normal(0, 1, len(genes))
    assert G.safe_corr(np.full(len(genes), 0.3), y) == (0.0, 0.0)
    assert G.safe_corr(np.zeros(2), np.ones(2)) == (0.0, 0.0)


def test_perfect_prediction_high_z_and_deterministic_seed():
    genes, gidx, vocab, rng = _panel(500)
    y = rng.normal(0, 1, 500)
    a = G.view_metrics(y, y, genes, gidx, vocab, ["c", "t", "v"], n_perm=200)
    b = G.view_metrics(y, y, genes, gidx, vocab, ["c", "t", "v"], n_perm=200)
    assert a == b and a["z"] > 10 and np.isclose(a["spearman"], 1.0) and a["sign_acc"] == 1.0
    neg = G.view_metrics(-y, y, genes, gidx, vocab, ["c", "t", "v"], n_perm=200)
    assert neg["z"] < -10 and neg["sign_acc"] == 0.0


def test_vector_lists_strict_signs_ties_and_cap():
    genes = ["B", "A", "C", "D", "E"]
    v = np.array([1.0, 1.0, 0.0, -2.0, -0.5])
    up, dn = G.vector_lists(v, genes)
    assert up == ["A", "B"] and dn == ["D", "E"]  # zero excluded, tie broken by symbol
    many = [f"G{i:03d}" for i in range(400)]
    up, dn = G.vector_lists(np.linspace(-1, 1, 400), many)
    assert len(up) == 150 and len(dn) == 150


def test_sign_accuracy_denominator_and_chance_credit():
    gidx = {"A": 0, "B": 1, "C": 2}
    truth = np.array([1.0, 0.0, -1.0])
    acc, n = G.sign_accuracy(["A", "B"], ["C", "ZZ"], truth, gidx)
    assert acc == 1.0 and n == 2  # zero truth and unmeasured genes excluded from the denominator
    assert G.sign_accuracy([], [], truth, gidx) == (None, 0)
    assert G.decision_value(None) == 0.5 and G.decision_value(0.7) == 0.7
    with pytest.raises(FloatingPointError):  # NaN never receives chance credit; only the documented NA (None) does
        G.decision_value(float("nan"))
    with pytest.raises(FloatingPointError):
        G.sign_accuracy(["A"], [], np.array([np.nan, 0.0, 1.0]), gidx)


def test_macro_averages_conditions_within_target_then_targets():
    rows = [{"target": "T1", "x": 1.0}, {"target": "T1", "x": 0.0}, {"target": "T2", "x": 1.0},
            {"target": "T3", "x": None}]
    m, per = G.macro_by_target(rows, "x")
    assert per == {"T1": 0.5, "T2": 1.0} and np.isclose(m, 0.75)
    m2, per2 = G.macro_by_target(rows, "x", chance=0.5)
    assert per2["T3"] == 0.5 and np.isclose(m2, (0.5 + 1.0 + 0.5) / 3)


def test_target_shuffle_identity_and_full_enumeration():
    targets = ["A", "B", "C", "D", "E", "F"]
    S = {}
    for cid in ("veh", "pic"):
        for t in ("A", "B", "C"):  # active recipients in both coupled conditions
            S[(cid, t)] = {s: (1.0 if s == t else 0.0) for s in targets}
    obs = G.shuffle_macro(S, {t: t for t in targets})
    perms = [dict(zip(targets, p)) for p in itertools.permutations(targets)]
    assert len(perms) == 720 and obs == 1.0
    null = np.array([G.shuffle_macro(S, p) for p in perms])
    assert null.max() == 1.0 and np.mean(null >= obs) == 1 / 120  # identity-preserving perms on A, B, C
    assert obs > np.percentile(null, 95)


def test_shuffle_couples_conditions_with_one_permutation():
    targets = ["A", "B"]
    S = {("c1", "A"): {"A": 1.0, "B": -1.0}, ("c2", "A"): {"A": 0.0, "B": 1.0}}
    assert G.shuffle_macro(S, {"A": "B", "B": "A"}) == 0.0
    assert G.shuffle_macro(S, {"A": "A", "B": "B"}) == 0.5


def test_threshold_boundaries_exact():
    assert G.passes(2.0, ">=", 2.0) and not G.passes(1.9999999, ">=", 2.0)
    assert G.passes(0.55, ">=", 0.55) and G.passes(0.05, ">=", 0.05)
    assert not G.passes(50.0, "<", 50.0) and G.passes(49.0, "<", 50.0)  # NTC median must be strictly below 50
    assert G.passes(100.0, "<=", 100.0) and not G.passes(100.5, "<=", 100.0)
    assert G.passes(0.20, "<=", 0.20) and not G.passes(0.0, ">", 0.0)
    assert not G.passes(float("nan"), ">=", 0.0) and not G.passes(float("inf"), "<=", 1.0)
    assert G.passes(0.80 * 27.58, ">=", 22.064 - 1e-12) and not G.passes(22.063, ">=", 0.80 * 27.58)


def test_inactive_rows_excluded_from_active_macro():
    rows = [{"target": "T1", "active": True, "x": 0.2}, {"target": "T2", "active": False, "x": -5.0}]
    m, _ = G.macro_by_target([r for r in rows if r["active"]], "x")
    assert m == 0.2


def test_rms_magnitude():
    assert np.isclose(G.rms(np.array([3.0, 4.0])), np.sqrt(12.5)) and G.rms(np.array([])) == 0.0


def test_nonfinite_inputs_raise_instead_of_scoring_zero():
    with pytest.raises(FloatingPointError):
        G.safe_corr(np.array([1.0, np.nan, 2.0, 3.0]), np.arange(4.0))
    with pytest.raises(FloatingPointError):
        G.vector_lists(np.array([1.0, np.inf]), ["A", "B"])


def test_macro_with_unequal_condition_counts():
    """A target measured in two conditions counts once (conditions averaged first), like a single-condition target."""
    s10 = load_script("10_score_gate2.py")
    import pandas as pd

    df = pd.DataFrame([{"target": "T1", "x": 1.0}, {"target": "T1", "x": 0.0}, {"target": "T1", "x": 0.5},
                       {"target": "T2", "x": 0.25}])
    assert np.isclose(s10.macro(df, "x"), (0.5 + 0.25) / 2)
    S = {("c1", "A"): {"A": 1.0, "B": 0.0}, ("c2", "A"): {"A": 0.0, "B": 1.0}, ("c1", "B"): {"A": 0.0, "B": 1.0}}
    assert np.isclose(G.shuffle_macro(S, {"A": "A", "B": "B"}), (0.5 + 1.0) / 2)


def test_ntc_count_rule_is_direct_inequality():
    """NTC_count <= 0.20 * median_active_count, with no 0/0 failure when both are zero (audit LOW 16)."""
    for ntc, med, ok in ((0, 0.0, True), (1, 0.0, False), (20, 100.0, True), (21, 100.0, False)):
        assert G.passes(ntc - 0.20 * med, "<=", 0.0) is ok


def test_expected_check_inventory_is_64_named_checks():
    keys = G.expected_check_keys()
    assert len(keys) == len(set(keys)) == G.N_EXPECTED_CHECKS == 64
    assert sum(k[0].startswith("C_") for k in keys) == 16  # 4 Split C tasks x 4 primary outer adapters
    assert {k[1] for k in keys if k[0].startswith("C_")} == {f"outer_{f}" for f in G.PRIMARY_OUTER_FOLDS}
    assert ("B_genes_positive_spearman_gain_count", "B_columbia") in keys
    assert G.B_ACTIVE_GENES_EXPECTED == ("INPP5D", "MS4A6A", "RABEP1")


def test_metric_schema_allows_na_only_for_zero_sign_denominator():
    import pandas as pd

    s10 = load_script("10_score_gate2.py")
    ok = {"arm": "arm3", "spearman": 0.1, "pearson": 0.1, "z": 1.0, "signed_score": 0.1, "sign_acc": None, "sign_n": 0,
          "raw_z": 0.0, "raw_sign_acc": 0.5, "raw_sign_n": 4}
    ridge = {**ok, "arm": "ridge", "raw_z": None, "raw_sign_acc": None, "raw_sign_n": None}
    assert s10.validate_metric_rows(pd.DataFrame([ok, ridge])) == []
    assert s10.validate_metric_rows(pd.DataFrame([{**ok, "sign_acc": None, "sign_n": 3}]))
    assert s10.validate_metric_rows(pd.DataFrame([{**ok, "z": float("nan")}]))
    assert s10.validate_metric_rows(pd.DataFrame([{**ok, "raw_sign_acc": None, "raw_sign_n": 2}]))


def _parse_vocab():
    v = json.loads((ROOT / "data" / "sanity" / "parse_vocab.json").read_text())["genes"]
    assert G.vocab_digest(v) == G.SPLIT_C_VOCAB_SHA256["parse"]
    return np.array(v)


def test_split_c_replay_reproduces_gate1_sherlock_reference_exactly():
    """Audit MEDIUM 10: the exact 02b convention (shared rng(123) stream, Colab greedy scored first) reproduces the
    saved cluster +27.58 / 84.84%; a fresh rng(123) per record does not (it gives about +27.74)."""
    s10 = load_script("10_score_gate2.py")
    sb = s10.load_02b()
    gt = json.loads((ROOT / "data" / "sanity" / "sanity_ground_truth.json").read_text())
    ref = json.loads((ROOT / "data" / "sanity" / "gate1_sherlock_reference.json").read_text())["records"]
    g, st = ref[s10.IFNG_GREEDY], ref[s10.IFNG_STOCH]
    out = s10.replay_gate1_ifng(sb, gt, _parse_vocab(), (g["up_genes"], g["down_genes"]), (st["up_genes"], st["down_genes"]))
    saved = json.loads((ROOT / "results" / "runner_sanity_check.json").read_text())["GSE255658_iMGL_IFNG"]["Greedy_T0"]
    assert round(out["ifng_greedy"]["wetlab_concordance_z"], 3) == saved["sherlock"]["wetlab_concordance_z"] == 27.58
    assert round(out["ifng_greedy"]["sign_accuracy"], 4) == saved["sherlock"]["sign_accuracy"] == 0.8484
    assert round(out["ifng_greedy"]["wetlab_concordance_z_10k_perm"], 3) == saved["sherlock"]["wetlab_concordance_z_10k_perm"]
    assert round(out["colab_greedy_rescored"]["wetlab_concordance_z"], 3) == saved["colab_rescored_here"]["wetlab_concordance_z"]
    sc = sb.screener_signed_score(g["up_genes"], g["down_genes"], set(gt["wetlab"][sb.IFNG_KEY]["top_up_100"]),
                                  set(gt["wetlab"][sb.IFNG_KEY]["top_down_100"]))
    w = gt["wetlab"][sb.IFNG_KEY]
    fresh, _ = sb.screener_perm_z(sc, len(g["up_genes"]), len(g["down_genes"]), _parse_vocab(), set(w["top_up_100"]),
                                  set(w["top_down_100"]), {}, np.random.default_rng(123))
    assert abs(fresh - 27.58) > 0.1  # the previous fresh-RNG variant is not the reference procedure
    assert out["ifng_greedy"]["wetlab_concordance_z"] >= G.IFNG_Z_MIN


def test_split_c_reparse_of_saved_raw_text_matches_saved_lists():
    from cellgemma_brain.cellgemma_core import parse_genes

    ref = json.loads((ROOT / "data" / "sanity" / "gate1_sherlock_reference.json").read_text())["records"]
    vocab = {g: i for i, g in enumerate(_parse_vocab())}
    for rid in ("sanity__wetlab__GSE255658_iMGL_IFNG__IFNG__T0", "sanity__wetlab__GSE255658_iMGL_IFNG__IFNG__rep0"):
        up, dn, inv = parse_genes(ref[rid]["raw_output"], vocab)
        assert (up, dn, inv) == (ref[rid]["up_genes"], ref[rid]["down_genes"], ref[rid]["n_invalid_tokens"])


def test_smoke_integrity_uses_exact_integer_comparison():
    """100 * valid >= 95 * (valid + invalid): 95/100 passes, 94/99 (0.94949...) fails even though it rounds to 0.9495."""
    def ok(valid, invalid):
        return 100 * valid >= 95 * (valid + invalid)

    assert ok(95, 5) and ok(19, 1) and not ok(94, 5) and not ok(18, 1)
