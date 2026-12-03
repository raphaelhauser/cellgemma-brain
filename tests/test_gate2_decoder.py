"""Brain ExpressionDecoder tests: reference parity, features (ranks, lengths), BN mode, units, nonnegativity,
duplicate signs, empty lists and finite gradients at zero baseline (docs/gate2_design.md Section 2.3)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from gate2_fixtures import K562_DIR, G
from cellgemma_brain.cellgemma_core import ExpressionDecoder, reconstruct_expression


@pytest.fixture(scope="module")
def k562_state():
    p = K562_DIR / "decoders" / "k562"
    if not (p / "model.safetensors").exists():
        torch.manual_seed(0)
        return ExpressionDecoder(12, [32, 32, 32]).state_dict()
    from safetensors.torch import load_file

    assert json.loads((p / "config.json").read_text()) == {"input_dim": 12, "hidden_dims": [32, 32, 32]}
    return load_file(str(p / "model.safetensors"))


def _pair(state):
    ref = ExpressionDecoder(12, [32, 32, 32])
    ref.load_state_dict(state)
    safe = G.SafeExpressionDecoder(12, [32, 32, 32])
    safe.load_state_dict(state)
    return ref.eval(), safe.eval()


def test_architecture_bn13_and_shared_mlp(k562_state):
    _, safe = _pair(k562_state)
    assert safe.bn0.num_features == 13
    lin = [m for m in safe.mlp if isinstance(m, torch.nn.Linear)]
    assert [(l.in_features, l.out_features) for l in lin] == [(13, 32), (32, 32), (32, 32), (32, 1)]


def test_forward_parity_with_reference(k562_state):
    ref, safe = _pair(k562_state)
    rng = np.random.default_rng(0)
    n = 2000
    f = np.zeros((n, 12), np.float32)
    f[:, 0] = rng.integers(0, 2, n)
    f[:, 1] = rng.integers(0, 500, n)
    f[:, 2] = rng.integers(1, 600, n)
    f[:, 3] = rng.integers(1, 600, n)
    f[:, 11] = 1.0
    b = np.concatenate([np.zeros(100), np.full(100, 1e-7), rng.uniform(0, 6, n - 200)]).astype(np.float32)
    with torch.no_grad():
        a = ref(torch.from_numpy(f), torch.from_numpy(b))
        s = safe(torch.from_numpy(f), torch.from_numpy(b))
    fin = torch.isfinite(a)
    assert torch.allclose(a[fin], s[fin], atol=1e-6) and torch.isfinite(s).all()


def test_finite_backward_at_zero_and_near_zero_baseline(k562_state):
    _, safe = _pair(k562_state)
    safe.train()
    f = torch.zeros(6, 12)
    f[:, 11] = 1.0
    f[:, 0] = torch.tensor([1.0, 0, 1, 0, 1, 0])
    f[:, 2:4] = 50.0
    b = torch.tensor([0.0, 0.0, 1e-9, 1e-6, 5.0, 8.0])
    # force large positive pre-activations too, where the unused exponential branch would overflow
    with torch.no_grad():
        safe.mlp[-1].bias += 50.0
    out = safe(f, b)
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert all(torch.isfinite(p.grad).all() for p in safe.parameters() if p.grad is not None)


def _force_output(dec, value: float):
    """Make the final pre-activation exactly ``value`` for every input (zero weights, bias = value)."""
    with torch.no_grad():
        dec.mlp[-1].weight.zero_()
        dec.mlp[-1].bias.fill_(value)


@pytest.mark.parametrize("x", [-0.5, 0.0, 0.5])
def test_singular_baseline_eps_forward_and_backward(k562_state, x):
    """b == 1e-6 (== eps) with x == 0 is 0/0 in the released formula; the safe decoder is finite and continuous."""
    ref, safe = _pair(k562_state)
    _force_output(safe, x)
    _force_output(ref, x)
    safe.train()
    f = torch.zeros(4, 12)
    f[:, 11] = 1.0
    b = torch.tensor([1e-6, 1e-6, 0.0, 2.0], dtype=torch.float32)
    out = safe(f, b)
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert all(torch.isfinite(p.grad).all() for p in safe.parameters() if p.grad is not None)
    eps = 1e-6
    if x == 0.0:
        assert torch.equal(out.view(-1), torch.full((4,), eps))  # limit of both branches
        with torch.no_grad():
            r = ref.eval()(f, b).view(-1)
        assert torch.isnan(r[:2]).all()  # the released formula is singular exactly here
    elif x > 0:
        assert torch.allclose(out.view(-1), torch.full((4,), x + eps))
    else:
        den = b + eps
        exp = den * (torch.exp(torch.clamp(torch.tensor(x) / den, max=88.0)) - 1.0) + eps
        assert torch.allclose(out.view(-1), exp, atol=1e-7)
        assert (out.view(-1)[:3] > -2e-6).all()  # cannot drive expression below the floor
    # gradient wrt x is finite on each side of zero at the singular baseline
    xt = torch.tensor([x], requires_grad=True)
    den = torch.tensor([[1e-6 + eps]])
    neg = xt.view(-1, 1) < 0
    x_neg = torch.where(neg, xt.view(-1, 1), torch.zeros_like(xt.view(-1, 1)))
    y = torch.where(xt.view(-1, 1) > 0, xt.view(-1, 1), torch.where(neg, den * (torch.exp(x_neg / den) - 1), 0 * xt.view(-1, 1)))
    y.sum().backward()
    assert torch.isfinite(xt.grad).all()


def test_features_within_sign_rank_and_lengths():
    gidx = {"A": 0, "B": 1, "C": 2, "D": 3}
    base = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    f, b, idx = G.decoder_features(["C", "A"], ["D", "ZZZ"], gidx, base)
    assert idx.tolist() == [2, 0, 3]
    assert f[:, 0].tolist() == [1, 1, 0] and f[:, 1].tolist() == [0, 1, 0]  # zero-based within-sign rank
    assert (f[:, 2] == 2).all() and (f[:, 3] == 2).all()  # lengths of the parsed lists
    assert (f[:, 4:11] == 0).all() and (f[:, 11] == 1).all()
    assert b.tolist() == [3.0, 1.0, 4.0]


def test_decode_matches_reference_reconstruction(k562_state):
    ref, safe = _pair(k562_state)
    genes = [f"G{i}" for i in range(20)]
    gidx = {g: i for i, g in enumerate(genes)}
    rng = np.random.default_rng(1)
    ctrl = rng.uniform(0, 3, 20).astype(np.float32)
    base = np.maximum(0, ctrl + rng.normal(0, 0.3, 20)).astype(np.float32)
    up, dn = ["G1", "G5", "G7"], ["G2", "G9"]
    _, total_ref, _ = reconstruct_expression(up, dn, genes, ctrl, base, ref)
    yhat, d = G.decode_total_log2(safe, up, dn, gidx, ctrl, base)
    assert np.allclose(yhat * G.LN2, total_ref, atol=1e-5)
    unl = [i for i in range(20) if genes[i] not in up + dn]
    assert (d[unl] == 0).all()
    assert (base + d >= -1e-5).all()  # nonnegative predicted expression within tolerance


def test_empty_lists_return_prompt_prior_exactly(k562_state):
    _, safe = _pair(k562_state)
    ctrl = np.array([1.0, 0.0, 2.0], np.float32)
    mu = np.array([0.5, -1.0, -10.0], np.float32)
    b, m = G.clip_prior(ctrl, mu)
    yhat, d = G.decode_total_log2(safe, [], [], {"A": 0, "B": 1, "C": 2}, ctrl, b)
    assert d.dtype == np.float64 and (d == 0.0).all() and not np.signbit(d).any()
    assert np.array_equal(yhat, m)  # bitwise: an empty reply IS the deployed Mean-Shift prediction
    assert b[2] == 0.0 and np.isclose(m[2], -2.0 / G.LN2)  # clipped at zero expression


def test_empty_reply_bitwise_on_realistic_panel(k562_state):
    """Audit HIGH 5: with separately rounded b and m, an empty reply produced thousands of nonzero transfer
    coordinates. With the canonical baseline every unlisted coordinate is exactly zero and Mean-Shift is exact."""
    _, safe = _pair(k562_state)
    rng = np.random.default_rng(3)
    n = 36591
    genes = [f"G{i}" for i in range(n)]
    gidx = {g: i for i, g in enumerate(genes)}
    ctrl = np.abs(rng.normal(0.8, 0.7, n)).astype(np.float32)
    ctrl[rng.random(n) < 0.2] = 0.0
    b, m = G.clip_prior(ctrl, rng.normal(0, 0.4, n).astype(np.float32))
    yhat, d = G.decode_total_log2(safe, [], [], gidx, ctrl, b)
    transfer = d / G.LN2
    assert (transfer == 0.0).all() and G.vector_lists(transfer, genes) == ([], [])
    assert np.array_equal(yhat, m) and np.array_equal(G.total_from_correction(ctrl, b, np.zeros(n)), m)
    # a nonempty reply: every unlisted coordinate keeps d == 0 and total == m bitwise
    up, dn = genes[:40], genes[40:70]
    yhat, d = G.decode_total_log2(safe, up, dn, gidx, ctrl, b)
    unl = np.ones(n, bool)
    unl[:70] = False
    assert (d[unl] == 0.0).all() and np.array_equal(yhat[unl], m[unl])
    tu, td = G.vector_lists(d / G.LN2, genes)
    assert set(tu) | set(td) <= set(up) | set(dn)


def test_native_log2_roundtrip():
    ctrl = np.array([0.5, 1.5], np.float32)
    y = np.array([0.3, -0.7], np.float32)
    p = ctrl + G.LN2 * y
    assert np.allclose((p - ctrl) / G.LN2, y, atol=1e-6)


def test_bn_frozen_in_eval_batch_independent(k562_state):
    _, safe = _pair(k562_state)
    safe.bn0.reset_running_stats()
    safe.train()
    x = torch.randn(256, 12)
    safe(x, torch.rand(256))
    rm = safe.bn0.running_mean.clone()
    safe.eval()
    a = safe(x[:5], torch.ones(5))
    bfull = safe(x, torch.ones(256))[:5]
    assert torch.allclose(a, bfull) and torch.equal(rm, safe.bn0.running_mean)


def test_gate2_parse_duplicates_conflicts_invalid():
    vocab = {"A": 0, "B": 1, "C": 2}
    p = G.parse_gate2("+A -A +B +B -C junk +ZZZ - +", vocab)
    assert p["up"] == ["A", "B"] and p["down"] == ["C"]
    assert p["n_both_sign_conflicts"] == 1 and p["n_same_sign_dups"] == 1 and p["n_invalid"] == 4
    assert p["n_valid_unique"] == 3 and p["n_raw_words"] == 9
    assert G.parse_gate2("", vocab)["n_valid_unique"] == 0
    assert G.parse_gate2("-a +a", vocab)["down"] == ["A"]  # first textual occurrence wins, case-folded
