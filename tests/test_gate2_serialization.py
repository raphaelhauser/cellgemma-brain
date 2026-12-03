"""Stage 1 serialization tests: KG text, modality prefixes, wrapper bytes, residual targets, interleaving, null
termination, masking, token budget, and the seeded sampling schedule (docs/gate2_design.md Sections 2.1-2.2)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from gate2_fixtures import TOKENIZER, G
from cellgemma_brain.cellgemma_core import PREAMBLE, build_prompt, wrap_gemma4_turn


def test_kg_whitespace_and_fallback():
    kg = {"MYC": "  MYC is a transcription factor.\nInteracts with MAX.  ", "BLANK": "   "}
    assert G.perturbation_text("MYC", "CRISPRi", kg) == "Gene knockdown: MYC is a transcription factor.\nInteracts with MAX."
    assert G.perturbation_text("BLANK", "CRISPRi", kg) == "Gene knockdown: BLANK"
    assert G.perturbation_text("ZZZ1", "CRISPRi", kg) == "Gene knockdown: ZZZ1"
    assert G.perturbation_text("myc", "CRISPRi", kg).startswith("Gene knockdown: MYC is")


def test_modality_prefixes_and_ntc():
    kg = {"T": "T desc"}
    assert G.perturbation_text("T", "CRISPRa", kg) == "Gene activation: T desc"
    assert G.perturbation_text("T", "CRISPR-KO", kg) == "Gene knockout: T desc"
    for mod, pre in (("CRISPRi", "Gene knockdown"), ("CRISPRa", "Gene activation"), ("CRISPR-KO", "Gene knockout")):
        assert G.perturbation_text(G.NTC, mod, kg) == f"{pre}: Non-Targeting"
    with pytest.raises(KeyError):
        G.perturbation_text("T", "cytokine", kg)


def test_exact_wrapper_bytes():
    genes = ["A", "B", "C", "D"]
    ctrl = np.array([3.0, 0.0, 1.0, 2.0], dtype=np.float32)
    base = np.array([0.5, 4.0, 0.0, 1.0], dtype=np.float32)
    p = build_prompt("Gene knockdown: X", genes, ctrl, base)
    assert p == f"{PREAMBLE}\n\nGene knockdown: X\n\nSource: A D C\n\nMean Global prediction: B D A\nTarget: "
    w = wrap_gemma4_turn(p)
    assert w.startswith("<bos><|turn>user\n" + PREAMBLE) and w.endswith("\nTarget: <turn|>\n<|turn>model\n")
    assert w.count("<bos>") == 1
    assert G.build_prompt_k("Gene knockdown: X", genes, ctrl, base) == p
    assert "Source: A D\n" in G.build_prompt_k("Gene knockdown: X", genes, ctrl, base, k_src=2, k_base=1)


def test_interleave_and_tail():
    assert G.interleave_signed(["A", "B", "C"], ["D"]) == "+A -D +B +C"
    assert G.interleave_signed(["A"], ["D", "E", "F"]) == "+A -D -E -F"
    assert G.interleave_signed([], []) == ""
    assert G.reply_text([], []) == "<turn|>"
    assert G.reply_text(["A"], ["B"]) == "+A -B<turn|>"


def test_residual_targets_filters_sign_ties_and_cap():
    genes = [f"G{i}" for i in range(8)]
    ctrl = np.array([1, 1, 1, 0, 1, 1, 1, 1], dtype=np.float32)
    y = np.array([0.5, 0.5, -0.4, 0.9, 0.02, 0.3, 0.6, -0.2], dtype=np.float32)
    fdr = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.2, 0.01, 0.01], dtype=np.float32)
    m = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85, 0.0], dtype=np.float32)
    up, dn = G.residual_reply_genes(genes, ctrl, y, fdr, m)
    # G3 has c=0, G4 |r|<0.05, G5 FDR>=0.05; G6 total +0.6 but residual -0.25 -> residual sign; G0/G1 tie -> lexicographic
    assert up == ["G0", "G1"]
    assert dn == ["G2", "G6", "G7"]
    big = [f"X{i:03d}" for i in range(400)]
    yb = np.linspace(-1, 1, 400).astype(np.float32)
    up, dn = G.residual_reply_genes(big, np.ones(400, np.float32), yb, np.zeros(400, np.float32), np.zeros(400, np.float32))
    assert len(up) == 150 and len(dn) == 150 and up[0] == "X399" and dn[0] == "X000"


def test_ntc_null_supervision_is_terminator_only():
    assert G.reply_text([], []) == G.TERMINATOR


@pytest.fixture(scope="module")
def tok():
    if not (TOKENIZER / "tokenizer.json").exists():
        pytest.skip("local tokenizer copy not present")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True)


def test_tokenize_masks_prompt_and_supervises_terminator(tok):
    prompt = build_prompt("Gene knockdown: TREM2", ["TREM2", "APOE"], np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    ids, labels = G.tokenize_example(tok, prompt, G.reply_text(["APOE"], ["TREM2"]))
    n_mask = labels.count(-100)
    assert ids[0] == tok.convert_tokens_to_ids("<bos>") and ids.count(ids[0]) == 1
    assert labels[:n_mask] == [-100] * n_mask and all(l != -100 for l in labels[n_mask:])
    assert labels[-1] == tok.convert_tokens_to_ids("<turn|>")
    # separate tokenization equals tokenizing the full training string (no boundary merge)
    full = tok(wrap_gemma4_turn(prompt) + "+APOE -TREM2<turn|>", add_special_tokens=False)["input_ids"]
    assert full == ids
    ids0, labels0 = G.tokenize_example(tok, prompt, G.reply_text([], []))
    assert [l for l in labels0 if l != -100] == [tok.convert_tokens_to_ids("<turn|>")]


def test_token_budget_trims_longer_list_alternately(tok):
    genes = [f"GENE{i}" for i in range(400)]
    rng = np.random.default_rng(0)
    ctrl = rng.uniform(0.1, 3, 400).astype(np.float32)
    base = rng.uniform(0.1, 3, 400).astype(np.float32)
    reply = G.reply_text(genes[:10], genes[10:20])
    _, n_full, n_rep, info = G.fit_prompt_to_budget(tok, "Gene knockdown: X", genes, ctrl, base, reply)
    assert info["trim_steps"] == 0
    budget = n_full - 200
    prompt, n_p, n_r, info = G.fit_prompt_to_budget(tok, "Gene knockdown: X", genes, ctrl, base, reply, budget=budget)
    assert n_p + n_r <= budget and info["trim_steps"] > 0 and abs(info["k_src"] - info["k_base"]) <= 10
    assert prompt.endswith("\nTarget: ") and "Gene knockdown: X" in prompt
    with pytest.raises(ValueError):
        G.fit_prompt_to_budget(tok, "Gene knockdown: X", genes, ctrl, base, reply, budget=50)


def _ex(lin, cls, coh, i):
    return {"example_id": f"{coh}_{cls}_{i}", "lineage": lin, "cls": cls, "cohort_id": coh}


def test_schedule_deterministic_and_weighted():
    ex = []
    for lin in G.LINEAGES:
        for cls in G.CLASSES:
            for i in range(3 if cls != "ntc" else 1):
                ex.append(_ex(lin, cls, f"{lin}_c", i))
    s1 = G.sampling_schedule(ex)
    s2 = G.sampling_schedule(list(reversed(ex)))
    assert s1 == s2 and len(s1) == G.N_EPOCHS * G.DRAWS_PER_EPOCH == 1536
    by = {e["example_id"]: e for e in ex}
    lc = Counter(by[i]["lineage"] for i in s1)
    assert abs(lc["microglia"] / 1536 - 0.40) < 0.04
    cc = Counter(by[i]["cls"] for i in s1)
    assert abs(cc["active"] / 1536 - 0.65) < 0.04 and abs(cc["ntc"] / 1536 - 0.15) < 0.03


def test_schedule_renormalizes_missing_lineage_and_class():
    ex = [_ex("neurons", "below", "n1", i) for i in range(4)] + [_ex("neurons", "ntc", "n1", 0)]
    ex += [_ex("neural_progenitors", "active", "p1", i) for i in range(2)]
    s = G.sampling_schedule(ex, n_draws=2000)
    by = {e["example_id"]: e for e in ex}
    lc = Counter(by[i]["lineage"] for i in s)
    assert set(lc) == {"neurons", "neural_progenitors"} and abs(lc["neurons"] / 2000 - 0.5) < 0.05
    cn = Counter(by[i]["cls"] for i in s if by[i]["lineage"] == "neurons")
    assert abs(cn["below"] / sum(cn.values()) - 0.20 / 0.35) < 0.05
    mg = G.sampling_schedule([_ex("microglia", "active", "m", 0), _ex("astrocytes", "active", "a", 0)],
                             n_draws=50, lineage_weights={"microglia": 1.0})
    assert set(mg) == {"m_active_0"}


def test_budget_constants():
    assert G.N_UPDATES == 96 and G.EFFECTIVE_BATCH == 16 and G.TOKEN_BUDGET == 8192 and G.MAX_NEW_TOKENS == 2048


# ----------------------------------------------------------------------------------------------
# Trimmed prompts, LR schedule, seeding, optimizer state (audit LOW 14, LOW 16, MEDIUM 9)
# ----------------------------------------------------------------------------------------------
class _WsTok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def test_trimmed_prompt_rebuilds_byte_exactly_from_trim_record():
    genes = [f"GENE{i}" for i in range(400)]
    rng = np.random.default_rng(0)
    ctrl = rng.uniform(0.1, 3, 400).astype(np.float32)
    base = rng.uniform(0.1, 3, 400).astype(np.float32)
    full, n_full, _, info0 = G.fit_prompt_to_budget(_WsTok(), "Gene knockdown: X", genes, ctrl, base, "")
    assert info0 == {"trim_steps": 0, "k_src": G.PROMPT_TOPK, "k_base": G.PROMPT_TOPK}
    assert G.rebuild_prompt("Gene knockdown: X", genes, ctrl, base, info0) == full
    trimmed, n_p, _, info = G.fit_prompt_to_budget(_WsTok(), "Gene knockdown: X", genes, ctrl, base, "", budget=n_full - 150)
    assert info["trim_steps"] > 0 and trimmed != full
    assert G.rebuild_prompt("Gene knockdown: X", genes, ctrl, base, info) == trimmed
    assert G.rebuild_prompt("Gene knockdown: X", genes, ctrl, base, info0) != trimmed  # untrimmed rebuild would abort


def test_lr_sequence_single_peak_and_exact_zero_endpoint():
    lr = G.lr_sequence()
    assert len(lr) == G.N_UPDATES == 96 and G.WARMUP_UPDATES == 10
    assert lr[:10] == [G.LR_PEAK * (u / 10) for u in range(1, 11)]
    assert lr.index(max(lr)) == 9 and lr.count(max(lr)) == 1  # update 10 only; update 11 is already below peak
    assert all(a > b for a, b in zip(lr[9:], lr[10:]))
    assert lr[-1] == 0.0 and lr[-2] > 0.0


def test_lambdalr_applies_exactly_the_locked_sequence():
    import torch

    s07 = pytest.importorskip("gate2_fixtures").load_script("07_train_lora.py")
    p = torch.nn.Parameter(torch.zeros(3))
    opt = torch.optim.AdamW([p], lr=s07.LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, s07.lr_lambda)
    applied = []
    for _ in range(G.N_UPDATES):
        applied.append(sched.get_last_lr()[0])
        p.grad = torch.ones(3)
        opt.step()
        sched.step()
    assert applied == G.lr_sequence()
    audit = s07.adam_moment_audit(opt)
    assert audit["steps"] == [96] and audit["moment_dtypes"] == ["torch.float32"]


def test_adam_moment_audit_requires_a_real_step():
    import torch

    s07 = pytest.importorskip("gate2_fixtures").load_script("07_train_lora.py")
    p = torch.nn.Parameter(torch.zeros(3))
    opt = torch.optim.AdamW([p], lr=1e-4)
    with pytest.raises(AssertionError):
        s07.adam_moment_audit(opt)  # empty state before the first step: the old check passed vacuously here
    p.grad = torch.ones(3)
    opt.step()
    assert s07.adam_moment_audit(opt)["n_state_tensors"] == 1


def test_seed_everything_fixes_lora_style_initialization():
    import torch

    s07 = pytest.importorskip("gate2_fixtures").load_script("07_train_lora.py")
    vals = []
    for _ in range(2):
        info = s07.seed_everything(G.SEED)
        layer = torch.nn.Linear(16, 4)
        torch.nn.init.kaiming_uniform_(layer.weight, a=5 ** 0.5)
        vals.append((layer.weight.detach().clone(), np.random.rand(), __import__("random").random()))
    assert torch.equal(vals[0][0], vals[1][0]) and vals[0][1] == vals[1][1] and vals[0][2] == vals[1][2]
    assert info["seed"] == 42 and info["cudnn_deterministic"] and info["deterministic_algorithms"] == "warn_only"


def test_preflight_parity_requires_a_nonempty_identical_prefix():
    s07 = pytest.importorskip("gate2_fixtures").load_script("07_train_lora.py")
    ref = " ".join(f"+G{i}" for i in range(40))
    assert s07.word_prefix_parity(" ".join(ref.split()[:20]) + " +G2", ref)["identical_prefix"]
    assert not s07.word_prefix_parity(" ".join(ref.split()[:5]), ref)["identical_prefix"]  # prefix too short
    bad = ref.split()[:20]
    bad[3] = "-G3"
    assert not s07.word_prefix_parity(" ".join(bad), ref)["identical_prefix"]
    assert not s07.word_prefix_parity("", ref)["identical_prefix"]


def test_preflight_timing_workload_is_fixed_and_outcome_independent(tok):
    s07 = pytest.importorskip("gate2_fixtures").load_script("07_train_lora.py")
    from gate2_fixtures import SANITY_TASKS

    w = s07.timing_workload(tok, SANITY_TASKS)
    assert len(w) == G.EFFECTIVE_BATCH and all(len(x) == G.TOKEN_BUDGET for x in w)
    assert w == s07.timing_workload(tok, SANITY_TASKS)  # depends only on the sealed IFNG prompt bytes
