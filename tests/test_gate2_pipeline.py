"""End-to-end Gate 2 entry-point tests on synthetic-outcome run roots (docs/gate2_design.md Section 6.7).

One successful synthetic pipeline (05 lock writer, 06, plan, synthetic adapters and generations in the 08 schema,
09, 10) plus one illegal single-field mutation per validity rule. No real outcome is ever opened: every lock here is
flagged synthetic, and the scorer refuses real locks in dry-run mode.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from gate2_fixtures import EOS, ROOT, SCREENER_ASSETS, G, GA, build_synthetic_run, load_script, write_adapter_config

DRY = ["--dry-run", "--skip-split-c", "--n-perm", "20", "--n-boot", "50", "--n-shuffle", "20"]


@pytest.fixture(scope="module")
def s09():
    m = load_script("09_fit_decoders_and_ridge.py")
    m.DEC_UPDATES = 25
    return m


@pytest.fixture(scope="module")
def s10():
    return load_script("10_score_gate2.py")


@pytest.fixture(scope="module")
def base_run(tmp_path_factory, s09):
    tmp = tmp_path_factory.mktemp("g2run")
    r = build_synthetic_run(tmp)
    s09.main(["--run-root", str(r["run"]), "--assets-dir", str(r["assets"])])
    return r


def clone(r: dict, tmp: Path) -> dict:
    out = dict(r)
    out["run"] = tmp / "run"
    shutil.copytree(r["run"], out["run"], symlinks=True)
    return out


def run10(s10, r, out: Path, extra):
    argv = ["--run-root", str(r["run"]), "--assets-dir", str(r["assets"]), "--out-dir", str(out)] + list(extra)
    try:
        s10.main(argv)
        return 0
    except SystemExit as e:
        return e.code


def spy_scoring(monkeypatch, seal_path: Path = None):
    """Record every access to lock/scoring/ (and whether the seal existed at that moment): the single verified read
    (``read_verified``), and any np.load or SHA-256 of a scoring path, which must never happen."""
    seen = []
    real_load, real_sha, real_read = np.load, G.sha256_file, GA.read_verified

    def note(p, how):
        if "/scoring/" in str(p):
            seen.append({"path": str(p), "how": how, "seal_exists": bool(seal_path and seal_path.exists())})

    def spy_load(p, *a, **k):
        note(p, "np.load")
        return real_load(p, *a, **k)

    def spy_sha(p):
        note(p, "sha256")
        return real_sha(p)

    def spy_read(p, *a, **k):
        note(p, "read_verified")
        return real_read(p, *a, **k)

    monkeypatch.setattr(np, "load", spy_load)
    monkeypatch.setattr(G, "sha256_file", spy_sha)
    monkeypatch.setattr(GA, "read_verified", spy_read)
    return seen


def rewrite_jsonl(path: Path, fn):
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    recs = fn(recs)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))


# ----------------------------------------------------------------------------------------------
# Successful dry run
# ----------------------------------------------------------------------------------------------
def test_dry_run_end_to_end_writes_only_dry_run_files(base_run, s10, tmp_path, monkeypatch):
    out = tmp_path / "out"
    seen = spy_scoring(monkeypatch, out / "gate2_dry_run_prediction_seal.json")
    assert run10(s10, base_run, out, DRY) == 0
    d = json.loads((out / "gate2_dry_run.json").read_text())
    assert d["status"] == "DRY_RUN" and d["verdict"] is None and d["valid_run"], d["invalidation_reasons"]
    assert d["n_checks"] == G.N_EXPECTED_CHECKS - 16 and d["budgets"]["split_c"] is False
    assert not (out / "gate2_pass_fail.json").exists()
    assert not any(p.name.startswith("gate2_") and not p.name.startswith("gate2_dry_run") for p in out.iterdir())
    for f in ("per_target.csv", "scoreboard.csv", "scoreboard_cohort.csv", "ntc.csv", "summary.json",
              "prediction_seal.json", "ablation_b.csv"):
        assert (out / f"gate2_dry_run_{f}").exists(), f
    assert seen and all(s["seal_exists"] for s in seen)  # predictions sealed before any outcome was opened or hashed
    # every outcome file is read once through the verified single read; no path-based np.load or hash of lock/scoring/
    assert {s["how"] for s in seen} == {"read_verified"}
    read = [Path(s["path"]).name for s in seen]
    assert len(read) == len(set(read)) and "target_activity.json" in read
    assert sorted(x for x in read if x.endswith(".npz")) == sorted(
        p.name for p in (base_run["run"] / "lock" / "scoring").glob("*.npz"))
    assert (base_run["run"] / "sealed" / "gate2_dry_run_prediction_seal.json").exists()
    seal = json.loads((out / "gate2_dry_run_prediction_seal.json").read_text())
    assert seal["seal_sha256"] == GA.seal_digest(seal) == d["prediction_seal_sha256"]
    ntc = json.loads((out / "gate2_dry_run_summary.json").read_text())["ntc_table"]
    for row in ntc:
        for k in ("ratio_total_predicted_denominator", "ratio_total_observed_denominator",
                  "ratio_correction_predicted_denominator", "ratio_correction_observed_denominator",
                  "active_predicted_to_observed_total_rms", "decision_total_observed_denominator"):
            assert k in row
        assert row["M_ntc_correction"] == 0.0  # synthetic LoRA NTC replies are empty: correction exactly zero


def test_empty_reply_mean_shift_and_transfer_are_exact_in_scored_rows(base_run, s10, tmp_path):
    import pandas as pd

    out = tmp_path / "out"
    assert run10(s10, base_run, out, DRY) == 0
    df = pd.read_csv(out / "gate2_dry_run_per_target.csv")
    ms = df[(df.prompt_set == "primary") & (df.arm == "mean_shift") & (df.view == "transfer")]
    assert (ms.n_pred_genes == 0).all() and (ms.spearman == 0).all()
    oracle = df[(df.arm == "oracle_h") & (df.view == "heldout")]
    assert (oracle.n_pred_genes == 0).all()


# ----------------------------------------------------------------------------------------------
# Production mode
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("extra", [["--skip-split-c"], ["--n-perm", "20"], ["--n-boot", "200"], ["--n-shuffle", "50"]])
def test_production_rejects_skipped_split_c_and_reduced_budgets(s10, extra):
    with pytest.raises(SystemExit) as e:
        s10.parse_args(["--run-root", "x", "--assets-dir", "y"] + extra)
    assert e.value.code == 2


def test_production_on_synthetic_lock_is_invalid_before_outcomes(base_run, s10, tmp_path, monkeypatch):
    out = tmp_path / "out"
    seen = spy_scoring(monkeypatch)
    assert run10(s10, base_run, out, []) == 2
    pf = json.loads((out / "gate2_pass_fail.json").read_text())
    assert pf["verdict"] == "INVALID" and pf["outcomes_opened"] is False and not seen
    assert any("synthetic" in r for r in pf["invalidation_reasons"])
    assert any("preflight" in r for r in pf["invalidation_reasons"])
    assert not list(out.glob("*scoreboard*")) and not list(out.glob("*per_target*"))


def test_dry_run_refuses_a_real_outcome_lock(base_run, s10, tmp_path, monkeypatch):
    r = clone(base_run, tmp_path)
    mp = r["run"] / "lock" / "manifest.json"
    man = json.loads(mp.read_text())
    man["synthetic_outcomes"] = False
    G.atomic_write_json(mp, man)
    # rebind the run identity to the edited manifest, so the scorer verifies it and reaches the synthetic-outcome guard
    ip = r["run"] / "lock" / "run_identity.json"
    ident = json.loads(ip.read_text())
    ident["manifest_sha256"] = G.sha256_file(mp)
    ident["run_id"] = GA.identity_id(ident)
    G.atomic_write_json(ip, ident)
    seen = spy_scoring(monkeypatch)
    assert run10(s10, r, tmp_path / "out", DRY) == 2
    d = json.loads((tmp_path / "out" / "gate2_dry_run.json").read_text())
    assert d["status"] == "DRY_RUN" and d["would_be_verdict"] == "INVALID" and not seen
    assert any("dry runs may only open synthetic outcomes" in x for x in d["invalidation_reasons"])


# ----------------------------------------------------------------------------------------------
# Generation provenance: one illegal single-field mutation per rule
# ----------------------------------------------------------------------------------------------
def _first(recs, pred=lambda r: True):
    return next(i for i, r in enumerate(recs) if pred(r))


def _set(field, value, pred=lambda r: True):
    def fn(recs):
        recs[_first(recs, pred)][field] = value
        return recs
    return fn


MUTATIONS = {
    "null_adapter_on_lora": ("outer_B_columbia", "test_B_columbia", _set("adapter_sha256", None)),
    "wrong_adapter_sha": ("outer_B_columbia", "test_B_columbia", _set("adapter_sha256", "0" * 64)),
    "frozen_generator_substituted": ("outer_B_columbia", "test_B_columbia", _set("generator_id", "frozen")),
    "wrong_canonical_fit": ("outer_B_columbia", "test_B_columbia", _set("canonical_fit_id", "outer_A_neurons")),
    "frozen_record_with_adapter": ("frozen", "test_B_columbia", _set("adapter_sha256", "a" * 64)),
    "unwrapped_prompt_hash": ("frozen", "test_A_microglia", _set("prompt_sha256", "b" * 64)),
    "wrapped_prompt_hash": ("frozen", "test_A_microglia", _set("wrapped_prompt_sha256", "c" * 64)),
    "temperature": ("frozen", "test_A_microglia", _set("temperature", 0.7)),
    "decoding_config": ("frozen", "test_A_microglia", _set("decoding_config", {**GA.decoding_config(0.0), "max_new_tokens": 512})),
    "base_snapshot": ("frozen", "test_A_microglia", _set("base_model_digest", "d" * 64)),
    "tokenizer": ("frozen", "test_A_microglia", _set("tokenizer_sha256", "e" * 64)),
    "panel": ("frozen", "test_A_microglia", _set("panel_sha256", "f" * 64)),
    "run_identity": ("frozen", "test_A_microglia", _set("gate2_run_id", "1" * 64)),
    "status_empty_with_text": ("frozen", "test_A_microglia", _set("status", "empty_stop")),
    "truncated_without_budget": ("frozen", "test_A_microglia", _set("finish_reason", "length")),
    "stored_parse_disagrees": ("frozen", "test_A_microglia", lambda recs: [
        {**r, "gate2_parse": {**r["gate2_parse"], "up": r["gate2_parse"]["up"][::-1] + ["G000"]}} if i == 0 else r
        for i, r in enumerate(recs)]),
    "raw_text_edited": ("frozen", "test_A_microglia", lambda recs: [
        {**r, "raw_output": r["raw_output"] + " +G001"} if i == 0 else r for i, r in enumerate(recs)]),
    "identical_duplicate": ("frozen", "test_A_microglia", lambda recs: recs + [recs[0]]),
    "conflicting_duplicate": ("frozen", "test_A_microglia", lambda recs: recs + [{**recs[0], "raw_output": ""}]),
    "missing_record": ("frozen", "test_A_microglia", lambda recs: recs[1:]),
    "extra_record": ("frozen", "test_A_microglia", lambda recs: recs + [{**recs[0], "run_id": "test_A_microglia__X__Y"}]),
    "inner_null_adapter": ("inner_B_columbia_k0", "xfit_B_columbia_k0", _set("adapter_sha256", None)),
    "ok_nonempty_zero_tokens": ("frozen", "test_A_microglia", _set("n_gen_tokens", 0, lambda r: r["status"] == "ok")),
    "eos_token_ids": ("frozen", "test_A_microglia", _set("eos_token_ids", [1])),
    "adapter_weights_digest_only": ("outer_A_neurons", "test_A_neurons", lambda recs: [
        {**r, "adapter_sha256": G.sha256_file(GA.adapter_dir(RUN_OF[0], "outer_A_neurons") / "adapter_model.safetensors")}
        for r in recs]),
}
RUN_OF = [None]  # the run root of the current mutation test (for mutations that need on-disk digests)


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_generation_validation_rejects_single_field_mutation(base_run, tmp_path, name):
    gen, sid, fn = MUTATIONS[name]
    r = clone(base_run, tmp_path)
    run, ident = r["run"], r["ident"]
    manifest = json.loads((run / "lock" / "manifest.json").read_text())
    prompts, errs = GA.verify_prompt_file(run, sid, GA.expected_inventory(manifest)[sid])
    assert not errs
    vocab = GA.brain_vocab(run / "lock")

    def load():
        canon, sha, e = GA.resolve_generator(run, gen, ident)
        recs, e2 = GA.load_generations(run, gen, sid, prompts, ident=ident, canonical=canon, adapter_sha=sha,
                                       vocab_for=lambda p: vocab[p["cohort_id"]], temperature_for=lambda p: 0.0)
        return e + e2

    assert load() == []  # the unmutated records are valid
    RUN_OF[0] = run
    rewrite_jsonl(run / "generations" / gen / f"{sid}.jsonl", fn)
    assert load(), name


def test_scorer_invalidates_null_adapter_before_outcomes(base_run, s10, tmp_path, monkeypatch):
    r = clone(base_run, tmp_path)
    rewrite_jsonl(r["run"] / "generations" / "outer_A_neurons" / "test_A_neurons.jsonl", _set("adapter_sha256", None))
    seen = spy_scoring(monkeypatch)
    assert run10(s10, r, tmp_path / "out", DRY) == 2
    d = json.loads((tmp_path / "out" / "gate2_dry_run.json").read_text())
    assert d["would_be_verdict"] == "INVALID" and d["outcomes_opened"] is False and not seen
    assert not list((tmp_path / "out").glob("*scoreboard*"))


def test_prompt_inventory_must_match_the_lock(base_run, tmp_path):
    r = clone(base_run, tmp_path)
    manifest = json.loads((r["run"] / "lock" / "manifest.json").read_text())
    rewrite_jsonl(r["run"] / "examples" / "gen" / "test_B_columbia.jsonl", lambda recs: recs[:-1])
    _, errs = GA.verify_prompt_file(r["run"], "test_B_columbia", GA.expected_inventory(manifest)["test_B_columbia"])
    assert errs


# ----------------------------------------------------------------------------------------------
# Checkpoint lineage and aliases
# ----------------------------------------------------------------------------------------------
def _meta_mut(field, fn):
    def apply(meta):
        meta[field] = fn(meta[field])
        return meta
    return apply


CKPT_MUTATIONS = {
    "95_updates": _meta_mut("n_updates", lambda v: 95),
    "short_history": _meta_mut("history", lambda h: h[:-1]),
    "lr_sequence": _meta_mut("history", lambda h: [{**x, "lr": x["lr"] * 1.01} for x in h]),
    "epoch3_digest": _meta_mut("epoch_adapter_sha256", lambda e: {**e, "3": "9" * 64}),
    "debug_adapter": _meta_mut("debug", lambda v: True),
    "selection": _meta_mut("selection", lambda v: "best validation"),
    "schedule_lineage": _meta_mut("lineage", lambda l: {**l, "schedule_sha256": "8" * 64}),
    "exclusions_lineage": _meta_mut("lineage", lambda l: {**l, "spec_sha256": "7" * 64}),
    "other_run": _meta_mut("lineage", lambda l: {**l, "gate2_run_id": "6" * 64}),
    "no_adam_check": _meta_mut("adam_moments_fp32", lambda v: False),
}


@pytest.mark.parametrize("name", sorted(CKPT_MUTATIONS))
def test_checkpoint_lineage_rejects_stale_or_shortened_fits(base_run, tmp_path, name):
    r = clone(base_run, tmp_path)
    fid = "outer_B_columbia"
    assert GA.verify_checkpoint(r["run"], fid, r["ident"])[1] == []
    p = GA.adapter_dir(r["run"], fid) / "train_meta.json"
    p.write_text(json.dumps(CKPT_MUTATIONS[name](json.loads(p.read_text()))))
    assert GA.verify_checkpoint(r["run"], fid, r["ident"])[1], name


def test_checkpoint_rejects_refit_schedule_and_changed_adapter_bytes(base_run, tmp_path):
    r = clone(base_run, tmp_path)
    fid = "outer_A_microglia"
    sp = r["run"] / "examples" / "fits" / fid / "schedule.json"
    sp.write_text(sp.read_text() + " ")
    assert any("schedule_sha256" in e for e in GA.verify_checkpoint(r["run"], fid, r["ident"])[1])
    r2 = clone(base_run, tmp_path / "b")
    (GA.adapter_dir(r2["run"], fid) / "adapter_model.safetensors").write_bytes(b"other")
    assert GA.verify_checkpoint(r2["run"], fid, r2["ident"])[1]


def test_alias_requires_identical_training_content(base_run):
    run = base_run["run"]
    summ = json.loads((run / "examples" / "summary.json").read_text())
    for canon, al in summ["training_aliases"].items():
        for a in al:
            assert GA.verify_alias(run, a, canon) == []
    assert GA.verify_alias(run, "outer_A_microglia", "outer_A_neurons")


def test_decoder_fit_aborts_on_ancestry_substitution(base_run, s09, tmp_path):
    """Frozen generations relabelled as an inner LoRA's cross-fitted records must never train the Arm 3 decoder."""
    r = clone(base_run, tmp_path)
    run = r["run"]
    gen_dir = run / "generations" / "inner_A_microglia_k0"
    src = run / "generations" / "frozen" / "xfit_A_microglia_k0.jsonl"
    rewrite_jsonl(gen_dir / "xfit_A_microglia_k0.jsonl",
                  lambda recs: [{**json.loads(l), "generator_id": "inner_A_microglia_k0"}
                                for l in src.read_text().splitlines() if l.strip()])
    with pytest.raises(SystemExit) as e:
        s09.main(["--run-root", str(run), "--assets-dir", str(r["assets"]), "--folds", "A_microglia"])
    assert "provenance" in str(e.value)


def test_code_change_invalidates_the_run_identity(base_run, tmp_path, monkeypatch):
    ident = dict(base_run["ident"])
    ident["code"] = {**ident["code"], "combined": "0" * 64}
    ident["run_id"] = GA.identity_id(ident)
    r = clone(base_run, tmp_path)
    G.atomic_write_json(r["run"] / "lock" / "run_identity.json", ident)
    _, errs = GA.verify_run_identity(r["run"], ROOT)
    assert any("code changed" in e for e in errs)


def test_generation_resume_rejects_duplicates_and_repairs_torn_tail(tmp_path):
    s08 = load_script("08_generate.py")
    p = tmp_path / "g.jsonl"
    p.write_text(json.dumps({"run_id": "a"}) + "\n" + '{"run_id": "b", "raw')
    assert list(s08.load_existing(p)) == ["a"] and p.read_text().count("\n") == 1
    p.write_text(json.dumps({"run_id": "a"}) + "\n" + json.dumps({"run_id": "a"}) + "\n")
    with pytest.raises(SystemExit):
        s08.load_existing(p)


# ----------------------------------------------------------------------------------------------
# Full 64-check inventory with Split C (real Gate 1 vocabularies; synthetic brain outcomes)
# ----------------------------------------------------------------------------------------------
@pytest.mark.skipif(not (SCREENER_ASSETS / "controls_sample.json").exists(), reason="Gate 1 Split C assets not present")
def test_full_inventory_dry_run_with_split_c_replay(tmp_path, s09, s10):
    r = build_synthetic_run(tmp_path, with_split_c=True)
    s09.main(["--run-root", str(r["run"]), "--assets-dir", str(r["assets"])])
    out = tmp_path / "out"
    assert run10(s10, r, out, ["--dry-run", "--n-perm", "20", "--n-boot", "50", "--n-shuffle", "20"]) == 0
    d = json.loads((out / "gate2_dry_run.json").read_text())
    assert d["valid_run"], d["invalidation_reasons"]
    keys = sorted((c["check"], c["split"]) for c in d["checks"])
    assert keys == sorted(G.expected_check_keys()) and len(keys) == 64
    c = {(x["check"], x["split"]): x for x in d["checks"]}
    for f in G.PRIMARY_OUTER_FOLDS:  # the synthetic adapters replay the saved cluster text: exact reference value
        z = c[("C_IFNG_Z", f"outer_{f}")]["value"]
        assert round(z, 2) == 27.58 and c[("C_IFNG_Z", f"outer_{f}")]["pass"]
        assert round(c[("C_IFNG_sign_acc", f"outer_{f}")]["value"], 4) == 0.8484
        assert c[("C_integrity_smoke__k562_MYC_KD", f"outer_{f}")]["pass"]
    sc = json.loads((out / "gate2_dry_run_split_c.json").read_text())
    assert set(sc["generators"]) == set(s10.C_GENERATORS)


# ----------------------------------------------------------------------------------------------
# Audit blockers: each one must fail cleanly as INVALID
# ----------------------------------------------------------------------------------------------
def _decision(out: Path, dry: bool) -> dict:
    return json.loads((out / ("gate2_dry_run.json" if dry else "gate2_pass_fail.json")).read_text())


def _no_tables(out: Path) -> bool:
    return not any(p.name.endswith(".csv") or "summary" in p.name or "seal" in p.name or "split_c" in p.name
                   for p in out.iterdir())


def _gt_mutated(tmp: Path) -> Path:
    """Reverse every sign in the IFNG log2fc_map (the read-only replay of the re-audit flips sign accuracy)."""
    gt = json.loads((ROOT / GA.SPLIT_C_INPUTS["sanity_ground_truth"]).read_text())
    sb = load_script_02b()
    w = gt["wetlab"][sb.IFNG_KEY]
    w["log2fc_map"] = {g: -v for g, v in w["log2fc_map"].items()}
    p = tmp / "sanity_ground_truth_mutated.json"
    p.write_text(json.dumps(gt))
    return p


def _gt_replaced(tmp: Path) -> Path:
    """Same content, different bytes: a replacement file is still not the bound truth file."""
    p = tmp / "sanity_ground_truth_replaced.json"
    p.write_text(json.dumps(json.loads((ROOT / GA.SPLIT_C_INPUTS["sanity_ground_truth"]).read_text()), indent=4))
    return p


def load_script_02b():
    import importlib.util

    spec = importlib.util.spec_from_file_location("sanity02b_t", ROOT / "scripts" / "02b_sanity_check_runner.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("variant", ["mutated", "replaced"])
@pytest.mark.parametrize("dry", [True, False])
def test_a_sanity_gt_must_match_the_run_identity(base_run, s10, tmp_path, monkeypatch, variant, dry):
    """(a) A mutated or replaced --sanity-gt is INVALID before any scoreboard or seal, in dry and production mode."""
    gt = (_gt_mutated if variant == "mutated" else _gt_replaced)(tmp_path)
    out = tmp_path / "out"
    seen = spy_scoring(monkeypatch)
    assert run10(s10, base_run, out, (DRY if dry else []) + ["--sanity-gt", str(gt)]) == 2
    d = _decision(out, dry)
    assert (d["would_be_verdict"] if dry else d["verdict"]) == "INVALID" and d["outcomes_opened"] is False
    assert any("sanity_ground_truth" in r and "run_identity" in r for r in d["invalidation_reasons"]), d
    assert not seen and _no_tables(out)


def test_a_split_c_scoring_rejects_truth_bytes_that_differ_from_the_bound_digest(s10, base_run, tmp_path):
    """Defence in depth: score_split_c hashes exactly the bytes it parses."""
    class A:
        sanity_gt = _gt_mutated(tmp_path)
    with pytest.raises(s10.Invalid):
        s10.score_split_c(A, {}, base_run["ident"])


def test_a_run_identity_binds_every_split_c_input(base_run):
    sc = base_run["ident"]["split_c_inputs"]
    for k, rel in GA.SPLIT_C_INPUTS.items():
        assert sc[f"{k}_sha256"] == G.sha256_file(ROOT / rel)
    assert base_run["ident"]["generation"]["eos_token_ids"] == EOS


def _consistent_regeneration(run: Path, ident: dict, gen: str, sid: str, edit_text):
    """Rewrite records the way a legitimate regeneration would: valid schema and parses, same IDs, new content."""
    s08 = load_script("08_generate.py")
    manifest = json.loads((run / "lock" / "manifest.json").read_text())
    prompts, errs = GA.verify_prompt_file(run, sid, GA.expected_inventory(manifest)[sid])
    assert not errs
    vocab = GA.brain_vocab(run / "lock")
    canon, sha, errs = GA.resolve_generator(run, gen, ident)
    assert not errs, errs
    identity = GA.record_identity(gen, canon, sha, ident, EOS)
    path = run / "generations" / gen / f"{sid}.jsonl"
    recs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    done = False
    out = []
    for r in recs:
        txt = r["raw_output"]
        if not done and txt.strip():
            new = edit_text(txt)
            if new != txt:
                txt, done = new, True
        p = prompts[r["run_id"]]
        out.append(s08.make_record(p, 0.0, txt, True, r["n_gen_tokens"], r["n_prompt_tokens"], identity,
                                   vocab[p["cohort_id"]]))
    assert done
    path.write_text("".join(json.dumps(r) + "\n" for r in out))
    recs2, errs = GA.load_generations(run, gen, sid, prompts, ident=ident, canonical=canon, adapter_sha=sha,
                                      vocab_for=lambda p: vocab[p["cohort_id"]], temperature_for=lambda p: 0.0)
    assert errs == []  # the regenerated file is itself valid: only the ancestry check can catch it
    return recs2


def _flip_first_sign(txt: str) -> str:
    w = txt.split()
    i = next(i for i, x in enumerate(w) if x[:1] in "+-" and x[1:].startswith("G"))
    w[i] = ("-" if w[i][0] == "+" else "+") + w[i][1:]
    return " ".join(w)


def _swap_first_gene(txt: str) -> str:
    w = txt.split()
    i = next(i for i, x in enumerate(w) if x[:1] in "+-" and x[1:].startswith("G"))
    used = {x[1:] for x in w}
    w[i] = w[i][0] + next(f"G{k:03d}" for k in range(60) if f"G{k:03d}" not in used)
    return " ".join(w)


@pytest.mark.parametrize("edit", ["sign", "gene"])
@pytest.mark.parametrize("gen", ["frozen", "inner_A_microglia_k0"])
def test_b_stale_decoder_with_identical_ids_is_invalid(base_run, s10, tmp_path, monkeypatch, edit, gen):
    """(b) Changing a gene or its sign in a decoder's consumed generation file, keeping every ID (and keeping the
    file itself valid), is INVALID before reconstruction."""
    r = clone(base_run, tmp_path)
    _consistent_regeneration(r["run"], r["ident"], gen, "xfit_A_microglia_k0",
                             _flip_first_sign if edit == "sign" else _swap_first_gene)
    out = tmp_path / "out"
    seen = spy_scoring(monkeypatch)
    assert run10(s10, r, out, DRY) == 2
    d = _decision(out, True)
    assert d["would_be_verdict"] == "INVALID" and d["outcomes_opened"] is False and not seen
    reasons = " ".join(d["invalidation_reasons"])
    assert "A_microglia" in reasons and ("stale decoder" in reasons or "consumed record contents" in reasons), reasons
    assert _no_tables(out)


def test_b_decoder_bound_to_the_exact_checkpoint_digest(base_run, s10, tmp_path):
    """A consistently retrained inner checkpoint (new weights, lineage-valid metadata, regenerated records) no longer
    matches the checkpoint the decoder was fitted on."""
    r = clone(base_run, tmp_path)
    run, ident = r["run"], r["ident"]
    canon = GA.alias_map(run)["inner_A_microglia_k0"]
    d = GA.adapter_dir(run, canon)
    (d / "adapter_model.safetensors").write_bytes(b"retrained adapter weights")
    meta = json.loads((d / "train_meta.json").read_text())
    dg = GA.adapter_digest(d)
    meta.update(adapter_sha256=dg["adapter_model_sha256"], adapter_digest=dg["digest"],
                epoch_adapter_sha256={**meta["epoch_adapter_sha256"], "3": dg["adapter_model_sha256"]})
    (d / "train_meta.json").write_text(json.dumps(meta))
    assert GA.verify_checkpoint(run, canon, ident)[1] == []
    for g, c in GA.alias_map(run).items():
        if c == canon:
            for f in (run / "generations" / g).glob("*.jsonl"):
                rewrite_jsonl(f, lambda recs: [{**x, "adapter_sha256": dg["digest"]} for x in recs])
    assert run10(s10, r, tmp_path / "out", DRY) == 2
    reasons = " ".join(_decision(tmp_path / "out", True)["invalidation_reasons"])
    assert "adapter_sha256" in reasons and "stale decoder" in reasons, reasons


@pytest.mark.parametrize("consistent", [False, True])
def test_c_lora_alpha_in_adapter_config_is_invalid(base_run, s10, tmp_path, monkeypatch, consistent):
    """(c) lora_alpha 32 -> 64 with the same weights: INVALID. With ``consistent`` the metadata and every record are
    updated to the new digest too, so only the locked-configuration check can catch it."""
    r = clone(base_run, tmp_path)
    run, fid = r["run"], "outer_A_neurons"
    d = GA.adapter_dir(run, fid)
    write_adapter_config(d, lora_alpha=64)
    if consistent:
        dg = GA.adapter_digest(d)
        meta = json.loads((d / "train_meta.json").read_text())
        meta.update(adapter_config_sha256=dg["adapter_config_sha256"], adapter_digest=dg["digest"])
        (d / "train_meta.json").write_text(json.dumps(meta))
        for f in (run / "generations" / fid).glob("*.jsonl"):
            rewrite_jsonl(f, lambda recs: [{**x, "adapter_sha256": dg["digest"]} for x in recs])
    errs = GA.verify_checkpoint(run, fid, r["ident"])[1]
    assert any("lora_alpha" in e for e in errs), errs
    out = tmp_path / "out"
    seen = spy_scoring(monkeypatch)
    assert run10(s10, r, out, DRY) == 2
    dd = _decision(out, True)
    assert dd["would_be_verdict"] == "INVALID" and dd["outcomes_opened"] is False and not seen
    assert any("lora_alpha" in x for x in dd["invalidation_reasons"])


def _full_adapter_config(tmp_path) -> dict:
    write_adapter_config(tmp_path)
    return GA.load_adapter_config(tmp_path)


@pytest.mark.parametrize("field,value", [
    ("r", 8), ("r", 16.0), ("lora_alpha", 64), ("lora_dropout", 0.1), ("target_modules", "q_proj"), ("bias", "all"),
    ("task_type", "SEQ_CLS"), ("peft_type", "LOHA"), ("use_rslora", True), ("use_rslora", 0), ("use_dora", True),
    ("alpha_pattern", {"q_proj": 64}), ("rank_pattern", {"q_proj": 4}), ("layers_to_transform", 0),
    ("layers_to_transform", [0]), ("layers_pattern", "layers"), ("init_lora_weights", False),
    ("init_lora_weights", "gaussian"), ("init_lora_weights", 1), ("modules_to_save", ["lm_head"]),
    ("fan_in_fan_out", True), ("megatron_config", {"tp": 2}), ("lora_bias", True), ("layer_replication", [[0, 1]]),
    ("loftq_config", {"loftq_bits": 4}), ("use_qalora", True), ("ensure_weight_tying", True),
    ("inference_mode", "yes"), ("some_future_scaling_knob", 2.0), ("another_unknown_field", False)])
def test_c_every_adapter_config_field_is_checked(tmp_path, field, value):
    """Every locked, scaling, layer and behavior field is compared with an explicit expected value (type-strict, so
    layers_to_transform: 0 and init_lora_weights: false fail), and unknown non-null fields are rejected."""
    cfg = _full_adapter_config(tmp_path)
    assert GA.validate_adapter_config(cfg) == []
    cfg[field] = value
    errs = GA.validate_adapter_config(cfg)
    assert errs and any(field in e for e in errs), errs


def test_c_adapter_config_negative_cases_named_by_the_audit(tmp_path):
    cfg = _full_adapter_config(tmp_path)
    assert GA.validate_adapter_config({**cfg, "layers_to_transform": 0})
    assert GA.validate_adapter_config({**cfg, "init_lora_weights": False})
    # absent optional fields take the PEFT default; an unknown null field is inert; a missing locked field is not
    assert GA.validate_adapter_config({k: v for k, v in cfg.items() if k not in GA.LORA_EXPECTED_DEFAULTS}) == []
    assert GA.validate_adapter_config({**cfg, "some_new_null_option": None}) == []
    assert GA.validate_adapter_config({k: v for k, v in cfg.items() if k != "lora_alpha"})


def test_c_loaded_peft_scaling_is_checked(tmp_path):
    """08 also checks the loaded PEFT model (rank and alpha / r scaling in every LoRA layer)."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, LlamaConfig

    s08 = load_script("08_generate.py")
    cfg = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, vocab_size=64)
    c = GA.LORA_CONFIG
    pm = get_peft_model(AutoModelForCausalLM.from_config(cfg), LoraConfig(
        task_type=c["task_type"], r=c["r"], lora_alpha=c["lora_alpha"], lora_dropout=c["lora_dropout"],
        bias=c["bias"], target_modules=c["target_modules"]))
    pm.save_pretrained(tmp_path / "ad")
    assert GA.validate_adapter_config(GA.load_adapter_config(tmp_path / "ad")) == []
    s08.check_loaded_lora(PeftModel.from_pretrained(AutoModelForCausalLM.from_config(cfg), str(tmp_path / "ad")))
    acfg = GA.load_adapter_config(tmp_path / "ad")
    acfg["lora_alpha"] = 64
    (tmp_path / "ad" / "adapter_config.json").write_text(json.dumps(acfg))
    with pytest.raises(AssertionError):
        s08.check_loaded_lora(PeftModel.from_pretrained(AutoModelForCausalLM.from_config(cfg), str(tmp_path / "ad")))


def test_d_retry_with_changed_predictions_keeps_the_first_seal(base_run, s10, tmp_path, monkeypatch):
    """(d) A second scoring attempt whose predictions differ is INVALID before outcomes; the first seal survives byte
    for byte and the earlier decision in the same output directory is replaced by INVALID."""
    r = clone(base_run, tmp_path)
    out = tmp_path / "out"
    assert run10(s10, r, out, DRY) == 0
    sp = r["run"] / "sealed" / "gate2_dry_run_prediction_seal.json"
    first = sp.read_bytes()
    assert _decision(out, True)["would_be_verdict"] in ("PASS", "FAIL")
    assert run10(s10, r, out, DRY) == 0 and sp.read_bytes() == first  # an identical retry reproduces the seal

    real = s10.FoldScorer.predictions

    def perturbed(self, *a, **k):
        res = real(self, *a, **k)
        rid = next((x for x in sorted(res) if "arm3" in res[x]["arms"]), None)
        if rid is not None:
            res[rid]["arms"]["arm3"]["total"] = res[rid]["arms"]["arm3"]["total"] + 1e-3
        return res

    monkeypatch.setattr(s10.FoldScorer, "predictions", perturbed)
    seen = spy_scoring(monkeypatch)
    assert run10(s10, r, out, DRY) == 2
    d = _decision(out, True)
    assert d["would_be_verdict"] == "INVALID" and d["stage"] == "prediction seal" and d["outcomes_opened"] is False
    assert any("differs from the first seal" in x for x in d["invalidation_reasons"])
    assert sp.read_bytes() == first and not seen
    # a different --out-dir cannot evade the run-root seal
    assert run10(s10, r, tmp_path / "elsewhere", DRY) == 2 and sp.read_bytes() == first


def test_d_missing_scoring_archive_after_the_seal_replaces_a_stale_decision(base_run, s10, tmp_path):
    r = clone(base_run, tmp_path)
    out = tmp_path / "out"
    assert run10(s10, r, out, DRY) == 0
    victim = sorted((r["run"] / "lock" / "scoring").glob("*.npz"))[0]
    victim.unlink()
    assert run10(s10, r, out, DRY) == 2
    d = _decision(out, True)
    assert d["would_be_verdict"] == "INVALID" and d["stage"] == "scoring"
    assert any("missing scoring archive" in x for x in d["invalidation_reasons"])


def test_d_scoring_archive_tampering_is_invalid(base_run, s10, tmp_path):
    r = clone(base_run, tmp_path)
    victim = sorted((r["run"] / "lock" / "scoring").glob("*.npz"))[0]
    victim.write_bytes(victim.read_bytes() + b"x")
    assert run10(s10, r, tmp_path / "out", DRY) == 2
    d = _decision(tmp_path / "out", True)
    assert d["stage"] == "scoring" and any("hash mismatch" in x for x in d["invalidation_reasons"])


def _passing_preflight(ident: dict, mode: str) -> dict:
    """The full check inventory Step 07 emits (gate2_audit.REQUIRED_PREFLIGHT_CHECKS), every check passing."""
    return {"status": "complete", "all_ok": True, "attempt_id": "test-attempt-0001", "gate2_run_id": ident["run_id"],
            "branch": mode, "fit_id": "outer_B_columbia",
            "checks": {k: True for k in GA.REQUIRED_PREFLIGHT_CHECKS},
            "split_c_inputs": ident["split_c_inputs"], "projected_fit_hours": 1.0}


def _verify_ready(run: Path, mode: str):
    import subprocess
    import sys

    text = (ROOT / "slurm" / "submit_gate2.sh").read_text()
    code = text.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    return subprocess.run([sys.executable, "-c", code, str(run), mode, str(ROOT)], capture_output=True, text=True,
                          cwd="/")


def test_e_failed_preflight_retry_replaces_an_earlier_pass(base_run, s10, tmp_path):
    """(e) After a passing preflight, a retry that fails (here: a mutated parity reference) leaves preflight.json at
    all_ok false; scoring and submission both refuse it, and every attempt is traced."""
    r = clone(base_run, tmp_path)
    run, ident = r["run"], r["ident"]
    reader = G.StoreReader(run / "lock")
    mode = reader.manifest["mode"]
    pf = run / "preflight" / "preflight.json"
    GA.publish_preflight(pf, _passing_preflight(ident, mode))

    class A:
        run_root = run
    assert s10.validate_preflight(A, reader, ident) == []

    ref = json.loads((ROOT / GA.SPLIT_C_INPUTS["sanity_reference"]).read_text())
    k = sorted(ref["records"])[0]
    ref["records"][k]["raw_output"] = "+IFNG " + ref["records"][k]["raw_output"]
    bad_ref = tmp_path / "gate1_sherlock_reference.json"
    bad_ref.write_text(json.dumps(ref))
    s07 = load_script("07_train_lora.py")
    with pytest.raises(SystemExit) as e:
        s07.main(["--run-root", str(run), "--fit-id", "outer_B_columbia", "--model", str(r["snapshot"]),
                  "--out-dir", str(run / "preflight"), "--preflight-only", "--preflight-out", str(pf),
                  "--sanity-reference", str(bad_ref)])
    assert "sanity_reference" in str(e.value)
    rec = json.loads(pf.read_text())
    assert rec["all_ok"] is False and rec["status"] == "error" and "sanity_reference" in rec["error"]
    errs = s10.validate_preflight(A, reader, ident)
    assert any("all_ok is not true" in x for x in errs)
    names = [p.name for p in (run / "preflight" / "preflight_attempts").glob("*.json")]
    assert sorted(t for t in ("_pass.json", "_in_progress.json", "_error.json") for n in names if n.endswith(t)) == \
        ["_error.json", "_in_progress.json", "_pass.json"] and len(names) == 3
    res = _verify_ready(run, mode)
    assert res.returncode != 0 and "all_ok is not true" in res.stderr

    # a complete attempt whose checks fail is equally authoritative
    GA.publish_preflight(pf, {**_passing_preflight(ident, mode), "all_ok": False,
                              "checks": {**_passing_preflight(ident, mode)["checks"],
                                         "same_gpu_base_vs_adapter_disabled_token_parity": False}})
    assert json.loads(pf.read_text())["all_ok"] is False and s10.validate_preflight(A, reader, ident)


def test_e_preflight_must_carry_the_same_gpu_parity_gate(base_run, s10):
    ident = base_run["ident"]
    rec = {**_passing_preflight(ident, "2fold"), "authoritative": True}
    assert GA.validate_preflight_record(rec, ident, "2fold") == []
    del rec["checks"]["same_gpu_base_vs_adapter_disabled_token_parity"]
    assert GA.validate_preflight_record(rec, ident, "2fold")
    rec = {**_passing_preflight(ident, "2fold"), "authoritative": True, "split_c_inputs": {}}
    assert GA.validate_preflight_record(rec, ident, "2fold")


def test_f_ok_generation_with_zero_tokens_is_invalid(base_run, s10, tmp_path, monkeypatch):
    """(f) A nonempty 'ok' record claiming n_gen_tokens == 0 is INVALID before outcomes."""
    r = clone(base_run, tmp_path)
    rewrite_jsonl(r["run"] / "generations" / "frozen" / "test_A_microglia.jsonl",
                  _set("n_gen_tokens", 0, lambda x: x["status"] == "ok" and x["raw_output"].strip()))
    seen = spy_scoring(monkeypatch)
    assert run10(s10, r, tmp_path / "out", DRY) == 2
    d = _decision(tmp_path / "out", True)
    assert d["would_be_verdict"] == "INVALID" and d["outcomes_opened"] is False and not seen
    assert any("zero generated tokens" in x for x in d["invalidation_reasons"])


def test_seal_publication_never_overwrites(tmp_path):
    p = tmp_path / "sealed" / "s.json"
    seal = {"a": 1, "seal_sha256": "x"}
    assert GA.publish_seal_once(p, seal) == [] and GA.publish_seal_once(p, seal) == []
    first = p.read_bytes()
    assert GA.publish_seal_once(p, {"a": 2, "seal_sha256": "y"}) and p.read_bytes() == first




# ----------------------------------------------------------------------------------------------
# Re-audit round 3: single-read outcomes, scoring-side activity, preflight admission and invalidation, staging
# ----------------------------------------------------------------------------------------------
def test_scoring_deserializes_exactly_the_verified_bytes(base_run, s10, tmp_path, monkeypatch):
    """CRITICAL: each scoring archive is read once, hashed, and parsed from that in-memory buffer. Replacing every
    archive on disk right after its verified read (a TOCTOU race) cannot change a single scored value."""
    import io

    ref, raced = clone(base_run, tmp_path / "a"), clone(base_run, tmp_path / "b")
    assert run10(s10, ref, tmp_path / "out_ref", DRY) == 0

    lock = raced["run"] / "lock"
    hashes = json.loads((lock / "manifest.json").read_text())["store_hashes"]
    npz_digests = {h for rel, h in hashes.items() if rel.startswith("scoring/") and rel.endswith(".npz")}
    real_read, real_load = GA.read_verified, np.load
    swapped, buffers = [], []

    def racing_read(path, expected, what):
        raw = real_read(path, expected, what)
        path = Path(path)
        if path.suffix == ".npz" and "/scoring/" in str(path):  # replace the file after the digest check
            with real_load(io.BytesIO(raw), allow_pickle=False) as z:
                arrs = {k: np.asarray(z[k]) for k in z.files}
            arrs["lfc"] = (-arrs["lfc"] + 0.5).astype(arrs["lfc"].dtype)
            np.savez_compressed(path, **arrs)
            assert G.sha256_bytes(path.read_bytes()) != expected
            swapped.append(path.name)
        return raw

    def spy_load(f, *a, **k):
        if isinstance(f, io.BytesIO):
            buffers.append(G.sha256_bytes(f.getvalue()))
        else:
            assert "/scoring/" not in str(f), f"scoring archive reopened from disk: {f}"
        return real_load(f, *a, **k)

    monkeypatch.setattr(GA, "read_verified", racing_read)
    monkeypatch.setattr(np, "load", spy_load)
    assert run10(s10, raced, tmp_path / "out_raced", DRY) == 0
    assert swapped and sorted(swapped) == sorted(p.name for p in (lock / "scoring").glob("*.npz"))
    # np.load received in-memory buffers whose bytes are exactly the locked (verified) archive bytes: bundles and
    # training-store archives are single-read too, and every scoring archive was deserialized from its verified buffer
    assert set(buffers) <= set(hashes.values())
    scored = [h for h in buffers if h in npz_digests]
    assert len(scored) == len(npz_digests) and set(scored) == npz_digests
    a = (tmp_path / "out_ref" / "gate2_dry_run_per_target.csv").read_bytes()
    b = (tmp_path / "out_raced" / "gate2_dry_run_per_target.csv").read_bytes()
    assert a == b
    d = _decision(tmp_path / "out_raced", True)
    assert d["valid_run"] and d["would_be_verdict"] == _decision(tmp_path / "out_ref", True)["would_be_verdict"]


def test_read_verified_rejects_missing_unbound_and_mismatched_files(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc")
    assert GA.read_verified(p, G.sha256_bytes(b"abc"), "x") == b"abc"
    for path, digest, msg in ((p, G.sha256_bytes(b"abd"), "hash mismatch"), (tmp_path / "nope", "0" * 64, "missing"),
                              (p, None, "no locked digest")):
        with pytest.raises(GA.LockedFileError, match=msg):
            GA.read_verified(path, digest, "x")


def test_manifest_holds_no_per_target_heldout_activity(base_run):
    """HIGH: per-target n_sig_fdr05 / active flags live only in scoring/target_activity.json (digest + cohort-level
    aggregates in the manifest), so StoreReader never deserializes them during fitting or reconstruction."""
    lock = base_run["run"] / "lock"
    man = json.loads((lock / "manifest.json").read_text())
    text = (lock / "manifest.json").read_text()
    assert '"n_sig_fdr05":' not in text and '"by_target":' not in text and '"active":' not in text

    def walk(x):
        if isinstance(x, dict):
            assert "n_sig_fdr05" not in x and "by_target" not in x and "active" not in x, sorted(x)[:8]
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(man)
    ta = man["target_activity"]
    assert ta["file"] == GA.TARGET_ACTIVITY_FILE and set(ta["per_cohort"]) == {c["cohort_id"] for c in man["cohorts"]}
    raw = (lock / GA.TARGET_ACTIVITY_FILE).read_bytes()
    assert G.sha256_bytes(raw) == ta["sha256"] == man["store_hashes"][GA.TARGET_ACTIVITY_FILE]
    rec = json.loads(raw)
    assert sum(len(v) for v in rec["by_target"].values()) == ta["n_occurrences"]
    assert rec["sha256"] == ta["content_sha256"]
    assert G.StoreReader(lock).manifest == man  # what fitting and reconstruction load


def test_target_activity_tampering_is_invalid_after_the_seal(base_run, s10, tmp_path, monkeypatch):
    r = clone(base_run, tmp_path)
    p = r["run"] / "lock" / GA.TARGET_ACTIVITY_FILE
    rec = json.loads(p.read_text())
    t = sorted(rec["by_target"])[0]
    rec["by_target"][t][0]["active"] = not rec["by_target"][t][0]["active"]
    p.write_text(json.dumps(rec))
    seen = spy_scoring(monkeypatch, r["run"] / "sealed" / "gate2_dry_run_prediction_seal.json")
    assert run10(s10, r, tmp_path / "out", DRY) == 2
    d = _decision(tmp_path / "out", True)
    assert d["stage"] == "scoring" and any("target_activity.json hash mismatch" in x for x in d["invalidation_reasons"])
    assert seen and all(s["seal_exists"] for s in seen)


def _admission(s10, run: Path, ident: dict, reader) -> tuple:
    class A:
        run_root = run
    return s10.validate_preflight(A, reader, ident), _verify_ready(run, reader.manifest["mode"])


def test_full_preflight_inventory_is_admitted_at_both_points(base_run, s10, tmp_path):
    r = clone(base_run, tmp_path)
    reader = G.StoreReader(r["run"] / "lock")
    GA.publish_preflight(r["run"] / "preflight" / "preflight.json", _passing_preflight(r["ident"], reader.manifest["mode"]))
    errs, res = _admission(s10, r["run"], r["ident"], reader)
    assert errs == [] and res.returncode == 0, (errs, res.stderr)


@pytest.mark.parametrize("missing", GA.REQUIRED_PREFLIGHT_CHECKS)
def test_omitting_any_required_check_fails_both_admission_points(base_run, s10, tmp_path, missing):
    r = clone(base_run, tmp_path)
    reader = G.StoreReader(r["run"] / "lock")
    rec = _passing_preflight(r["ident"], reader.manifest["mode"])
    del rec["checks"][missing]
    GA.publish_preflight(r["run"] / "preflight" / "preflight.json", rec)
    errs, res = _admission(s10, r["run"], r["ident"], reader)
    assert any("inventory incomplete" in e and missing in e for e in errs), errs
    assert res.returncode != 0 and "inventory incomplete" in res.stderr and missing in res.stderr


@pytest.mark.parametrize("mutation", ["no_plan", "train_tsv", "frozen_tsv", "extra_check", "failed_check"])
def test_plan_and_task_tables_are_mandatory_at_both_admission_points(base_run, s10, tmp_path, mutation):
    r = clone(base_run, tmp_path)
    run = r["run"]
    reader = G.StoreReader(run / "lock")
    rec = _passing_preflight(r["ident"], reader.manifest["mode"])
    if mutation == "no_plan":
        (run / "plan" / "plan.json").unlink()
    elif mutation.endswith("_tsv"):
        t = run / "plan" / f"{mutation.split('_')[0]}_tasks.tsv"
        t.write_text(t.read_text() + "extra\tline\n")
    elif mutation == "extra_check":
        rec["checks"]["unvetted_check"] = True
    else:
        rec["checks"]["resume_equivalence"] = False
    GA.publish_preflight(run / "preflight" / "preflight.json", rec)
    errs, res = _admission(s10, run, r["ident"], reader)
    assert errs and res.returncode != 0, (errs, res.stdout)


def test_preflight_record_is_bound_to_the_canonical_path(base_run, tmp_path):
    """HIGH: --preflight-out / --out-dir cannot redirect a retry; the canonical record is invalidated and then records
    the refusal, so an earlier pass cannot survive."""
    r = clone(base_run, tmp_path)
    run, ident = r["run"], r["ident"]
    pf = run / "preflight" / "preflight.json"
    s07 = load_script("07_train_lora.py")
    for extra in (["--out-dir", str(run / "preflight"), "--preflight-out", str(tmp_path / "elsewhere.json")],
                  ["--out-dir", str(tmp_path / "elsewhere_dir")]):
        GA.publish_preflight(pf, _passing_preflight(ident, "2fold"))
        with pytest.raises(SystemExit) as e:
            s07.main(["--run-root", str(run), "--fit-id", "outer_B_columbia", "--model", str(r["snapshot"]),
                      "--preflight-only"] + extra)
        assert "canonical" in str(e.value)
        rec = json.loads(pf.read_text())
        assert rec["all_ok"] is False and rec["status"] == "error" and "canonical" in rec["error"]
    assert not (tmp_path / "elsewhere.json").exists() and not (tmp_path / "elsewhere_dir").exists()


def _sh_env(tmp_path: Path, run: Path, **extra) -> dict:
    import os

    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "CGB_", "GATE2_"))}
    env.update(GATE2_RUN_ROOT=str(run), GPU_CONSTRAINT="test_gpu_80gb", CGB_BASE=str(tmp_path / "base"), CGB_SIF=str(tmp_path / "no.sif"),
               CGB_SCRATCH=str(tmp_path / "scratch"), **extra)
    return env


@pytest.mark.parametrize("slurm", [True, False])
def test_worker_invalidates_preflight_before_any_setup_can_fail(base_run, s10, tmp_path, slurm):
    """HIGH: gate2_task.sh preflight replaces preflight.json with in_progress before the Slurm, container, snapshot and
    nvidia-smi steps; here it then fails on the missing container (or outside Slurm), and no earlier pass survives."""
    import subprocess

    r = clone(base_run, tmp_path)
    run, ident = r["run"], r["ident"]
    reader = G.StoreReader(run / "lock")
    pf = run / "preflight" / "preflight.json"
    GA.publish_preflight(pf, _passing_preflight(ident, reader.manifest["mode"]))
    assert _admission(s10, run, ident, reader)[0] == []
    env = _sh_env(tmp_path, run, **({"SLURM_JOB_ID": "4242"} if slurm else {}))
    res = subprocess.run(["bash", str(ROOT / "slurm" / "gate2_task.sh"), "preflight"], env=env,
                         capture_output=True, text=True)
    assert res.returncode == 2 and ("missing" in res.stderr if slurm else "outside a Slurm" in res.stderr), res.stderr
    rec = json.loads(pf.read_text())
    assert rec["status"] == "in_progress" and rec["all_ok"] is False and rec["stage"] == "worker_started"
    errs, ready = _admission(s10, run, ident, reader)
    assert any("all_ok is not true" in e for e in errs) and ready.returncode != 0
    assert any(p.name.endswith("_in_progress_worker_started.json") for p in (run / "preflight" / "preflight_attempts").iterdir())


def test_submitter_invalidates_preflight_before_sbatch(base_run, s10, tmp_path):
    """HIGH: submit_gate2.sh preflight invalidates preflight.json before calling sbatch, so a queued, failed or never
    started retry leaves 'main' blocked."""
    import subprocess

    r = clone(base_run, tmp_path)
    run, ident = r["run"], r["ident"]
    reader = G.StoreReader(run / "lock")
    pf = run / "preflight" / "preflight.json"
    GA.publish_preflight(pf, _passing_preflight(ident, reader.manifest["mode"]))
    bindir = tmp_path / "bin"
    bindir.mkdir()
    seen = tmp_path / "seen_at_sbatch.json"
    (bindir / "squeue").write_text("#!/bin/bash\nexit 0\n")
    (bindir / "sbatch").write_text(f"#!/bin/bash\ncp '{pf}' '{seen}'\necho 'sbatch: error: simulated' >&2\nexit 1\n")
    for f in bindir.iterdir():
        f.chmod(0o755)
    import os

    env = _sh_env(tmp_path, run, PATH=f"{bindir}:{os.environ['PATH']}", GATE2_MODE=reader.manifest["mode"])
    res = subprocess.run(["bash", str(ROOT / "slurm" / "submit_gate2.sh"), "preflight"], env=env,
                         capture_output=True, text=True)
    assert res.returncode != 0 and "simulated" in res.stderr, res.stderr
    at_submit = json.loads(seen.read_text())
    assert at_submit["status"] == "in_progress" and at_submit["all_ok"] is False and at_submit["stage"] == "submitted"
    assert json.loads(pf.read_text())["status"] == "in_progress"
    errs, ready = _admission(s10, run, ident, reader)
    assert errs and ready.returncode != 0 and "all_ok is not true" in ready.stderr


def test_submission_reads_the_canonical_check_inventory_from_gate2_audit():
    import ast

    text = (ROOT / "slurm" / "submit_gate2.sh").read_text()
    assert "REQUIRED_PREFLIGHT_CHECKS" in text and "gate2_audit.py" in text
    tree = ast.parse((ROOT / "src" / "cellgemma_brain" / "gate2_audit.py").read_text())
    lit = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) for t in n.targets
           if isinstance(t, ast.Name) and t.id in ("REQUIRED_PREFLIGHT_CHECKS", "N_FIT_SPECS")}
    assert tuple(lit["REQUIRED_PREFLIGHT_CHECKS"]) == GA.REQUIRED_PREFLIGHT_CHECKS and lit["N_FIT_SPECS"] == GA.N_FIT_SPECS
    s07 = (ROOT / "scripts" / "gate2" / "07_train_lora.py").read_text()
    block = s07.split('rep["checks"] = {', 1)[1].split("}", 1)[0]
    emitted = tuple(l.strip().split('"')[1] for l in block.splitlines() if l.strip().startswith('"'))
    assert emitted == GA.REQUIRED_PREFLIGHT_CHECKS




# ----------------------------------------------------------------------------------------------
# Re-audit round 4: verified manifest handed to StoreReader; preflight invalidation order and attempt ownership
# ----------------------------------------------------------------------------------------------
def test_scorer_uses_the_verified_manifest_when_manifest_and_archive_are_replaced(base_run, s10, tmp_path, monkeypatch):
    """CRITICAL: right after load_verified_run verifies lock/manifest.json, replace BOTH a scoring archive (different
    finite LFC, same genes, targets, shape and DEG counts) and the manifest (rebound to the substitute's digest). Step 10
    never reopens the manifest, so it checks the archive against the verified digest and the run is INVALID."""
    r = clone(base_run, tmp_path)
    lock = r["run"] / "lock"
    mp = lock / "manifest.json"
    victim = sorted((lock / "scoring").glob("*.npz"))[0]
    rel = f"scoring/{victim.name}"
    verified_digest = json.loads(mp.read_bytes())["store_hashes"][rel]
    real = GA.load_verified_run
    swapped, manifest_reads = [], []

    def racing(*a, **k):
        ident, manifest, errs = real(*a, **k)
        if not swapped:  # the substitution happens after the verified read, before StoreReader is built
            z = GA.load_npz_bytes(victim.read_bytes())
            z["lfc"] = (-z["lfc"] + 0.5).astype(z["lfc"].dtype)
            with open(victim, "wb") as f:
                np.savez_compressed(f, **z)
            man = json.loads(mp.read_bytes())
            man["store_hashes"][rel] = G.sha256_file(victim)
            G.atomic_write_json(mp, man)
            swapped.append(G.sha256_file(victim))
        return ident, manifest, errs

    real_rb, real_rt = Path.read_bytes, Path.read_text

    def spy_rb(self):
        if swapped and self.name == "manifest.json" and self.parent.name == "lock":
            manifest_reads.append(str(self))
        return real_rb(self)

    def spy_rt(self, *a, **k):
        if swapped and self.name == "manifest.json" and self.parent.name == "lock":
            manifest_reads.append(str(self))
        return real_rt(self, *a, **k)

    monkeypatch.setattr(GA, "load_verified_run", racing)
    monkeypatch.setattr(Path, "read_bytes", spy_rb)
    monkeypatch.setattr(Path, "read_text", spy_rt)
    assert run10(s10, r, tmp_path / "out", DRY) == 2
    monkeypatch.undo()
    assert swapped and swapped[0] != verified_digest
    assert manifest_reads == [], f"lock/manifest.json reopened after verification: {manifest_reads}"
    d = _decision(tmp_path / "out", True)
    assert d["would_be_verdict"] == "INVALID" and d["stage"] == "scoring" and d["outcomes_opened"] is True
    assert any(f"scoring archive {rel} hash mismatch" in x for x in d["invalidation_reasons"]), d["invalidation_reasons"]
    # the substituted pair is self-consistent: a reader that reopened the path would have accepted the archive
    assert json.loads(mp.read_bytes())["store_hashes"][rel] == G.sha256_file(victim)


def test_store_reader_never_opens_the_manifest_path_when_given_the_verified_dict(base_run, tmp_path):
    r = clone(base_run, tmp_path)
    ident, manifest, errs = GA.load_verified_run(r["run"], ROOT)
    assert errs == [] and manifest is not None
    (r["run"] / "lock" / "manifest.json").write_text('{"tampered": true}')
    reader = G.StoreReader(r["run"] / "lock", verified_manifest=manifest)
    assert reader.manifest is manifest and reader.manifest["store_hashes"]
    # and a manifest whose digest does not verify is never returned
    _, m2, errs2 = GA.load_verified_run(r["run"], ROOT)
    assert m2 is None and any("lock manifest digest mismatch" in e for e in errs2)


def _fake_slurm(tmp_path: Path, pf: Path) -> Path:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "squeue").write_text("#!/bin/bash\nexit 0\n")
    (bindir / "sbatch").write_text(f"#!/bin/bash\ncp '{pf}' '{tmp_path / 'seen_at_sbatch.json'}'\n"
                                   f"printf '%s\\n' \"$@\" > '{tmp_path / 'sbatch_args.txt'}'\n"
                                   "echo 'sbatch: error: simulated' >&2\nexit 1\n")
    for f in bindir.iterdir():
        f.chmod(0o755)
    return bindir


@pytest.mark.parametrize("history", ["readonly_dir", "not_a_dir"])
@pytest.mark.parametrize("script", ["submit", "worker", "step07"])
def test_unwritable_history_still_invalidates_the_canonical_preflight(base_run, s10, tmp_path, script, history):
    """HIGH: the canonical preflight.json is replaced (in_progress, all_ok false) BEFORE any history trace, and the trace
    is best effort: an unwritable preflight_attempts/ can never leave an earlier pass admissible."""
    import os
    import subprocess

    r = clone(base_run, tmp_path)
    run, ident = r["run"], r["ident"]
    reader = G.StoreReader(run / "lock")
    pf = run / "preflight" / "preflight.json"
    GA.publish_preflight(pf, _passing_preflight(ident, reader.manifest["mode"]))
    assert _admission(s10, run, ident, reader)[0] == []
    hist = run / "preflight" / "preflight_attempts"
    shutil.rmtree(hist)
    if history == "readonly_dir":
        hist.mkdir()
        hist.chmod(0o500)
    else:
        hist.write_text("not a directory")
    try:
        if script == "step07":
            s07 = load_script("07_train_lora.py")
            with pytest.raises(SystemExit):
                s07.main(["--run-root", str(run), "--fit-id", "outer_B_columbia", "--model", str(r["snapshot"]),
                          "--out-dir", str(tmp_path / "elsewhere_dir"), "--preflight-only"])
            rec = json.loads(pf.read_text())
            assert rec["status"] == "error" and rec["all_ok"] is False and rec["attempt_id"]
        else:
            if script == "submit":
                env = _sh_env(tmp_path, run, PATH=f"{_fake_slurm(tmp_path, pf)}:{os.environ['PATH']}",
                              GATE2_MODE=reader.manifest["mode"])
                cmd, stage = ["bash", str(ROOT / "slurm" / "submit_gate2.sh"), "preflight"], "submitted"
            else:
                env = _sh_env(tmp_path, run)
                cmd, stage = ["bash", str(ROOT / "slurm" / "gate2_task.sh"), "preflight"], "worker_started"
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            assert res.returncode != 0
            assert "history trace not written" in res.stderr or history == "readonly_dir", res.stderr
            rec = json.loads(pf.read_text())
            assert rec["status"] == "in_progress" and rec["all_ok"] is False and rec["stage"] == stage, res.stderr
            assert rec["attempt_id"] and not (run / "preflight" / ".preflight.lock.d").exists()
            if script == "submit":  # the submitter reached sbatch only after the canonical invalidation
                assert "simulated" in res.stderr and json.loads((tmp_path / "seen_at_sbatch.json").read_text()) == rec
    finally:
        if hist.is_dir():
            hist.chmod(0o700)
    errs, ready = _admission(s10, run, ident, reader)
    assert any("all_ok is not true" in e for e in errs) and ready.returncode != 0


def test_attempt_id_propagates_from_submission_to_the_worker(base_run, tmp_path):
    import os
    import subprocess

    r = clone(base_run, tmp_path)
    run = r["run"]
    pf = run / "preflight" / "preflight.json"
    env = _sh_env(tmp_path, run, PATH=f"{_fake_slurm(tmp_path, pf)}:{os.environ['PATH']}", GATE2_MODE="2fold")
    subprocess.run(["bash", str(ROOT / "slurm" / "submit_gate2.sh"), "preflight"], env=env, capture_output=True)
    aid = json.loads(pf.read_text())["attempt_id"]
    assert aid and f"--export=ALL,GATE2_RUN_ROOT={run},GATE2_MODE=2fold,GEN_BS=16,GATE2_PREFLIGHT_ATTEMPT_ID={aid}" in \
        (tmp_path / "sbatch_args.txt").read_text().splitlines()
    # the worker inherits the submitted ID and claims preflight.json for it
    res = subprocess.run(["bash", str(ROOT / "slurm" / "gate2_task.sh"), "preflight"],
                         env=_sh_env(tmp_path, run, GATE2_PREFLIGHT_ATTEMPT_ID=aid), capture_output=True, text=True)
    rec = json.loads(pf.read_text())
    assert res.returncode == 2 and rec["attempt_id"] == aid and rec["stage"] == "worker_started"
    task = (ROOT / "slurm" / "gate2_task.sh").read_text()
    assert 'ENVS+=(--env "GATE2_PREFLIGHT_ATTEMPT_ID=$GATE2_PREFLIGHT_ATTEMPT_ID")' in task
    assert "pf.get('attempt_id') == sys.argv[2]" in task
    # two submissions never share an attempt ID
    subprocess.run(["bash", str(ROOT / "slurm" / "submit_gate2.sh"), "preflight"], env=env, capture_output=True)
    assert json.loads(pf.read_text())["attempt_id"] not in ("", aid)


def test_a_superseded_preflight_worker_cannot_overwrite_a_newer_attempt(base_run, s10, tmp_path, monkeypatch):
    """HIGH: worker OLD claims the attempt; a newer attempt NEW then invalidates preflight.json (through gate2_task.sh).
    When OLD finishes with a full pass, Step 07 refuses to publish it under the lock and exits nonzero; the newer
    attempt's record stays and both admission points refuse to proceed."""
    import subprocess

    r = clone(base_run, tmp_path)
    run, ident = r["run"], r["ident"]
    reader = G.StoreReader(run / "lock")
    mode = reader.manifest["mode"]
    pf = run / "preflight" / "preflight.json"
    old, new = "20261203T000000-1-aaaaaaaaaaaaaaaa", "20261203T000100-2-bbbbbbbbbbbbbbbb"
    GA.publish_preflight(pf, {"status": "in_progress", "all_ok": False, "stage": "worker_started"}, attempt_id=old)
    monkeypatch.setenv(GA.PREFLIGHT_ATTEMPT_ENV, old)
    s07 = load_script("07_train_lora.py")
    published = {}

    def fake_run(args):  # the old worker runs; meanwhile a newer attempt is submitted and its worker starts
        assert GA.current_attempt_id(pf) == old == args.preflight_attempt_id
        GA.publish_preflight(pf, {"status": "in_progress", "all_ok": False, "stage": "submitted"}, attempt_id=new)
        res = subprocess.run(["bash", str(ROOT / "slurm" / "gate2_task.sh"), "preflight"],
                             env=_sh_env(tmp_path, run, GATE2_PREFLIGHT_ATTEMPT_ID=new), capture_output=True, text=True)
        assert res.returncode == 2 and GA.current_attempt_id(pf) == new, res.stderr
        published["before"] = pf.read_bytes()
        s07.publish_result(args, _passing_preflight(ident, mode))  # the old worker's full pass

    monkeypatch.setattr(s07, "run", fake_run)
    with pytest.raises(GA.PreflightSuperseded) as e:
        s07.main(["--run-root", str(run), "--fit-id", "outer_B_columbia", "--model", str(r["snapshot"]),
                  "--out-dir", str(run / "preflight"), "--preflight-only"])
    assert e.value.code and "superseded" in str(e.value.code)
    assert pf.read_bytes() == published["before"]  # neither the pass nor an error record replaced the newer attempt
    rec = json.loads(pf.read_text())
    assert rec["attempt_id"] == new and rec["status"] == "in_progress" and rec["all_ok"] is False
    errs, ready = _admission(s10, run, ident, reader)
    assert any("all_ok is not true" in x for x in errs) and ready.returncode != 0

    # a worker whose inherited ID is already superseded refuses at start and never touches the newer record
    monkeypatch.undo()
    monkeypatch.setenv(GA.PREFLIGHT_ATTEMPT_ENV, old)
    s07 = load_script("07_train_lora.py")
    before = pf.read_bytes()
    with pytest.raises(GA.PreflightSuperseded):
        s07.main(["--run-root", str(run), "--fit-id", "outer_B_columbia", "--model", str(r["snapshot"]),
                  "--out-dir", str(run / "preflight"), "--preflight-only"])
    assert pf.read_bytes() == before

    # the worker that owns the current attempt publishes normally
    monkeypatch.setenv(GA.PREFLIGHT_ATTEMPT_ENV, new)

    def owner_run(args):
        s07.publish_result(args, _passing_preflight(ident, mode))

    monkeypatch.setattr(s07, "run", owner_run)
    s07.main(["--run-root", str(run), "--fit-id", "outer_B_columbia", "--model", str(r["snapshot"]),
              "--out-dir", str(run / "preflight"), "--preflight-only"])
    rec = json.loads(pf.read_text())
    assert rec["attempt_id"] == new and rec["all_ok"] is True and rec["status"] == "complete"
    errs, ready = _admission(s10, run, ident, reader)
    assert errs == [] and ready.returncode == 0, (errs, ready.stderr)


def _hold_lock(pf: Path, age_s: float = 3600.0) -> tuple:
    """A foreign holder of the run root's preflight lock (a paused publisher or a dead one), aged ``age_s``."""
    import os
    import time

    lock = pf.parent / GA.PREFLIGHT_LOCK_DIR
    lock.mkdir(parents=True)
    token = "shell 999999 othernode deadbeefdeadbeefdeadbeefdeadbeef"
    (lock / GA.PREFLIGHT_LOCK_OWNER).write_text(token + "\n")
    old = time.time() - age_s
    os.utime(lock / GA.PREFLIGHT_LOCK_OWNER, (old, old))
    os.utime(lock, (old, old))
    return lock, token


def _release_lock(lock: Path) -> None:  # the holder releases normally
    (lock / GA.PREFLIGHT_LOCK_OWNER).unlink()
    lock.rmdir()


def test_publication_is_serialized_by_the_run_root_preflight_lock(tmp_path):
    """CRITICAL: the lock is strict. A held lock (even one aged far beyond a minute) is never broken: every Python write,
    owner-checked or a fresh-attempt invalidation, raises a TimeoutError without touching preflight.json, the lockdir
    or the holder's owner token. Once the holder releases normally, the next attempt acquires the lock and succeeds."""
    pf = tmp_path / "preflight" / "preflight.json"
    GA.publish_preflight(pf, {"status": "in_progress", "all_ok": False}, attempt_id="A1")
    before = pf.read_bytes()
    lock, token = _hold_lock(pf)
    for kw in ({"attempt_id": "A1", "owner_check": True}, {"attempt_id": "B2"}):  # result write / fresh invalidation
        for rep in ({"status": "complete", "all_ok": True}, {"status": "in_progress", "all_ok": False}):
            with pytest.raises(TimeoutError) as e:
                GA.publish_preflight(pf, rep, lock_timeout_s=0.5, **kw)
            assert isinstance(e.value, GA.PreflightLockTimeout) and "left untouched" in str(e.value)
            assert pf.read_bytes() == before and (lock / GA.PREFLIGHT_LOCK_OWNER).read_text().strip() == token
    assert sorted(p.name for p in lock.iterdir()) == [GA.PREFLIGHT_LOCK_OWNER]
    _release_lock(lock)
    GA.publish_preflight(pf, {"status": "complete", "all_ok": True}, attempt_id="A1", owner_check=True,
                         lock_timeout_s=0.5)
    assert json.loads(pf.read_text())["all_ok"] is True and not lock.exists()
    with pytest.raises(GA.PreflightSuperseded):
        GA.publish_preflight(pf, {"status": "complete", "all_ok": True}, attempt_id="A0", owner_check=True)
    assert not lock.exists()


def test_python_lock_release_requires_this_holders_owner_token(tmp_path, capsys):
    d = tmp_path / "preflight"
    d.mkdir()
    lock = d / GA.PREFLIGHT_LOCK_DIR
    with GA.preflight_lock(d, timeout_s=0.5) as held:
        assert held == lock and (lock / GA.PREFLIGHT_LOCK_OWNER).read_text().startswith("python ")
    assert not lock.exists()  # a normal release removes this holder's lock
    with GA.preflight_lock(d, timeout_s=0.5):
        (lock / GA.PREFLIGHT_LOCK_OWNER).write_text("someone else\n")  # not ours any more
    assert (lock / GA.PREFLIGHT_LOCK_OWNER).read_text() == "someone else\n"
    assert "not owned by this process" in capsys.readouterr().err


@pytest.mark.parametrize("script", ["submit", "worker", "step07"])
def test_a_held_preflight_lock_fails_closed_in_every_writer(base_run, tmp_path, monkeypatch, script):
    """CRITICAL: with preflight/.preflight.lock.d held by another process (aged 1 h, beyond any old staleness rule),
    submit_gate2.sh, gate2_task.sh and Step 07 all exit nonzero without modifying preflight.json and without deleting
    the holder's lockdir or owner token (no stealing, no unlocked fallback). After the holder releases normally, the
    same writer acquires the lock and proceeds."""
    import os
    import subprocess

    r = clone(base_run, tmp_path)
    run = r["run"]
    pf = run / "preflight" / "preflight.json"
    aid = "20261203T000000-1-aaaaaaaaaaaaaaaa"
    GA.publish_preflight(pf, {"status": "in_progress", "all_ok": False, "stage": "submitted"}, attempt_id=aid)
    before = pf.read_bytes()
    lock, token = _hold_lock(pf)
    hist_before = sorted(p.name for p in (run / "preflight" / "preflight_attempts").iterdir())
    s07 = load_script("07_train_lora.py")
    monkeypatch.setattr(GA, "PREFLIGHT_LOCK_TIMEOUT_S", 0.5)
    monkeypatch.setenv(GA.PREFLIGHT_ATTEMPT_ENV, aid)
    monkeypatch.setattr(s07, "run", lambda args: None)
    s07_args = ["--run-root", str(run), "--fit-id", "outer_B_columbia", "--model", str(r["snapshot"]),
                "--out-dir", str(run / "preflight"), "--preflight-only"]

    def attempt():
        if script == "step07":
            try:
                s07.main(s07_args)
            except GA.PreflightLockTimeout as e:
                return 1, str(e)
            return 0, ""
        if script == "submit":
            env = _sh_env(tmp_path, run, PATH=f"{_fake_slurm(tmp_path, pf)}:{os.environ['PATH']}", GATE2_MODE="2fold",
                          GATE2_PREFLIGHT_LOCK_TRIES="3")
            cmd = ["bash", str(ROOT / "slurm" / "submit_gate2.sh"), "preflight"]
        else:
            env = _sh_env(tmp_path, run, SLURM_JOB_ID="4242", GATE2_PREFLIGHT_ATTEMPT_ID=aid,
                          GATE2_PREFLIGHT_LOCK_TRIES="3")
            cmd = ["bash", str(ROOT / "slurm" / "gate2_task.sh"), "preflight"]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        return res.returncode, res.stderr

    rc, err = attempt()
    assert rc != 0 and "left untouched" in err, err
    assert pf.read_bytes() == before
    assert lock.is_dir() and (lock / GA.PREFLIGHT_LOCK_OWNER).read_text().strip() == token
    assert sorted(p.name for p in lock.iterdir()) == [GA.PREFLIGHT_LOCK_OWNER]
    assert sorted(p.name for p in (run / "preflight" / "preflight_attempts").iterdir()) == hist_before
    assert not list((run / "preflight").glob(".preflight.json.*"))
    assert not (tmp_path / "seen_at_sbatch.json").exists()  # the submitter never reached sbatch

    _release_lock(lock)
    rc, err = attempt()
    rec = json.loads(pf.read_text())
    assert not lock.exists() and rec["status"] == "in_progress" and rec["all_ok"] is False, err
    if script == "step07":
        assert rc == 0 and rec["attempt_id"] == aid and rec["stage"] == "step07_started"
    elif script == "submit":
        assert "simulated" in err and rec["stage"] == "submitted" and rec["attempt_id"] != aid
        assert json.loads((tmp_path / "seen_at_sbatch.json").read_text()) == rec
    else:
        assert rc == 2 and "missing" in err and rec["attempt_id"] == aid and rec["stage"] == "worker_started"


def test_shell_lock_release_requires_this_holders_owner_token(tmp_path):
    """The shell release removes the lockdir only if it still carries this process's own token."""
    import subprocess

    txt = (ROOT / "slurm" / "gate2_task.sh").read_text()
    blk = txt.split("# >>> preflight invalidation", 1)[1].split("# <<< preflight invalidation", 1)[0]
    d = tmp_path / "preflight"
    d.mkdir()
    script = "#" + blk + f"""
set -u
d='{d}'
preflight_lock "$d" || exit 10
case "$(cat "$d/.preflight.lock.d/owner")" in "shell $$ "*) ;; *) exit 11 ;; esac
preflight_unlock "$d" || exit 12
[ ! -e "$d/.preflight.lock.d" ] || exit 13
preflight_lock "$d" || exit 14
echo 'someone else' > "$d/.preflight.lock.d/owner"
if preflight_unlock "$d"; then exit 15; fi
[ "$(cat "$d/.preflight.lock.d/owner")" = 'someone else' ] || exit 16
GATE2_PREFLIGHT_LOCK_TRIES=2
if preflight_lock "$d"; then exit 17; fi
[ "$(cat "$d/.preflight.lock.d/owner")" = 'someone else' ] || exit 18
echo ok
"""
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert res.returncode == 0 and res.stdout.strip() == "ok", (res.returncode, res.stderr)
    assert "not owned by this process" in res.stderr and "left untouched" in res.stderr


_NONFINITE = {"nan": "NaN", "inf": "Infinity", "neg_inf": "-Infinity"}


@pytest.mark.parametrize("state", ["replaced_by_failure", "missing", "corrupt", "ambiguous", "nested_ws",
                                   "corrupt_braces", "dup_top", "dup_nested", "nan", "inf", "neg_inf",
                                   "space_id"])
def test_a_delayed_worker_of_a_superseded_attempt_exits_before_its_first_write(base_run, s10, tmp_path, monkeypatch,
                                                                                state):
    """CRITICAL: submissions A then B pass the queue guard; B claims preflight.json and fails. A's delayed worker then
    starts through gate2_task.sh with its inherited (older) GATE2_PREFLIGHT_ATTEMPT_ID. Under the lock and BEFORE any
    write it compares that ID with preflight.json, exits nonzero, releases the lock and leaves B's record byte-identical
    (likewise when the record is missing, corrupt or ambiguous). Step 07 under A's ID refuses the same way, and both
    admission points stay closed."""
    import os
    import subprocess

    r = clone(base_run, tmp_path)
    run, ident = r["run"], r["ident"]
    reader = G.StoreReader(run / "lock")
    pf = run / "preflight" / "preflight.json"
    GA.publish_preflight(pf, _passing_preflight(ident, reader.manifest["mode"]))  # an earlier pass
    senv = _sh_env(tmp_path, run, PATH=f"{_fake_slurm(tmp_path, pf)}:{os.environ['PATH']}", GATE2_MODE="2fold")
    sub = ["bash", str(ROOT / "slurm" / "submit_gate2.sh"), "preflight"]
    subprocess.run(sub, env=senv, capture_output=True)
    aid_a = json.loads(pf.read_text())["attempt_id"]
    subprocess.run(sub, env=senv, capture_output=True)
    aid_b = json.loads(pf.read_text())["attempt_id"]
    assert aid_a and aid_b and aid_a != aid_b
    # B's worker started and its preflight failed: B's failure is the authoritative record
    GA.publish_preflight(pf, {"status": "in_progress", "all_ok": False, "stage": "step07_started"}, attempt_id=aid_b,
                         owner_check=True)
    GA.publish_preflight(pf, {**_passing_preflight(ident, reader.manifest["mode"]), "all_ok": False,
                              "checks": {k: k != "same_gpu_base_vs_adapter_disabled_token_parity"
                                         for k in GA.REQUIRED_PREFLIGHT_CHECKS}},
                         attempt_id=aid_b, owner_check=True)
    if state == "missing":
        pf.unlink()
    elif state == "corrupt":
        pf.write_text('{"status": "complete", "attempt_id": "' + aid_a + '", "all_ok": tr')  # torn, carries A's ID
    elif state == "ambiguous":
        pf.write_text(json.dumps({"attempt_id": aid_b, "nested": {"attempt_id": aid_a}}, indent=1))
    elif state == "nested_ws":  # valid JSON: B owns it at top level (legal whitespace before ':'), A only nested
        pf.write_text('{"status": "complete", "attempt_id" : "' + aid_b + '", "meta": {"attempt_id": "' + aid_a + '"}}\n')
    elif state == "corrupt_braces":  # corrupt JSON with intact outer braces and exactly one (A's) ID
        pf.write_text('{"attempt_id": "' + aid_a + '", bad}\n')
    elif state == "dup_top":  # duplicate top-level key: a last-wins parser would read A
        pf.write_text('{"attempt_id": "' + aid_b + '", "attempt_id": "' + aid_a + '"}\n')
    elif state == "dup_nested":  # A at top level, but a duplicate key deeper down: still not a strict record
        pf.write_text('{"attempt_id": "' + aid_a + '", "meta": {"k": 1, "k": 2}}\n')
    elif state in _NONFINITE:  # A at top level, but a non-standard constant elsewhere: not JSON, never A's record
        pf.write_text('{"attempt_id": "' + aid_a + '", "meta": {"x": ' + _NONFINITE[state] + '}}\n')
    elif state == "space_id":  # a malformed top-level ID owns nothing, not even for a worker carrying that string
        pf.write_text('{"attempt_id": "A 1", "status": "complete"}\n')
    before = pf.read_bytes() if pf.exists() else None
    hist = run / "preflight" / "preflight_attempts"
    hist_before = sorted(p.name for p in hist.iterdir())

    res = subprocess.run(["bash", str(ROOT / "slurm" / "gate2_task.sh"), "preflight"],
                         env=_sh_env(tmp_path, run, SLURM_JOB_ID="5151", GATE2_PREFLIGHT_ATTEMPT_ID=aid_a),
                         capture_output=True, text=True)
    assert res.returncode == 4 and "superseded" in res.stderr, (res.returncode, res.stderr)
    assert "mode=preflight" not in res.stdout  # exited before any further step
    assert (pf.read_bytes() if pf.exists() else None) == before
    assert sorted(p.name for p in hist.iterdir()) == hist_before  # no worker_started trace either
    assert not (run / "preflight" / GA.PREFLIGHT_LOCK_DIR).exists()  # the lock was released
    assert not list((run / "preflight").glob(".preflight.json.*"))

    monkeypatch.setenv(GA.PREFLIGHT_ATTEMPT_ENV, aid_a)  # Step 07 under A's stale ID refuses as well
    s07 = load_script("07_train_lora.py")
    monkeypatch.setattr(s07, "run", lambda args: s07.publish_result(args, _passing_preflight(ident, "2fold")))
    with pytest.raises(GA.PreflightSuperseded):
        s07.main(["--run-root", str(run), "--fit-id", "outer_B_columbia", "--model", str(r["snapshot"]),
                  "--out-dir", str(run / "preflight"), "--preflight-only"])
    assert (pf.read_bytes() if pf.exists() else None) == before
    if state == "replaced_by_failure":
        rec = json.loads(pf.read_text())
        assert rec["attempt_id"] == aid_b and rec["all_ok"] is False and rec["status"] == "complete"
        errs, ready = _admission(s10, run, ident, reader)
        assert any("all_ok is not true" in e for e in errs) and ready.returncode != 0
        # B's own (inherited) worker still owns the record and may start
        res = subprocess.run(["bash", str(ROOT / "slurm" / "gate2_task.sh"), "preflight"],
                             env=_sh_env(tmp_path, run, SLURM_JOB_ID="5152", GATE2_PREFLIGHT_ATTEMPT_ID=aid_b),
                             capture_output=True, text=True)
        assert res.returncode == 2 and GA.current_attempt_id(pf) == aid_b, res.stderr
        assert json.loads(pf.read_text())["stage"] == "worker_started"


@pytest.mark.parametrize("value", [None, "", "  ", 7, True, "A 1", "A1\n", "A/1", ["A1"]])
def test_both_admission_points_require_a_nonempty_attempt_id(base_run, s10, tmp_path, value):
    r = clone(base_run, tmp_path)
    reader = G.StoreReader(r["run"] / "lock")
    rec = _passing_preflight(r["ident"], reader.manifest["mode"])
    pf = r["run"] / "preflight" / "preflight.json"
    G.atomic_write_json(pf, {**rec, "authoritative": True, "attempt_id": value})
    errs, res = _admission(s10, r["run"], r["ident"], reader)
    assert any("attempt_id" in e for e in errs) and res.returncode != 0 and "attempt_id" in res.stderr


def test_shell_invalidation_is_identical_in_both_scripts_and_precedes_history():
    blocks = []
    for name in ("submit_gate2.sh", "gate2_task.sh"):
        txt = (ROOT / "slurm" / name).read_text()
        blk = txt.split("# >>> preflight invalidation", 1)[1].split("# <<< preflight invalidation", 1)[0]
        blocks.append(blk)
        fn = blk.split("invalidate_preflight() {", 1)[1]
        assert fn.index('mv -f "$tmp" "$d/preflight.json"') < fn.index('mkdir -p "$d/preflight_attempts"')
        assert txt.count("invalidate_preflight() {") == 1
    assert blocks[0] == blocks[1]
    assert GA.PREFLIGHT_LOCK_DIR in blocks[0] and GA.PREFLIGHT_ATTEMPT_ENV in blocks[0]


@pytest.mark.parametrize("body,expect", [
    ('{"attempt_id" : "A1", "meta": {"attempt_id": "B2"}}', "A1"),  # top level wins; whitespace before ':' is legal
    ('{\n "meta": {"attempt_id": "B2"},\n "attempt_id":"A1"\n}', "A1"),
    ('{"meta": {"attempt_id": "A1"}}', None),  # only a nested ID: no owner
    ('{"attempt_id": "A1", bad}', None),
    ('{"attempt_id": "B2", "attempt_id": "A1"}', None),
    ('{"attempt_id": "A1", "meta": {"k": 1, "k": 2}}', None),
    ('["attempt_id", "A1"]', None),
    ('{"attempt_id": 7}', None),
    ('{"attempt_id": ""}', None),
    ('{"attempt_id": "A1\\n"}', None),
    ('{"attempt_id": "A 1"}', None),
    ('{"attempt_id": "A1", "meta": NaN}', None),  # NaN / Infinity / -Infinity are not JSON, wherever they appear
    ('{"attempt_id": "A1", "meta": {"x": [Infinity]}}', None),
    ('{"attempt_id": "A1", "x": -Infinity}', None),
    ('{"attempt_id": "A1", "x": 1e400}', "A1"),  # an overflowing literal is still standard JSON syntax
])
def test_shell_and_python_preflight_owner_parse_strictly_and_agree(tmp_path, body, expect):
    """The shell preflight_owner and GA.current_attempt_id both parse real JSON, reject any duplicate key at any level,
    and return only a well-formed top-level string attempt_id."""
    import subprocess

    f = tmp_path / "preflight.json"
    f.write_text(body)
    txt = (ROOT / "slurm" / "gate2_task.sh").read_text()
    blk = txt.split("# >>> preflight invalidation", 1)[1].split("# <<< preflight invalidation", 1)[0]
    res = subprocess.run(["bash", "-c", "#" + blk + f"\npreflight_owner '{f}'"], capture_output=True, text=True)
    assert (res.stdout if res.returncode == 0 else None) == expect, (res.returncode, res.stdout, res.stderr)
    assert GA.current_attempt_id(f) == expect


def test_shell_preflight_owner_fails_closed_without_python3(tmp_path):
    import subprocess

    f = tmp_path / "preflight.json"
    f.write_text('{"attempt_id": "A1"}')
    empty = tmp_path / "bin"
    empty.mkdir()
    txt = (ROOT / "slurm" / "gate2_task.sh").read_text()
    blk = txt.split("# >>> preflight invalidation", 1)[1].split("# <<< preflight invalidation", 1)[0]
    res = subprocess.run(["/bin/bash", "-c", "#" + blk + f"\nPATH='{empty}'; preflight_owner '{f}'"],
                         capture_output=True, text=True)
    assert res.returncode != 0 and res.stdout == ""


@pytest.mark.parametrize("body", ["dup_top", "dup_nested"])
def test_duplicate_key_preflight_is_rejected_by_gate2_audit_and_both_admission_points(base_run, s10, tmp_path, body):
    r = clone(base_run, tmp_path)
    reader = G.StoreReader(r["run"] / "lock")
    rec = {**_passing_preflight(r["ident"], reader.manifest["mode"]), "authoritative": True, "attempt_id": "A1"}
    pf = r["run"] / "preflight" / "preflight.json"
    G.atomic_write_json(pf, rec)
    errs, res = _admission(s10, r["run"], r["ident"], reader)
    assert errs == [] and res.returncode == 0, (errs, res.stderr)  # the strict record itself is admissible
    txt = pf.read_text().rstrip().rstrip("}")
    if body == "dup_top":
        pf.write_text(txt + ', "all_ok": true}\n')  # a repeated (even agreeing) key is never admitted
    else:
        pf.write_text(txt + ', "meta": {"x": 1, "x": 1}}\n')
    with pytest.raises(GA.PreflightRecordError, match="duplicate key"):
        GA.load_preflight_record(pf)
    assert GA.current_attempt_id(pf) is None
    with pytest.raises(GA.PreflightSuperseded):  # no owner-checked write can claim it either
        GA.publish_preflight(pf, {"status": "in_progress"}, attempt_id="A1", owner_check=True)
    errs, res = _admission(s10, r["run"], r["ident"], reader)
    assert any("duplicate key" in e for e in errs), errs
    assert res.returncode != 0 and "duplicate key" in res.stderr, res.stderr


@pytest.mark.parametrize("const", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_constant_preflight_is_rejected_by_gate2_audit_and_both_admission_points(base_run, s10, tmp_path,
                                                                                         const):
    r = clone(base_run, tmp_path)
    reader = G.StoreReader(r["run"] / "lock")
    rec = {**_passing_preflight(r["ident"], reader.manifest["mode"]), "authoritative": True, "attempt_id": "A1"}
    pf = r["run"] / "preflight" / "preflight.json"
    G.atomic_write_json(pf, rec)
    errs, res = _admission(s10, r["run"], r["ident"], reader)
    assert errs == [] and res.returncode == 0, (errs, res.stderr)  # the strict record itself is admissible
    pf.write_text(pf.read_text().rstrip().rstrip("}") + f', "meta": {{"unused": {const}}}}}\n')  # an unused field
    with pytest.raises(GA.PreflightRecordError, match="non-standard JSON constant"):
        GA.load_preflight_record(pf)
    assert GA.current_attempt_id(pf) is None
    before = pf.read_bytes()
    with pytest.raises(GA.PreflightSuperseded):  # no owner-checked write can claim it either
        GA.publish_preflight(pf, {"status": "in_progress"}, attempt_id="A1", owner_check=True)
    assert pf.read_bytes() == before
    errs, res = _admission(s10, r["run"], r["ident"], reader)
    assert any("non-standard JSON constant" in e for e in errs), errs
    assert res.returncode != 0 and "non-standard JSON constant" in res.stderr, res.stderr


@pytest.mark.parametrize("rel", ["lock/run_identity.json", "lock/manifest.json", "plan/plan.json"])
def test_nonfinite_constant_in_any_run_record_is_rejected_at_admission(base_run, s10, tmp_path, rel):
    r = clone(base_run, tmp_path)
    run = r["run"]
    reader = G.StoreReader(run / "lock")
    GA.publish_preflight(run / "preflight" / "preflight.json", _passing_preflight(r["ident"], reader.manifest["mode"]))
    errs, res = _admission(s10, run, r["ident"], reader)
    assert errs == [] and res.returncode == 0, (errs, res.stderr)
    f = run / rel
    txt = f.read_text().rstrip()
    assert txt.endswith("}")
    if f.is_symlink():
        f.unlink()
    f.write_text(txt[:-1] + ', "unused": NaN}\n')
    res = _verify_ready(run, reader.manifest["mode"])
    assert res.returncode != 0 and "non-standard JSON constant" in res.stderr, res.stderr
    if rel == "plan/plan.json":  # Step 10 reads plan.json itself (the identity and manifest are handed in verified)
        errs, _ = _admission(s10, run, r["ident"], reader)
        assert any("non-standard JSON constant" in e for e in errs), errs
    else:
        if rel == "lock/run_identity.json":
            with pytest.raises(GA.StrictJSONError, match="non-standard JSON constant"):
                GA.load_run_identity(run)
        _, man, errs = GA.load_verified_run(run, ROOT)
        if rel == "lock/manifest.json":  # the digest check catches it first; re-seal the identity so only the strict
            assert man is None and any("hash mismatch" in e for e in errs), errs  # parser stands in the way
            ident = {**json.loads((run / "lock" / "run_identity.json").read_text()),
                     "manifest_sha256": G.sha256_bytes(f.read_bytes())}
            ident["run_id"] = GA.identity_id(ident)
            ip = run / "lock" / "run_identity.json"
            if ip.is_symlink():
                ip.unlink()
            ip.write_text(json.dumps(ident))
            _, man, errs = GA.load_verified_run(run, ROOT)
            assert man is None
        assert any("non-standard JSON constant" in e for e in errs), errs


# --- shell runtime: Bash 4.2 (cluster) empty-array expansion, >= 80 GB GPU default, preflight requires prep ---------
_SAFE_ARRAY = __import__("re").compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\[@\]\+"\$\{\1\[@\]\}"\}')


@pytest.mark.parametrize("name", ["gate2_task.sh", "submit_gate2.sh"])
def test_every_array_expansion_is_safe_under_bash42_nounset(name):
    """bash < 4.4 (cluster runs 4.2.46) treats "${arr[@]}" of an EMPTY array as unbound under set -u: every array
    expansion in both scripts must use the ${arr[@]+"${arr[@]}"} idiom."""
    text = (ROOT / "slurm" / name).read_text()
    assert _SAFE_ARRAY.search(text)
    rest = _SAFE_ARRAY.sub("", text)
    assert "[@]" not in rest and "[*]" not in rest, [l for l in rest.splitlines() if "[@]" in l or "[*]" in l]


def _stub_container_env(tmp_path: Path, run: Path) -> tuple:
    """A stub apptainer (records each call's argv, one file per call) and nvidia-smi, so gate2_task.sh reaches
    run_generation under its own set -euo pipefail without a container, GPU or model."""
    import os

    bindir, calls = tmp_path / "stubbin", tmp_path / "calls"
    bindir.mkdir()
    calls.mkdir()
    (bindir / "apptainer").write_text(
        "#!/bin/bash\n"
        f"n=$(ls '{calls}' | wc -l | tr -d ' ')\n"
        f"printf '%s\\n' \"$@\" > '{calls}'/$(printf '%03d' \"$n\")\n"
        "for a in \"$@\"; do [ \"$a\" = -c ] && { echo /stub/snapshot; exit 0; }; done\n"
        "exit 0\n")
    (bindir / "nvidia-smi").write_text("#!/bin/bash\necho 'Stub GPU, 0, 81920 MiB'\n")
    for f in bindir.iterdir():
        f.chmod(0o755)
    sif = tmp_path / "stub.sif"
    sif.write_text("not empty")
    env = _sh_env(tmp_path, run, PATH=f"{bindir}:{os.environ['PATH']}", SLURM_JOB_ID="777", SLURM_ARRAY_TASK_ID="0",
                  CGB_DATA=str(tmp_path / "data"))
    env["CGB_SIF"] = str(sif)
    return env, calls


def _generate_calls(calls: Path) -> list:
    out = []
    for p in sorted(calls.iterdir()):
        argv = p.read_text().splitlines()
        if any(a.endswith("/08_generate.py") for a in argv):
            out.append(argv[argv.index(next(a for a in argv if a.endswith("/08_generate.py"))) + 1:])
    return out


@pytest.mark.parametrize("bash", ["bash", "/bin/bash"])
@pytest.mark.parametrize("case", ["frozen_no_split_c", "frozen_with_split_c", "train_inner_k0"])
def test_run_generation_expands_empty_adapter_and_extra_arrays(tmp_path, case, bash):
    """frozen generation has an empty ad=() and an inner_*_k0 generator without split_c an empty extra=(); both must
    expand to nothing (not abort as unbound) under set -euo pipefail, including the macOS /bin/bash 3.2, which shares
    the bash 4.2 behaviour."""
    import subprocess

    if not Path(bash).exists() and bash.startswith("/"):
        bash = "bash"
    run = tmp_path / "run"
    (run / "plan").mkdir(parents=True)
    if case == "train_inner_k0":
        (run / "plan" / "train_tasks.tsv").write_text("inner_A_k0\tinner_A_k0=test_A_microglia,test_A_astro\n")
        mode = "train"
    else:
        sets = "test_A_microglia" + (",split_c" if case == "frozen_with_split_c" else "")
        (run / "plan" / "frozen_tasks.tsv").write_text(f"frozen\t{sets}\n")
        mode = "frozen"
    env, calls = _stub_container_env(tmp_path, run)
    res = subprocess.run([bash, str(ROOT / "slurm" / "gate2_task.sh"), mode], env=env, capture_output=True, text=True)
    assert res.returncode == 0, (res.returncode, res.stderr)
    assert "unbound variable" not in res.stderr
    gens = _generate_calls(calls)
    assert len(gens) == 1, gens
    argv = gens[0]
    sets_at, out_at = argv.index("--sets"), argv.index("--out-dir")
    if case == "train_inner_k0":
        assert "GATE2_TRAIN_TASK_DONE inner_A_k0" in res.stdout
        assert argv[argv.index("--adapter") + 1] == str(run / "adapters" / "inner_A_k0" / "adapter_final")
        assert argv[argv.index("--generator-id") + 1] == "inner_A_k0"
        assert argv[sets_at + 1:out_at] == ["test_A_microglia", "test_A_astro"]  # extra=() expanded to nothing
        assert "--split-c" not in argv
    else:
        assert "GATE2_FROZEN_TASK_DONE" in res.stdout
        assert "--adapter" not in argv and argv[argv.index("--generator-id") + 1] == "frozen"  # ad=() -> nothing
        want = ["test_A_microglia"] + (["--split-c", "--assets-dir", str(tmp_path / "data" / "cellgemma_assets")]
                                       if case == "frozen_with_split_c" else [])
        assert argv[sets_at + 1:out_at] == want
    assert argv[out_at + 1] == str(run / "generations" / argv[argv.index("--generator-id") + 1])
    assert "" not in argv  # no empty-string arguments from an empty array


def test_preflight_submission_requires_prep_and_a_gpu_constraint(base_run, tmp_path):
    """Submitting preflight to an un-prepped run root (no lock/run_identity.json) exits nonzero before touching
    preflight/ or sbatch. On a prepped root it refuses to run without GPU_CONSTRAINT and passes it to sbatch."""
    import os
    import subprocess

    run = tmp_path / "unprepped"
    pf = run / "preflight" / "preflight.json"
    env = _sh_env(tmp_path, run, PATH=f"{_fake_slurm(tmp_path, pf)}:{os.environ['PATH']}", GATE2_MODE="2fold")
    res = subprocess.run(["bash", str(ROOT / "slurm" / "submit_gate2.sh"), "preflight"], env=env,
                         capture_output=True, text=True)
    assert res.returncode != 0 and "run prep first before submitting preflight" in res.stderr, res.stderr
    assert not (run / "preflight").exists()
    assert not (tmp_path / "sbatch_args.txt").exists() and not (tmp_path / "seen_at_sbatch.json").exists()

    r = clone(base_run, tmp_path)
    assert (r["run"] / "lock" / "run_identity.json").is_file()
    env = {**env, "GATE2_RUN_ROOT": str(r["run"])}
    missing = {k: v for k, v in env.items() if k != "GPU_CONSTRAINT"}
    res = subprocess.run(["bash", str(ROOT / "slurm" / "submit_gate2.sh"), "preflight"], env=missing,
                         capture_output=True, text=True)
    assert res.returncode != 0 and "GPU_CONSTRAINT" in res.stderr, res.stderr
    assert not (tmp_path / "sbatch_args.txt").exists()
    res = subprocess.run(["bash", str(ROOT / "slurm" / "submit_gate2.sh"), "preflight"], env=env,
                         capture_output=True, text=True)
    assert "simulated" in res.stderr, res.stderr  # reached sbatch (the fake one fails)
    args = (tmp_path / "sbatch_args.txt").read_text().splitlines()
    assert args[args.index("-C") + 1] == env["GPU_CONSTRAINT"]
