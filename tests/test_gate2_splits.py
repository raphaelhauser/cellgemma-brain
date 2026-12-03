"""Gate 2 split, purge, reservation and isolation tests (docs/gate2_design.md Sections 1.3, 1.4, 6.2, 6.3)."""

from __future__ import annotations

import numpy as np
import pytest

from gate2_fixtures import DEV, ROOT, G, load_script, make_cohorts


@pytest.fixture(scope="module")
def cohorts():
    return make_cohorts()


@pytest.fixture(scope="module")
def specs(cohorts):
    return G.build_fit_specs(cohorts, "2fold")


def _predicted(cohorts, spec):
    if spec.kind == "inner":
        _, outer_purged = G.outer_pool(cohorts, spec.outer_fold)
        return G.pool_rows(cohorts, spec.heldout_accessions, outer_purged)
    return [(cid, t) for cid, c in cohorts.items() if c.accession in spec.heldout_accessions for t in [G.NTC] + c.targets]


def test_fit_inventory(specs):
    kinds = [s.kind for s in specs]
    assert kinds.count("outer") == 4 and kinds.count("inner") == 8 and kinds.count("arm4") == 1
    assert len(specs) == 13


def test_accession_and_target_disjointness(cohorts, specs):
    for s in specs:
        chk = G.assert_fit_disjoint(cohorts, s, _predicted(cohorts, s))
        assert chk["accession_overlap"] == 0 and chk["target_overlap"] == 0


def test_quarantine_and_audit_never_fit(cohorts, specs):
    for s in specs:
        assert not set(s.train_accessions) & (G.QUARANTINE_ACCESSIONS | G.AUDIT_ACCESSIONS)
    assert "GSE272093" not in G.fitting_accessions(cohorts)
    assert "GSE142078" not in G.fitting_accessions(cohorts)


def test_b_reserved_in_every_a_fold_and_targets_purged_everywhere(cohorts, specs):
    for s in specs:
        if s.outer_fold in G.A_FOLDS:
            assert G.B_ACCESSION not in s.train_accessions
        assert set(G.B_TARGETS) <= set(s.purged_targets)
        assert G.RESERVED_TARGETS <= set(s.purged_targets)
        rows = G.pool_rows(cohorts, s.train_accessions, set(s.purged_targets), s.lineage_restrict)
        # INPP5D also appears in a neuron cohort: purge is global across lineages and modalities
        assert all(t not in G.B_TARGETS for _, t in rows)


def test_global_target_purge_of_test_accession(cohorts):
    accs, purged = G.outer_pool(cohorts, "A_microglia")
    assert "SHARED1" in purged  # targeted in the held-out accession, so purged from MG1_a and TIAN_I too
    rows = G.pool_rows(cohorts, accs, purged)
    assert all(t != "SHARED1" for _, t in rows)


def test_source_duplicates_held_out_together(cohorts, specs):
    """All cohorts of one biological accession sit on the same side of every split."""
    for s in specs:
        for acc in s.heldout_accessions:
            assert acc not in s.train_accessions
    astro = [s for s in specs if s.fit_id == "outer_A_astrocytes"][0]
    assert {c.cohort_id for c in cohorts.values() if c.accession in astro.heldout_accessions} == {"AST_V", "AST_I"}


def test_inner_partition_covers_pool_and_purges_held_targets(cohorts, specs):
    for fold in G.PRIMARY_OUTER_FOLDS:
        accs, purged = G.outer_pool(cohorts, fold)
        inner = [s for s in specs if s.kind == "inner" and s.outer_fold == fold]
        h0, h1 = inner[0].heldout_accessions, inner[1].heldout_accessions
        assert sorted(h0 + h1) == sorted(accs) and not set(h0) & set(h1)
        for s in inner:
            held_t = {t for _, t in G.pool_rows(cohorts, s.heldout_accessions, purged) if t != G.NTC}
            assert held_t <= set(s.purged_targets)
            assert set(G.OUTER_TEST_ACCESSIONS[fold]).isdisjoint(s.train_accessions)


def test_partition_is_deterministic(cohorts):
    accs, purged = G.outer_pool(cohorts, "B_columbia")
    assert G.inner_partition_2fold(cohorts, accs, purged) == G.inner_partition_2fold(cohorts, list(reversed(accs)), purged)


def test_7030_fallback_single_inner(cohorts):
    sp = G.build_fit_specs(cohorts, "7030")
    assert sum(s.kind == "inner" for s in sp) == 4 and len(sp) == 9


def test_arm4_microglia_only(cohorts, specs):
    a4 = [s for s in specs if s.kind == "arm4"][0]
    rows = G.pool_rows(cohorts, a4.train_accessions, set(a4.purged_targets), a4.lineage_restrict)
    assert rows and all(cohorts[c].lineage == "microglia" for c, _ in rows)
    assert G.B_ACCESSION not in a4.train_accessions


def test_prior_excludes_own_accession_and_target(cohorts, specs):
    s = [x for x in specs if x.fit_id == "outer_B_columbia"][0]
    rows = G.pool_rows(cohorts, s.train_accessions, set(s.purged_targets))
    pool = G.PriorPool(cohorts, rows, sorted({g for c in cohorts.values() for g in c.genes}))
    mu, src, prov = pool.query("microglia", "CRISPRi", "GSE335887", {"T1"})
    assert all(e["accession"] != "GSE335887" for e in prov["contributing"])
    # leave-target-out: removing T1 changes nothing when T1 is only in the excluded accession
    mu2, _, _ = pool.query("microglia", "CRISPRi", "GSE335887", set())
    assert np.allclose(mu, mu2)


def test_prior_fallback_strata(cohorts):
    rows = G.pool_rows(cohorts, ["GSE152988"], set())
    pool = G.PriorPool(cohorts, rows, sorted({g for c in cohorts.values() for g in c.genes}))
    mu, src, _ = pool.query("astrocytes", "CRISPRi", "GSE182308", set())
    assert (src == 1).all()  # no astrocyte cohort -> same modality across lineages
    mu, src, _ = pool.query("astrocytes", "CRISPR-KO", "GSE182308", set())
    assert (src == 2).all()  # no KO cohort -> all fitting cohorts
    empty = G.PriorPool(cohorts, [], sorted(cohorts["NEU"].genes))
    mu, src, _ = empty.query("neurons", "CRISPRi", None, set())
    assert (src == 3).all() and (mu == 0).all()


def test_heldout_label_mutation_leaves_fitting_artifacts_identical(specs):
    """Mutating every held-out perturbation matrix of a fold leaves that fold's priors, prompt bytes, baselines and
    training targets byte-identical (outer, inner and Arm 4 fits)."""
    kg = {"T1": "T1 desc"}
    base_co = make_cohorts()
    universe = sorted({g for c in base_co.values() for g in c.genes})
    uidx = {g: i for i, g in enumerate(universe)}
    for fold in G.PRIMARY_OUTER_FOLDS:
        mutated = make_cohorts()
        for c in mutated.values():
            if c.accession in G.OUTER_TEST_ACCESSIONS[fold]:
                c.lfc = c.lfc * -7.0 + 3.0
                c.fdr = np.zeros_like(c.fdr)
                c.n_sig = c.n_sig * 0 + 999
        assert artifacts_for_fold(mutated, specs, fold, kg, universe, uidx) == \
            artifacts_for_fold(base_co, specs, fold, kg, universe, uidx), fold


def artifacts_for_fold(co, specs, fold, kg, universe, uidx):
    out = []
    for s in specs:
        if s.outer_fold != fold:
            continue
        rows = G.pool_rows(co, s.train_accessions, set(s.purged_targets), s.lineage_restrict)
        pool = G.PriorPool(co, rows, universe)
        for cid, t in rows + _predicted(co, s):
            pr = G.row_prompt(pool, co[cid], t, kg, uidx, set() if t == G.NTC else {t})
            out.append(G.sha256_text(pr["prompt"]) + G.sha256_bytes(pr["b"].tobytes()))
            if t != G.NTC and co[cid].accession in s.train_accessions:
                r = co[cid].row(t)
                up, dn = G.residual_reply_genes(co[cid].genes, co[cid].ntc, co[cid].lfc[r], co[cid].fdr[r], pr["m"])
                out.append(G.reply_text(up, dn))
    return out


def test_canonical_aliases():
    assert G.canonical_target("h2afz") == "H2AZ1"
    assert G.canonical_target(" MARCH1 ") == "MARCHF1"
    assert G.canonical_target("TREM2") == "TREM2"


@pytest.mark.skipif(not (DEV / "processed_all").exists(), reason="local dev copy of processed_all not present")
def test_real_index_matches_design_table():
    co = G.load_cohorts(DEV / "processed_all", ROOT / "results" / "multilineage_cohort_index.json")
    specs = G.build_fit_specs(co, "2fold")
    h0 = {s.outer_fold: s.heldout_accessions for s in specs if s.kind == "inner" and s.inner_index == 0}
    assert h0 == {"A_microglia": ["GSE152988", "GSE200774", "GSE284197"],
                  "A_astrocytes": ["GSE152988", "GSE284197", "GSE311359"],
                  "A_neurons": ["GSE152988", "GSE284197", "GSE311359"],
                  "B_columbia": ["GSE152988", "GSE200774", "GSE284197", "GSE311359"]}
    for s in specs:
        G.assert_fit_disjoint(co, s, _predicted(co, s))
    assert all(t not in c.targets for c in co.values() for t in G.RESERVED_TARGETS)


# ----------------------------------------------------------------------------------------------
# Nested Ridge (audit HIGH 4): the real 09 pipeline, mutated inner validation outcomes
# ----------------------------------------------------------------------------------------------
def _ridge_inputs(co):
    accs, purged = G.outer_pool(co, "B_columbia")
    universe = sorted({g for c in co.values() for g in c.genes})
    out_genes = sorted({g for c in co.values() if c.accession == G.B_ACCESSION for g in c.genes})
    kg = {f"T{i}": f"T{i} kinase signalling {i % 3}" for i in range(1, 21)}
    return accs, purged, universe, out_genes, kg


def test_ridge_inner_validation_outcomes_never_reach_inner_training():
    s09 = load_script("09_fit_decoders_and_ridge.py")
    base = make_cohorts(varied_panels=True)
    accs, purged, universe, out_genes, kg = _ridge_inputs(base)
    a = "GSE335887"
    assert a in accs
    r0 = s09.ridge_nested_cv(base, accs, purged, kg, universe, out_genes, keep_arrays=True)
    mutated = make_cohorts(varied_panels=True)
    for c in mutated.values():
        if c.accession == a:
            c.lfc = (c.lfc * -3.0 + 0.7).astype(np.float32)
    r1 = s09.ridge_nested_cv(mutated, accs, purged, kg, universe, out_genes, keep_arrays=True)
    f0 = next(d for d in r0["cv_detail"] if d["heldout_accession"] == a)
    f1 = next(d for d in r1["cv_detail"] if d["heldout_accession"] == a)
    for k in ("Ytr", "Mtr", "Xtr", "Xva", "pred"):  # inner training residuals, transforms and predictions
        assert np.array_equal(f0["arrays"][k], f1["arrays"][k]), k
        assert f0["arrays"][k].tobytes() == f1["arrays"][k].tobytes(), k
    assert a not in f0["inner_pool_accessions"]
    assert not np.array_equal(f0["arrays"]["Yva"], f1["arrays"]["Yva"])
    assert f0["val_mse_by_alpha"] != f1["val_mse_by_alpha"]  # validation loss does respond to validation outcomes
    others = [(d0, d1) for d0, d1 in zip(r0["cv_detail"], r1["cv_detail"]) if d0["heldout_accession"] != a]
    assert any(d0["train_residual_sha256"] != d1["train_residual_sha256"] for d0, d1 in others)  # a trains elsewhere


def test_ridge_inner_prior_purges_validation_identities_globally():
    """SHARED1 is targeted in the validation accession and elsewhere; no inner training row or prior may use it."""
    s09 = load_script("09_fit_decoders_and_ridge.py")
    co = make_cohorts()
    accs, purged, universe, out_genes, kg = _ridge_inputs(co)
    r = s09.ridge_nested_cv(co, accs, purged, kg, universe, out_genes)
    d = next(x for x in r["cv_detail"] if x["heldout_accession"] == "GSE335887")
    assert d["n_train_rows"] == len([1 for cid, t in G.pool_rows(co, [x for x in accs if x != "GSE335887"],
                                                               set(purged) | {"T1", "T2", "T3", "SHARED1", "T4", "T5"})
                                     if t != G.NTC])
    assert r["alpha"] in list(s09.ALPHAS)


# ----------------------------------------------------------------------------------------------
# Panels, stores, activity integrity
# ----------------------------------------------------------------------------------------------
def test_permuted_and_unequal_panels_align_by_symbol():
    co = make_cohorts(varied_panels=True)
    assert co["NEU"].genes != co["MGA"].genes and len(co["NEU"].genes) == 50 and co["NPC"].genes == sorted(co["NPC"].genes, reverse=True)
    universe = sorted({g for c in co.values() for g in c.genes})
    rows = G.pool_rows(co, ["GSE250378", "GSE152988"], set())
    pool = G.PriorPool(co, rows, universe)
    mu, src, _ = pool.query("neurons", "CRISPRi", None, set())
    # reorder NPC's panel back to sorted order (columns permuted consistently): the universe prior is unchanged
    c = co["NPC"]
    order = np.argsort(c.genes)
    co2 = make_cohorts(varied_panels=True)
    co2["NPC"].genes = [c.genes[i] for i in order]
    co2["NPC"].gene_idx = {g: i for i, g in enumerate(co2["NPC"].genes)}
    co2["NPC"].lfc = c.lfc[:, order]
    co2["NPC"].ntc = c.ntc[order]
    pool2 = G.PriorPool(co2, rows, universe)
    mu2, src2, _ = pool2.query("neurons", "CRISPRi", None, set())
    assert np.array_equal(mu, mu2) and np.array_equal(src, src2)
    s09 = load_script("09_fit_decoders_and_ridge.py")
    og = {g: i for i, g in enumerate(sorted(co["NPC"].genes))}
    uidx = {g: i for i, g in enumerate(universe)}
    Y1, M1, *_ = s09.residual_matrix(co, pool, [("NPC", "T16")], {}, uidx, og)
    Y2, M2, *_ = s09.residual_matrix(co2, pool2, [("NPC", "T16")], {}, uidx, og)
    assert np.array_equal(Y1, Y2) and np.array_equal(M1, M2)


def test_train_store_never_holds_columbia_labels(cohorts, specs):
    s05 = load_script("05_lock_data.py")
    accs = s05.train_store_accessions(cohorts, specs)
    assert G.B_ACCESSION not in accs and not accs & (G.QUARANTINE_ACCESSIONS | G.AUDIT_ACCESSIONS)
    assert set(G.OUTER_TEST_ACCESSIONS["A_microglia"]) <= accs  # A outcomes legitimately train other folds


def test_row_activity_validation_catches_permuted_rows():
    import pandas as pd

    rng = np.random.default_rng(0)
    fdr = rng.uniform(0, 0.2, (3, 200)).astype(np.float32)
    n_sig = (fdr < 0.05).sum(axis=1)
    targets = ["A", "B", "C"]
    qc = pd.DataFrame({"target": targets, "n_sig_fdr05": n_sig, "n_cells": [30, 40, 50]})
    G.validate_row_activity("c", targets, fdr, n_sig, np.array([30, 40, 50]), qc)
    with pytest.raises(AssertionError):
        G.validate_row_activity("c", targets, fdr[[1, 0, 2]], n_sig, np.array([30, 40, 50]), qc)
    with pytest.raises(AssertionError):
        G.validate_ntc_vector("c", np.array([0.5, np.nan], np.float32), 2)
    with pytest.raises(AssertionError):
        G.validate_ntc_vector("c", np.array([0.5, 12.0], np.float32), 2)  # not log1p CP10K


# ----------------------------------------------------------------------------------------------
# Source provenance and row identity (re-audit MEDIUM): real dev copy of processed_all
# ----------------------------------------------------------------------------------------------
DEV_PROCESSED = DEV / "processed_all"
LINEAGE_INDEX = ROOT / "results" / "multilineage_cohort_index.json"
CATALOG = ROOT / "results" / "dataset_catalog.json"


@pytest.fixture(scope="module")
def real_cohorts():
    return G.load_cohorts(DEV_PROCESSED, LINEAGE_INDEX)


@pytest.mark.skipif(not DEV_PROCESSED.exists(), reason="local dev copy of processed_all not present")
def test_source_provenance_reconciles_on_the_real_cohorts(real_cohorts):
    s05 = load_script("05_lock_data.py")
    pv = s05.source_provenance(real_cohorts, DEV_PROCESSED, LINEAGE_INDEX, CATALOG)
    assert len(pv["cohorts"]) == 24
    for cid, rec in pv["cohorts"].items():
        c = real_cohorts[cid]
        assert rec["geo_accession"] == c.accession and rec["n_cells_used"] == int(c.n_cells.sum()) + c.n_ntc
        assert rec["source_key"] in pv["source_libraries"]
    ta = s05.target_activity(real_cohorts)
    assert sum(len(v) for v in ta["by_target"].values()) == sum(len(c.targets) for c in real_cohorts.values())


@pytest.mark.skipif(not DEV_PROCESSED.exists(), reason="local dev copy of processed_all not present")
@pytest.mark.parametrize("field,delta", [("n_cells_used", 1), ("n_cells_assigned", -1), ("n_ntc", 1),
                                         ("source_key", "GSE000000"), ("geo_accession", "GSE000001")])
def test_source_provenance_rejects_a_changed_field(real_cohorts, tmp_path, field, delta):
    import json

    s05 = load_script("05_lock_data.py")
    idx = json.loads(LINEAGE_INDEX.read_text())
    e = idx["cohorts"][0]
    e[field] = (e[field] + delta) if isinstance(delta, int) else delta
    p = tmp_path / "index.json"
    p.write_text(json.dumps(idx))
    with pytest.raises(AssertionError):
        s05.source_provenance(real_cohorts, DEV_PROCESSED, p, CATALOG)


@pytest.mark.skipif(not DEV_PROCESSED.exists(), reason="local dev copy of processed_all not present")
def test_source_provenance_rejects_a_catalog_total_mismatch(real_cohorts, tmp_path):
    import json

    s05 = load_script("05_lock_data.py")
    cat = json.loads(CATALOG.read_text())
    d = next(d for d in cat["datasets"] if d["id"] == "GSE335887")
    d["cells"] += 9040  # counting the iTF CITE overlap twice
    p = tmp_path / "catalog.json"
    p.write_text(json.dumps(cat))
    with pytest.raises(AssertionError, match="GSE335887"):
        s05.source_provenance(real_cohorts, DEV_PROCESSED, LINEAGE_INDEX, p)


@pytest.mark.skipif(not DEV_PROCESSED.exists(), reason="local dev copy of processed_all not present")
def test_row_identity_rejects_exchanged_lfc_rows():
    """Exchanging two LFC rows leaves the FDR rows, and so every activity count, unchanged; it still fails the lock
    because each row must reproduce its own target's ground-truth extreme genes and on-target fold change."""
    import json

    import pandas as pd

    cid = "GSE289721_iMGL_polyIC"
    z = np.load(DEV_PROCESSED / cid / "pseudobulks.npz")
    gt = json.loads((DEV_PROCESSED / cid / "ground_truth.json").read_text())
    raw = [str(t) for t in z["targets"]]
    genes = [str(g) for g in z["genes"]]
    lfc, fdr = np.asarray(z["lfc_matrix"], np.float32), np.asarray(z["fdr_matrix"], np.float32)
    qc = pd.read_csv(DEV_PROCESSED / cid / "qc_table.csv")
    qc_ok = qc[(qc["passed_min_cells"]) & (qc["target"] != G.NTC)]
    canon = [G.canonical_target(t) for t in raw]
    G.validate_row_identity(cid, raw, canon, genes, lfc, gt, qc_ok)
    sw = lfc.copy()
    sw[[0, 1]] = sw[[1, 0]]
    n_sig = np.array([gt["degs"][t]["n_sig_fdr05"] for t in raw])
    n_cells = np.array([gt["degs"][t]["n_cells"] for t in raw])
    G.validate_row_activity(cid, raw, fdr, n_sig, n_cells, qc_ok)  # the activity check alone cannot see the swap
    with pytest.raises(AssertionError, match="do not match their targets"):
        G.validate_row_identity(cid, raw, canon, genes, sw, gt, qc_ok)
