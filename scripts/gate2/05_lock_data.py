"""Gate 2 step 05: validate processed_all and write the immutable data lock.

Outputs under ``<run-root>/lock/``:
  manifest.json           input hashes, cohort table (ordered-panel digests), alias map, exclusions, fit specs
                          (outer, inner, Arm 4), inner partitions, disjointness assertions, Split C reservations
                          (unwrapped and wrapped prompt hashes, vocabulary digests), source-reuse audit, and the
                          source provenance reconciliation (per cohort: source library, accession, cell type,
                          condition, modality, assigned/used/NTC cell counts, target and gene counts, activity
                          counts; per source library: catalog totals) next to the row fingerprints; never any
                          per-target held-out activity
  run_identity.json       code, design, data lock, branch, model snapshot, tokenizer and EOS IDs, assets, Split C
                          inputs (tasks, IFNG truth file, Gate 1 cluster parity reference, parse vocabulary),
                          generation and training configuration; every later step re-verifies it
  universe_genes.json     sorted union gene universe used by transfer priors
  train_store/<cid>.npz   outcomes of the accessions some fit may train on or cross-fit (union of fit permissions;
                          never Columbia, quarantine or audit labels)
  bundles/<cid>.npz       control-only inference bundles for every outer test cohort (genes, NTC, targets, modality)
  scoring/<cid>.npz       evaluation labels for outer test cohorts (read only by 10_score_gate2.py)
  scoring/target_activity.json  per-target (cohort, n_sig_fdr05, active) records for every cohort; the manifest
                          keeps only its digest and cohort-level aggregate counts (read only by 10, after the seal)
  panel_masks.npz         per-cohort membership in the gene universe
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cellgemma_brain import gate2 as G  # noqa: E402
from cellgemma_brain import gate2_audit as GA  # noqa: E402
from cellgemma_brain.cellgemma_core import wrap_gemma4_turn  # noqa: E402


def fresh_run_root(run_root: Path) -> None:
    lock = run_root / "lock"
    produced = [d for d in ("examples", "adapters", "generations", "fitted", "results", "plan", "preflight", "sealed")
                if (run_root / d).exists()]
    if (lock / "run_identity.json").exists() or (lock / "manifest.json").exists() or produced:
        raise SystemExit(f"[05] {run_root} already holds a lock or outputs ({produced}); use a fresh run root")


def test_table_of(cohorts: Dict[str, G.Cohort]) -> dict:
    out = {}
    for fold, accs in G.OUTER_TEST_ACCESSIONS.items():
        cids = sorted(cid for cid, c in cohorts.items() if c.accession in accs)
        pairs = [(cid, t) for cid in cids for t in cohorts[cid].targets]
        act = [(cid, t) for cid, t in pairs if cohorts[cid].is_active(t)]
        out[fold] = {"cohorts": cids, "eligible_pairs": len(pairs), "active_pairs": len(act),
                     "distinct_active_genes": len({t for _, t in act})}
    return out


def disjointness(cohorts: Dict[str, G.Cohort], specs: List[G.FitSpec]) -> list:
    checks = []
    for s in specs:
        if s.kind == "inner":
            _, outer_purged = G.outer_pool(cohorts, s.outer_fold)
            predicted = G.pool_rows(cohorts, s.heldout_accessions, outer_purged)
        else:
            predicted = [(cid, t) for cid, c in cohorts.items() if c.accession in s.heldout_accessions
                         for t in [G.NTC] + c.targets]
        chk = G.assert_fit_disjoint(cohorts, s, predicted)
        if s.kind == "inner":  # outer test accessions and their targets never reach any inner fit or prior
            test_accs = set(G.OUTER_TEST_ACCESSIONS[s.outer_fold])
            assert not (set(s.train_accessions) & test_accs), s.fit_id
            assert G.accession_targets(cohorts, test_accs) <= set(s.purged_targets), s.fit_id
        checks.append(chk)
    return checks


def train_store_accessions(cohorts: Dict[str, G.Cohort], specs: List[G.FitSpec]) -> set:
    """Union of what any fit may train on or cross-fit (inner held-out halves lie inside outer pools)."""
    fit_accs = set()
    for s in specs:
        fit_accs |= set(s.train_accessions)
        if s.kind == "inner":
            fit_accs |= set(s.heldout_accessions)
    assert G.B_ACCESSION not in fit_accs, "Columbia labels must never enter the training store"
    assert not fit_accs & (G.QUARANTINE_ACCESSIONS | G.AUDIT_ACCESSIONS), fit_accs
    assert fit_accs <= set(G.fitting_accessions(cohorts))
    return fit_accs


def write_lock(lock: Path, cohorts: Dict[str, G.Cohort], specs: List[G.FitSpec], mode: str, sanity_tasks: Path,
               synthetic_outcomes: bool, extra: dict) -> dict:
    """Write universe, masks, stores, Split C seal and manifest; returns the manifest."""
    for sub in ("train_store", "bundles", "scoring"):
        (lock / sub).mkdir(parents=True, exist_ok=True)
    universe = sorted({g for c in cohorts.values() for g in c.genes})
    uidx = {g: i for i, g in enumerate(universe)}
    masks = {}
    for cid, c in cohorts.items():
        m = np.zeros(len(universe), dtype=bool)
        m[[uidx[g] for g in c.genes]] = True
        masks[cid] = m
    np.savez_compressed(lock / "panel_masks.npz", **masks)
    G.atomic_write_json(lock / "universe_genes.json", universe)

    test_table = test_table_of(cohorts)
    test_cids = {cid for fold in G.OUTER_TEST_ACCESSIONS for cid in test_table[fold]["cohorts"]}
    fit_accs = train_store_accessions(cohorts, specs)
    store_hashes = {}
    for cid, c in sorted(cohorts.items()):
        meta = dict(genes=np.array(c.genes), targets=np.array(c.targets), raw_targets=np.array(c.raw_targets),
                    ntc=c.ntc, accession=c.accession, lineage=c.lineage, modality=c.modality,
                    condition=c.condition, n_ntc=c.n_ntc)
        if c.accession in fit_accs:
            p = lock / "train_store" / f"{cid}.npz"
            np.savez_compressed(p, lfc=c.lfc, fdr=c.fdr, n_sig=c.n_sig, n_cells=c.n_cells, **meta)
            store_hashes[f"train_store/{cid}.npz"] = G.sha256_file(p)
        if cid in test_cids:
            p = lock / "bundles" / f"{cid}.npz"
            np.savez_compressed(p, **meta)
            store_hashes[f"bundles/{cid}.npz"] = G.sha256_file(p)
            p = lock / "scoring" / f"{cid}.npz"
            np.savez_compressed(p, lfc=c.lfc, fdr=c.fdr, n_sig=c.n_sig, n_cells=c.n_cells, genes=np.array(c.genes),
                                targets=np.array(c.targets), ntc=c.ntc)
            store_hashes[f"scoring/{cid}.npz"] = G.sha256_file(p)

    # ---- per-target activity (held-out n_sig_fdr05 and active flags): scoring side only, never in the manifest
    ta = target_activity(cohorts)
    p = lock / GA.TARGET_ACTIVITY_FILE
    G.atomic_write_json(p, ta)
    store_hashes[GA.TARGET_ACTIVITY_FILE] = G.sha256_file(p)
    activity_summary = {
        "file": GA.TARGET_ACTIVITY_FILE, "sha256": store_hashes[GA.TARGET_ACTIVITY_FILE],
        "content_sha256": ta["sha256"], "n_targets": ta["n_targets"],
        "n_occurrences": sum(len(v) for v in ta["by_target"].values()),
        "n_active_occurrences": sum(o["active"] for v in ta["by_target"].values() for o in v),
        "per_cohort": {cid: {"n_targets": len(c.targets), "n_active": int((c.n_sig >= G.ACTIVE_MIN_SIG).sum())}
                       for cid, c in sorted(cohorts.items())},
        "note": "per-target records are in scoring/target_activity.json, read only by step 10 after the seal"}

    # ---- Split C sealed prompts (byte hashes only; never used for fitting)
    sanity = [json.loads(l) for l in open(sanity_tasks, encoding="utf-8") if l.strip()]
    split_c = [{"run_id": t["run_id"], "cohort_id": t["cohort_id"], "target": t["target"], "decoder": t["decoder"],
                "temperature": float(t["temperature"]), "prompt_sha256": G.sha256_text(t["prompt"]),
                "wrapped_prompt_sha256": G.sha256_text(wrap_gemma4_turn(t["prompt"])),
                "vocab_sha256": G.SPLIT_C_VOCAB_SHA256[t["decoder"]]} for t in sanity]
    assert sorted(c["run_id"] for c in split_c) == sorted(G.SPLIT_C_RUN_IDS), [c["run_id"] for c in split_c]

    cohort_table = []
    for cid, c in sorted(cohorts.items()):
        disp = ("quarantine" if c.accession in G.QUARANTINE_ACCESSIONS else
                "audit_only" if c.accession in G.AUDIT_ACCESSIONS else
                "test_B" if c.accession == G.B_ACCESSION else
                "test_A_or_fit" if cid in test_cids else "fit")
        cohort_table.append({"cohort_id": cid, "accession": c.accession, "lineage": c.lineage, "modality": c.modality,
                             "condition": c.condition, "n_genes": len(c.genes), "genes_sha256": G.vocab_digest(c.genes),
                             "n_targets": len(c.targets), "n_active": int((c.n_sig >= G.ACTIVE_MIN_SIG).sum()),
                             "n_ntc": c.n_ntc, "disposition": disp, "targets": list(c.targets),
                             "in_train_store": c.accession in fit_accs,
                             "on_target_expected_sign_frac": _expected_sign_frac(c)})
    partitions = {fold: [s.heldout_accessions for s in specs if s.kind == "inner" and s.outer_fold == fold]
                  for fold in G.PRIMARY_OUTER_FOLDS}
    manifest = {
        "design": "docs/gate2_design.md (Sections 1-5 + Section 6 Fast-Track)",
        "mode": mode, "synthetic_outcomes": bool(synthetic_outcomes),
        "n_cohorts": len(cohorts), "n_universe_genes": len(universe), "universe_sha256": G.vocab_digest(universe),
        "train_store_accessions": sorted(fit_accs),
        "units": {"lfc": "log2, y=(p-c)/ln2", "prompt_baseline": "native log1p CP10K, b=max(0,c+ln2*mu) float32",
                  "prior": "m=(b-c)/ln2 float64 from the stored b", "decoder_residual": "native d",
                  "score": "log2 y_hat=(b+d-c)/ln2; transfer residual d/ln2"},
        "active_definition": f"n_sig_fdr05 >= {G.ACTIVE_MIN_SIG} (sensitivity {G.ACTIVE_SENS_SIG})",
        "alias_map": G.TARGET_ALIASES,
        "exclusions": {"quarantine": sorted(G.QUARANTINE_ACCESSIONS), "audit_only": sorted(G.AUDIT_ACCESSIONS),
                       "reserved_targets": sorted(G.RESERVED_TARGETS), "b_targets": list(G.B_TARGETS)},
        "test_table": test_table,
        "fits": [s.to_json() for s in specs],
        "inner_partitions": partitions,
        "disjointness_checks": disjointness(cohorts, specs),
        "split_c": split_c,
        "cohorts": cohort_table,
        "store_hashes": store_hashes,
        "target_activity": activity_summary,
        **extra,
    }
    assert "target_activity" not in extra, "per-target activity must never enter the shared manifest"
    G.atomic_write_json(lock / "manifest.json", manifest)
    return manifest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--processed", type=Path, required=True, help="data/processed_all")
    ap.add_argument("--lineage-index", type=Path, default=ROOT / GA.PREP_INPUTS["lineage_index"])
    ap.add_argument("--assets-dir", type=Path, required=True)
    ap.add_argument("--sanity-tasks", type=Path, default=ROOT / "data" / "sanity" / "sanity_tasks.jsonl")
    ap.add_argument("--sanity-gt", type=Path, default=ROOT / GA.SPLIT_C_INPUTS["sanity_ground_truth"],
                    help="canonical Split C truth file; its digest is bound into the run identity")
    ap.add_argument("--sanity-reference", type=Path, default=ROOT / GA.SPLIT_C_INPUTS["sanity_reference"],
                    help="saved Gate 1 cluster parity reference; its digest is bound into the run identity")
    ap.add_argument("--parse-vocab", type=Path, default=ROOT / GA.SPLIT_C_INPUTS["parse_vocab"])
    ap.add_argument("--catalog", type=Path, default=ROOT / GA.PREP_INPUTS["catalog"])
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--mode", choices=["2fold", "7030"], default="2fold")
    ap.add_argument("--model", type=Path, required=True, help="local model snapshot (bound into the run identity)")
    args = ap.parse_args(argv)

    lock = args.run_root / "lock"
    fresh_run_root(args.run_root)
    for f in (args.sanity_tasks, args.sanity_gt, args.sanity_reference, args.parse_vocab):
        assert f.is_file() and f.stat().st_size > 0, f"missing Split C input {f}"
    # includes row-level activity, row-to-target identity and NTC validation
    cohorts = G.load_cohorts(args.processed, args.lineage_index)
    expected = {c["cohort_id"] for c in json.loads(args.lineage_index.read_text())["cohorts"]}
    assert set(cohorts) == expected, f"cohort set mismatch: {set(cohorts) ^ expected}"
    assert len(cohorts) == 24, len(cohorts)

    # ---- alias audit: which documented aliases were applied, and no cross-accession collisions introduced
    alias_applied = sorted({(r, c) for co in cohorts.values() for r, c in zip(co.raw_targets, co.targets) if r.upper() != c})
    for t in G.RESERVED_TARGETS:
        assert all(t not in co.targets for co in cohorts.values()), f"reserved {t} is an intervention in the index"

    # ---- B and A table checks (Section 1.3)
    b_cohorts = sorted(cid for cid, c in cohorts.items() if c.accession == G.B_ACCESSION)
    assert b_cohorts == ["GSE289721_iMGL_polyIC", "GSE289721_iMGL_vehicle"], b_cohorts
    b_targets = sorted({t for cid in b_cohorts for t in cohorts[cid].targets})
    assert b_targets == sorted(G.B_TARGETS), b_targets
    b_active = sorted({t for cid in b_cohorts for t in cohorts[cid].targets if cohorts[cid].is_active(t)})
    assert b_active == sorted(G.B_ACTIVE_GENES_EXPECTED), b_active
    test_table = test_table_of(cohorts)
    expect = {"A_microglia": (10, 4, 4), "A_astrocytes": (60, 29, 20), "A_neurons": (40, 12, 12), "B_columbia": (12, 5, 3)}
    for fold, (e, a, g) in expect.items():
        tt = test_table[fold]
        assert (tt["eligible_pairs"], tt["active_pairs"], tt["distinct_active_genes"]) == (e, a, g), (fold, tt)

    # ---- fit specs, partitions
    specs = G.build_fit_specs(cohorts, args.mode)
    for fold in G.PRIMARY_OUTER_FOLDS:
        inner = [s for s in specs if s.kind == "inner" and s.outer_fold == fold]
        if args.mode == "2fold":
            accs, _ = G.outer_pool(cohorts, fold)
            assert sorted(inner[0].heldout_accessions + inner[1].heldout_accessions) == sorted(accs), fold
            assert not set(inner[0].heldout_accessions) & set(inner[1].heldout_accessions), fold
    design_table = {  # docs/gate2_design.md Section 6.2 (H0 per fold); mismatch = failed manifest
        "A_microglia": ["GSE152988", "GSE200774", "GSE284197"],
        "A_astrocytes": ["GSE152988", "GSE284197", "GSE311359"],
        "A_neurons": ["GSE152988", "GSE284197", "GSE311359"],
        "B_columbia": ["GSE152988", "GSE200774", "GSE284197", "GSE311359"],
    }
    if args.mode == "2fold":
        for fold, h0 in design_table.items():
            h = [s.heldout_accessions for s in specs if s.kind == "inner" and s.outer_fold == fold][0]
            assert h == h0, (fold, h, h0)

    input_hashes = {}
    for cid in sorted(cohorts):
        cdir = args.processed / cid
        for f in ("pseudobulks.npz", "ground_truth.json", "qc_table.csv"):
            input_hashes[f"{cid}/{f}"] = G.sha256_file(cdir / f)
    for rel in ("kg_sentences.json", "decoders/k562/model.safetensors", "decoders/k562/config.json",
                "decoders/k562/mean_delta_global.json"):
        input_hashes[f"assets/{rel}"] = G.sha256_file(args.assets_dir / rel)
    k562_cfg = json.loads((args.assets_dir / "decoders/k562/config.json").read_text())
    assert k562_cfg == {"input_dim": 12, "hidden_dims": [32, 32, 32]}, k562_cfg

    provenance = source_provenance(cohorts, args.processed, args.lineage_index, args.catalog)
    for rel in ("cohort_index.json",):
        input_hashes[rel] = G.sha256_file(args.processed / rel)
    input_hashes["results/multilineage_cohort_index.json"] = G.sha256_file(args.lineage_index)
    input_hashes["results/dataset_catalog.json"] = G.sha256_file(args.catalog)
    manifest = write_lock(lock, cohorts, specs, args.mode, args.sanity_tasks, synthetic_outcomes=False,
                          extra={"aliases_applied": alias_applied, "input_hashes": input_hashes,
                                 "source_audit": audit_sources(cohorts), "source_provenance": provenance})
    ident = GA.build_run_identity(ROOT, args.mode, args.model, args.assets_dir, lock / "manifest.json",
                                  args.sanity_tasks, synthetic_outcomes=False, sanity_gt=args.sanity_gt,
                                  sanity_reference=args.sanity_reference, parse_vocab=args.parse_vocab)
    for dec, h in ident["assets"]["split_c_vocab"].items():
        assert h == G.SPLIT_C_VOCAB_SHA256[dec], f"Split C {dec} vocabulary differs from the Gate 1 assets"
    G.atomic_write_json(lock / "run_identity.json", ident)
    print(f"[05] run_id={ident['run_id']} code={ident['code']['combined'][:12]} model={ident['model']['digest'][:12]}")
    print(json.dumps({"mode": args.mode, "fits": [s.fit_id for s in specs], "test_table": manifest["test_table"],
                      "train_store_accessions": manifest["train_store_accessions"],
                      "aliases_applied": alias_applied, "n_checks": len(manifest["disjointness_checks"])}, indent=1))
    print(f"[05] LOCK_OK -> {lock}")


def audit_sources(cohorts) -> dict:
    """Source-reuse evidence (Section 1.2): no NTC vector or perturbation row is byte-identical across cohorts, the
    merged iTF file stays restricted to batch crop_6tf, and the normalization and guide-assignment code is pinned."""
    seen_ntc, seen_rows, dups = {}, {}, []
    for cid, c in sorted(cohorts.items()):
        k = G.sha256_bytes(G.vocab_digest(c.genes).encode() + c.ntc.tobytes())
        if k in seen_ntc:
            dups.append(f"NTC vector of {cid} identical to {seen_ntc[k]}")
        seen_ntc[k] = cid
        for t, row in zip(c.targets, c.lfc):
            k = G.sha256_bytes(G.vocab_digest(c.genes).encode() + row.tobytes())
            if k in seen_rows:
                dups.append(f"{cid}/{t} perturbation row identical to {seen_rows[k]}")
            seen_rows[k] = f"{cid}/{t}"
    assert not dups, dups[:5]
    gp = ROOT / "src" / "cellgemma_brain" / "geo_parsers.py"
    lines = [l for l in gp.read_text(encoding="utf-8").splitlines() if '"GSE335887_iTF_crop"' in l and "h5ad" in l]
    assert len(lines) == 1 and lines[0].rstrip().rstrip(",").rstrip(")").endswith('"crop_6tf"'), lines
    return {"n_ntc_vectors": len(seen_ntc), "n_perturbation_rows": len(seen_rows), "byte_identical_duplicates": 0,
            "itf_crop_batch_restriction": "crop_6tf (removes the 9,040-barcode overlap with iTF CITE)",
            "normalization": "log1p CP10K via geo_parsers._log1p_cp10k_csr; NTC vectors finite, >=0, <=log1p(1e4)",
            "guide_assignment_and_parsers_sha256": G.sha256_file(gp),
            "activity_counts": "every n_sig_fdr05 equals its FDR row (<0.05) and its QC record",
            "row_identity": "every LFC row reproduces its own ground_truth top/bottom genes and on-target LFC"}


PROV_KEYS = ("geo_accession", "source_key", "cell_type", "condition", "modality", "n_ntc", "n_targets",
             "n_cells_assigned", "n_cells_used", "n_genes", "n_active_fdr05_ge100", "n_active_fdr05_ge200")


def source_provenance(cohorts: Dict[str, G.Cohort], processed: Path, lineage_index: Path, catalog: Path) -> dict:
    """Reconcile the source-library, accession and cell provenance of every locked cohort (Section 6.7, MEDIUM 11).

    Per cohort, the processed ``cohort_index.json`` and ``results/multilineage_cohort_index.json`` must agree on every
    provenance field, and those fields must equal what the locked rows imply: accession, modality, condition, NTC
    cells, targets, genes, activity counts at both thresholds, cells used = NTC cells + the per-target cells of the
    locked rows, and cells assigned = every QC-table cell (NTC, kept and dropped targets). Per source library, the
    ``results/dataset_catalog.json`` totals must equal the sums over its cohorts (cells used, NTC cells, cohort-target
    pairs), and every cohort must belong to exactly one catalog library whose id is its ``source_key``. Barcode lists
    are not part of processed_all, so cell reuse is reconciled through these counts. Any disagreement fails the lock."""
    import pandas as pd

    idx = {e["cohort_id"]: e for e in json.loads((processed / "cohort_index.json").read_text(encoding="utf-8"))}
    lin = {e["cohort_id"]: e for e in json.loads(lineage_index.read_text(encoding="utf-8"))["cohorts"]}
    cat = json.loads(catalog.read_text(encoding="utf-8"))["datasets"]
    errs, per = [], {}
    for cid, c in sorted(cohorts.items()):
        e, m = idx.get(cid), lin.get(cid)
        if e is None or m is None:
            errs.append(f"{cid}: absent from cohort_index.json or the lineage index")
            continue
        for k in PROV_KEYS:
            if e.get(k) != m.get(k):
                errs.append(f"{cid}: {k} differs between processed cohort_index ({e.get(k)!r}) and lineage index ({m.get(k)!r})")
        qc = pd.read_csv(processed / cid / "qc_table.csv")
        implied = {"geo_accession": c.accession, "modality": c.modality, "condition": c.condition, "n_ntc": c.n_ntc,
                   "n_targets": len(c.targets), "n_genes": len(c.genes),
                   "n_active_fdr05_ge100": int((c.n_sig >= G.ACTIVE_MIN_SIG).sum()),
                   "n_active_fdr05_ge200": int((c.n_sig >= G.ACTIVE_SENS_SIG).sum()),
                   "n_cells_used": int(c.n_cells.sum()) + int(c.n_ntc), "n_cells_assigned": int(qc["n_cells"].sum())}
        for k, v in implied.items():
            got = str(m.get(k)) if k == "condition" else m.get(k)
            if got != v:
                errs.append(f"{cid}: lineage index {k}={m.get(k)!r} but the locked rows imply {v!r}")
        if not m.get("n_cells_used", 0) <= m.get("n_cells_assigned", -1):
            errs.append(f"{cid}: more cells used than assigned")
        homes = [d["id"] for d in cat if cid in (d.get("cohorts") or [])]
        if homes != [m.get("source_key")]:
            errs.append(f"{cid}: catalog libraries {homes} != source_key {m.get('source_key')!r}")
        per[cid] = {**{k: m.get(k) for k in PROV_KEYS}, "lineage": m.get("lineage"),
                    "per_target_cells_sha256": G.canonical_sha([[t, int(n)] for t, n in zip(c.targets, c.n_cells)]),
                    "qc_table_sha256": G.sha256_file(processed / cid / "qc_table.csv")}
    libs = {}
    for d in cat:
        cs = [cid for cid in (d.get("cohorts") or []) if cid in cohorts]
        if not cs:
            continue
        tot = {"cells": sum(per[c]["n_cells_used"] for c in cs if c in per),
               "ntc_cells": sum(per[c]["n_ntc"] for c in cs if c in per),
               "cohort_target_pairs": sum(per[c]["n_targets"] for c in cs if c in per)}
        for k, v in tot.items():
            if d.get(k) != v:
                errs.append(f"catalog {d['id']}: {k}={d.get(k)!r} != sum over its locked cohorts {v}")
        extra = sorted(set(d.get("cohorts") or []) - set(cohorts))
        if extra:
            errs.append(f"catalog {d['id']}: lists cohorts outside the lock {extra}")
        libs[d["id"]] = {"cohorts": sorted(cs), **tot, "status": d.get("status")}
    assert not errs, errs[:8]
    return {"cohorts": per, "source_libraries": libs,
            "rule": "index fields == lineage index == locked-row implications; catalog totals == cohort sums",
            "barcode_lists": "not in processed_all; reuse reconciled through assigned/used/NTC cell counts"}


def target_activity(cohorts: Dict[str, G.Cohort]) -> dict:
    """Per canonical target, every (cohort, n_sig, active) occurrence across cohorts, with a consistency check that
    each cohort's activity calls follow its own validated DEG counts at the locked threshold."""
    out: Dict[str, list] = {}
    for cid, c in sorted(cohorts.items()):
        for t, n in zip(c.targets, c.n_sig):
            assert c.is_active(t) == (int(n) >= G.ACTIVE_MIN_SIG), (cid, t)
            out.setdefault(t, []).append({"cohort_id": cid, "accession": c.accession, "n_sig_fdr05": int(n),
                                          "active": bool(int(n) >= G.ACTIVE_MIN_SIG)})
    return {"n_targets": len(out), "sha256": G.canonical_sha(out), "by_target": out}


def _expected_sign_frac(c: G.Cohort):
    if c.modality == "CRISPR-KO":
        return None
    sign = -1 if c.modality == "CRISPRi" else 1
    vals = [float(c.lfc[i, c.gene_idx[t]]) for i, t in enumerate(c.raw_targets) if t in c.gene_idx]
    if not vals:
        return None
    return round(float(np.mean([np.sign(v) == sign for v in vals])), 4)


if __name__ == "__main__":
    main()
