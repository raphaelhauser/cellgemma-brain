"""Gate 2 step 06: fold-specific priors, byte-exact Stage 1 prompts, signed residual targets, schedules, and
generation prompt sets, all built from the immutable lock written by 05_lock_data.py.

Outputs under ``<run-root>/examples/``:
  fits/<fit_id>/train_examples.jsonl   one record per usable training row (prompt, reply, token counts, hashes)
  fits/<fit_id>/schedule.json          1,536 seeded draws (3 epochs x 512) + repeat counts
  gen/<set_id>.jsonl                   generation prompts (test, K562-prior sensitivity, B microglia prior,
                                       cross-fitted inner held-out rows); no evaluation labels
  gen/<set_id>_prior_support.npz       per-gene prior source code and contributing-cohort count for every prompt
  summary.json                         counts, token statistics, truncation counts, file hashes, isolation audit

This script never opens lock/scoring/. Test-cohort prompts come from control-only bundles.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cellgemma_brain import gate2 as G  # noqa: E402
from cellgemma_brain import gate2_audit as GA  # noqa: E402
from cellgemma_brain.cellgemma_core import wrap_gemma4_turn  # noqa: E402


def load_kg(assets: Path) -> dict:
    return {k.upper(): v for k, v in json.loads((assets / "kg_sentences.json").read_text(encoding="utf-8")).items()}


def write_jsonl(path: Path, recs) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    tmp.replace(path)
    return G.sha256_file(path)


class Tok:
    """Thin tokenizer wrapper that counts tokens of the wrapped prompt; tolerant of a missing tokenizer in tests."""

    def __init__(self, path):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)

    def __call__(self, text, add_special_tokens=False):
        return self.tok(text, add_special_tokens=add_special_tokens)


def build_train_examples(reader: G.StoreReader, spec: G.FitSpec, kg: dict, tok) -> tuple:
    pool, co = reader.prior_pool(spec)
    rows = G.pool_rows(co, spec.train_accessions, set(spec.purged_targets), spec.lineage_restrict)
    train_accs = set(spec.train_accessions)
    purged = set(spec.purged_targets)
    recs, n_trim, fails = [], 0, []
    for cid, t in rows:
        c = co[cid]
        assert c.accession in train_accs and t not in purged
        is_ntc = t == G.NTC
        excl = set() if is_ntc else {t}
        pr = G.row_prompt(pool, c, t, kg, reader.uidx, excl)
        contrib_accs = {x["accession"] for x in pr["prior_provenance"]["contributing"]}
        assert c.accession not in contrib_accs and contrib_accs <= train_accs, (spec.fit_id, cid, t)
        if is_ntc:
            up, dn, cls, n_sig = [], [], "ntc", None
        else:
            r = c.row(t)
            up, dn = G.residual_reply_genes(c.genes, c.ntc, c.lfc[r], c.fdr[r], pr["m"])
            n_sig = int(c.n_sig[r])
            cls = G.row_class(n_sig, False)
        reply = G.reply_text(up, dn)
        ptext = G.perturbation_text(t, c.modality, kg)
        try:
            prompt, n_p, n_r, trim = G.fit_prompt_to_budget(tok, ptext, c.genes, c.ntc, pr["b"], reply)
        except ValueError:
            fails.append(f"{cid}__{t}")
            continue
        if trim["trim_steps"]:
            n_trim += 1
        else:
            assert prompt == pr["prompt"]
        recs.append({
            "example_id": f"{spec.fit_id}__{cid}__{t}", "fit_id": spec.fit_id, "cohort_id": cid,
            "accession": c.accession, "lineage": c.lineage, "modality": c.modality, "condition": c.condition,
            "target": t, "is_ntc": is_ntc, "cls": cls, "n_sig_fdr05": n_sig, "n_reply_up": len(up),
            "n_reply_down": len(dn), "prompt": prompt, "reply": reply, "n_prompt_tokens": n_p,
            "n_reply_tokens": n_r, "n_total_tokens": n_p + n_r, "trim": trim,
            "prompt_sha256": G.sha256_text(prompt), "wrapped_prompt_sha256": G.sha256_text(wrap_gemma4_turn(prompt)),
            "b_sha256": pr["b_sha256"], "m_sha256": pr["m_sha256"], "prior_source_counts": pr["prior_source_counts"],
            "prior_contributing": sorted(contrib_accs), "n_clipped": pr["n_clipped"],
        })
    return recs, n_trim, fails


def gen_rows_for(reader: G.StoreReader, spec: G.FitSpec, set_id: str, kg: dict, tok, prior_kind: str = "transfer",
                 k562_md=None, cohort_source: str = "bundle", prior_spec: G.FitSpec = None) -> tuple:
    """Generation prompts for the accessions a fit predicts. ``prior_spec`` defaults to ``spec``."""
    ps = prior_spec or spec
    pool, _ = reader.prior_pool(ps)
    pool_accs = set(ps.train_accessions)
    recs, support = [], {}
    pool_targets = _pool_targets(pool)
    if cohort_source == "bundle":
        cids = reader.cohort_ids(spec.heldout_accessions)
        cohorts = {cid: reader.bundle(cid) for cid in cids}
        rows = [(cid, t) for cid in cids for t in [G.NTC] + cohorts[cid].targets]
    else:  # inner held-out half: rows come from the outer pool (already purged of outer targets)
        _, outer_purged = G.outer_pool(GA.meta_cohorts(reader.manifest), spec.outer_fold)
        cohorts = reader.train_cohorts(spec.heldout_accessions)
        rows = G.pool_rows(cohorts, spec.heldout_accessions, outer_purged)
    for cid, t in rows:
        c = cohorts[cid]
        assert c.accession not in pool_accs, (set_id, cid)
        assert t == G.NTC or (t in set(ps.purged_targets) and t not in pool_targets), (set_id, cid, t)
        excl = set() if t == G.NTC else {t}
        pr = G.row_prompt(pool, c, t, kg, reader.uidx, excl, prior_kind=prior_kind, k562_md=k562_md)
        if prior_kind == "transfer":
            contrib = {x["accession"] for x in pr["prior_provenance"]["contributing"]}
            assert contrib <= pool_accs and c.accession not in contrib
        ptext = G.perturbation_text(t, c.modality, kg)
        prompt, n_p, _, trim = G.fit_prompt_to_budget(tok, ptext, c.genes, c.ntc, pr["b"], "")
        assert G.rebuild_prompt(ptext, c.genes, c.ntc, pr["b"], trim) == prompt
        rid = f"{set_id}__{cid}__{t}"
        recs.append({
            "run_id": rid, "set_id": set_id, "prior_fit_id": ps.fit_id,
            "predicting_fit_id": spec.fit_id, "outer_fold": spec.outer_fold, "cohort_id": cid,
            "accession": c.accession, "lineage": c.lineage, "modality": c.modality, "condition": c.condition,
            "target": t, "is_ntc": t == G.NTC, "prior_kind": prior_kind, "temperature": 0.0, "prompt": prompt,
            "n_prompt_tokens": n_p, "trim": trim, "prompt_sha256": G.sha256_text(prompt),
            "wrapped_prompt_sha256": G.sha256_text(wrap_gemma4_turn(prompt)),
            "b_sha256": pr["b_sha256"], "m_sha256": pr["m_sha256"], "genes_sha256": G.vocab_digest(c.genes),
            "prior_source_counts": pr["prior_source_counts"], "n_clipped": pr["n_clipped"],
            "prior_contributing": pr["prior_provenance"].get("contributing"),
        })
        support[f"{rid}__src"] = pr["prior_source_per_gene"]
        support[f"{rid}__ncoh"] = pr["prior_support_per_gene"]
    return recs, support


def _pool_targets(pool: G.PriorPool) -> set:
    return {t for e in pool.entries for t in e["targets"]}


def schedule_for(spec: G.FitSpec, recs: list) -> dict:
    lw = {"microglia": 1.0} if spec.lineage_restrict == "microglia" else None
    ids = G.sampling_schedule([{"example_id": r["example_id"], "lineage": r["lineage"], "cls": r["cls"],
                                "cohort_id": r["cohort_id"]} for r in recs], lineage_weights=lw)
    by_id = {r["example_id"]: r for r in recs}
    drawn = [by_id[i] for i in ids]
    return {
        "fit_id": spec.fit_id, "seed": G.SEED, "n_draws": len(ids), "epochs": G.N_EPOCHS,
        "draws_per_epoch": G.DRAWS_PER_EPOCH, "effective_batch": G.EFFECTIVE_BATCH, "n_updates": G.N_UPDATES,
        "lineage_weights": lw or G.LINEAGE_WEIGHTS, "class_weights": G.CLASS_WEIGHTS,
        "example_ids": ids,
        "repeat_counts": {
            "lineage": dict(Counter(r["lineage"] for r in drawn)),
            "cls": dict(Counter(r["cls"] for r in drawn)),
            "modality": dict(Counter(r["modality"] for r in drawn)),
            "cohort": dict(Counter(r["cohort_id"] for r in drawn)),
            "gene_top20": Counter(r["target"] for r in drawn).most_common(20),
            "gene": dict(sorted(Counter(r["target"] for r in drawn).items())),
            "example": dict(sorted(Counter(ids).items())),
            "n_unique_examples": len(set(ids)), "n_unique_targets": len({r["target"] for r in drawn if not r["is_ntc"]}),
        },
        "scheduled_tokens": int(sum(r["n_total_tokens"] for r in drawn)),
        "scheduled_supervised_tokens": int(sum(r["n_reply_tokens"] for r in drawn)),
    }


def training_pool_hash(recs: list) -> str:
    """Order-free hash of the complete training pool (every row, prompt and reply), independent of the fit id."""
    return G.sha256_text("\n".join(sorted(f"{r['cohort_id']}|{r['target']}|{r['wrapped_prompt_sha256']}|"
                                          f"{G.sha256_text(r['reply'])}" for r in recs)))


def main(argv=None, tok=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--assets-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True, help="local model snapshot dir (tokenizer files)")
    ap.add_argument("--fits", nargs="*", default=None, help="subset of fit ids (default all)")
    args = ap.parse_args(argv)

    t0 = time.time()
    lock = args.run_root / "lock"
    out = args.run_root / "examples"
    ident, manifest, errs = GA.load_verified_run(args.run_root, ROOT, model_dir=args.tokenizer,
                                                 assets_dir=args.assets_dir)
    GA.require(errs, "run identity")
    reader = G.StoreReader(lock, verified_manifest=manifest)  # never reopens lock/manifest.json
    kg = load_kg(args.assets_dir)
    k562_md = {k.upper(): float(v) for k, v in json.loads(
        (args.assets_dir / "decoders/k562/mean_delta_global.json").read_text()).items()}
    tok = tok or Tok(args.tokenizer)
    specs = reader.specs()
    if args.fits:
        specs = [s for s in specs if s.fit_id in set(args.fits)]

    summary = {"fits": {}, "gen_sets": {}, "mode": reader.manifest["mode"]}
    for spec in specs:
        recs, n_trim, fails = build_train_examples(reader, spec, kg, tok)
        assert not fails, f"{spec.fit_id}: rows cannot fit {G.TOKEN_BUDGET} tokens: {fails[:5]}"
        assert max(r["n_total_tokens"] for r in recs) <= G.TOKEN_BUDGET
        h = write_jsonl(out / "fits" / spec.fit_id / "train_examples.jsonl", recs)
        sched = schedule_for(spec, recs)
        G.atomic_write_json(out / "fits" / spec.fit_id / "schedule.json", sched)
        tl = np.array([r["n_total_tokens"] for r in recs])
        content = GA.training_content_hash(recs, sched)
        summary["fits"][spec.fit_id] = {
            "training_content_sha256": content, "training_pool_sha256": training_pool_hash(recs),
            "schedule_sha256": G.sha256_file(out / "fits" / spec.fit_id / "schedule.json"),
            "kind": spec.kind, "n_examples": len(recs), "classes": dict(Counter(r["cls"] for r in recs)),
            "lineages": dict(Counter(r["lineage"] for r in recs)), "n_truncated": n_trim, "n_failed_budget": len(fails),
            "tokens_max": int(tl.max()), "tokens_p50": float(np.median(tl)), "tokens_p95": float(np.percentile(tl, 95)),
            "reply_tokens_max": int(max(r["n_reply_tokens"] for r in recs)),
            "n_empty_replies": sum(1 for r in recs if r["reply"] == G.TERMINATOR),
            "examples_sha256": h, "scheduled_tokens": sched["scheduled_tokens"],
            "repeat_counts": {k: v for k, v in sched["repeat_counts"].items() if k not in ("cohort", "gene", "example")},
        }
        print(f"[06] {spec.fit_id}: {len(recs)} examples, tokens max {tl.max()} p95 {np.percentile(tl, 95):.0f}, "
              f"trunc {n_trim}, sched_tokens {sched['scheduled_tokens']} ({time.time() - t0:.0f}s)", flush=True)

    # ---- generation prompt sets
    by_id = {s.fit_id: s for s in reader.specs()}
    sets = [(sid, by_id[f], pk, src, by_id[pf] if pf else None) for sid, f, pk, src, pf in GA.gen_set_plan(reader.manifest)]
    if args.fits:
        sets = [x for x in sets if x[1].fit_id in set(args.fits)]
    inventory = GA.expected_inventory(reader.manifest)
    for set_id, spec, pk, src, prior_spec in sets:
        recs, support = gen_rows_for(reader, spec, set_id, kg, tok, prior_kind=pk, k562_md=k562_md,
                                     cohort_source=src, prior_spec=prior_spec)
        ids = [r["run_id"] for r in recs]
        assert len(ids) == len(set(ids)) and set(ids) == set(inventory[set_id]), f"{set_id}: inventory differs from lock"
        h = write_jsonl(out / "gen" / f"{set_id}.jsonl", recs)
        np.savez_compressed(out / "gen" / f"{set_id}_prior_support.npz", **support)
        tl = np.array([r["n_prompt_tokens"] for r in recs])
        summary["gen_sets"][set_id] = {"n_prompts": len(recs), "n_ntc": sum(r["is_ntc"] for r in recs),
                                       "predicting_fit": spec.fit_id, "prior_fit": (prior_spec or spec).fit_id,
                                       "prior_kind": pk, "prompt_tokens_max": int(tl.max()),
                                       "n_truncated": sum(1 for r in recs if r["trim"]["trim_steps"]), "sha256": h}
        print(f"[06] gen {set_id}: {len(recs)} prompts ({time.time() - t0:.0f}s)", flush=True)

    groups = {}
    for fid, info in summary["fits"].items():
        groups.setdefault(info["training_content_sha256"], []).append(fid)
    for fids in groups.values():  # an alias needs identical draw sequence AND identical full training pool
        assert len({summary["fits"][f]["training_pool_sha256"] for f in fids}) == 1, fids
    summary["training_aliases"] = {fids[0]: fids[1:] for fids in groups.values() if len(fids) > 1}
    summary["unique_trainings"] = [fids[0] for fids in groups.values()]
    summary["gate2_run_id"] = ident["run_id"]

    opened = sorted(set(reader.opened))
    assert not any(o.startswith("scoring/") for o in opened), "06 opened evaluation labels"
    summary["isolation_audit"] = {"opened": opened, "opened_scoring": False}
    summary["elapsed_s"] = round(time.time() - t0, 1)
    G.atomic_write_json(out / ("summary.json" if not args.fits else "summary_subset.json"), summary)
    print(f"[06] EXAMPLES_OK -> {out} ({summary['elapsed_s']}s)")


if __name__ == "__main__":
    main()
