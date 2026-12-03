"""Gate 2 step 10: locked scoring of all arms and the conjunctive pass/fail record (docs/gate2_design.md Section 3).

Order of operations (Section 6.7), each stage gated on the previous one:

0. **Mark the attempt.** The decision file is first replaced by an ``INVALID`` "attempt started" record, so an
   aborted or failed retry can never leave an earlier passing decision in place.
1. **Validate without outcomes.** Run identity (code, design, data lock, model, assets, EOS IDs), the Split C truth
   file (``--sanity-gt``) and tasks against the digests bound in ``lock/run_identity.json``, training-store and bundle
   hashes (never the scoring archives), the authoritative latest preflight (``all_ok`` true, this run, this branch,
   this plan), every production checkpoint's lineage and canonical adapter digest (weights + locked
   ``adapter_config.json``), every generation record against the inventory derived from the lock, decoder and Ridge
   artifact digests, the decoder ancestry (exact equality of the generation-file and adapter digests and record
   contents step 09 consumed with those verified now), and the Split C records. Any error writes ``INVALID`` and
   stops before any outcome is opened or hashed and before any table is written.
2. **Reconstruct and seal.** Lists are reparsed from raw text; continuous vectors are rebuilt for Mean-Shift,
   fold-matched Ridge, Zero-Shot, Vehicle-Calibrated, Arm 1, Arm 2, Arm 3, Arm 4 vs Arm 2 on B and the K562 prior
   sensitivity. The native decoded correction ``d`` is carried through, the transfer residual is ``d / ln 2``
   exactly, and an empty reply reproduces Mean-Shift bitwise. A full-content digest of every prediction array, gene
   order, raw list and checkpoint or comparator artifact is written to the prediction seal. The first seal of a run
   root (``<run-root>/sealed/``) is never replaced: a retry must reproduce it byte for byte, else ``INVALID``.
3. **Open outcomes** (lock/scoring/ archives and scoring/target_activity.json, read only now, each exactly once:
   the bytes read are digest-checked and deserialized in memory, never reopened from disk), validate them, reconcile
   the per-target activity record with the archives, and score Total, Transfer-Residual and Held-Out Cohort-Residual
   views: 1,000-draw perm_z, identity shuffles (720 on B, 1,000 per A accession), paired
   target-cluster bootstrap (10,000), leave-one-active-gene-out on B, NTC counts and magnitudes (predicted
   denominators primary, observed denominators published), lineage leakage, and Split C retention for every primary
   outer adapter replayed with the exact Gate 1 02b RNG convention.
4. **Publish.** All tables, then re-verify the seal, then the decision file last. Production requires all 64 named
   checks and the full budgets; ``--dry-run`` (synthetic-outcome locks only) writes ``gate2_dry_run*`` files with
   status ``DRY_RUN`` and never ``gate2_pass_fail.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cellgemma_brain import gate2 as G  # noqa: E402
from cellgemma_brain import gate2_audit as GA  # noqa: E402
from cellgemma_brain.cellgemma_core import homeostatic_hit_rate, wrap_gemma4_turn  # noqa: E402

VIEWS = ("total", "transfer", "heldout")
METRICS = ("spearman", "pearson", "z", "sign_acc", "raw_z", "raw_sign_acc")
LIST_ARMS = ("mean_shift", "zero_shot", "vehicle_cal", "arm1", "arm2", "arm3", "arm4", "oracle_h")
IFNG_GREEDY = "sanity__wetlab__GSE255658_iMGL_IFNG__IFNG__T0"
IFNG_STOCH = "sanity__wetlab__GSE255658_iMGL_IFNG__IFNG__rep0"
SMOKE = ("sanity__smoke__k562_MYC_KD", "sanity__smoke__tahoe_Panobinostat_0.5uM")
C_GENERATORS = tuple(f"outer_{f}" for f in G.PRIMARY_OUTER_FOLDS) + (G.ARM4_FIT, GA.FROZEN)


class Invalid(Exception):
    pass


def log(msg: str) -> None:
    print(f"[10 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_02b():
    spec = importlib.util.spec_from_file_location("sanity02b", ROOT / "scripts" / "02b_sanity_check_runner.py")
    sb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sb)
    return sb


def load_decoder(path: Path) -> G.SafeExpressionDecoder:
    from safetensors.torch import load_file

    dec = G.SafeExpressionDecoder(12, [32, 32, 32])
    dec.load_state_dict(load_file(str(path)))
    return dec.eval()


# ----------------------------------------------------------------------------------------------
# Arguments and modes
# ----------------------------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--assets-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--sanity-gt", type=Path, default=ROOT / "data" / "sanity" / "sanity_ground_truth.json")
    ap.add_argument("--sanity-tasks", type=Path, default=ROOT / "data" / "sanity" / "sanity_tasks.jsonl")
    ap.add_argument("--compute-json", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="synthetic-outcome locks only; writes gate2_dry_run*.json/csv, never gate2_pass_fail.json")
    ap.add_argument("--n-perm", type=int, default=None, help="dry runs only")
    ap.add_argument("--n-boot", type=int, default=None, help="dry runs only")
    ap.add_argument("--n-shuffle", type=int, default=None, help="dry runs only")
    ap.add_argument("--skip-split-c", action="store_true", help="dry runs only")
    args = ap.parse_args(argv)
    prod = {"n_perm": G.N_PERM, "n_boot": G.N_BOOT, "n_shuffle": G.N_SHUFFLE_A}
    if not args.dry_run:
        if args.skip_split_c:
            ap.error("--skip-split-c is not permitted for a production verdict (Split C is 16 of the 64 checks)")
        for k, v in prod.items():
            if getattr(args, k) is not None and getattr(args, k) != v:
                ap.error(f"--{k.replace('_', '-')} {getattr(args, k)} overrides the production budget {v}")
    for k, v in prod.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    args.prefix = "gate2_dry_run_" if args.dry_run else "gate2_"
    args.decision_name = "gate2_dry_run.json" if args.dry_run else "gate2_pass_fail.json"
    return args


def budgets_of(args) -> dict:
    return {"n_perm": args.n_perm, "n_boot": args.n_boot, "n_shuffle_A": args.n_shuffle, "n_perm_B": G.N_PERM_B,
            "split_c": not args.skip_split_c}


def write_decision(args, verdict: str, invalid: List[str], checks: list, extra: dict) -> None:
    sci_pass = bool(checks) and all(c["pass"] for c in checks)
    rec = {"verdict": verdict if not args.dry_run else None, "valid_run": not invalid,
           "invalidation_reasons": invalid, "all_scientific_checks_pass": sci_pass if not invalid else False,
           "n_checks": len(checks), "n_expected_checks": G.N_EXPECTED_CHECKS,
           "n_failed": sum(not c["pass"] for c in checks), "checks": checks, "budgets": budgets_of(args),
           "primary_arm": "arm3 (multi-lineage LoRA + cross-fitted brain decoder)",
           "decision_rule": "conjunctive; any failed check stops Gate 3 (docs/gate2_design.md Section 3.2)",
           "gate3_started": False, **extra}
    if args.dry_run:
        rec = {"status": "DRY_RUN", "would_be_verdict": verdict,
               "note": "dry run on a synthetic-outcome lock; not a Gate 2 decision", **rec}
    G.atomic_write_json(args.out_dir / args.decision_name, rec)


# ----------------------------------------------------------------------------------------------
# Stage 1: validation without outcomes
# ----------------------------------------------------------------------------------------------
class Inputs:
    def __init__(self, args, reader: G.StoreReader, ident: dict):
        self.args, self.reader, self.ident = args, reader, ident
        self.run_root = args.run_root
        self.inventory = GA.expected_inventory(reader.manifest)
        self.vocab = GA.brain_vocab(args.run_root / "lock")
        self.errors: List[str] = []
        self.prompts: Dict[str, Dict[str, dict]] = {}
        self.gens: Dict[Tuple[str, str], Dict[str, dict]] = {}
        self.adapters: Dict[str, Optional[str]] = {}
        self.files: Dict[str, str] = {}
        self._cache: dict = {}

    def prompt_set(self, set_id: str) -> Dict[str, dict]:
        if set_id not in self.prompts:
            recs, errs = GA.verify_prompt_file(self.run_root, set_id, self.inventory[set_id])
            self.errors += errs
            self.prompts[set_id] = recs
            self.files[f"examples/gen/{set_id}.jsonl"] = G.sha256_file(self.run_root / "examples" / "gen" / f"{set_id}.jsonl")
        return self.prompts[set_id]

    def generations(self, generator: str, set_id: str, prompts: Dict[str, dict], temperature_for=None,
                    vocab_for=None, parser: str = "gate2") -> Dict[str, dict]:
        key = (generator, set_id)
        if key in self.gens:
            return self.gens[key]
        canon, sha, errs = GA.resolve_generator(self.run_root, generator, self.ident, self._cache,
                                                manifest=self.reader.manifest)
        self.errors += errs
        self.adapters[generator] = sha
        info: dict = {}
        recs, errs = GA.load_generations(self.run_root, generator, set_id, prompts, ident=self.ident, canonical=canon,
                                         adapter_sha=sha, vocab_for=vocab_for or (lambda p: self.vocab[p["cohort_id"]]),
                                         temperature_for=temperature_for or (lambda p: 0.0), parser=parser, info=info)
        self.errors += errs
        if "file_sha256" in info:  # digest of exactly the bytes that were validated
            self.files[f"generations/{generator}/{set_id}.jsonl"] = info["file_sha256"]
        self.gens[key] = recs
        return recs


def validate_preflight(args, reader, ident) -> List[str]:
    """The authoritative latest preflight attempt must pass with the full required check inventory, belong to this run
    and branch, and agree with the mandatory plan/plan.json and both task-table digests (same rules as submission)."""
    p = args.run_root / "preflight" / "preflight.json"
    if not p.exists():
        return ["missing passing preflight (preflight/preflight.json)"]
    try:
        pf = GA.load_preflight_record(p)  # strict: corrupt JSON or any duplicate key is rejected
    except (OSError, GA.PreflightRecordError) as e:
        return [f"preflight/preflight.json is unreadable or not strict JSON: {e}"]
    errs = GA.validate_preflight_record(pf, ident, reader.manifest["mode"])
    errs += GA.validate_plan(args.run_root, ident, reader.manifest, pf)  # plan.json is mandatory
    return errs


def validate_fitted(args, ident) -> Tuple[dict, dict, List[str]]:
    errs = []
    fitted = args.run_root / "fitted"
    fs = json.loads((fitted / "fit_summary.json").read_text())
    metas: Dict[Tuple[str, str], dict] = {}
    if fs.get("gate2_run_id") != ident["run_id"]:
        errs.append("fit_summary belongs to a different run identity")
    for fold in G.PRIMARY_OUTER_FOLDS:
        if fold not in fs:
            errs.append(f"fit_summary missing fold {fold}")
            continue
        for kind in ("frozen", "lora"):
            d = fitted / "decoders" / f"{fold}__{kind}"
            sha = G.sha256_file(d / "model.safetensors")
            meta = json.loads((d / "meta.json").read_text())
            metas[(fold, kind)] = meta
            e = fs[fold][f"decoder_{kind}"]
            if not (sha == meta["sha256"] == e["sha256"]) or G.sha256_file(d / "meta.json") != e["meta_sha256"]:
                errs.append(f"{fold}/{kind}: decoder artifact digest mismatch")
            if meta.get("gate2_run_id") != ident["run_id"]:
                errs.append(f"{fold}/{kind}: decoder from a different run")
            if e["ancestry"]["n_rows"] <= 0 or e["n_lists"] <= 0:
                errs.append(f"{fold}/{kind}: empty decoder ancestry")
            exp_gen = (lambda s: GA.FROZEN) if kind == "frozen" else (lambda s: s)
            for f in meta["ancestry"]["inner_fits"]:
                if f["generator"] != exp_gen(f["fit_id"]):
                    errs.append(f"{fold}/{kind}: decoder trained on records of generator {f['generator']}")
                if kind == "frozen" and f["adapter_sha256"] is not None:
                    errs.append(f"{fold}/frozen: decoder records carry an adapter")
                if kind == "lora" and not f["adapter_sha256"]:
                    errs.append(f"{fold}/lora: decoder records carry no adapter")
        r = fs[fold]["ridge"]
        if G.sha256_file(fitted / f"ridge_{fold}.npz") != r["corrections_sha256"] or \
                G.sha256_file(fitted / f"ridge_{fold}_model.npz") != r["model_sha256"]:
            errs.append(f"{fold}: Ridge artifact digest mismatch")
    return fs, metas, errs


def validate_split_c(args, I: Inputs) -> Dict[str, Dict[str, dict]]:
    try:  # one read, digest-checked, parsed from the same bytes
        raw = GA.read_verified(args.sanity_tasks, I.ident["split_c_inputs"].get("sanity_tasks_sha256"),
                               "Split C task file (--sanity-tasks)")
    except GA.LockedFileError as e:
        I.errors.append(str(e))
        return {}
    sc, errs = GA.split_c_prompts(I.reader.manifest, raw)
    I.errors += errs
    vocab = {}
    for t in sc.values():
        genes = GA.split_c_vocab(args.assets_dir, t["decoder"])
        if G.vocab_digest(genes) != G.SPLIT_C_VOCAB_SHA256[t["decoder"]]:
            I.errors.append(f"Split C {t['decoder']} vocabulary digest differs from the Gate 1 assets")
        vocab[t["cohort_id"]] = ({g: i for i, g in enumerate(genes)}, G.vocab_digest(genes))
    out = {}
    for gen in C_GENERATORS:
        out[gen] = I.generations(gen, "split_c", sc, temperature_for=lambda p: float(p["temperature"]),
                                 vocab_for=lambda p: vocab[p["cohort_id"]], parser="gate1")
    return out


def validate_decoder_records(I: Inputs, fit_summary: dict, metas: Dict[Tuple[str, str], dict]) -> List[str]:
    """Stale-decoder guard, run BEFORE reconstruction. Re-verify every cross-fitted record set a decoder may have
    used (generator, checkpoint lineage, raw text), then require exact equality between what step 09 recorded as
    consumed and what is verified now: each generation file's SHA-256 (the validated bytes), each generating
    checkpoint's canonical adapter digest (weights + adapter_config.json) and both component digests, the content
    digest of every (run ID, up, down) record, and the record ID set. Any difference is INVALID."""
    errs: List[str] = []
    expected: Dict[Tuple[str, str], Dict[str, dict]] = {}
    consumed: Dict[Tuple[str, str], list] = {}
    for spec in I.reader.specs():
        if spec.kind != "inner":
            continue
        sid = f"xfit_{spec.outer_fold}_k{spec.inner_index}"
        P = I.prompt_set(sid)
        for kind, gen in (("frozen", GA.FROZEN), ("lora", spec.fit_id)):
            recs = I.generations(gen, sid, P)
            sha = I.adapters.get(gen)
            canon = GA.alias_map(I.run_root).get(gen) if gen != GA.FROZEN else None
            adig = GA.adapter_digest(GA.adapter_dir(I.run_root, canon)) if canon else None
            expected.setdefault((spec.outer_fold, kind), {})[spec.fit_id] = {
                "generator": gen, "set_id": sid, "adapter_sha256": sha,
                "adapter_model_sha256": adig["adapter_model_sha256"] if adig else None,
                "adapter_config_sha256": adig["adapter_config_sha256"] if adig else None,
                "generation_file_sha256": I.files.get(f"generations/{gen}/{sid}.jsonl"),
                "nonempty": sorted((rid, r["up"], r["down"]) for rid, r in recs.items() if r["up"] or r["down"])}
    errs += I.errors
    I.errors = []
    if errs:
        return errs
    for (fold, kind), by_fit in sorted(expected.items()):
        meta = metas.get((fold, kind))
        if meta is None:
            errs.append(f"{fold}/{kind}: no decoder metadata")
            continue
        fits = {f["fit_id"]: f for f in meta["ancestry"]["inner_fits"]}
        if sorted(fits) != sorted(by_fit):
            errs.append(f"{fold}/{kind}: decoder inner fits {sorted(fits)} != locked {sorted(by_fit)}")
            continue
        used = []
        for fid, cur in sorted(by_fit.items()):
            rec = fits[fid]
            for k in ("generator", "set_id", "adapter_sha256", "adapter_model_sha256", "adapter_config_sha256",
                      "generation_file_sha256"):
                if rec.get(k) != cur[k] or (k == "generation_file_sha256" and not cur[k]):
                    errs.append(f"{fold}/{kind}/{fid}: decoder was fitted on {k}={str(rec.get(k))[:16]!r}, "
                                f"currently verified {str(cur[k])[:16]!r} (stale decoder)")
            if rec.get("n_consumed_records") != len(cur["nonempty"]) or \
                    rec.get("consumed_records_sha256") != GA.consumed_records_digest(cur["nonempty"]):
                errs.append(f"{fold}/{kind}/{fid}: consumed record contents differ from the verified generations")
            used.extend(cur["nonempty"])
        e = fit_summary[fold][f"decoder_{kind}"]
        if G.canonical_sha(sorted(rid for rid, _, _ in used)) != e["record_run_ids_sha256"]:
            errs.append(f"{fold}/{kind}: decoder record IDs differ from the verified cross-fitted generations")
        if GA.consumed_records_digest(used) != e.get("consumed_records_sha256") or \
                e.get("consumed_records_sha256") != meta.get("consumed_records_sha256"):
            errs.append(f"{fold}/{kind}: decoder record contents differ from the verified cross-fitted generations")
    return errs


# ----------------------------------------------------------------------------------------------
# Stage 2: reconstruction
# ----------------------------------------------------------------------------------------------
def arm(d: Optional[np.ndarray], ctrl, b, up, dn, *, total=None, transfer=None) -> dict:
    """Prediction with total (log2) and transfer residual (log2, relative to m); from a native correction d when given."""
    if d is not None:
        return {"total": G.total_from_correction(ctrl, b, d), "transfer": d / G.LN2, "up": up, "down": dn}
    return {"total": total, "transfer": transfer, "up": up, "down": dn}


class FoldScorer:
    def __init__(self, I: Inputs, fold, kg, k562, k562_md):
        self.I, self.reader, self.run_root, self.fold, self.kg = I, I.reader, I.run_root, fold, kg
        self.k562, self.k562_md = k562, k562_md
        self.spec = self.reader.spec(f"outer_{fold}")
        self.pool, _ = self.reader.prior_pool(self.spec)
        fitted = self.run_root / "fitted"
        self.dec = {k: load_decoder(fitted / "decoders" / f"{fold}__{k}" / "model.safetensors") for k in ("frozen", "lora")}
        z = np.load(fitted / f"ridge_{fold}.npz")
        self.ridge = {str(r): np.asarray(z[str(r)], dtype=np.float64) for r in z["__run_ids__"]}

    def baseline(self, p: dict, pool: G.PriorPool, kind: str) -> dict:
        c = self.reader.bundle(p["cohort_id"])
        excl = set() if p["is_ntc"] else {p["target"]}
        pr = G.row_prompt(pool, c, p["target"], self.kg, self.reader.uidx, excl, prior_kind=kind, k562_md=self.k562_md)
        prompt = G.rebuild_prompt(pr["ptext"], c.genes, c.ntc, pr["b"], p["trim"])
        if G.sha256_text(prompt) != p["prompt_sha256"] or G.sha256_text(wrap_gemma4_turn(prompt)) != p["wrapped_prompt_sha256"]:
            raise Invalid(f"baseline rebuild does not reproduce the prompt bytes of {p['run_id']}")
        if pr["b_sha256"] != p["b_sha256"] or pr["m_sha256"] != p["m_sha256"]:
            raise Invalid(f"baseline rebuild does not reproduce the numeric b/m of {p['run_id']}")
        return {"b": pr["b"], "m": pr["m"], "cohort": c}

    def predictions(self, set_id: str, gens: Dict[str, str], kind: str = "transfer", pool=None,
                    arms: Optional[List[str]] = None) -> Dict[str, dict]:
        pool = pool or self.pool
        P = self.I.prompt_set(set_id)
        Gn = {k: self.I.generations(g, set_id, P) for k, g in gens.items()}
        base = {rid: self.baseline(p, pool, kind) for rid, p in P.items()}
        ntc_by_c = {p["cohort_id"]: rid for rid, p in P.items() if p["is_ntc"]}
        out = {}
        for rid, p in sorted(P.items()):
            bb = base[rid]
            c, b, m = bb["cohort"], bb["b"], bb["m"]
            gi, ctrl = c.gene_idx, c.ntc
            A: Dict[str, dict] = {}
            if "frozen" in Gn:
                fr = Gn["frozen"][rid]
                fu, fd = fr["up"], fr["down"]
                d_zs = G.decode_correction(self.k562, fu, fd, gi, b)
                A["zero_shot"] = arm(d_zs, ctrl, b, fu, fd)
                nr = Gn["frozen"][ntc_by_c[c.cohort_id]]
                n_res = G.decode_correction(self.k562, nr["up"], nr["down"], gi, base[ntc_by_c[c.cohort_id]]["b"])
                su, sd = set(nr["up"]), set(nr["down"])
                A["vehicle_cal"] = arm(d_zs - n_res, ctrl, b, [g for g in fu if g not in su], [g for g in fd if g not in sd])
                if kind != "k562_only":
                    A["arm1"] = arm(G.decode_correction(self.dec["frozen"], fu, fd, gi, b), ctrl, b, fu, fd)
            if "lora" in Gn:
                lr = Gn["lora"][rid]
                lu, ld = lr["up"], lr["down"]
                A["arm2"] = arm(G.decode_correction(self.k562, lu, ld, gi, b), ctrl, b, lu, ld)
                A["arm3"] = arm(G.decode_correction(self.dec["lora"], lu, ld, gi, b), ctrl, b, lu, ld)
            if "arm4" in Gn:
                r4 = Gn["arm4"][rid]
                A["arm4"] = arm(G.decode_correction(self.k562, r4["up"], r4["down"], gi, b), ctrl, b, r4["up"], r4["down"])
            mu, md_ = G.vector_lists(m, c.genes)
            A["mean_shift"] = arm(np.zeros(len(b), dtype=np.float64), ctrl, b, mu, md_)
            assert np.array_equal(A["mean_shift"]["total"], m)
            if kind == "transfer" and set_id == f"test_{self.fold}" and not p["is_ntc"]:
                corr = self.ridge[rid]
                A["ridge"] = arm(None, ctrl, b, None, None, total=m + corr, transfer=corr)
            if arms:
                A = {k: v for k, v in A.items() if k in arms}
            for k, v in A.items():
                if not (np.isfinite(v["total"]).all() and np.isfinite(v["transfer"]).all()):
                    raise Invalid(f"non-finite {k} prediction {rid}")
            out[rid] = {"prompt": p, "cohort": c, "b": b, "m": m, "arms": A, "gen": {k: g[rid] for k, g in Gn.items()}}
        return out


def build_seal(groups: Dict[str, Dict[str, Dict[str, dict]]], I: Inputs, fit_summary: dict, args) -> dict:
    preds = {}
    for gname, by_fold in sorted(groups.items()):
        for fold, P in sorted(by_fold.items()):
            for rid, x in sorted(P.items()):
                for a, v in sorted(x["arms"].items()):
                    preds[f"{gname}/{fold}/{rid}/{a}"] = GA.seal_entry(v["total"], v["transfer"], x["cohort"].genes,
                                                                       v["up"], v["down"])
                preds[f"{gname}/{fold}/{rid}/m"] = {"m_sha256": G.array_sha(x["m"]), "b_sha256": G.array_sha(x["b"])}
    seal = {"gate2_run_id": I.ident["run_id"], "n_predictions": len(preds), "predictions": preds,
            "adapters": dict(sorted(I.adapters.items())), "input_files": dict(sorted(I.files.items())),
            "decoders": {f"{f}/{k}": fit_summary[f][f"decoder_{k}"]["sha256"] for f in G.PRIMARY_OUTER_FOLDS
                         for k in ("frozen", "lora")},
            "ridge": {f: fit_summary[f]["ridge"] for f in G.PRIMARY_OUTER_FOLDS},
            "k562_decoder_sha256": G.sha256_file(args.assets_dir / "decoders/k562/model.safetensors"),
            "budgets": budgets_of(args)}
    seal["seal_sha256"] = GA.seal_digest(seal)
    return seal


# ----------------------------------------------------------------------------------------------
# Stage 3: scoring helpers
# ----------------------------------------------------------------------------------------------
def score_rows(preds: Dict[str, dict], labels: Dict[str, dict], split: str, prompt_set: str, n_perm: int) -> list:
    rows = []
    for rid, P in preds.items():
        p = P["prompt"]
        if p["is_ntc"]:
            continue
        c = P["cohort"]
        L = labels[c.cohort_id]
        r = L["targets"].index(p["target"])
        y = L["lfc"][r].astype(np.float64)
        h = G.heldout_reference(L["lfc"], r, c.ntc)
        m = P["m"]
        vocab = np.array(c.genes)
        n_sig = int(L["n_sig"][r])
        A = dict(P["arms"])
        if prompt_set == "primary":
            A["oracle_h"] = {"total": h, "transfer": h - m, "up": [], "down": []}
        for a, v in A.items():
            for view in VIEWS:
                if view == "total":
                    pv, tv = v["total"], y
                elif view == "transfer":
                    pv, tv = v["transfer"], y - m
                else:
                    pv, tv = v["total"] - h, y - h
                vm = G.view_metrics(pv, tv, c.genes, c.gene_idx, vocab, [c.cohort_id, p["target"], view],
                                    raw_up=v["up"], raw_down=v["down"] if v["up"] is not None else None, n_perm=n_perm)
                rows.append({"split": split, "accession": c.accession, "cohort_id": c.cohort_id,
                             "target": p["target"], "n_sig_fdr05": n_sig, "active": n_sig >= G.ACTIVE_MIN_SIG,
                             "ge200": n_sig >= G.ACTIVE_SENS_SIG, "prompt_set": prompt_set, "arm": a,
                             "view": view, "n_perm": n_perm, **vm,
                             "n_raw_valid": (len(v["up"]) + len(v["down"])) if v["up"] is not None else None})
    return rows


def validate_metric_rows(df: pd.DataFrame) -> List[str]:
    """NA is allowed only where the schema allows it: sign accuracy with a zero denominator, and Ridge raw lists."""
    errs = []
    for col in ("spearman", "pearson", "z", "signed_score"):
        if not np.isfinite(df[col].astype(float)).all():
            errs.append(f"non-finite {col}")
    if ((df.sign_acc.isna()) != (df.sign_n == 0)).any():
        errs.append("sign_acc NA does not coincide with a zero sign denominator")
    lst = df[df.arm != "ridge"]
    if not np.isfinite(lst.raw_z.astype(float)).all():
        errs.append("non-finite raw_z")
    if ((lst.raw_sign_acc.isna()) != (lst.raw_sign_n == 0)).any():
        errs.append("raw_sign_acc NA does not coincide with a zero raw sign denominator")
    if df[df.arm == "ridge"][["raw_z", "raw_sign_acc"]].notna().any().any():
        errs.append("Ridge carries raw-list metrics")
    return errs


def macro(df: pd.DataFrame, metric: str, chance: Optional[float] = None) -> float:
    vals = df[metric]
    if chance is not None:
        vals = vals.apply(lambda v: chance if pd.isna(v) else float(v))  # NA only for the documented zero denominator
    else:
        vals = vals.dropna()
        df = df.loc[vals.index]
    if len(vals) == 0:
        return float("nan")
    return float(pd.Series(vals.values, index=df["target"].values).groupby(level=0).mean().mean())


def split_macro(df: pd.DataFrame, split: str, metric: str, chance=None) -> float:
    if split == "A":
        return float(np.mean([macro(df[df.split == s], metric, chance) for s in G.A_FOLDS]))
    return macro(df[df.split == split], metric, chance)


def per_target(df: pd.DataFrame, metric: str, chance=None) -> Dict[str, float]:
    vals = df[metric].apply(lambda v: chance if pd.isna(v) else float(v)) if chance is not None else df[metric]
    return pd.Series(vals.values, index=df["target"].values).groupby(level=0).mean().to_dict()


def replay_gate1_ifng(sb, gt: dict, vocab: np.ndarray, greedy: Tuple[list, list], stoch: Tuple[list, list]) -> dict:
    """Score a generator's IFNG lists with the exact 02b convention: one rng(123) and one rng(7) stream with shared
    caches, consumed in the order Colab greedy, candidate greedy, Colab T=0.7, candidate T=0.7."""
    w = gt["wetlab"][sb.IFNG_KEY]
    gu, gd, lfc_map = set(w["top_up_100"]), set(w["top_down_100"]), w["log2fc_map"]
    colab = gt["colab_outputs"]
    rng, cache = np.random.default_rng(123), {}
    rng10k, cache10k = np.random.default_rng(7), {}

    def metrics(up, dn):
        sc = sb.screener_signed_score(up, dn, gu, gd)
        z, pv = sb.screener_perm_z(sc, len(up), len(dn), vocab, gu, gd, cache, rng)
        z10, _ = sb.screener_perm_z(sc, len(up), len(dn), vocab, gu, gd, cache10k, rng10k, n_perm=10000)
        acc, n_eval = sb.screener_sign_accuracy(up, dn, lfc_map)
        return {"n_up": len(up), "n_down": len(dn), "signed_score": sc, "wetlab_concordance_z": z, "wetlab_p": pv,
                "wetlab_concordance_z_10k_perm": z10, "sign_accuracy": acc, "n_sign_evaluated": n_eval,
                "top10_up": list(up[:10]), "top10_down": list(dn[:10])}

    cg = colab["wetlab__GSE255658_iMGL_IFNG__IFNG__T0"]
    cs = colab["wetlab__GSE255658_iMGL_IFNG__IFNG__rep0"]
    out = {"colab_greedy_rescored": metrics(cg["up_genes"], cg["down_genes"])}
    out["ifng_greedy"] = metrics(*greedy)
    out["colab_T0.7_rescored"] = metrics(cs["up_genes"], cs["down_genes"])
    out["ifng_T0.7_descriptive"] = metrics(*stoch)
    return out


def score_split_c(args, recs: Dict[str, Dict[str, dict]], ident: dict) -> dict:
    sb = load_02b()
    try:  # one read; the digest of exactly the bytes parsed must equal the bound truth digest
        raw = GA.read_verified(args.sanity_gt, ident["split_c_inputs"]["sanity_ground_truth_sha256"],
                               "Split C truth file (--sanity-gt)")
    except GA.LockedFileError as e:
        raise Invalid(f"{e}: differs from the digest bound in lock/run_identity.json") from None
    gt = json.loads(raw)
    vocab = np.array(GA.split_c_vocab(args.assets_dir, "parse"))
    assert G.vocab_digest(list(vocab)) == G.SPLIT_C_VOCAB_SHA256["parse"]
    out = {"thresholds": {"ifng_z_min": G.IFNG_Z_MIN, "ifng_sign_acc_min": G.IFNG_ACC_MIN,
                          "integrity": "100*valid >= 95*(valid+invalid) (integers), >=20 unique up and >=20 down"},
           "procedure": "exact 02b replay: shared rng(123) 1,000-perm and rng(7) 10,000-perm streams with caches, "
                        "Colab greedy, candidate greedy, Colab T=0.7, candidate T=0.7; Gate 1 parse_genes lists "
                        "reparsed from raw text", "reference": G.GATE1_IFNG_SHERLOCK, "generators": {}}
    for gen in C_GENERATORS:
        R = recs[gen]
        g, s = R[IFNG_GREEDY], R[IFNG_STOCH]
        e = replay_gate1_ifng(sb, gt, vocab, (g["up"], g["down"]), (s["up"], s["down"]))
        e["ifng_greedy"].update(status=g["status"], n_gen_tokens=g["n_gen_tokens"])
        for rid in SMOKE:
            r = R[rid]
            mk = sb.MARKERS[rid.removeprefix("sanity__")]
            valid, inval = r["n_valid"], r["n_invalid"]
            e[rid.removeprefix("sanity__")] = {
                "n_valid": valid, "n_invalid_tokens": inval, "n_up": len(r["up"]), "n_down": len(r["down"]),
                "status": r["status"], "valid_token_ratio_descriptive": valid / max(1, valid + inval),
                "marker_hits_up_in_up": sorted(set(mk["up"]) & set(r["up"])),
                "marker_hits_down_in_down": sorted(set(mk["down"]) & set(r["down"])),
                "marker_wrong_sign": sorted((set(mk["up"]) & set(r["down"])) | (set(mk["down"]) & set(r["up"]))),
                "pass": bool(100 * valid >= 95 * (valid + inval) and len(r["up"]) >= G.SMOKE_MIN_UP
                             and len(r["down"]) >= G.SMOKE_MIN_DOWN)}
        e["ifng_pass"] = bool(e["ifng_greedy"]["wetlab_concordance_z"] >= G.IFNG_Z_MIN and
                              e["ifng_greedy"]["sign_accuracy"] >= G.IFNG_ACC_MIN)
        e["role"] = ("primary outer Arm 3 adapter (gated)" if gen.startswith("outer_") else
                     "descriptive" if gen == G.ARM4_FIT else "frozen backbone reference (descriptive)")
        out["generators"][gen] = e
    return out


# ----------------------------------------------------------------------------------------------
# Stage 3: outcome access (only after the prediction seal; single read, digest-checked, parsed in memory)
# ----------------------------------------------------------------------------------------------
def load_labels(lock: Path, reader: G.StoreReader) -> Dict[str, dict]:
    """Read each scoring archive and scoring/target_activity.json exactly once, verify those bytes against the locked
    digests, and deserialize the same in-memory buffers. The paths are never reopened, so replacing a file after its
    digest check cannot change what is scored. The per-target activity record must reconcile with the archives."""
    hashes = reader.manifest["store_hashes"]
    labels: Dict[str, dict] = {}
    for fold in G.PRIMARY_OUTER_FOLDS:
        for cid in reader.cohort_ids(G.OUTER_TEST_ACCESSIONS[fold]):
            rel = f"scoring/{cid}.npz"
            try:
                raw = GA.read_verified(lock / rel, hashes.get(rel), f"scoring archive {rel}")
            except GA.LockedFileError as e:
                raise Invalid(str(e)) from None
            z = GA.load_npz_bytes(raw)
            L = {"lfc": z["lfc"], "n_sig": z["n_sig"], "targets": [str(t) for t in z["targets"]],
                 "genes": [str(g) for g in z["genes"]]}
            b = reader.bundle(cid)
            if L["genes"] != b.genes or L["targets"] != b.targets:
                raise Invalid(f"{cid}: scoring panel or targets differ from the bundle")
            if not np.isfinite(L["lfc"]).all() or L["lfc"].shape != (len(b.targets), len(b.genes)):
                raise Invalid(f"{cid}: non-finite or misshapen evaluation outcomes")
            if not np.issubdtype(L["n_sig"].dtype, np.integer) or (L["n_sig"] < 0).any() or \
                    L["n_sig"].shape != (len(b.targets),):
                raise Invalid(f"{cid}: invalid DEG counts")
            labels[cid] = L
    ta = reader.manifest.get("target_activity") or {}
    rel = ta.get("file")
    if rel != GA.TARGET_ACTIVITY_FILE or hashes.get(rel) != ta.get("sha256"):
        raise Invalid("manifest does not bind scoring/target_activity.json consistently")
    try:
        raw = GA.read_verified(lock / rel, ta.get("sha256"), rel)
    except GA.LockedFileError as e:
        raise Invalid(str(e)) from None
    by_target = json.loads(raw)["by_target"]
    occ = {(o["cohort_id"], t): o for t, lst in by_target.items() for o in lst}
    if sum(len(v) for v in by_target.values()) != ta.get("n_occurrences") or len(occ) != ta.get("n_occurrences"):
        raise Invalid("target_activity.json occurrence count differs from the manifest aggregate")
    for cid, L in labels.items():
        for t, n in zip(L["targets"], L["n_sig"]):
            o = occ.get((cid, t))
            if o is None or o["n_sig_fdr05"] != int(n) or o["active"] is not (int(n) >= G.ACTIVE_MIN_SIG):
                raise Invalid(f"{cid}/{t}: target_activity.json does not reconcile with the scoring archive")
    return labels


# ----------------------------------------------------------------------------------------------
def seal_path(args) -> Path:
    """The first prediction seal of a run root lives in the run root, whatever ``--out-dir`` a retry uses."""
    return args.run_root / "sealed" / f"{args.prefix}prediction_seal.json"


def stage1(args, lock: Path, invalid: List[str], ctx: dict) -> dict:
    """Validate everything without opening or hashing any evaluation outcome. Appends errors to ``invalid``."""
    ctx["ident"] = {}
    # run_identity.json and lock/manifest.json are each read once; the manifest dict is parsed from the bytes that were
    # verified against the run identity and is the only manifest this scorer ever uses (never reopened from disk)
    ident, manifest, errs = GA.load_verified_run(args.run_root, ROOT, assets_dir=args.assets_dir)
    ctx["ident"] = ident
    invalid += errs
    if not ident or manifest is None:
        return ctx
    # Split C truth and tasks first: a replaced or mutated --sanity-gt can never reach a scoreboard
    invalid += GA.verify_split_c_inputs(ident, sanity_tasks=args.sanity_tasks, sanity_ground_truth=args.sanity_gt)
    reader = G.StoreReader(lock, verified_manifest=manifest)
    ctx["reader"] = reader
    synthetic = bool(reader.manifest.get("synthetic_outcomes"))
    if args.dry_run and not synthetic:
        invalid.append("dry runs may only open synthetic outcomes; this lock holds real evaluation labels")
    if not args.dry_run and synthetic:
        invalid.append("production verdict requested on a synthetic-outcome lock")
    if bool(ident.get("synthetic_outcomes")) != synthetic:
        invalid.append("run identity and manifest disagree about synthetic outcomes")
    scoring = [rel for rel in reader.manifest["store_hashes"] if rel.startswith("scoring/")]
    for fold in G.PRIMARY_OUTER_FOLDS:
        for cid in reader.cohort_ids(G.OUTER_TEST_ACCESSIONS[fold]):
            if f"scoring/{cid}.npz" not in scoring:
                invalid.append(f"manifest binds no scoring digest for {cid}")
    if GA.TARGET_ACTIVITY_FILE not in scoring or (reader.manifest.get("target_activity") or {}).get("sha256") != \
            reader.manifest["store_hashes"].get(GA.TARGET_ACTIVITY_FILE):
        invalid.append(f"manifest binds no consistent digest for {GA.TARGET_ACTIVITY_FILE}")
    for rel, h in reader.manifest["store_hashes"].items():
        if rel.startswith("scoring/"):
            continue  # evaluation outcomes are hashed only after the prediction seal
        p = lock / rel
        if not p.is_file():
            invalid.append(f"missing locked store file {rel}")
        elif G.sha256_file(p) != h:
            invalid.append(f"store hash mismatch {rel}")
    if not args.dry_run:
        invalid += validate_preflight(args, reader, ident)
    try:
        fit_summary, metas, errs = validate_fitted(args, ident)
    except Exception as e:
        fit_summary, metas, errs = {}, {}, [f"fitted artifacts unreadable: {type(e).__name__}: {e}"]
    invalid += errs
    ctx.update(fit_summary=fit_summary, metas=metas)
    ctx["kg"] = {k.upper(): v for k, v in json.loads((args.assets_dir / "kg_sentences.json").read_text()).items()}
    ctx["k562_md"] = {k.upper(): float(v) for k, v in
                      json.loads((args.assets_dir / "decoders/k562/mean_delta_global.json").read_text()).items()}
    ctx["k562"] = load_decoder(args.assets_dir / "decoders/k562/model.safetensors")
    I = Inputs(args, reader, ident)
    ctx["I"] = I
    ctx["c_recs"] = validate_split_c(args, I) if not args.skip_split_c else None
    invalid += I.errors
    I.errors = []
    if fit_summary and not invalid:  # stale-decoder guard before any reconstruction
        invalid += validate_decoder_records(I, fit_summary, metas)
    for fold in G.PRIMARY_OUTER_FOLDS:  # validate every scored record before reconstructing
        for sid in (f"test_{fold}", f"test_{fold}_k562prior"):
            P = I.prompt_set(sid)
            for g in (GA.FROZEN, f"outer_{fold}"):
                I.generations(g, sid, P)
        if fold == "B_columbia":
            P = I.prompt_set("test_B_columbia_mgprior")
            for g in (f"outer_{fold}", G.ARM4_FIT):
                I.generations(g, "test_B_columbia_mgprior", P)
    invalid += I.errors
    I.errors = []
    return ctx


def main(argv=None) -> None:
    args = parse_args(argv)
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lock = args.run_root / "lock"
    # authoritative latest attempt: a stale decision of an earlier attempt never survives a failed or aborted retry
    write_decision(args, "INVALID", ["scoring attempt started and has not reached a decision"], [],
                   {"stage": "started", "outcomes_opened": False})

    def abort(reasons: List[str], stage: str, opened: bool, checks=None, **extra) -> None:
        write_decision(args, "INVALID", reasons, checks or [],
                       {"stage": stage, "outcomes_opened": opened, "gate2_run_id": ctx.get("ident", {}).get("run_id"),
                        **extra})
        log(f"VERDICT INVALID ({stage}): {reasons[:5]}")
        sys.exit(2)

    # ================= Stage 1: validate without outcomes =================
    invalid: List[str] = []
    ctx: dict = {}
    try:
        stage1(args, lock, invalid, ctx)
    except Exception as e:  # any failure to establish provenance is INVALID, never a crash
        invalid.append(f"pre-outcome validation failed: {type(e).__name__}: {e}")
    if invalid:
        abort(invalid, "pre-outcome validation", False)
    ident, reader, I = ctx["ident"], ctx["reader"], ctx["I"]
    fit_summary, c_recs = ctx["fit_summary"], ctx["c_recs"]

    # ================= Stage 2: reconstruct =================
    preds, sens, abl = {}, {}, {}
    try:
        for fold in G.PRIMARY_OUTER_FOLDS:
            fsc = FoldScorer(I, fold, ctx["kg"], ctx["k562"], ctx["k562_md"])
            gens = {"frozen": GA.FROZEN, "lora": f"outer_{fold}"}
            preds[fold] = fsc.predictions(f"test_{fold}", gens)
            sens[fold] = fsc.predictions(f"test_{fold}_k562prior", gens, kind="k562")
            if fold == "B_columbia":
                mg_pool, _ = reader.prior_pool(reader.spec(G.ARM4_FIT))
                abl[fold] = fsc.predictions("test_B_columbia_mgprior", {"lora": f"outer_{fold}", "arm4": G.ARM4_FIT},
                                            pool=mg_pool, arms=["arm2", "arm4"])
            log(f"reconstructed {fold}: {len(preds[fold])} prompts ({time.time() - t0:.0f}s)")
    except Exception as e:
        invalid.append(f"{type(e).__name__}: {e}")
    invalid += I.errors
    I.errors = []
    if invalid:
        abort(invalid, "reconstruction", False)

    # ================= Seal: first seal of this run root is immutable =================
    groups = {"primary": preds, "sens_k562prior": sens, "ablation_mgprior": abl}
    seal = build_seal(groups, I, fit_summary, args)
    errs = GA.publish_seal_once(seal_path(args), seal)
    if errs:
        abort(errs, "prediction seal", False, recomputed_seal_sha256=seal["seal_sha256"])
    G.atomic_write_json(args.out_dir / f"{args.prefix}prediction_seal.json", seal)
    log(f"prediction seal {seal['seal_sha256'][:16]} over {seal['n_predictions']} arrays, written before outcomes")

    # ================= Stage 3: outcomes (hashed and read only now) =================
    checks: List[dict] = []
    try:
        labels = load_labels(lock, reader)
        result = score_all(args, reader, preds, sens, abl, labels, c_recs, fit_summary, ident, seal, checks, t0)
    except Exception as e:  # any failure after the seal is INVALID and replaces the decision file
        abort([f"{type(e).__name__}: {e}"], "scoring", True, checks, prediction_seal_sha256=seal["seal_sha256"])

    # ================= Stage 4: re-verify the seal, then the decision last =================
    again = build_seal(groups, I, fit_summary, args)
    inval = list(result["invalid"])
    if again["seal_sha256"] != seal["seal_sha256"]:
        inval.append("predictions changed after the seal")
    if seal_path(args).read_bytes() != GA.seal_bytes(again):
        inval.append("recomputed predictions differ from the first seal of this run root")
    sci_pass = all(c["pass"] for c in checks)
    verdict = "INVALID" if inval else ("PASS" if sci_pass else "FAIL")
    write_decision(args, verdict, inval, checks, {"gate2_run_id": ident["run_id"], "mode": reader.manifest["mode"],
                                                  "prediction_seal_sha256": seal["seal_sha256"], "outcomes_opened": True})
    log(f"VERDICT {verdict}: {sum(c['pass'] for c in checks)}/{len(checks)} checks pass; invalid={inval}")
    for c in checks:
        log(f"  {'PASS' if c['pass'] else 'FAIL'} {c['check']} [{c['split']}] {c['value']:.4f} {c['op']} {c['threshold']}")


def score_all(args, reader, preds, sens, abl, labels, c_recs, fit_summary, ident, seal, checks, t0) -> dict:
    invalid: List[str] = []
    rows = []
    for fold in G.PRIMARY_OUTER_FOLDS:
        rows += score_rows(preds[fold], labels, fold, "primary", args.n_perm)
        rows += score_rows(sens[fold], labels, fold, "sens_k562prior", args.n_perm)
        if fold in abl:
            rows += score_rows(abl[fold], labels, fold, "ablation_mgprior", args.n_perm)
        log(f"scored {fold} ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    errs = validate_metric_rows(df)
    if errs:
        raise Invalid("; ".join(errs))
    prim = df[(df.prompt_set == "primary")]
    oracle = prim[(prim.arm == "oracle_h") & (prim.view == "heldout")]
    oracle_zero = bool((oracle["n_pred_genes"] == 0).all() and (oracle["spearman"] == 0).all())
    if not oracle_zero:
        invalid.append("oracle residual not exactly zero")
    ms = prim[(prim.arm == "mean_shift") & (prim.view == "transfer")]
    if not ((ms.n_pred_genes == 0).all() and (ms.spearman == 0).all()):
        invalid.append("Mean-Shift transfer residual not exactly zero")

    # ---- scoreboards (split-level and individual cohort)
    sb, sbc = [], []
    for pset in ("primary", "sens_k562prior", "ablation_mgprior"):
        d0 = df[df.prompt_set == pset]
        for (a, view), d1 in d0.groupby(["arm", "view"]):
            for subset in ("all", "active", "ge200"):
                d2 = d1 if subset == "all" else d1[d1[subset]]
                for split in list(G.PRIMARY_OUTER_FOLDS) + ["A"]:
                    ds = d2[d2.split.isin(G.A_FOLDS)] if split == "A" else d2[d2.split == split]
                    if ds.empty:
                        continue
                    rec = {"prompt_set": pset, "arm": a, "view": view, "subset": subset, "split": split,
                           "n_pairs": int(len(ds)), "n_targets": int(ds.target.nunique())}
                    for mtr in METRICS:
                        rec[mtr] = split_macro(ds, split, mtr) if split == "A" else macro(ds, mtr)
                    rec["sign_acc_decision"] = split_macro(ds, split, "sign_acc", 0.5) if split == "A" else macro(ds, "sign_acc", 0.5)
                    rec["raw_sign_acc_decision"] = (split_macro(ds, split, "raw_sign_acc", 0.5) if split == "A"
                                                    else macro(ds, "raw_sign_acc", 0.5))
                    sb.append(rec)
                for cid, dc in d2.groupby("cohort_id"):
                    rec = {"prompt_set": pset, "arm": a, "view": view, "subset": subset, "cohort_id": cid,
                           "split": dc.split.iloc[0], "n_pairs": int(len(dc)), "n_targets": int(dc.target.nunique())}
                    for mtr in METRICS:
                        rec[mtr] = macro(dc, mtr)
                    rec["sign_acc_decision"] = macro(dc, "sign_acc", 0.5)
                    rec["raw_sign_acc_decision"] = macro(dc, "raw_sign_acc", 0.5)
                    sbc.append(rec)
    sbd = pd.DataFrame(sb)

    def S(a, view, split, metric, chance=None, subset="active"):
        d = prim[(prim.arm == a) & (prim.view == view)]
        if subset == "active":
            d = d[d.active]
        return split_macro(d, split, metric, chance)

    def chk(name, split, value, op, thr, extra=None):
        ok = G.passes(value, op, thr)
        checks.append({"check": name, "split": split, "value": value, "op": op, "threshold": thr, "pass": ok,
                       **(extra or {})})
        return ok

    act = prim[prim.active]
    for split in ("A", "B_columbia"):
        chk("active_heldout_residual_Z", split, S("arm3", "heldout", split, "z"), ">=", 2.0)
        chk("active_heldout_residual_sign_acc", split, S("arm3", "heldout", split, "sign_acc", 0.5), ">=", 0.55)
        chk("active_heldout_residual_spearman", split, S("arm3", "heldout", split, "spearman"), ">=", 0.05)
        chk("arm3_minus_ridge_spearman", split, S("arm3", "heldout", split, "spearman") - S("ridge", "heldout", split, "spearman"), ">=", 0.02)
        chk("arm3_minus_ridge_sign_acc", split, S("arm3", "heldout", split, "sign_acc", 0.5) - S("ridge", "heldout", split, "sign_acc", 0.5), ">=", 0.02)
        chk("arm3_minus_ridge_Z", split, S("arm3", "heldout", split, "z") - S("ridge", "heldout", split, "z"), ">=", 1.0)
        a3sp = S("arm3", "heldout", split, "spearman")
        a3raw = S("arm3", "heldout", split, "raw_sign_acc", 0.5)
        for ctl in ("mean_shift", "zero_shot", "vehicle_cal"):
            chk(f"spearman_gt_{ctl}", split, a3sp - S(ctl, "heldout", split, "spearman"), ">", 0.0,
                {"arm3": a3sp, "control": S(ctl, "heldout", split, "spearman")})
            chk(f"raw_sign_acc_gt_{ctl}", split, a3raw - S(ctl, "heldout", split, "raw_sign_acc", 0.5), ">", 0.0,
                {"arm3": a3raw, "control": S(ctl, "heldout", split, "raw_sign_acc", 0.5)})
        tr3 = S("arm3", "transfer", split, "spearman")
        chk("transfer_residual_spearman_positive", split, tr3, ">", 0.0)
        chk("transfer_residual_spearman_gt_ridge", split, tr3 - S("ridge", "transfer", split, "spearman"), ">", 0.0,
            {"arm3": tr3, "ridge": S("ridge", "transfer", split, "spearman")})
    for s in G.A_FOLDS:
        chk("A_accession_heldout_spearman_positive", s, S("arm3", "heldout", s, "spearman"), ">", 0.0)
    bact = act[(act.split == "B_columbia") & (act.view == "heldout")]
    a3t = per_target(bact[bact.arm == "arm3"], "spearman")
    rgt = per_target(bact[bact.arm == "ridge"], "spearman")
    bdiff = {t: a3t[t] - rgt[t] for t in sorted(a3t)}
    if sorted(bdiff) != sorted(G.B_ACTIVE_GENES_EXPECTED) or sorted(rgt) != sorted(G.B_ACTIVE_GENES_EXPECTED):
        invalid.append(f"B active genes {sorted(bdiff)} != {sorted(G.B_ACTIVE_GENES_EXPECTED)}")
    chk("B_genes_positive_spearman_gain_count", "B_columbia", float(sum(v > 0 for v in bdiff.values())), ">=", 2.0,
        {"per_gene_diff": bdiff, "expected_genes": list(G.B_ACTIVE_GENES_EXPECTED)})

    # ---- target specificity: identity shuffles (Arm 3 total vectors)
    rng = np.random.default_rng(G.SEED)
    shuffle, null_by_split = {}, {}
    for fold in G.PRIMARY_OUTER_FOLDS:
        P = {rid: x for rid, x in preds[fold].items() if not x["prompt"]["is_ntc"]}
        cids = sorted({x["cohort"].cohort_id for x in P.values()})
        targets = sorted({x["prompt"]["target"] for x in P.values()})
        for cid in cids:
            if sorted(labels[cid]["targets"]) != targets:
                raise Invalid(f"coupled cohorts need identical target panels {cid}")
        S_mat = {}
        for cid in cids:
            L = labels[cid]
            vec = {x["prompt"]["target"]: x["arms"]["arm3"]["total"] for x in P.values() if x["cohort"].cohort_id == cid}
            ntc_c = reader.bundle(cid).ntc
            for t in targets:
                r = L["targets"].index(t)
                if int(L["n_sig"][r]) < G.ACTIVE_MIN_SIG:
                    continue
                h = G.heldout_reference(L["lfc"], r, ntc_c)
                tv = L["lfc"][r].astype(np.float64) - h
                S_mat[(cid, t)] = {s: G.safe_corr(vec[s] - h, tv)[0] for s in targets}
        obs = G.shuffle_macro(S_mat, {t: t for t in targets})
        if fold == "B_columbia":
            perms = [dict(zip(targets, p)) for p in itertools.permutations(targets)]
            if len(perms) != G.N_PERM_B:
                raise Invalid(f"B shuffle uses {len(perms)} permutations, expected {G.N_PERM_B}")
        else:
            perms = [dict(zip(targets, list(rng.permutation(targets)))) for _ in range(args.n_shuffle)]
        null = np.array([G.shuffle_macro(S_mat, p) for p in perms])
        null_by_split[fold] = null
        shuffle[fold] = {"observed": obs, "n_perm": len(perms), "p95": float(np.percentile(null, 95)),
                         "frac_ge_obs": float(np.mean(null >= obs)), "n_active_recipients": len(S_mat),
                         "n_conditions": len(cids)}
    a_null = np.mean([null_by_split[s] for s in G.A_FOLDS], axis=0)
    a_obs = float(np.mean([shuffle[s]["observed"] for s in G.A_FOLDS]))
    shuffle["A"] = {"observed": a_obs, "n_perm": len(a_null), "p95": float(np.percentile(a_null, 95)),
                    "frac_ge_obs": float(np.mean(a_null >= a_obs))}
    for split in ("A", "B_columbia"):
        chk("target_shuffle_obs_gt_p95", split, shuffle[split]["observed"] - shuffle[split]["p95"], ">", 0.0,
            shuffle[split])
    for split in ("A", "B_columbia"):
        d = act[(act.arm == "arm3") & (act.view == "heldout")]
        d = d[d.split.isin(G.A_FOLDS)] if split == "A" else d[d.split == split]
        chk("active_pairs_with_ge10_valid_genes_frac", split, float((d.n_raw_valid >= 10).mean()), ">=", 0.80,
            {"n_active_pairs": int(len(d))})

    # ---- NTC false positives and magnitudes (Arm 3 generator = outer LoRA)
    ntc_rows = []
    for fold in G.PRIMARY_OUTER_FOLDS:
        for rid, x in preds[fold].items():
            if not x["prompt"]["is_ntc"]:
                continue
            c = x["cohort"]
            L = labels[c.cohort_id]
            g2 = x["gen"]["lora"]["parse"]
            act_pairs = [y for y in preds[fold].values() if not y["prompt"]["is_ntc"] and y["cohort"].cohort_id == c.cohort_id
                         and int(L["n_sig"][L["targets"].index(y["prompt"]["target"])]) >= G.ACTIVE_MIN_SIG]
            if not act_pairs:
                raise Invalid(f"{c.cohort_id}: no active pairs; NTC denominators undefined")
            act_counts = [y["gen"]["lora"]["parse"]["n_valid_unique"] for y in act_pairs]
            a3 = x["arms"]["arm3"]
            tot_act = [G.rms(y["arms"]["arm3"]["total"]) for y in act_pairs]
            cor_act = [G.rms(y["arms"]["arm3"]["transfer"]) for y in act_pairs]
            yrow = {y["prompt"]["run_id"]: L["lfc"][L["targets"].index(y["prompt"]["target"])].astype(np.float64)
                    for y in act_pairs}
            obs_tot = [G.rms(yrow[y["prompt"]["run_id"]]) for y in act_pairs]
            obs_cor = [G.rms(yrow[y["prompt"]["run_id"]] - y["m"]) for y in act_pairs]
            med_cnt = float(np.median(act_counts))
            row = {
                "split": fold, "cohort_id": c.cohort_id, "modality": c.modality,
                "ntc_status": x["gen"]["lora"]["status"], "ntc_finish_reason": x["gen"]["lora"]["finish_reason"],
                "ntc_valid_unique": g2["n_valid_unique"], "ntc_raw_words": g2["n_raw_words"],
                "ntc_invalid_words": g2["n_invalid"], "ntc_both_sign_conflicts": g2["n_both_sign_conflicts"],
                "frozen_ntc_valid_unique": x["gen"]["frozen"]["parse"]["n_valid_unique"],
                "median_active_valid_count": med_cnt, "n_active_pairs": len(act_pairs),
                "ntc_count_excess_over_20pct": g2["n_valid_unique"] - 0.20 * med_cnt,
                "ntc_count_decision": bool(g2["n_valid_unique"] <= 0.20 * med_cnt),
                "ntc_count_ratio_descriptive": (g2["n_valid_unique"] / med_cnt) if med_cnt > 0 else None,
                "M_ntc_total": G.rms(a3["total"]), "M_ntc_correction": G.rms(a3["transfer"]),
                "median_active_M_total_predicted": float(np.median(tot_act)),
                "median_active_M_correction_predicted": float(np.median(cor_act)),
                "median_active_M_total_observed": float(np.median(obs_tot)),
                "median_active_M_correction_observed": float(np.median(obs_cor)),
            }
            for kind in ("total", "correction"):
                M = row[f"M_ntc_{kind}"]
                thr = 0.50 if kind == "total" else 0.25
                for den in ("predicted", "observed"):
                    dv = row[f"median_active_M_{kind}_{den}"]
                    ratio = M / dv if dv > 0 else float("inf")
                    row[f"ratio_{kind}_{den}_denominator"] = ratio
                    row[f"decision_{kind}_{den}_denominator"] = bool(ratio <= thr)
            row["active_predicted_to_observed_total_rms"] = (row["median_active_M_total_predicted"] /
                                                             row["median_active_M_total_observed"]
                                                             if row["median_active_M_total_observed"] > 0 else None)
            ntc_rows.append(row)
    ntc = pd.DataFrame(ntc_rows)
    for split in ("A", "B_columbia"):
        d = ntc[ntc.split.isin(G.A_FOLDS)] if split == "A" else ntc[ntc.split == split]
        chk("ntc_median_valid_count", split, float(d.ntc_valid_unique.median()), "<", 50.0)
        chk("ntc_max_cohort_valid_count", split, float(d.ntc_valid_unique.max()), "<=", 100.0)
        chk("ntc_count_le_20pct_of_median_active_all_cohorts", split, float(d.ntc_count_excess_over_20pct.max()), "<=", 0.0,
            {"rule": "NTC_count <= 0.20 * median_active_count in every cohort (value = max excess)",
             "per_cohort_excess": dict(zip(d.cohort_id, d.ntc_count_excess_over_20pct)),
             "per_cohort_ratio": dict(zip(d.cohort_id, d.ntc_count_ratio_descriptive))})
        chk("ntc_M_total_le_0.50_median_active", split, float(d.ratio_total_predicted_denominator.max()), "<=", 0.50,
            {"denominator": "predicted (primary, Section 6.4)",
             "per_cohort_predicted": dict(zip(d.cohort_id, d.ratio_total_predicted_denominator)),
             "per_cohort_observed_descriptive": dict(zip(d.cohort_id, d.ratio_total_observed_denominator)),
             "observed_denominator_decision_descriptive": bool(d.decision_total_observed_denominator.all())})
        chk("ntc_M_correction_le_0.25_median_active", split, float(d.ratio_correction_predicted_denominator.max()), "<=", 0.25,
            {"denominator": "predicted (primary, Sections 3.2 and 6.4)",
             "per_cohort_predicted": dict(zip(d.cohort_id, d.ratio_correction_predicted_denominator)),
             "per_cohort_observed_descriptive": dict(zip(d.cohort_id, d.ratio_correction_observed_denominator)),
             "observed_denominator_decision_descriptive": bool(d.decision_correction_observed_denominator.all())})

    # ---- lineage leakage on active pairs (raw Arm 3 lists, before expression filtering)
    leak_rows = []
    for fold in G.PRIMARY_OUTER_FOLDS:
        for x in preds[fold].values():
            p = x["prompt"]
            if p["is_ntc"]:
                continue
            L = labels[x["cohort"].cohort_id]
            if int(L["n_sig"][L["targets"].index(p["target"])]) < G.ACTIVE_MIN_SIG:
                continue
            c = x["cohort"]
            up, dn = x["gen"]["lora"]["up"], x["gen"]["lora"]["down"]
            genes = up + dn
            frac = float(np.mean([c.ntc[c.gene_idx[g]] <= 0 for g in genes])) if genes else 0.0
            leak_rows.append({"split": fold, "cohort_id": c.cohort_id, "target": p["target"], "frac": frac,
                              "is_empty": not genes, "status": x["gen"]["lora"]["status"],
                              "homeostatic_hit_rate": homeostatic_hit_rate(up, dn) if c.lineage == "microglia" else None})
    leak = pd.DataFrame(leak_rows)
    for split in ("A", "B_columbia"):
        if split == "A":
            v = float(np.mean([macro(leak[leak.split == s], "frac") for s in G.A_FOLDS]))
            d = leak[leak.split.isin(G.A_FOLDS)]
        else:
            d = leak[leak.split == split]
            v = macro(d, "frac")
        chk("lineage_leakage_zero_ntc_frac", split, v, "<", 0.02, {"n_empty_lists": int(d.is_empty.sum())})

    # ---- bootstrap and leave-one-active-gene-out (descriptive)
    brng = np.random.default_rng(G.SEED)
    boot = {}
    for split in ("A", "B_columbia"):
        accs = G.A_FOLDS if split == "A" else ("B_columbia",)
        per = {}
        for s in accs:
            d = act[(act.split == s) & (act.view == "heldout")]
            per[s] = {}
            for mtr, ch in (("spearman", None), ("sign_acc", 0.5), ("z", None)):
                a3 = per_target(d[d.arm == "arm3"], mtr, ch)
                rg = per_target(d[d.arm == "ridge"], mtr, ch)
                ts = sorted(a3)
                per[s][mtr] = (np.array([a3[t] for t in ts]), np.array([rg[t] for t in ts]))
        res = {}
        for mtr in ("spearman", "sign_acc", "z"):
            reps = np.zeros(args.n_boot)
            for s in accs:
                a3, rg = per[s][mtr]
                idx = brng.integers(0, len(a3), size=(args.n_boot, len(a3)))
                reps += (a3[idx] - rg[idx]).mean(axis=1)
            reps /= len(accs)
            point = float(np.mean([(per[s][mtr][0] - per[s][mtr][1]).mean() for s in accs]))
            res[mtr] = {"diff_arm3_minus_ridge": point, "n_boot": int(args.n_boot),
                        "ci95": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]}
        boot[split] = res
    loo = {}
    bd = act[(act.split == "B_columbia") & (act.view == "heldout")]
    for g in sorted(bd.target.unique()):
        d = bd[bd.target != g]
        loo[g] = {f"{a}_{m}": macro(d[d.arm == a], m, 0.5 if "sign" in m else None)
                  for a in ("arm3", "ridge") for m in ("spearman", "sign_acc", "z")}

    # ---- Split C retention
    split_c = {}
    if c_recs is not None:
        split_c = score_split_c(args, c_recs, ident)
        for f in G.PRIMARY_OUTER_FOLDS:
            gen = f"outer_{f}"
            e = split_c["generators"][gen]
            chk("C_IFNG_Z", gen, e["ifng_greedy"]["wetlab_concordance_z"], ">=", G.IFNG_Z_MIN)
            chk("C_IFNG_sign_acc", gen, e["ifng_greedy"]["sign_accuracy"], ">=", G.IFNG_ACC_MIN)
            for k in SMOKE:
                q = e[k.removeprefix("sanity__")]
                chk(f"C_integrity_{k.removeprefix('sanity__')}", gen, float(q["pass"]), ">=", 1.0, q)

    # ---- Arm 4 vs Arm 2 ablation on B
    ab = df[(df.prompt_set == "ablation_mgprior") & (df.view == "heldout")]
    ab_rows = []
    for (cid, t), d in ab.groupby(["cohort_id", "target"]):
        r2 = d[d.arm == "arm2"].iloc[0]
        r4 = d[d.arm == "arm4"].iloc[0]
        ab_rows.append({"cohort_id": cid, "target": t, "active": bool(r2.active), "n_sig_fdr05": int(r2.n_sig_fdr05),
                        **{f"arm2_{m}": r2[m] for m in METRICS}, **{f"arm4_{m}": r4[m] for m in METRICS},
                        "arm2_n_raw_valid": r2.n_raw_valid, "arm4_n_raw_valid": r4.n_raw_valid,
                        "diff_spearman_arm4_minus_arm2": r4.spearman - r2.spearman,
                        "diff_z_arm4_minus_arm2": r4.z - r2.z})
    abd = pd.DataFrame(ab_rows)
    for subset in ("all", "active"):
        d = ab if subset == "all" else ab[ab.active]
        rec = {"cohort_id": f"MACRO_{subset}", "target": "", "active": subset == "active"}
        for a in ("arm2", "arm4"):
            for m in METRICS:
                rec[f"{a}_{m}"] = macro(d[d.arm == a], m, 0.5 if "sign" in m else None)
        rec["diff_spearman_arm4_minus_arm2"] = rec["arm4_spearman"] - rec["arm2_spearman"]
        rec["diff_z_arm4_minus_arm2"] = rec["arm4_z"] - rec["arm2_z"]
        abd = pd.concat([abd, pd.DataFrame([rec])], ignore_index=True)
    fit_info = {}
    for fid in ("outer_B_columbia", G.ARM4_FIT):
        sc = json.loads((args.run_root / "examples" / "fits" / fid / "schedule.json").read_text())
        canon = GA.alias_map(args.run_root).get(fid, fid)
        meta_p = GA.adapter_dir(args.run_root, canon) / "train_meta.json"
        fit_info[fid] = {"n_updates": json.loads(meta_p.read_text())["n_updates"] if meta_p.exists() else None,
                         "n_unique_targets": sc["repeat_counts"]["n_unique_targets"],
                         "microglia_draws": sc["repeat_counts"]["lineage"].get("microglia", 0)}

    # ---- full check inventory
    keys = [(c["check"], c["split"]) for c in checks]
    expected = G.expected_check_keys()
    if c_recs is None:
        expected = [k for k in expected if not k[0].startswith("C_")]
    if len(keys) != len(set(keys)) or sorted(keys) != sorted(expected):
        invalid.append(f"check inventory differs from the {len(expected)} expected named checks "
                       f"(missing {sorted(set(expected) - set(keys))[:3]}, extra {sorted(set(keys) - set(expected))[:3]})")
    if not args.dry_run and len(checks) != G.N_EXPECTED_CHECKS:
        invalid.append(f"{len(checks)} checks != {G.N_EXPECTED_CHECKS}")

    # ---- tables first; the decision file is written by the caller last
    pre = args.prefix
    df.to_csv(args.out_dir / f"{pre}per_target.csv", index=False)
    sbd.to_csv(args.out_dir / f"{pre}scoreboard.csv", index=False)
    pd.DataFrame(sbc).to_csv(args.out_dir / f"{pre}scoreboard_cohort.csv", index=False)
    abd.to_csv(args.out_dir / f"{pre}ablation_b.csv", index=False)
    ntc.to_csv(args.out_dir / f"{pre}ntc.csv", index=False)
    if split_c:
        G.atomic_write_json(args.out_dir / f"{pre}split_c.json", split_c)
    top = sbd[(sbd.prompt_set == "primary") & (sbd.subset == "active") & (sbd.split.isin(["A", "B_columbia"]))]
    summary = {
        "design": "docs/gate2_design.md Sections 1-5 + Section 6 Fast-Track", "mode": reader.manifest["mode"],
        "gate2_run_id": ident["run_id"], "budgets": budgets_of(args), "prediction_seal_sha256": seal["seal_sha256"],
        "test_table": reader.manifest["test_table"], "oracle_residual_exactly_zero": oracle_zero,
        "active_heldout_scoreboard": top[top.view == "heldout"][["split", "arm", "spearman", "z", "sign_acc_decision",
                                                                 "raw_sign_acc_decision", "n_pairs", "n_targets"]].to_dict("records"),
        "active_transfer_scoreboard": top[top.view == "transfer"][["split", "arm", "spearman", "z", "sign_acc_decision",
                                                                   "n_pairs"]].to_dict("records"),
        "target_shuffle": shuffle, "bootstrap_arm3_minus_ridge": boot, "B_leave_one_active_gene_out": loo,
        "B_gene_spearman_diff_arm3_minus_ridge": bdiff,
        "ntc_table": ntc.to_dict("records"), "lineage_leakage": leak.to_dict("records"),
        "ablation_fit_info": fit_info, "fit_summary": fit_summary,
        "draw_counts": {"perm_z_per_row_view": args.n_perm, "n_score_rows": int(len(df)),
                        "shuffle_A_per_accession": args.n_shuffle, "shuffle_B": G.N_PERM_B, "bootstrap": args.n_boot},
        "elapsed_s": round(time.time() - t0, 1),
    }
    if args.compute_json and args.compute_json.exists():
        summary["compute"] = json.loads(args.compute_json.read_text())
    G.atomic_write_json(args.out_dir / f"{pre}summary.json", summary)
    return {"invalid": invalid}


if __name__ == "__main__":
    main()
