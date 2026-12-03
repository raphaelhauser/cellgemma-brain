"""Gate 2 step 09: cross-fitted brain ExpressionDecoders (Arms 1 and 3) and fold-matched Ridge, per outer fold.

Before anything is fitted (docs/gate2_design.md Section 6.7) the run identity is re-verified; every cross-fitted
prompt set must equal the inventory derived from the lock; every generation record must match its prompt bytes
(unwrapped and wrapped), generator, canonical fit or verified alias, adapter and base-snapshot digests, tokenizer,
panel and decoding configuration (frozen records must carry no adapter); and each inner checkpoint must carry the
locked lineage (schedule, examples, exclusions, 96 updates, epoch-3 digest). Lists are always reparsed from
``raw_output``. Ancestry is checked against the rows that actually reached the generating checkpoint.
Each decoder's ``meta.json`` records exactly what it consumed: the SHA-256 of every generation file as validated
(the bytes read once), the prompt file, the canonical adapter digest of each generating checkpoint together with its
``adapter_model.safetensors`` and ``adapter_config.json`` digests, and a content digest of every (run ID, up list,
down list) record used. Step 10 requires all of them to equal the currently verified inputs before reconstruction.

Decoder (Section 2.3 + Section 6.3): records come only from cross-fitted lists generated on an inner held-out half.
Prompt baselines are rebuilt from the inner prior pool (with the saved trim record) and must reproduce the stored
prompt bytes and the stored float32 ``b`` and float64 ``m`` digests. Initialized from K562 weights with BN running
statistics reset; FP32 AdamW lr 1e-3, weight decay 1e-4, batch 256 gene records, 1,000 updates, seed 42;
Huber(delta=0.1) in native units against p - b (targeting) or c - b (genuine NTC); hierarchical sampling.

Ridge (Section 2.4): TF-IDF (English stop words, <=2,048 features) + truncated SVD (<=64) on frozen KG text with
symbol fallback, plus target NTC expression (zero fallback), fitted inside the training partition; shared
multi-output ridge on y - m over measured rows only; genes with <3 training observations predict zero correction;
common alpha from logspace(0,4,9) by leave-one-accession-out inner CV. For each inner validation accession a fresh
prior pool is rebuilt from the remaining inner training accessions after globally purging the validation
accession's intervention identities, and BOTH the inner training residuals and the validation residuals are
recomputed from it (Sections 1.4 and 2.4). MSE averaged per target, then cohort; larger alpha on ties.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cellgemma_brain import gate2 as G  # noqa: E402
from cellgemma_brain import gate2_audit as GA  # noqa: E402
from cellgemma_brain.cellgemma_core import wrap_gemma4_turn  # noqa: E402

ALPHAS = np.logspace(0, 4, 9)
DEC_UPDATES, DEC_BATCH, DEC_LR, DEC_WD, HUBER_DELTA = 1000, 256, 1e-3, 1e-4, 0.1


def log(msg: str) -> None:
    print(f"[09 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ----------------------------------------------------------------------------------------------
# Verified inputs
# ----------------------------------------------------------------------------------------------
class Verified:
    """Collects every provenance error; nothing is fitted unless the list is empty."""

    def __init__(self, run_root: Path, reader: G.StoreReader, ident: dict):
        self.run_root, self.reader, self.ident = run_root, reader, ident
        self.inventory = GA.expected_inventory(reader.manifest)
        self.vocab = GA.brain_vocab(run_root / "lock")
        self.errors: List[str] = []
        self._gen_cache: dict = {}

    def prompts(self, set_id: str) -> Dict[str, dict]:
        recs, errs = GA.verify_prompt_file(self.run_root, set_id, self.inventory[set_id])
        self.errors += errs
        return recs

    def generations(self, generator: str, set_id: str, prompts: Dict[str, dict]) -> Tuple[Dict[str, dict], Optional[str], Optional[str], dict]:
        canon, sha, errs = GA.resolve_generator(self.run_root, generator, self.ident, self._gen_cache,
                                                manifest=self.reader.manifest)
        self.errors += errs
        info: dict = {}
        recs, errs = GA.load_generations(self.run_root, generator, set_id, prompts, ident=self.ident,
                                         canonical=canon, adapter_sha=sha,
                                         vocab_for=lambda p: self.vocab[p["cohort_id"]],
                                         temperature_for=lambda p: 0.0, info=info)
        self.errors += errs
        return recs, canon, sha, info


def rebuild_baseline(reader: G.StoreReader, pool: G.PriorPool, c: G.Cohort, p: dict, kg: dict) -> Tuple[dict, List[str]]:
    """Rebuild b and m from the permitted prior and require the stored prompt bytes and numeric digests."""
    errs = []
    excl = set() if p["is_ntc"] else {p["target"]}
    pr = G.row_prompt(pool, c, p["target"], kg, reader.uidx, excl, prior_kind=p.get("prior_kind", "transfer"),
                      k562_md=None)
    prompt = G.rebuild_prompt(pr["ptext"], c.genes, c.ntc, pr["b"], p["trim"])
    if G.sha256_text(prompt) != p["prompt_sha256"] or G.sha256_text(wrap_gemma4_turn(prompt)) != p["wrapped_prompt_sha256"]:
        errs.append(f"baseline rebuild does not reproduce the prompt bytes of {p['run_id']}")
    if pr["b_sha256"] != p["b_sha256"] or pr["m_sha256"] != p["m_sha256"]:
        errs.append(f"baseline rebuild does not reproduce the numeric b/m arrays of {p['run_id']}")
    return pr, errs


# ----------------------------------------------------------------------------------------------
# Decoder
# ----------------------------------------------------------------------------------------------
def k562_decoder(assets: Path) -> G.SafeExpressionDecoder:
    from safetensors.torch import load_file

    cfg = json.loads((assets / "decoders/k562/config.json").read_text())
    assert cfg == {"input_dim": 12, "hidden_dims": [32, 32, 32]}, cfg
    dec = G.SafeExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    dec.load_state_dict(load_file(str(assets / "decoders/k562/model.safetensors")))
    return dec


def decoder_lists(V: Verified, fold: str, generator_kind: str, kg: dict) -> Tuple[list, dict]:
    """Cross-fitted list records for one outer fold and Stage 1 source, with ancestry and prompt-byte checks."""
    reader, run_root = V.reader, V.run_root
    lists, audit = [], {"inner_fits": [], "n_rows": 0, "n_nonempty": 0, "n_gene_records": 0, "status_counts": {}}
    consumed_all = []
    for spec in [s for s in reader.specs() if s.kind == "inner" and s.outer_fold == fold]:
        set_id = f"xfit_{fold}_k{spec.inner_index}"
        prompts = V.prompts(set_id)
        generator = GA.FROZEN if generator_kind == "frozen" else spec.fit_id
        gen, canon, sha, ginfo = V.generations(generator, set_id, prompts)
        consumed = []
        pool, _ = reader.prior_pool(spec)
        prior_targets = {t for e in pool.entries for t in e["targets"]}
        if canon is not None:
            used_accs, used_targets = GA.trained_rows(run_root, canon)
        else:
            used_accs, used_targets = set(), set()
        held = reader.train_cohorts(spec.heldout_accessions)
        for rid, p in sorted(prompts.items()):
            c = held[p["cohort_id"]]
            # ---- ancestry (Section 6.3): out-of-sample for the prior AND for the checkpoint that generated it
            ok = (c.accession in spec.heldout_accessions and c.accession not in spec.train_accessions
                  and c.accession not in used_accs and c.accession not in G.OUTER_TEST_ACCESSIONS[fold]
                  and (p["target"] == G.NTC or (p["target"] not in prior_targets and p["target"] in spec.purged_targets
                                                and p["target"] not in used_targets)))
            if not ok:
                V.errors.append(f"{fold}/{generator_kind}/{rid}: ancestry violation")
                continue
            pr, errs = rebuild_baseline(reader, pool, c, p, kg)
            V.errors += errs
            g = gen.get(rid)
            if g is None or errs:
                continue
            audit["n_rows"] += 1
            audit["status_counts"][g["status"]] = audit["status_counts"].get(g["status"], 0) + 1
            if not (g["up"] or g["down"]):
                continue
            f, b_g, idx = G.decoder_features(g["up"], g["down"], c.gene_idx, pr["b"])
            if p["target"] == G.NTC:
                tgt = c.ntc[idx].astype(np.float64) - b_g
                cls = "ntc"
            else:
                r = c.row(p["target"])
                tgt = c.ntc[idx].astype(np.float64) + G.LN2 * c.lfc[r, idx].astype(np.float64) - b_g
                cls = G.row_class(int(c.n_sig[r]), False)
            if not (np.isfinite(tgt).all() and np.isfinite(f).all()):
                V.errors.append(f"{rid}: non-finite decoder record")
                continue
            consumed.append((rid, g["up"], g["down"]))
            lists.append({"run_id": rid, "fit_id": spec.fit_id, "cohort_id": c.cohort_id, "lineage": c.lineage,
                          "cls": cls, "feats": f, "base": b_g, "target": tgt.astype(np.float32)})
            audit["n_nonempty"] += 1
            audit["n_gene_records"] += len(idx)
        adig = GA.adapter_digest(GA.adapter_dir(run_root, canon)) if canon is not None else None
        audit["inner_fits"].append({
            "fit_id": spec.fit_id, "set_id": set_id, "generator": generator, "canonical_fit": canon,
            "adapter_sha256": sha, "n_prompts": len(prompts),
            "adapter_model_sha256": adig["adapter_model_sha256"] if adig else None,
            "adapter_config_sha256": adig["adapter_config_sha256"] if adig else None,
            "generation_file": f"generations/{generator}/{set_id}.jsonl",
            "generation_file_sha256": ginfo.get("file_sha256"),
            "prompt_file_sha256": G.sha256_file(run_root / "examples" / "gen" / f"{set_id}.jsonl"),
            "n_consumed_records": len(consumed), "consumed_records_sha256": GA.consumed_records_digest(consumed)})
        if adig is not None and adig["digest"] != sha:
            V.errors.append(f"{fold}/{generator_kind}/{spec.fit_id}: adapter changed during verification")
        consumed_all += consumed
    audit["consumed_records_sha256"] = GA.consumed_records_digest(consumed_all)
    return lists, audit


def sample_records(lists: list, n: int, rng: np.random.Generator):
    tree: Dict[str, Dict[str, Dict[str, List[int]]]] = {}
    for i, l in enumerate(lists):
        tree.setdefault(l["lineage"], {}).setdefault(l["cls"], {}).setdefault(l["cohort_id"], []).append(i)
    lins = [l for l in G.LINEAGES if l in tree]
    lp = np.array([G.LINEAGE_WEIGHTS[l] for l in lins])
    lp /= lp.sum()
    F, B, T = [], [], []
    counts: Counter = Counter()
    for _ in range(n):
        lin = lins[rng.choice(len(lins), p=lp)]
        cl = [c for c in G.CLASSES if c in tree[lin]]
        cp = np.array([G.CLASS_WEIGHTS[c] for c in cl])
        cp /= cp.sum()
        c = cl[rng.choice(len(cl), p=cp)]
        cohorts = sorted(tree[lin][c])
        co = cohorts[rng.integers(len(cohorts))]
        li = tree[lin][c][co][rng.integers(len(tree[lin][c][co]))]
        L = lists[li]
        j = rng.integers(len(L["base"]))
        F.append(L["feats"][j])
        B.append(L["base"][j])
        T.append(L["target"][j])
        counts[f"{lin}|{c}|{co}"] += 1
    return np.asarray(F, np.float32), np.asarray(B, np.float32), np.asarray(T, np.float32), counts


def fit_decoder(lists: list, assets: Path) -> Tuple[G.SafeExpressionDecoder, dict]:
    torch.manual_seed(G.SEED)
    rng = np.random.default_rng(G.SEED)
    dec = k562_decoder(assets)
    dec.bn0.reset_running_stats()
    dec.train()
    opt = torch.optim.AdamW(dec.parameters(), lr=DEC_LR, weight_decay=DEC_WD)
    loss_fn = torch.nn.HuberLoss(delta=HUBER_DELTA)
    F, B, T, counts = sample_records(lists, DEC_UPDATES * DEC_BATCH, rng)
    hist = []
    for u in range(DEC_UPDATES):
        s = slice(u * DEC_BATCH, (u + 1) * DEC_BATCH)
        out = dec(torch.from_numpy(F[s]), torch.from_numpy(B[s])).view(-1)
        loss = loss_fn(out, torch.from_numpy(T[s]))
        opt.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in dec.parameters() if p.grad is not None)
        opt.step()
        if u % 100 == 0 or u == DEC_UPDATES - 1:
            hist.append({"update": u + 1, "huber": float(loss.detach())})
    dec.eval()
    assert all(torch.isfinite(p).all() for p in dec.state_dict().values())
    by_class = Counter()
    by_lineage = Counter()
    for k, v in counts.items():
        lin, cls, _ = k.split("|")
        by_class[cls] += v
        by_lineage[lin] += v
    return dec, {"loss_curve": hist, "n_sampled_records": int(len(T)), "sampled_class_counts": dict(by_class),
                 "sampled_lineage_counts": dict(by_lineage), "sampled_cohort_counts": dict(sorted(counts.items())),
                 "bn_running_mean": dec.bn0.running_mean.tolist(), "bn_running_var": dec.bn0.running_var.tolist()}


# ----------------------------------------------------------------------------------------------
# Ridge
# ----------------------------------------------------------------------------------------------
def kg_doc(t: str, kg: dict) -> str:
    d = kg.get(t.upper(), "").strip()
    return d if d else t


def featurize(train_docs: List[str], train_expr: np.ndarray, docs: List[str], expr: np.ndarray, keep: bool = False):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(max_features=2048, stop_words="english")
    Ttr = vec.fit_transform(train_docs)
    Tte = vec.transform(docs)
    n_comp = min(64, Ttr.shape[0] - 1, Ttr.shape[1] - 1)
    svd = None
    if n_comp >= 2:
        svd = TruncatedSVD(n_components=n_comp, random_state=G.SEED)
        Ztr, Zte = svd.fit_transform(Ttr), svd.transform(Tte)
    else:
        Ztr, Zte = Ttr.toarray(), Tte.toarray()
    info = {"n_tfidf": int(Ttr.shape[1]), "n_svd": int(n_comp)}
    if keep:
        terms = np.array(sorted(vec.vocabulary_, key=vec.vocabulary_.get))
        info["model"] = {"tfidf_terms": terms, "tfidf_idf": vec.idf_.astype(np.float64),
                         "svd_components": svd.components_ if svd is not None else np.zeros((0, 0))}
    return (np.hstack([Ztr, train_expr[:, None]]).astype(np.float64),
            np.hstack([Zte, expr[:, None]]).astype(np.float64), info)


def ridge_predict(Xtr: np.ndarray, Y: np.ndarray, M: np.ndarray, Xte: np.ndarray, alphas,
                  coef: bool = False):
    """Per-gene ridge with intercept on measured rows only. Y (n, g) residuals, M (n, g) measured mask.
    Returns (len(alphas), n_te, g) corrections; genes with <3 observations predict 0. With ``coef`` (one alpha),
    also returns the coefficient matrix (features, g) and intercept (g,)."""
    n, g = Y.shape
    out = np.zeros((len(alphas), Xte.shape[0], g), dtype=np.float64)
    W = np.zeros((Xtr.shape[1], g), dtype=np.float64)
    b0 = np.zeros(g, dtype=np.float64)
    pats, inv = np.unique(M.T, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    for k, pat in enumerate(pats):
        cols = np.flatnonzero(inv == k)
        rows = np.flatnonzero(pat)
        if len(rows) < 3:
            continue
        X = Xtr[rows]
        mx = X.mean(axis=0)
        Xc = X - mx
        Yk = Y[np.ix_(rows, cols)]
        my = Yk.mean(axis=0)
        s, V = np.linalg.eigh(Xc.T @ Xc)
        s = np.clip(s, 0, None)
        XtY = V.T @ (Xc.T @ (Yk - my))
        Zte = (Xte - mx) @ V
        for a_i, a in enumerate(alphas):
            out[a_i][:, cols] = Zte @ (XtY / (s + a)[:, None]) + my
        if coef:
            Wk = V @ (XtY / (s + alphas[0])[:, None])
            W[:, cols] = Wk
            b0[cols] = my - mx @ Wk
    return (out, W, b0) if coef else out


def residual_matrix(co: Dict[str, G.Cohort], pool: G.PriorPool, rows: Sequence[Tuple[str, str]], kg: dict,
                    uidx: Dict[str, int], og: Dict[str, int]):
    """Y = y - m on the output genes (row's own accession and target excluded from its prior), measured mask, docs,
    target NTC expression, accession and target per row."""
    Y = np.zeros((len(rows), len(og)), dtype=np.float64)
    Mk = np.zeros((len(rows), len(og)), dtype=bool)
    docs, expr, accs, tg = [], [], [], []
    for i, (cid, t) in enumerate(rows):
        c = co[cid]
        pr = G.row_prompt(pool, c, t, kg, uidx, {t})
        r = c.lfc[c.row(t)].astype(np.float64) - pr["m"]
        cols = np.array([og.get(g, -1) for g in c.genes])
        ok = cols >= 0
        Y[i, cols[ok]] = r[ok]
        Mk[i, cols[ok]] = True
        docs.append(kg_doc(t, kg))
        expr.append(float(c.ntc[c.gene_idx[t]]) if t in c.gene_idx else 0.0)
        accs.append(c.accession)
        tg.append(t)
    assert np.isfinite(Y).all()
    return Y, Mk, docs, np.asarray(expr), np.asarray(accs), np.asarray(tg)


def ridge_nested_cv(co: Dict[str, G.Cohort], train_accs: Sequence[str], purged: set, kg: dict,
                    universe: Sequence[str], out_genes: Sequence[str], keep_arrays: bool = False) -> dict:
    """Leave-one-accession-out alpha selection with a fresh inner prior pool per validation accession."""
    uidx = {g: i for i, g in enumerate(universe)}
    og = {g: i for i, g in enumerate(out_genes)}
    rows = [(cid, t) for cid, t in G.pool_rows(co, train_accs, purged) if t != G.NTC]
    cv = {a: [] for a in range(len(ALPHAS))}
    detail = []
    for a in sorted({co[cid].accession for cid, _ in rows}):
        val_rows = [(cid, t) for cid, t in rows if co[cid].accession == a]
        val_t = {t for _, t in val_rows}
        inner_accs = [x for x in train_accs if x != a]
        inner_purged = set(purged) | val_t
        inner_all = G.pool_rows(co, inner_accs, inner_purged)
        inner_pool = G.PriorPool(co, inner_all, universe)
        tr_rows = [(cid, t) for cid, t in inner_all if t != G.NTC]
        assert not any(co[cid].accession == a for cid, _ in tr_rows) and not ({t for _, t in tr_rows} & val_t)
        assert all(e["accession"] != a for e in inner_pool.entries)
        Ytr, Mtr, dtr, etr, _, _ = residual_matrix(co, inner_pool, tr_rows, kg, uidx, og)
        Yva, Mva, dva, eva, _, _ = residual_matrix(co, inner_pool, val_rows, kg, uidx, og)
        Xtr, Xva, _ = featurize(dtr, etr, dva, eva)
        pred = ridge_predict(Xtr, Ytr, Mtr, Xva, ALPHAS)
        cohort_of = [cid for cid, _ in val_rows]
        target_of = [t for _, t in val_rows]
        mse_by_alpha = []
        for a_i in range(len(ALPHAS)):
            err = (pred[a_i] - Yva) ** 2
            row_mse = np.array([err[j][Mva[j]].mean() if Mva[j].any() else 0.0 for j in range(len(val_rows))])
            per_c: Dict[str, Dict[str, List[float]]] = {}
            for cid, t, e in zip(cohort_of, target_of, row_mse):
                per_c.setdefault(cid, {}).setdefault(t, []).append(float(e))
            vals = [float(np.mean([np.mean(v) for v in d.values()])) for d in per_c.values()]  # per target, then cohort
            cv[a_i].extend(vals)
            mse_by_alpha.append(float(np.mean(vals)))
        d = {"heldout_accession": a, "n_val_rows": len(val_rows), "n_train_rows": len(tr_rows),
             "inner_pool_accessions": sorted({e["accession"] for e in inner_pool.entries}),
             "train_residual_sha256": G.array_sha(Ytr), "train_mask_sha256": G.array_sha(Mtr),
             "features_sha256": G.array_sha(np.vstack([Xtr, Xva])), "val_pred_sha256": G.array_sha(pred),
             "val_residual_sha256": G.array_sha(Yva), "val_mse_by_alpha": mse_by_alpha}
        if keep_arrays:
            d["arrays"] = {"Ytr": Ytr, "Mtr": Mtr, "Xtr": Xtr, "Xva": Xva, "pred": pred, "Yva": Yva}
        detail.append(d)
    mean_cv = np.array([np.mean(cv[a_i]) for a_i in range(len(ALPHAS))])
    best = float(np.min(mean_cv))
    choice = max(i for i in range(len(ALPHAS)) if mean_cv[i] <= best * (1 + 1e-12))
    return {"alpha": float(ALPHAS[choice]), "cv_mean_mse": mean_cv.tolist(), "alphas": ALPHAS.tolist(),
            "cv_detail": detail}


def ridge_fold(reader: G.StoreReader, V: Verified, fold: str, kg: dict) -> Tuple[dict, dict, dict]:
    spec = reader.spec(f"outer_{fold}")
    pool, co = reader.prior_pool(spec)
    purged = set(spec.purged_targets)
    rows = [(cid, t) for cid, t in G.pool_rows(co, spec.train_accessions, purged) if t != G.NTC]
    test_prompts = [p for _, p in sorted(V.prompts(f"test_{fold}").items()) if not p["is_ntc"]]
    test_cids = sorted({p["cohort_id"] for p in test_prompts})
    bundles = {cid: reader.bundle(cid) for cid in test_cids}
    out_genes = sorted({g for b in bundles.values() for g in b.genes})
    og = {g: i for i, g in enumerate(out_genes)}
    log(f"ridge {fold}: {len(rows)} training rows, {len(out_genes)} output genes")

    cvr = ridge_nested_cv(co, spec.train_accessions, purged, kg, reader.universe, out_genes)
    alpha = cvr["alpha"]

    # ---- outer fit on the full permitted outer pool and test predictions
    Y, Mk, docs, expr, _, _ = residual_matrix(co, pool, rows, kg, reader.uidx, og)
    test_docs = [kg_doc(p["target"], kg) for p in test_prompts]
    test_expr = np.array([float(bundles[p["cohort_id"]].ntc[bundles[p["cohort_id"]].gene_idx[p["target"]]])
                          if p["target"] in bundles[p["cohort_id"]].gene_idx else 0.0 for p in test_prompts])
    Xtr, Xte, finfo = featurize(docs, expr, test_docs, test_expr, keep=True)
    pred, W, b0 = ridge_predict(Xtr, Y, Mk, Xte, [alpha], coef=True)
    pred = pred[0]
    n_obs = Mk.sum(axis=0)
    corr = {}
    for p, row in zip(test_prompts, pred):
        b = bundles[p["cohort_id"]]
        corr[p["run_id"]] = row[[og[g] for g in b.genes]].astype(np.float64)
        assert np.isfinite(corr[p["run_id"]]).all()
    model = {**finfo.pop("model"), "coef": W.astype(np.float32), "intercept": b0.astype(np.float32),
             "n_obs_per_gene": n_obs.astype(np.int32), "output_genes": np.array(out_genes),
             "feature_mean": Xtr.mean(axis=0)}
    info = {"alpha": alpha, "cv_mean_mse": cvr["cv_mean_mse"], "alphas": cvr["alphas"], "cv_detail": cvr["cv_detail"],
            "features": finfo, "n_train_rows": len(rows), "n_output_genes": len(out_genes),
            "n_genes_lt3_obs": int((n_obs < 3).sum()), "n_obs_quantiles": np.percentile(n_obs, [0, 25, 50, 75, 100]).tolist(),
            "nested_prior": "fresh inner prior pool per validation accession (Sections 1.4, 2.4, 6.7)"}
    return info, corr, model


# ----------------------------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--assets-dir", type=Path, required=True)
    ap.add_argument("--folds", nargs="*", default=list(G.PRIMARY_OUTER_FOLDS))
    args = ap.parse_args(argv)
    from safetensors.torch import save_file

    t0 = time.time()
    ident, manifest, errs = GA.load_verified_run(args.run_root, ROOT, assets_dir=args.assets_dir)
    GA.require(errs, "run identity")
    reader = G.StoreReader(args.run_root / "lock", verified_manifest=manifest)  # never reopens lock/manifest.json
    kg = {k.upper(): v for k, v in json.loads((args.assets_dir / "kg_sentences.json").read_text()).items()}
    out = args.run_root / "fitted"
    V = Verified(args.run_root, reader, ident)

    # ---- verify everything before fitting anything
    lists = {}
    for fold in args.folds:
        for kind in ("frozen", "lora"):
            lists[(fold, kind)] = decoder_lists(V, fold, kind, kg)
            if not lists[(fold, kind)][0]:
                V.errors.append(f"{fold}/{kind}: no nonempty cross-fitted lists")
    GA.require(V.errors, "decoder input provenance")
    log(f"provenance verified for {len(lists)} decoder inputs ({time.time() - t0:.0f}s)")

    summary = {"gate2_run_id": ident["run_id"]}
    for fold in args.folds:
        fs = {}
        for kind in ("frozen", "lora"):
            L, audit = lists[(fold, kind)]
            dec, info = fit_decoder(L, args.assets_dir)
            d = out / "decoders" / f"{fold}__{kind}"
            d.mkdir(parents=True, exist_ok=True)
            save_file({k: v.detach().clone().contiguous() for k, v in dec.state_dict().items()}, str(d / "model.safetensors"))
            meta = {"gate2_run_id": ident["run_id"], "fold": fold, "stage1_source": kind,
                    "config": {"input_dim": 12, "hidden_dims": [32, 32, 32]},
                    "init": "k562 weights, BN running stats reset", "units": "native log1p; target p-b or c-b",
                    "optim": {"lr": DEC_LR, "wd": DEC_WD, "batch": DEC_BATCH, "updates": DEC_UPDATES,
                              "huber_delta": HUBER_DELTA, "seed": G.SEED},
                    "ancestry": audit, "n_lists": len(L),
                    "lists_by_class": {c: sum(1 for l in L if l["cls"] == c) for c in G.CLASSES},
                    "lists_by_lineage": {l: sum(1 for x in L if x["lineage"] == l) for l in G.LINEAGES},
                    "record_run_ids_sha256": G.canonical_sha(sorted(l["run_id"] for l in L)),
                    "consumed_records_sha256": audit["consumed_records_sha256"],
                    "generation_files_sha256": {f["generation_file"]: f["generation_file_sha256"]
                                                for f in audit["inner_fits"]},
                    "adapter_digests": {f["fit_id"]: f["adapter_sha256"] for f in audit["inner_fits"]},
                    **info, "sha256": G.sha256_file(d / "model.safetensors")}
            G.atomic_write_json(d / "meta.json", meta)
            fs[f"decoder_{kind}"] = {k: meta[k] for k in ("n_lists", "lists_by_class", "lists_by_lineage", "sha256",
                                                          "sampled_class_counts", "record_run_ids_sha256",
                                                          "consumed_records_sha256", "generation_files_sha256",
                                                          "adapter_digests")}
            fs[f"decoder_{kind}"]["final_huber"] = info["loss_curve"][-1]["huber"]
            fs[f"decoder_{kind}"]["ancestry"] = audit
            fs[f"decoder_{kind}"]["meta_sha256"] = G.sha256_file(d / "meta.json")
            log(f"decoder {fold}/{kind}: {len(L)} lists, final huber {info['loss_curve'][-1]['huber']:.4f}")
        rf, corr, model = ridge_fold(reader, V, fold, kg)
        GA.require(V.errors, f"ridge inputs {fold}")
        rp = out / f"ridge_{fold}.npz"
        np.savez_compressed(rp, **{k.replace("/", "_"): v for k, v in corr.items()},
                            __run_ids__=np.array(list(corr.keys())))
        mp = out / f"ridge_{fold}_model.npz"
        np.savez_compressed(mp, **model)
        rf.update(gate2_run_id=ident["run_id"], corrections_sha256=G.sha256_file(rp), model_sha256=G.sha256_file(mp))
        G.atomic_write_json(out / f"ridge_{fold}.json", rf)
        fs["ridge"] = {k: rf[k] for k in ("alpha", "n_train_rows", "n_output_genes", "n_genes_lt3_obs", "features",
                                          "corrections_sha256", "model_sha256")}
        log(f"ridge {fold}: alpha={rf['alpha']} ({time.time() - t0:.0f}s)")
        summary[fold] = fs
    opened = sorted(set(reader.opened))
    assert not any(o.startswith("scoring/") for o in opened)
    summary["isolation_audit"] = {"opened": opened}
    G.atomic_write_json(out / "fit_summary.json", summary)
    log(f"FIT_DONE ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
