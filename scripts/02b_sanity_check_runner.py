"""Runner sanity check: replay microglia-rejuvenation-screener (Colab vLLM) prompts through the cluster
Gate 1 runner (scripts/02_run_gate1.py, transformers bf16 HF backend) and score them exactly as the
screener did.

Subcommands
-----------
build    (local, read-only on the screener repo) -> data/sanity/sanity_tasks.jsonl + sanity_ground_truth.json
         Tasks: GSE255658_iMGL_IFNG greedy T=0 (+ its T=0.7 rep0), smoke__k562_MYC_KD, smoke__tahoe_Panobinostat_0.5uM.
         Smoke tasks had no 'temperature' in the screener (Colab default T=0.7); here they run greedy (T=0).
prepare  (in the Slurm job) -> <sanity-root>/processed/cohort_index.json + per-decoder pseudobulks.npz holding
         only the decoder gene vocabulary (exactly what the Colab runner parsed against), and a
         download_manifest.json pointing at the cached model snapshot. This lets the UNMODIFIED Gate 1 runner
         parse DEG tokens against the CellGemma decoder vocabularies.
score    -> results/runner_sanity_check.json. Wet-lab metrics replicate
         microglia-rejuvenation-screener/scripts/06_analyze_phase2.py PART 3 (normalized rank-weighted signed
         score, 1,000-permutation length-matched null with separate up/down draws and ddof=1,
         directional sign accuracy over predicted genes with non-zero wet-lab log2FC, Stage 2 Spearman
         using the parse decoder + mean-shift baseline). The Colab records are re-scored with the same code
         so the Z comparison is apples-to-apples (permutation noise included).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# checkout of https://github.com/raphaelhauser/cellgemma-microglia-eval (the zero-shot evaluation repository)
SCREENER = Path(os.environ.get("CELLGEMMA_MICROGLIA_EVAL", ROOT.parent / "cellgemma-microglia-eval"))

IFNG_KEY = "GSE255658_iMGL_IFNG"
IFNG_STATE = "GSE255658_WT_iMGL"
SRC_RUN_IDS = {
    "wetlab__GSE255658_iMGL_IFNG__IFNG__T0": ("phase2", 0.0),
    "wetlab__GSE255658_iMGL_IFNG__IFNG__rep0": ("phase2", 0.7),
    "smoke__k562_MYC_KD": ("phase1", 0.0),
    "smoke__tahoe_Panobinostat_0.5uM": ("phase1", 0.0),
}
COLAB_REPORTED = {  # microglia-rejuvenation-screener/results/wetlab_benchmark_results.csv
    "Greedy_T0": {"wetlab_concordance_z": 28.32, "sign_accuracy": 0.8532, "stage2_spearman": 0.114,
                  "n_deg": 1012, "top5_up": ["CXCL9", "CXCL10", "IDO1", "GBP1", "GBP5"],
                  "top5_down": ["SPP1", "MT-ND2", "APLP2", "MT-ND3", "SELENOP"]},
    "Stochastic_T0.7_rep0": {"wetlab_concordance_z": 27.071, "sign_accuracy": 0.8482, "stage2_spearman": 0.123,
                             "n_deg": 1018},
}
# Light biological plausibility markers (informational): K562 MYC knockdown -> erythroid/heme genes up,
# MYC targets (ribosome biogenesis / glycolysis / chaperones) down. HDAC inhibitor -> H1-0 / histone / CDKN1A up.
MARKERS = {
    "smoke__k562_MYC_KD": {
        "up": ["HBZ", "HBG1", "HBG2", "HBA1", "HBA2", "GYPA", "GYPB", "ALAS2", "KEL", "SLC25A37", "BLVRB", "FAM210B", "TFRC"],
        "down": ["MYC", "NPM1", "NME1", "NCL", "HSP90AA1", "HSPD1", "ENO1", "GAPDH", "LDHA", "PPP1R14B", "TOMM40", "HMGA1", "SRM", "NOP56"],
    },
    "smoke__tahoe_Panobinostat_0.5uM": {
        "up": ["H1-0", "H3-3B", "H2BC12", "H2AC6", "H1-2", "CDKN1A", "AREG", "TUBA1A", "STMN1", "HSP90AA1", "GDF15"],
        "down": ["MYC", "MDM2", "CA12", "SMAD3", "TYMS", "MCM3", "E2F1", "CCND1"],
    },
}
N_PERM = 1000


# ----------------------------------------------------------------------------------------------
# Screener scoring (verbatim logic from microglia-rejuvenation-screener/scripts/06_analyze_phase2.py)
# ----------------------------------------------------------------------------------------------


def rank_weights(n: int) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    return 1.0 / np.log2(np.arange(n, dtype=np.float64) + 2.0)


def screener_signed_score(up: List[str], down: List[str], target_up: set, target_dn: set) -> float:
    wu, wd = rank_weights(len(up)), rank_weights(len(down))
    denom = float(wu.sum() + wd.sum())
    if denom <= 0:
        return 0.0
    num = 0.0
    for r, g in enumerate(up):
        if g in target_up:
            num += wu[r]
        elif g in target_dn:
            num -= wu[r]
    for r, g in enumerate(down):
        if g in target_dn:
            num += wd[r]
        elif g in target_up:
            num -= wd[r]
    return float(num / denom)


def screener_perm_z(obs, n_up, n_down, vocab, target_up, target_dn, cache, rng, n_perm=N_PERM) -> Tuple[float, float]:
    if n_up + n_down == 0:
        return 0.0, 1.0
    key = (len(vocab), n_up, n_down, id(target_up), id(target_dn), n_perm)
    if key not in cache:
        lab = np.array([1.0 if g in target_up else (-1.0 if g in target_dn else 0.0) for g in vocab])
        wu, wd = rank_weights(n_up), rank_weights(n_down)
        denom = float(wu.sum() + wd.sum())
        n_tot = len(vocab)
        null_s = np.empty(n_perm, dtype=np.float64)
        for p in range(n_perm):
            pu = rng.choice(n_tot, size=min(n_up, n_tot), replace=False) if n_up > 0 else np.empty(0, dtype=int)
            pdn = rng.choice(n_tot, size=min(n_down, n_tot), replace=False) if n_down > 0 else np.empty(0, dtype=int)
            null_s[p] = ((lab[pu] * wu[: len(pu)]).sum() - (lab[pdn] * wd[: len(pdn)]).sum()) / denom
        cache[key] = (float(null_s.mean()), float(max(null_s.std(ddof=1), 1e-8)), null_s)
    mu, sd, null_s = cache[key]
    return float((obs - mu) / sd), float((np.sum(null_s >= obs) + 1.0) / (n_perm + 1.0))


def screener_sign_accuracy(up: Sequence[str], down: Sequence[str], lfc_map: Dict[str, float]) -> Tuple[float, int]:
    n_match, n_eval = 0, 0
    for g in up:
        if g in lfc_map and lfc_map[g] != 0:
            n_eval += 1
            n_match += int(lfc_map[g] > 0)
    for g in down:
        if g in lfc_map and lfc_map[g] != 0:
            n_eval += 1
            n_match += int(lfc_map[g] < 0)
    return n_match / max(1, n_eval), n_eval


# ----------------------------------------------------------------------------------------------


def decoder_vocab(assets_dir: Path, dec: str) -> List[str]:
    """Same vocabulary the Colab runner parsed against (controls_sample.json, else mean_delta_global keys)."""
    controls = json.loads((assets_dir / "controls_sample.json").read_text(encoding="utf-8"))
    if dec in controls:
        return [g.upper() for g in controls[dec]["genes"]]
    md = json.loads((assets_dir / "decoders" / dec / "mean_delta_global.json").read_text(encoding="utf-8"))
    return [k.upper() for k in md.keys()]


def cmd_build(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from cellgemma_brain.cellgemma_core import wrap_gemma4_turn

    proc = args.screener / "data" / "processed"
    src: Dict[str, dict] = {}
    for fname in ("phase2_tasks.jsonl", "inference_tasks.jsonl"):
        for line in open(proc / fname, encoding="utf-8"):
            if line.strip():
                t = json.loads(line)
                if t["run_id"] in SRC_RUN_IDS:
                    src[t["run_id"]] = t
    missing = set(SRC_RUN_IDS) - set(src)
    assert not missing, f"missing source tasks: {missing}"

    tasks = []
    for rid, (phase, temp) in SRC_RUN_IDS.items():
        t = src[rid]
        assert wrap_gemma4_turn(t["prompt"]) == t["wrapped_prompt"], f"{rid}: wrapped_prompt != wrap_gemma4_turn(prompt)"
        tasks.append({
            # fields consumed by scripts/02_run_gate1.py
            "run_id": f"sanity__{rid}",
            "cohort_id": f"sanity_{t['decoder']}",
            "geo_accession": "GSE255658" if rid.startswith("wetlab") else "cellgemma_smoke",
            "cell_type": t["cell_state"],
            "condition": t.get("contrast_key", "smoke_test"),
            "modality": t["modality"],
            "baseline_mode": f"cellgemma_mean_global_{t['decoder']}",
            "target": t["perturbation_id"],
            "is_ntc": False,
            "temperature": temp,
            "prompt": t["prompt"],
            # provenance
            "source_run_id": rid,
            "source_phase": phase,
            "source_temperature": float(t.get("temperature", 0.7)),
            "decoder": t["decoder"],
        })

    colab = {}
    for fname in ("phase2_predictions.jsonl", "raw_predictions.jsonl"):
        for line in open(args.screener / "results" / fname, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r["run_id"] in SRC_RUN_IDS:
                    colab[r["run_id"]] = {k: r.get(k) for k in ("up_genes", "down_genes", "n_invalid_tokens", "gen_tokens",
                                                                 "prompt_tokens", "temperature", "decoder")}
    gt_all = json.loads((proc / "wetlab_ground_truth.json").read_text(encoding="utf-8"))
    wl = np.load(proc / "wetlab_baselines.npz")
    ctrl = wl[f"{IFNG_STATE}__parse"].astype(np.float32)
    vocab = decoder_vocab(args.screener / "data" / "cellgemma_assets", "parse")
    assert len(vocab) == len(ctrl), (len(vocab), len(ctrl))

    out_dir = ROOT / "data" / "sanity"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "sanity_tasks.jsonl", "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    gt = {
        "source": "microglia-rejuvenation-screener data/processed/wetlab_ground_truth.json + wetlab_baselines.npz; "
                  "Colab outputs from results/phase2_predictions.jsonl and raw_predictions.jsonl",
        "wetlab": {IFNG_KEY: {**gt_all[IFNG_KEY], "decoder": "parse", "cell_state": IFNG_STATE,
                              "ctrl_expr_parse_vocab": [round(float(x), 6) for x in ctrl]}},
        "colab_reported_metrics": {IFNG_KEY: COLAB_REPORTED},
        "colab_outputs": colab,
        "markers": MARKERS,
    }
    (out_dir / "sanity_ground_truth.json").write_text(json.dumps(gt), encoding="utf-8")
    print(f"[build] wrote {len(tasks)} tasks and ground truth to {out_dir}")


def cmd_prepare(args: argparse.Namespace) -> None:
    tasks = [json.loads(l) for l in open(args.tasks, encoding="utf-8") if l.strip()]
    proc = args.sanity_root / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    index = []
    for dec in sorted({t["decoder"] for t in tasks}):
        genes = decoder_vocab(args.assets_dir, dec)
        cdir = proc / f"sanity_{dec}"
        cdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cdir / "pseudobulks.npz", genes=np.array(genes))
        index.append({"cohort_id": f"sanity_{dec}", "decoder": dec, "n_genes": len(genes), "path": str(cdir)})
        print(f"[prepare] {dec}: {len(genes)} vocab genes -> {cdir}")
    (proc / "cohort_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    m = json.loads((args.main_data_root / "download_manifest.json").read_text(encoding="utf-8"))
    (args.sanity_root / "download_manifest.json").write_text(
        json.dumps({"model_snapshot_dir": m["model_snapshot_dir"], "note": "copied for sanity check"}, indent=2), encoding="utf-8")
    print(f"[prepare] model_snapshot_dir={m['model_snapshot_dir']}")


def list_overlap(a: Sequence[str], b: Sequence[str]) -> dict:
    sa, sb = set(a), set(b)
    prefix = 0
    for x, y in zip(a, b):
        if x != y:
            break
        prefix += 1
    return {"jaccard": round(len(sa & sb) / max(1, len(sa | sb)), 4),
            "top50_overlap": len(set(a[:50]) & set(b[:50])),
            "identical_prefix_len": prefix,
            "identical": list(a) == list(b)}


def cmd_score(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from scipy import stats

    from cellgemma_brain.cellgemma_core import compute_mean_shift_baseline, load_decoder_from_dir, reconstruct_expression

    preds = {}
    for line in open(args.predictions, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            preds[r["run_id"].removeprefix("sanity__")] = r
    gt = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    colab = gt["colab_outputs"]
    w = gt["wetlab"][IFNG_KEY]
    gt_up, gt_dn, lfc_map = set(w["top_up_100"]), set(w["top_down_100"]), w["log2fc_map"]

    vocab_list = decoder_vocab(args.assets_dir, "parse")
    vocab_arr = np.array(vocab_list)
    decoder, mean_deltas = load_decoder_from_dir(args.assets_dir, "parse")
    ctrl = np.asarray(w["ctrl_expr_parse_vocab"], dtype=np.float32)
    baseline = compute_mean_shift_baseline(vocab_list, ctrl, mean_deltas)
    common_idx = [i for i, g in enumerate(vocab_list) if g in lfc_map]
    true_vec = np.array([lfc_map[vocab_list[i]] for i in common_idx], dtype=np.float64)
    ms_rho = float(stats.spearmanr((baseline - ctrl)[common_idx], true_vec).statistic)

    rng, cache = np.random.default_rng(123), {}
    rng10k, cache10k = np.random.default_rng(7), {}

    def wetlab_metrics(up: List[str], dn: List[str]) -> dict:
        sc = screener_signed_score(up, dn, gt_up, gt_dn)
        z, p = screener_perm_z(sc, len(up), len(dn), vocab_arr, gt_up, gt_dn, cache, rng)
        z10k, _ = screener_perm_z(sc, len(up), len(dn), vocab_arr, gt_up, gt_dn, cache10k, rng10k, n_perm=10000)
        acc, n_eval = screener_sign_accuracy(up, dn, lfc_map)
        _, total_lfc, res_vec = reconstruct_expression(up, dn, vocab_list, ctrl, baseline, decoder)
        return {
            "n_up": len(up), "n_down": len(dn), "n_deg": len(up) + len(dn),
            "signed_score": round(sc, 5),
            "wetlab_concordance_z": round(z, 3), "wetlab_p": round(p, 4),
            "wetlab_concordance_z_10k_perm": round(z10k, 3),
            "sign_accuracy": round(acc, 4), "n_sign_evaluated": n_eval,
            "stage2_spearman": round(float(stats.spearmanr(total_lfc[common_idx], true_vec).statistic), 4),
            "stage2_pearson": round(float(stats.pearsonr(total_lfc[common_idx], true_vec).statistic), 4),
            "residual_only_spearman": round(float(stats.spearmanr(res_vec[common_idx], true_vec).statistic), 4),
            "mean_shift_only_spearman": round(ms_rho, 4),
            "top10_up": up[:10], "top10_down": dn[:10],
        }

    def run_summary(r: dict) -> dict:
        return {k: r[k] for k in ("backend", "temperature", "valid_token_ratio", "n_invalid_tokens")} | {
            "n_up": len(r["up_genes"]), "n_down": len(r["down_genes"]),
            "raw_output_chars": len(r["raw_output"]), "raw_output_head": r["raw_output"][:160]}

    out: dict = {"runner": "scripts/02_run_gate1.py (unmodified) --backend hf, bf16, SDPA, max_tokens=2048",
                 "scoring": "microglia-rejuvenation-screener/scripts/06_analyze_phase2.py PART 3 (replicated); "
                            "fresh rng(123) 1,000-perm null + a 10,000-perm null for precision",
                 "colab_reference": "vLLM bf16 on Colab GPU, max_tokens=2048"}
    ifng = {}
    for rid, label in (("wetlab__GSE255658_iMGL_IFNG__IFNG__T0", "Greedy_T0"),
                       ("wetlab__GSE255658_iMGL_IFNG__IFNG__rep0", "Stochastic_T0.7_rep0")):
        c = colab[rid]
        entry = {"colab_reported": COLAB_REPORTED[label],
                 "colab_rescored_here": wetlab_metrics(c["up_genes"], c["down_genes"]),
                 "colab_gen_tokens": c.get("gen_tokens")}
        if rid in preds:
            r = preds[rid]
            entry["sherlock"] = run_summary(r) | wetlab_metrics(r["up_genes"], r["down_genes"])
            entry["sherlock_vs_colab_lists"] = {"up": list_overlap(r["up_genes"], c["up_genes"]),
                                                "down": list_overlap(r["down_genes"], c["down_genes"])}
        ifng[label] = entry
    g = ifng["Greedy_T0"].get("sherlock")
    if g:
        ifng["verdict"] = {
            "criteria": "sign_accuracy >= 0.80 and wetlab_concordance_z > 20 (Colab: 0.853, +28.32)",
            "pass": bool(g["sign_accuracy"] >= 0.80 and g["wetlab_concordance_z"] > 20),
            "delta_z_vs_colab_reported": round(g["wetlab_concordance_z"] - 28.32, 3),
            "delta_z_vs_colab_rescored": round(g["wetlab_concordance_z"] - ifng["Greedy_T0"]["colab_rescored_here"]["wetlab_concordance_z"], 3),
            "delta_sign_accuracy_vs_colab": round(g["sign_accuracy"] - 0.8532, 4),
        }
    out[IFNG_KEY] = ifng

    for rid in ("smoke__k562_MYC_KD", "smoke__tahoe_Panobinostat_0.5uM"):
        c = colab[rid]
        e: dict = {"colab_T0.7": {"n_up": len(c["up_genes"]), "n_down": len(c["down_genes"]),
                                  "n_invalid_tokens": c["n_invalid_tokens"], "top10_up": c["up_genes"][:10],
                                  "top10_down": c["down_genes"][:10]}}
        if rid in preds:
            r = preds[rid]
            mk = MARKERS[rid]
            e["sherlock_T0"] = run_summary(r) | {
                "top15_up": r["up_genes"][:15], "top15_down": r["down_genes"][:15],
                "marker_hits_up_in_up": sorted(set(mk["up"]) & set(r["up_genes"])),
                "marker_hits_down_in_down": sorted(set(mk["down"]) & set(r["down_genes"])),
                "marker_wrong_sign": sorted((set(mk["up"]) & set(r["down_genes"])) | (set(mk["down"]) & set(r["up_genes"]))),
            }
            e["sherlock_vs_colab_lists"] = {"up": list_overlap(r["up_genes"], c["up_genes"]),
                                            "down": list_overlap(r["down_genes"], c["down_genes"])}
            e["pass"] = bool(r["valid_token_ratio"] > 0.95 and len(r["up_genes"]) >= 20 and len(r["down_genes"]) >= 20)
        out[rid] = e

    out["all_pass"] = bool(ifng.get("verdict", {}).get("pass")) and all(out[k].get("pass") for k in
                                                                      ("smoke__k562_MYC_KD", "smoke__tahoe_Panobinostat_0.5uM"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: (v.get("verdict") if k == IFNG_KEY else v) for k, v in out.items()
                      if k in (IFNG_KEY, "all_pass")}, indent=2))
    if g:
        print("[ifng] sherlock greedy:", {k: g[k] for k in ("wetlab_concordance_z", "sign_accuracy", "stage2_spearman", "n_deg", "valid_token_ratio")})
        print("[ifng] colab greedy rescored:", {k: ifng["Greedy_T0"]["colab_rescored_here"][k] for k in ("wetlab_concordance_z", "sign_accuracy", "stage2_spearman", "n_deg")})
    print(f"[done] wrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--screener", type=Path, default=SCREENER)
    p = sub.add_parser("prepare")
    p.add_argument("--tasks", type=Path, default=ROOT / "data" / "sanity" / "sanity_tasks.jsonl")
    p.add_argument("--assets-dir", type=Path, required=True)
    p.add_argument("--main-data-root", type=Path, required=True)
    p.add_argument("--sanity-root", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--predictions", type=Path, required=True)
    s.add_argument("--ground-truth", type=Path, default=ROOT / "data" / "sanity" / "sanity_ground_truth.json")
    s.add_argument("--assets-dir", type=Path, required=True)
    s.add_argument("--out", type=Path, default=ROOT / "results" / "runner_sanity_check.json")
    args = ap.parse_args()
    {"build": cmd_build, "prepare": cmd_prepare, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
