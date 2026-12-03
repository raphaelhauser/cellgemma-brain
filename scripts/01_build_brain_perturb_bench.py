"""Offline CPU builder for BrainPerturbBench: parses GEO datasets, audits QC, and writes Gate 1 prompts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from cellgemma_brain.cellgemma_core import (
    build_prompt,
    compute_mean_shift_baseline,
    format_crispri_perturbation_text,
    load_decoder_from_dir,
)
from cellgemma_brain.geo_parsers import (
    EXPANDED_GEO_PARSERS,
    PARSE_GAPS,
    CohortArtifact,
    on_target_gate,
    parse_scperturb_all,
    parse_gse152988,
    parse_gse178317,
    parse_gse182308,
    parse_gse289721,
    parse_gse335887,
    save_cohort_artifact,
)


def main() -> None:
    default_root = Path(os.environ.get("SCRATCH", ".")) / "cellgemma-brain" / "data" if os.environ.get("SCRATCH") else Path("data")
    parser = argparse.ArgumentParser(description="Build BrainPerturbBench processed cohorts and Gate 1 prompts.")
    parser.add_argument("--data-root", type=Path, default=default_root)
    parser.add_argument("--datasets", choices=["microglia", "all", "expanded"], default="microglia",
                        help="expanded = all + scPerturb/GEO human neural sources (SCPERTURB_SPECS, EXPANDED_GEO_PARSERS)")
    parser.add_argument("--min-cells", type=int, default=30)
    parser.add_argument(
        "--out-subdir",
        default="processed",
        help="Output dir under --data-root (default 'processed' = Gate 1). Use e.g. 'processed_all' so a "
        "multi-lineage build never overwrites the Gate 1 microglia processed/ artifacts.",
    )
    args = parser.parse_args()

    raw_dir = args.data_root / "raw"
    assets_dir = args.data_root / "cellgemma_assets"
    proc_dir = args.data_root / args.out_subdir
    if args.datasets in ("all", "expanded") and args.out_subdir == "processed":
        raise SystemExit("--datasets all/expanded must use a separate --out-subdir (e.g. processed_all) to protect Gate 1 outputs")
    print(f"[build] datasets={args.datasets} -> {proc_dir}")
    proc_dir.mkdir(parents=True, exist_ok=True)

    with open(assets_dir / "kg_sentences.json", encoding="utf-8") as f:
        kg_sentences: Dict[str, str] = {k.upper(): v for k, v in json.load(f).items()}
    _, k562_mean_deltas = load_decoder_from_dir(assets_dir, "k562")

    cohorts: List[CohortArtifact] = []
    if (raw_dir / "GSE335887").exists():
        cohorts.extend(parse_gse335887(raw_dir / "GSE335887", min_cells=args.min_cells))
    if (raw_dir / "GSE178317").exists():
        cohorts.extend(parse_gse178317(raw_dir / "GSE178317", min_cells=args.min_cells))
    if (raw_dir / "GSE289721").exists():
        cohorts.extend(parse_gse289721(raw_dir / "GSE289721", min_cells=args.min_cells))
    if args.datasets in ("all", "expanded"):
        if (raw_dir / "GSE182308").exists():
            cohorts.extend(parse_gse182308(raw_dir / "GSE182308", min_cells=args.min_cells))
        if (raw_dir / "GSE152988").exists():
            cohorts.extend(parse_gse152988(raw_dir / "GSE152988", min_cells=args.min_cells))
    if args.datasets == "expanded":
        cohorts.extend(parse_scperturb_all(raw_dir, min_cells=args.min_cells))
        for acc, fn in EXPANDED_GEO_PARSERS.items():
            if (raw_dir / acc).exists():
                print(f"[build] parsing {acc}", flush=True)
                cohorts.extend(fn(raw_dir / acc, min_cells=args.min_cells))

    if args.datasets == "expanded":  # on-target QC gate (Gate 1 microglia/'all' builds are left exactly as before)
        kept = []
        for art in cohorts:
            ok, msg = on_target_gate(art)
            print(f"[qc-gate] {art.cohort_id}: {'PASS' if ok else 'FAIL'} - {msg}")
            if ok:
                kept.append(art)
            else:
                PARSE_GAPS.append({"cohort_id": art.cohort_id, "geo_accession": art.geo_accession,
                                   "source": art.source_key or art.geo_accession, "reason": f"failed on-target QC gate: {msg}"})
        cohorts = kept

    if not cohorts:
        raise FileNotFoundError(f"No downloaded GEO directories found in {raw_dir}")
    with open(proc_dir / "parse_gaps.json", "w", encoding="utf-8") as f:
        json.dump(PARSE_GAPS, f, indent=2)
    for gap in PARSE_GAPS:
        print(f"[gap] {gap}")

    all_qc: List[dict] = []
    cohort_index: List[dict] = []
    tasks: List[dict] = []

    for art in cohorts:
        cdir = save_cohort_artifact(art, proc_dir)
        all_qc.extend(art.qc_rows)
        n_sig = np.array([art.gt_degs[t]["n_sig_fdr05"] for t in art.targets], dtype=np.int64)
        cohort_index.append(
            {
                "cohort_id": art.cohort_id,
                "geo_accession": art.geo_accession,
                "source_key": art.source_key or art.geo_accession,
                "cell_type": art.cell_type,
                "condition": art.condition,
                "modality": art.modality,
                "n_ntc": art.n_ntc,
                "n_targets": len(art.targets),
                # single-target-assigned cells (all targets incl. those below --min-cells) and cells actually used
                "n_cells_assigned": int(sum(r["n_cells"] for r in art.qc_rows)),
                "n_cells_used": int(art.n_ntc + sum(art.gt_degs[t]["n_cells"] for t in art.targets)),
                "n_genes": len(art.genes),
                "n_active_fdr05_ge100": int(np.sum(n_sig >= 100)),
                "n_active_fdr05_ge200": int(np.sum(n_sig >= 200)),
                "path": str(cdir),
            }
        )

        k562_bvec = compute_mean_shift_baseline(art.genes, art.ntc_expr, k562_mean_deltas)
        lfc = np.asarray(art.lfc_matrix, dtype=np.float32)
        n_targets = lfc.shape[0]
        lfc_sum = lfc.sum(axis=0) if n_targets else np.zeros(len(art.genes), dtype=np.float32)
        full_mean = lfc_sum / max(1, n_targets)

        def oof_bvec(tgt: str) -> np.ndarray:
            """Strict out-of-fold cohort mean shift: excludes the prompted target's own log2FC."""
            if tgt == "Non-Targeting":
                mvec = full_mean
            else:
                idx_t = art.targets.index(tgt)
                mvec = (lfc_sum - lfc[idx_t]) / max(1, n_targets - 1)
            return compute_mean_shift_baseline(
                art.genes, art.ntc_expr, {g: float(v) for g, v in zip(art.genes, mvec)}
            )

        baseline_fns = {
            "k562_baseline": lambda tgt: k562_bvec,
            "oof_cohort_baseline": oof_bvec,
        }

        mod_str = "CRISPRa activation" if art.modality == "CRISPRa" else "CRISPRi knockdown"
        prompt_targets = ["Non-Targeting"] + list(art.targets)
        for bmode, bfn in baseline_fns.items():
            for tgt in prompt_targets:
                ptext = format_crispri_perturbation_text(
                    target_gene=tgt, kg_sentences=kg_sentences, modality=mod_str
                )
                prompt = build_prompt(ptext, art.genes, art.ntc_expr, bfn(tgt))
                tasks.append(
                    {
                        "run_id": f"{art.cohort_id}__{bmode}__{tgt}",
                        "cohort_id": art.cohort_id,
                        "geo_accession": art.geo_accession,
                        "cell_type": art.cell_type,
                        "condition": art.condition,
                        "modality": art.modality,
                        "decoder": "k562",
                        "baseline_mode": bmode,
                        "target": tgt,
                        "is_ntc": tgt == "Non-Targeting",
                        "temperature": 0.0,
                        "prompt": prompt,
                    }
                )

    pd.DataFrame(all_qc).to_csv(proc_dir / "qc_summary.csv", index=False)
    with open(proc_dir / "cohort_index.json", "w", encoding="utf-8") as f:
        json.dump(cohort_index, f, indent=2)
    tasks_path = proc_dir / "gate1_tasks.jsonl"
    with open(tasks_path, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")

    print(f"[done] Built {len(cohorts)} cohorts, {len(all_qc)} QC rows, and {len(tasks)} Gate 1 tasks -> {tasks_path}")


if __name__ == "__main__":
    main()
