"""Summarize a multi-lineage BrainPerturbBench build (microglia + astrocytes + neurons).

Reads <data-root>/<processed-subdir>/{cohort_index.json, qc_summary.csv, parse_gaps.json, */pseudobulks.npz}
and writes ONLY:
  <out-dir>/multilineage_qc_summary.csv   per-(cohort, target) QC rows annotated with lineage
  <out-dir>/multilineage_cohort_index.json per-cohort + per-lineage + all-lineage counts and parse gaps
Never touches results/gate1_* or figures/fig1_gate1_scoreboard.*.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ACTIVE_THRESHOLDS = (100, 200)
LINEAGES = ("microglia", "astrocytes", "neurons", "neural_progenitors", "organoids", "other")


def lineage_of(cell_type: str) -> str:
    """Map a cohort cell_type string to a lineage bucket (order matters: organoid > glia > neuron > progenitor)."""
    ct = cell_type.lower()
    if "organoid" in ct or "assembloid" in ct:
        return "organoids"
    if "microglia" in ct or "imgl" in ct:
        return "microglia"
    if "astrocyte" in ct:
        return "astrocytes"
    if "neuron" in ct:
        return "neurons"
    if any(k in ct for k in ("progenitor", "npc", "radial_glia", "radial glia")):
        return "neural_progenitors"
    return "other"


def summarize(cohorts: List[dict], qc: pd.DataFrame, genes_by_cohort: Dict[str, set]) -> dict:
    ids = [c["cohort_id"] for c in cohorts]
    tq = qc[qc["cohort_id"].isin(ids) & (qc["target"] != "Non-Targeting") & qc["passed_min_cells"].astype(bool)]
    out = {
        "n_cohorts": len(cohorts),
        "cohort_ids": ids,
        "geo_accessions": sorted({c["geo_accession"] for c in cohorts}),
        "n_cells_used": int(sum(c["n_cells_used"] for c in cohorts)),
        "n_cells_assigned": int(sum(c["n_cells_assigned"] for c in cohorts)),
        "n_ntc": int(sum(c["n_ntc"] for c in cohorts)),
        "n_targets": int(sum(c["n_targets"] for c in cohorts)),  # (cohort, target) pairs passing --min-cells
        "n_unique_target_genes": int(tq["target"].nunique()),
        "n_unique_measured_genes": int(len(set().union(*[genes_by_cohort[i] for i in ids]))) if ids else 0,
    }
    for thr in ACTIVE_THRESHOLDS:
        act = tq[tq["n_sig_fdr05"] >= thr]
        out[f"n_active_fdr05_ge{thr}"] = int(len(act))  # (cohort, target) pairs
        out[f"n_unique_active_genes_fdr05_ge{thr}"] = int(act["target"].nunique())
    return out


def main() -> None:
    default_root = Path(os.environ["SCRATCH"]) / "cellgemma-brain" / "data" if os.environ.get("SCRATCH") else Path("data")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, default=default_root)
    ap.add_argument("--processed-subdir", default="processed_all")
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    proc = args.data_root / args.processed_subdir
    if args.processed_subdir == "processed":
        print("[warn] summarizing the Gate 1 processed/ dir (read-only); outputs are still multilineage_* only")
    cohorts = json.loads((proc / "cohort_index.json").read_text(encoding="utf-8"))
    qc = pd.read_csv(proc / "qc_summary.csv")
    gaps_path = proc / "parse_gaps.json"
    gaps = json.loads(gaps_path.read_text(encoding="utf-8")) if gaps_path.exists() else []

    genes_by_cohort: Dict[str, set] = {}
    for c in cohorts:
        c["lineage"] = lineage_of(c["cell_type"])
        genes_by_cohort[c["cohort_id"]] = {str(g) for g in np.load(Path(c["path"]) / "pseudobulks.npz")["genes"]}

    meta = pd.DataFrame(cohorts)[["cohort_id", "lineage", "geo_accession", "cell_type", "condition", "modality"]]
    qc_out = qc.merge(meta, on="cohort_id", how="left")
    lead = ["lineage", "geo_accession", "cohort_id", "cell_type", "condition", "modality"]
    qc_out = qc_out[lead + [c for c in qc_out.columns if c not in lead]]

    by_lineage = {lin: summarize([c for c in cohorts if c["lineage"] == lin], qc, genes_by_cohort) for lin in LINEAGES}
    expected = {"GSE182308": "astrocytes", "GSE152988": "neurons", "GSE124703": "neurons", "GSE284197": "neural_progenitors",
                "GSE289235": "neurons", "GSE142078": "neurons", "GSE250378": "neural_progenitors", "GSE272093": "neurons",
                "GSE311359": "microglia", "GSE200774": "neurons", "GSE319096": "neurons"}
    for acc, lin in expected.items():
        if not any(c["geo_accession"] == acc for c in cohorts):
            gaps.append({"geo_accession": acc, "lineage": lin, "reason": "0 cohorts built (see parse_gaps / build log)"})

    index = {
        "processed_dir": str(proc),
        "active_definition": "target passing --min-cells with n_sig_fdr05 (Welch t, BH-FDR<0.05 genes vs NTC) >= threshold",
        "cohorts": cohorts,
        "by_lineage": by_lineage,
        "all_lineages": summarize(cohorts, qc, genes_by_cohort),
        "parse_gaps": gaps,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    qc_path = args.out_dir / "multilineage_qc_summary.csv"
    idx_path = args.out_dir / "multilineage_cohort_index.json"
    assert not qc_path.name.startswith("gate1_") and not idx_path.name.startswith("gate1_")
    qc_out.to_csv(qc_path, index=False)
    idx_path.write_text(json.dumps(index, indent=2), encoding="utf-8")

    cols = ["n_cohorts", "n_cells_used", "n_ntc", "n_targets", "n_unique_target_genes",
            "n_active_fdr05_ge100", "n_active_fdr05_ge200", "n_unique_measured_genes"]
    print(pd.DataFrame({**by_lineage, "ALL": index["all_lineages"]}).T[cols].to_string())
    print(pd.DataFrame(cohorts)[["cohort_id", "n_cells_used", "n_ntc", "n_targets", "n_active_fdr05_ge100",
                                 "n_active_fdr05_ge200", "n_genes"]].to_string(index=False))
    for g in gaps:
        print(f"[gap] {g}")
    print(f"[done] wrote {qc_path} and {idx_path}")


if __name__ == "__main__":
    main()
