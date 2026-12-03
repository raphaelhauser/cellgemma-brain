"""Unified GEO Perturb-seq / CROP-seq ingestion and QC aggregation for BrainPerturbBench."""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import io as scipy_io
from scipy import sparse, stats

NTC_TOKENS = ("non-targeting", "non_targeting", "nontargeting", "ntc", "neg_ctrl", "negctrl", "scramble", "safe", "control", "ctrl")
# Retired HGNC symbols used in older sgRNA libraries -> current symbols (as in GRCh38 / kg_sentences.json).
GENE_ALIASES = {"ADRBK1": "GRK2", "SUV420H1": "KMT5B", "HLADRA": "HLA-DRA"}
# Cohorts/files that could not be built (missing guide features, too few NTC cells, ...); filled by parsers.
PARSE_GAPS: List[dict] = []


@dataclass
class CohortArtifact:
    cohort_id: str
    geo_accession: str
    cell_type: str
    condition: str
    modality: str
    genes: List[str]
    ntc_expr: np.ndarray
    n_ntc: int
    mean_delta_global: np.ndarray
    targets: List[str]
    lfc_matrix: np.ndarray
    fdr_matrix: np.ndarray
    qc_rows: List[dict]
    gt_degs: Dict[str, dict]
    source_key: str = ""  # download key (raw/<key>); defaults to geo_accession


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(1, n + 1, dtype=np.float64))
    q_rev = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(q_rev, 0.0, 1.0)
    return out


def extract_tar_once(tar_path: Path, out_dir: Path) -> Path:
    """Extract a GEO *_RAW.tar archive once into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / ".extracted_ok"
    if marker.exists():
        return out_dir
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(out_dir, filter="data")
    marker.write_text(f"extracted from {tar_path.name}\n", encoding="utf-8")
    return out_dir


def normalize_gene_target(raw_name: str, name_to_target: Optional[Dict[str, str]] = None) -> str:
    """Normalize sgRNA/perturbation identifier to clean uppercase HGNC target or 'Non-Targeting'."""
    s = str(raw_name).strip()
    if not s or s.lower() in ("nan", "none", "unassigned", "unknown", "multiplet", "doublet"):
        return "Unassigned"
    if name_to_target and s in name_to_target:
        s = name_to_target[s]
    if s.startswith("ENH:"):  # non-gene (enhancer / gene-body control) guide: never a target, never a control
        return s
    low = s.lower()
    if any(tok in low for tok in NTC_TOKENS):
        return "Non-Targeting"
    # Horlbeck/Weissman CRISPRi-v2 / CRISPRa-v2 guide ids: GENE_+_123456.23-P1P2 (or "|"-joined pairs)
    m = re.match(r"^([A-Za-z0-9.\-]+?)_[+-]_\d", s)
    if m:
        s = m.group(1)
    # Strip trailing guide suffixes like -1, _g2, _sg1, i-3-1, _AB
    m = re.match(r"^([A-Za-z0-9.\-]+?)(?:i)?[-_](?:\d+(?:[-_]\d+)?|g\d+|sg\d+|p\d+|cr\d+)$", s)
    if m:
        s = m.group(1)
    s = s.upper()
    return GENE_ALIASES.get(s, s)


def read_10x_h5(h5_path: Path) -> Tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read 10x CellRanger v2/v3 HDF5 matrix and return (X_csr[cells x feats], barcodes, names, ids, types)."""
    with h5py.File(h5_path, "r") as f:
        if "matrix" in f:
            grp = f["matrix"]
            data = grp["data"][:]
            indices = grp["indices"][:]
            indptr = grp["indptr"][:]
            shape = tuple(int(x) for x in grp["shape"][:])  # (n_feats, n_cells)
            barcodes = np.array([b.decode("utf-8", "ignore") for b in grp["barcodes"][:]])
            feats = grp["features"]
            names = np.array([x.decode("utf-8", "ignore") for x in feats["name"][:]])
            ids = np.array([x.decode("utf-8", "ignore") for x in feats["id"][:]])
            if "feature_type" in feats:
                types = np.array([x.decode("utf-8", "ignore") for x in feats["feature_type"][:]])
            else:
                types = np.array(["Gene Expression"] * len(names))
            csc = sparse.csc_matrix((data, indices, indptr), shape=shape)
            return csc.T.tocsr(), barcodes, names, ids, types
        # Fallback legacy v2 group name (hg19 / GRCh38)
        key = list(f.keys())[0]
        grp = f[key]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = tuple(int(x) for x in grp["shape"][:])
        barcodes = np.array([b.decode("utf-8", "ignore") for b in grp["barcodes"][:]])
        names = np.array([x.decode("utf-8", "ignore") for x in grp["gene_names"][:]])
        ids = np.array([x.decode("utf-8", "ignore") for x in grp["genes"][:]])
        types = np.array(["Gene Expression"] * len(names))
        csc = sparse.csc_matrix((data, indices, indptr), shape=shape)
        return csc.T.tocsr(), barcodes, names, ids, types


def read_10x_mtx_prefix(
    directory: Path, prefix: str
) -> Tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read paired <prefix>barcodes.tsv.gz, features.tsv.gz, matrix.mtx.gz."""
    bc_path = directory / f"{prefix}barcodes.tsv.gz"
    ft_path = directory / f"{prefix}features.tsv.gz"
    mtx_path = directory / f"{prefix}matrix.mtx.gz"

    with gzip.open(bc_path, "rt", encoding="utf-8") as f:
        barcodes = np.array([line.strip().split("\t")[0] for line in f if line.strip()])
    ids, names, types = [], [], []
    with gzip.open(ft_path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            ids.append(parts[0])
            names.append(parts[1] if len(parts) > 1 else parts[0])
            types.append(parts[2] if len(parts) > 2 else "Gene Expression")
    with gzip.open(mtx_path, "rb") as f:
        mat = scipy_io.mmread(f).T.tocsr()
    return mat, barcodes, np.array(names), np.array(ids), np.array(types)


def assign_single_guide_targets(
    guide_csr: sparse.csr_matrix,
    barcodes: Sequence[str],
    guide_names: Sequence[str],
    min_umi: int = 5,
    min_frac: float = 0.70,
    name_to_target: Optional[Dict[str, str]] = None,
    min_ratio: Optional[float] = None,
    collapse: bool = True,
) -> Dict[str, str]:
    """Assign each barcode to a confident single-target knockdown or 'Non-Targeting'.

    Default rule: total guide UMI >= min_umi and top target holds >= min_frac of target UMIs.
    If ``min_ratio`` is set (datasets with diffuse ambient guide background, e.g. GSE182308): top target
    UMI >= min_umi and top >= min_ratio x second-best target (min_frac is ignored).
    ``collapse=False`` compares individual guide columns (then maps the winner to its target), so a target with
    many guides (e.g. 4 NTC guides) cannot win on summed ambient background alone.
    """
    g = guide_csr.tocsr()
    row_sums = np.asarray(g.sum(axis=1)).ravel()
    assigned: Dict[str, str] = {}
    targets_per_col = [normalize_gene_target(gn, name_to_target=name_to_target) for gn in guide_names]
    uniq_targets = sorted(set(targets_per_col))
    if not uniq_targets:
        return assigned
    t_to_col = {t: i for i, t in enumerate(uniq_targets)}

    if not collapse:
        uniq_targets = list(targets_per_col)
        t_to_col = None
    # Collapse guides targeting the same gene before dominance ratio check
    col_map = (np.arange(len(guide_names), dtype=np.int32) if not collapse
               else np.array([t_to_col[t] for t in targets_per_col], dtype=np.int32))
    collapse = sparse.csr_matrix(
        (np.ones(len(guide_names), dtype=np.float32), (np.arange(len(guide_names)), col_map)),
        shape=(len(guide_names), len(uniq_targets)),
    )
    target_mat = (g @ collapse).tocsr()
    t_sums = np.asarray(target_mat.sum(axis=1)).ravel()
    max_vals = target_mat.max(axis=1).toarray().ravel()
    arg_max = np.asarray(target_mat.argmax(axis=1)).ravel()

    if min_ratio is not None:
        dense = target_mat.toarray()
        if dense.shape[1] > 1:
            second = np.partition(dense, -2, axis=1)[:, -2]
        else:
            second = np.zeros(dense.shape[0], dtype=dense.dtype)
        ok = (max_vals >= min_umi) & (max_vals >= min_ratio * np.maximum(second, 1.0))
        return {str(bc): uniq_targets[int(arg_max[i])] for i, bc in enumerate(barcodes) if ok[i]}

    for i, bc in enumerate(barcodes):
        tot = float(row_sums[i])
        ts = float(t_sums[i])
        if tot >= min_umi and ts > 0 and (float(max_vals[i]) / ts) >= min_frac:
            assigned[str(bc)] = uniq_targets[int(arg_max[i])]
    return assigned


def _log_assignment(tag: str, targets: Sequence[str]) -> None:
    arr = np.asarray(targets, dtype=object)
    n_assigned = int(np.sum(arr != "Unassigned"))
    n_ntc = int(np.sum(arr == "Non-Targeting"))
    n_tgt = len(set(arr.tolist()) - {"Unassigned", "Non-Targeting"})
    print(f"[parser] {tag}: {n_assigned}/{len(arr)} cells single-target assigned, NTC={n_ntc}, targets={n_tgt}")


def _log1p_cp10k_csr(x_csr: sparse.csr_matrix) -> sparse.csr_matrix:
    """Library-size normalize sparse matrix to 10,000 counts per cell + ln(1+x)."""
    x = x_csr.astype(np.float32, copy=True).tocsr()
    row_sums = np.asarray(x.sum(axis=1)).ravel().astype(np.float32)
    max_val = float(x.data.max()) if x.nnz > 0 else 0.0
    # Detect already log-normalized input (non-integer and low max)
    is_already_log = (max_val <= 25.0) and (x.nnz > 0) and (not np.allclose(x.data[: min(1000, x.nnz)], np.round(x.data[: min(1000, x.nnz)])))
    if is_already_log:
        return x
    inv = np.where(row_sums > 0, 1e4 / np.maximum(row_sums, 1.0), 0.0).astype(np.float32)
    row_idx = np.repeat(np.arange(x.shape[0], dtype=np.int32), np.diff(x.indptr))
    x.data *= inv[row_idx]
    np.log1p(x.data, out=x.data)
    return x


def _dedup_genes(x_csr: sparse.csr_matrix, gene_names: Sequence[str]) -> Tuple[sparse.csr_matrix, List[str]]:
    """Keep unique uppercase non-empty HGNC symbols (first occurrence with highest signal or first order)."""
    seen: Dict[str, int] = {}
    keep_idx: List[int] = []
    out_genes: List[str] = []
    for i, g in enumerate(gene_names):
        sym = str(g).strip().upper()
        if not sym or sym.startswith("ENSG00") or sym == "NAN":
            continue
        if sym not in seen:
            seen[sym] = len(out_genes)
            keep_idx.append(i)
            out_genes.append(sym)
    return x_csr[:, keep_idx].tocsr(), out_genes


def aggregate_perturbation_cohort(
    cohort_id: str,
    geo_accession: str,
    cell_type: str,
    condition: str,
    modality: str,
    gex_csr: sparse.csr_matrix,
    gene_names: Sequence[str],
    cell_targets: Sequence[str],
    min_cells: int = 30,
    already_normalized: bool = False,
) -> CohortArtifact:
    """Compute pseudobulks, log2FC vs NTC, BH-FDR, and target knockdown QC for one cohort."""
    x_dedup, genes = _dedup_genes(gex_csr, gene_names)
    x_norm = x_dedup.astype(np.float32).tocsr() if already_normalized else _log1p_cp10k_csr(x_dedup)
    targets_arr = np.array(cell_targets, dtype=object)

    ntc_mask = targets_arr == "Non-Targeting"
    n_ntc = int(np.sum(ntc_mask))
    if n_ntc < min_cells:
        raise RuntimeError(f"[{cohort_id}] Insufficient NTC cells: {n_ntc} < {min_cells}")

    x_ntc = x_norm[ntc_mask]
    ntc_mean = np.asarray(x_ntc.mean(axis=0), dtype=np.float64).ravel()
    ntc_sq = np.asarray(x_ntc.power(2).mean(axis=0), dtype=np.float64).ravel()
    ntc_var = np.maximum(0.0, ntc_sq - ntc_mean ** 2) * (n_ntc / max(1, n_ntc - 1))

    gene_to_idx = {g: i for i, g in enumerate(genes)}
    uniq_targets = sorted(t for t in set(targets_arr) if t not in ("Unassigned", "Non-Targeting"))

    qc_rows: List[dict] = []
    kept_targets: List[str] = []
    lfc_rows: List[np.ndarray] = []
    fdr_rows: List[np.ndarray] = []
    gt_degs: Dict[str, dict] = {}
    ln2 = np.log(2.0)

    # Record NTC row first in QC table
    qc_rows.append(
        {
            "cohort_id": cohort_id,
            "target": "Non-Targeting",
            "n_cells": n_ntc,
            "passed_min_cells": True,
            "target_in_panel": False,
            "target_ntc_expr": np.nan,
            "target_pert_expr": np.nan,
            "target_log2fc": 0.0,
            "n_sig_fdr05": 0,
        }
    )

    for tgt in uniq_targets:
        m = targets_arr == tgt
        n_c = int(np.sum(m))
        passed = n_c >= min_cells
        if not passed:
            qc_rows.append(
                {
                    "cohort_id": cohort_id,
                    "target": tgt,
                    "n_cells": n_c,
                    "passed_min_cells": False,
                    "target_in_panel": tgt in gene_to_idx,
                    "target_ntc_expr": float(ntc_mean[gene_to_idx[tgt]]) if tgt in gene_to_idx else np.nan,
                    "target_pert_expr": np.nan,
                    "target_log2fc": np.nan,
                    "n_sig_fdr05": 0,
                }
            )
            continue

        xp = x_norm[m]
        p_mean = np.asarray(xp.mean(axis=0), dtype=np.float64).ravel()
        p_sq = np.asarray(xp.power(2).mean(axis=0), dtype=np.float64).ravel()
        p_var = np.maximum(0.0, p_sq - p_mean ** 2) * (n_c / max(1, n_c - 1))

        lfc = (p_mean - ntc_mean) / ln2
        se = np.sqrt(p_var / n_c + ntc_var / n_ntc)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stat = np.where(se > 1e-12, (p_mean - ntc_mean) / se, 0.0)
            num = (p_var / n_c + ntc_var / n_ntc) ** 2
            den = ((p_var / n_c) ** 2) / max(1, n_c - 1) + ((ntc_var / n_ntc) ** 2) / max(1, n_ntc - 1)
            df = np.where(den > 1e-12, num / den, float(n_c + n_ntc - 2))
        pvals = 2.0 * stats.t.sf(np.abs(t_stat), np.maximum(df, 1.0))
        pvals = np.where(np.isnan(pvals), 1.0, pvals)
        fdrs = _bh_fdr(pvals)

        t_idx = gene_to_idx.get(tgt)
        t_ntc = float(ntc_mean[t_idx]) if t_idx is not None else np.nan
        t_pert = float(p_mean[t_idx]) if t_idx is not None else np.nan
        t_lfc = float(lfc[t_idx]) if t_idx is not None else np.nan
        n_sig = int(np.sum(fdrs < 0.05))

        # Top 150 up and top 150 down DEGs by rank score (excluding target gene artifact optional? Keep full & record target_log2fc)
        order_up = np.argsort(lfc)[::-1]
        order_dn = np.argsort(lfc)
        up_150 = [genes[i] for i in order_up[:150] if lfc[i] > 0]
        dn_150 = [genes[i] for i in order_dn[:150] if lfc[i] < 0]

        qc_rows.append(
            {
                "cohort_id": cohort_id,
                "target": tgt,
                "n_cells": n_c,
                "passed_min_cells": True,
                "target_in_panel": t_idx is not None,
                "target_ntc_expr": round(t_ntc, 4) if not np.isnan(t_ntc) else np.nan,
                "target_pert_expr": round(t_pert, 4) if not np.isnan(t_pert) else np.nan,
                "target_log2fc": round(t_lfc, 4) if not np.isnan(t_lfc) else np.nan,
                "n_sig_fdr05": n_sig,
            }
        )
        kept_targets.append(tgt)
        lfc_rows.append(lfc.astype(np.float32))
        fdr_rows.append(fdrs.astype(np.float32))
        gt_degs[tgt] = {
            "up_genes": up_150,
            "down_genes": dn_150,
            "target_log2fc": float(t_lfc) if not np.isnan(t_lfc) else None,
            "n_cells": n_c,
            "n_sig_fdr05": n_sig,
        }

    lfc_mat = np.vstack(lfc_rows) if lfc_rows else np.zeros((0, len(genes)), dtype=np.float32)
    fdr_mat = np.vstack(fdr_rows) if fdr_rows else np.zeros((0, len(genes)), dtype=np.float32)
    mean_delta = np.mean(lfc_mat, axis=0).astype(np.float32) if len(lfc_rows) > 0 else np.zeros(len(genes), dtype=np.float32)

    return CohortArtifact(
        cohort_id=cohort_id,
        geo_accession=geo_accession,
        cell_type=cell_type,
        condition=condition,
        modality=modality,
        genes=genes,
        ntc_expr=ntc_mean.astype(np.float32),
        n_ntc=n_ntc,
        mean_delta_global=mean_delta,
        targets=kept_targets,
        lfc_matrix=lfc_mat,
        fdr_matrix=fdr_mat,
        qc_rows=qc_rows,
        gt_degs=gt_degs,
    )


def _read_rna_from_h5ad_or_h5mu(path: Path) -> ad.AnnData:
    if path.suffix == ".h5ad":
        return ad.read_h5ad(path)
    try:
        import mudata as md  # type: ignore

        mdata = md.read_h5mu(path)
        for key in ("rna", "GEX", "RNA", "gex"):
            if key in mdata.mod:
                rna = mdata.mod[key]
                # Merge outer obs columns that aren't already in rna.obs
                for c in mdata.obs.columns:
                    if c not in rna.obs.columns:
                        rna.obs[c] = mdata.obs.loc[rna.obs_names, c]
                return rna
        first_k = list(mdata.mod.keys())[0]
        return mdata.mod[first_k]
    except ImportError:
        with h5py.File(path, "r") as f:
            rna_grp = f["mod"]["rna"]
            x_mat = ad.io.read_elem(rna_grp["X"])
            obs_df = ad.io.read_elem(rna_grp["obs"])
            var_df = ad.io.read_elem(rna_grp["var"])
            outer_obs = ad.io.read_elem(f["obs"])
            for c in outer_obs.columns:
                if c not in obs_df.columns:
                    obs_df[c] = outer_obs.loc[obs_df.index, c]
            return ad.AnnData(X=x_mat, obs=obs_df, var=var_df)


def _detect_perturbation_obs(obs: pd.DataFrame) -> np.ndarray:
    priority = [
        "perturbed_gene",
        "target_gene_name",
        "target_gene",
        "perturbation",
        "perturbation_name",
        "gene_target",
        "gene",
        "target",
        "sgrna_target",
        "feature_call",
        "guide_target",
    ]
    chosen = None
    for col in priority:
        if col in obs.columns:
            chosen = col
            break
    if chosen is None:
        for col in obs.columns:
            vals = obs[col].astype(str).unique()
            if 5 <= len(vals) <= 300 and any(any(t in v.lower() for t in NTC_TOKENS) for v in vals):
                chosen = col
                break
    if chosen is None:
        raise KeyError(f"Could not auto-detect perturbation column in obs: {list(obs.columns)}")
    print(f"[parser] Using obs column '{chosen}' for perturbation assignments (n_unique={obs[chosen].nunique()})")
    return np.array([normalize_gene_target(v) for v in obs[chosen].astype(str)], dtype=object)


def _counts_matrix(adata: ad.AnnData) -> Tuple[sparse.csr_matrix, List[str], str]:
    """Return (raw UMI counts csr, var_names, source). GSE335887 stores log1p in X and counts in layers."""
    for layer in ("raw_counts", "counts"):
        if layer in adata.layers:
            x_mat, var_names, src = adata.layers[layer], list(adata.var_names), f"layers['{layer}']"
            break
    else:
        if adata.raw is not None and adata.raw.shape[0] == adata.shape[0]:
            x_mat, var_names, src = adata.raw.X, list(adata.raw.var_names), "raw.X"
        else:
            x_mat, var_names, src = adata.X, list(adata.var_names), "X"
    x_mat = x_mat.tocsr() if sparse.issparse(x_mat) else sparse.csr_matrix(x_mat)
    return x_mat, var_names, src


def parse_gse335887(raw_dir: Path, min_cells: int = 30) -> List[CohortArtifact]:
    """Parse McQuade & Kampmann (Neuron 2026) GSE335887 iTF and iMG processed objects.

    The iTF merged_crop h5ad contains batches 'crop_6tf' and 'cite_6tf'; the latter is exactly the
    iTF cite_crop h5mu (all 9,040 barcodes overlap). The merged file is restricted to 'crop_6tf' so
    the iTF CROP and iTF CITE cohorts are disjoint.
    """
    candidates = [
        ("GSE335887_iTF_crop", "human_iTF_microglia", "baseline", raw_dir / "GSE335887_iTF_processed_merged_crop.h5ad", "crop_6tf"),
        ("GSE335887_iMG_cite_crop", "human_iMG_microglia", "baseline", raw_dir / "GSE335887_iMG_processed_cite_crop.h5mu", None),
        ("GSE335887_iTF_cite_crop", "human_iTF_microglia", "cite_crop", raw_dir / "GSE335887_iTF_processed_cite_crop.h5mu", None),
    ]
    out: List[CohortArtifact] = []
    for cid, ctype, cond, fpath, batch in candidates:
        if not fpath.exists():
            continue
        adata = _read_rna_from_h5ad_or_h5mu(fpath)
        if batch is not None:
            if "batch" not in adata.obs.columns:
                raise KeyError(f"[{cid}] expected obs['batch'] to select '{batch}' in {fpath.name}")
            adata = adata[adata.obs["batch"].astype(str).to_numpy() == batch]
        x_mat, var_names, src = _counts_matrix(adata)
        print(f"[parser] {cid}: {adata.n_obs} cells x {len(var_names)} genes from {src}")
        cell_targets = _detect_perturbation_obs(adata.obs)
        _log_assignment(cid, cell_targets)
        out.append(
            aggregate_perturbation_cohort(
                cohort_id=cid,
                geo_accession="GSE335887",
                cell_type=ctype,
                condition=cond,
                modality="CRISPRi",
                gex_csr=x_mat,
                gene_names=var_names,
                cell_targets=cell_targets,
                min_cells=min_cells,
            )
        )
    return out


GSE178317_ASSIGNMENT_FILE = "GSE178317_sgRNA_assignments.csv"


def _load_gse178317_assignments(path: Path) -> Dict[Tuple[str, str], str]:
    """Load an external per-cell sgRNA table: columns lane (Lane1..Lane4), barcode, and sgRNA or target."""
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    if "lane" not in cols or "barcode" not in cols:
        raise KeyError(f"{path.name} needs 'lane' and 'barcode' columns, got {list(df.columns)}")
    label_col = next((cols[c] for c in ("target", "target_gene", "sgrna", "guide") if c in cols), None)
    if label_col is None:
        raise KeyError(f"{path.name} needs a 'target'/'sgRNA'/'guide' column, got {list(df.columns)}")
    out: Dict[Tuple[str, str], str] = {}
    for lane, bc, lab in zip(df[cols["lane"]].astype(str), df[cols["barcode"]].astype(str), df[label_col].astype(str)):
        out[(lane, bc)] = normalize_gene_target(lab)
    return out


def parse_gse178317(raw_dir: Path, min_cells: int = 30) -> List[CohortArtifact]:
    """Parse Drager, Kampmann & Gan (Nat. Neurosci. 2022) GSE178317 4-lane iTF-Microglia CROP-seq.

    The deposited *_sgRNAenrichment_* h5 files were run through `cellranger count` against
    GRCh38-3.0.0 only: they hold the same 33,538 Gene Expression features as the GEX lanes and no
    CRISPR Guide Capture features, so guide identity cannot be recovered from GEO processed data
    (the authors called sgRNAs from FASTQs with the Hill et al. 2018 workflow + demuxEM).
    Guide assignments are therefore taken from an optional external table
    `<raw_dir>/GSE178317_sgRNA_assignments.csv` (lane, barcode, target|sgRNA). Without it, or if
    the enrichment h5 files gain guide features, the cohort is skipped with a warning.
    """
    tar_path = raw_dir / "GSE178317_RAW.tar"
    ext = extract_tar_once(tar_path, raw_dir / "extracted")
    ext_assign_path = raw_dir / GSE178317_ASSIGNMENT_FILE
    ext_assign = _load_gse178317_assignments(ext_assign_path) if ext_assign_path.exists() else None
    all_x, all_targets = [], []
    genes_ref: Optional[np.ndarray] = None

    for lane in ("Lane1", "Lane2", "Lane3", "Lane4"):
        gex_matches = sorted(ext.glob(f"*_10X_{lane}_filtered_feature_bc_matrix.h5"))
        sg_matches = sorted(ext.glob(f"*_sgRNAenrichment_{lane}_filtered_feature_bc_matrix.h5"))
        if not gex_matches or not sg_matches:
            raise FileNotFoundError(f"Missing Lane files for {lane} in {ext}")
        gx, gbc, gnames, _, _ = read_10x_h5(gex_matches[0])
        if genes_ref is None:
            genes_ref = gnames
        if ext_assign is not None:
            targets = [ext_assign.get((lane, str(b)), "Unassigned") for b in gbc]
        else:
            sx, sbc, snames, _, stypes = read_10x_h5(sg_matches[0])
            guide_mask = stypes != "Gene Expression"
            if int(np.sum(guide_mask)) == 0:
                print(
                    f"[warn] GSE178317 skipped: {sg_matches[0].name} has 0 CRISPR guide features "
                    f"({len(snames)} GRCh38 gene features only), so sgRNA identity is not in the GEO "
                    f"processed files. Provide {ext_assign_path} (lane,barcode,target) to enable this cohort."
                )
                return []
            bc_assign = assign_single_guide_targets(sx[:, guide_mask], sbc, snames[guide_mask], min_umi=5, min_frac=0.70)
            targets = [bc_assign.get(str(b), "Unassigned") for b in gbc]
        _log_assignment(f"GSE178317 {lane}", targets)
        keep = np.array([t != "Unassigned" for t in targets])
        all_x.append(gx[keep])
        all_targets.extend([t for t, k in zip(targets, keep) if k])

    x_pool = sparse.vstack(all_x, format="csr")
    assert genes_ref is not None
    return [
        aggregate_perturbation_cohort(
            cohort_id="GSE178317_iTF_Microglia",
            geo_accession="GSE178317",
            cell_type="human_iTF_microglia",
            condition="baseline",
            modality="CRISPRi",
            gex_csr=x_pool,
            gene_names=list(genes_ref),
            cell_targets=all_targets,
            min_cells=min_cells,
        )
    ]


def parse_gse289721(raw_dir: Path, min_cells: int = 30) -> List[CohortArtifact]:
    """Parse Cardona et al. (2025) GSE289721 IMR90 iMGLs (vehicle vs polyIC)."""
    ref_gz = raw_dir / "GSE289721_feature_ref4.csv.gz"
    name_to_target: Dict[str, str] = {}
    with gzip.open(ref_gz, "rt", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            tgt = row.get("target_gene_name", "").strip()
            if tgt:
                name_to_target[row["id"].strip()] = tgt
                name_to_target[row["name"].strip()] = tgt

    ext = extract_tar_once(raw_dir / "GSE289721_RAW.tar", raw_dir / "extracted")
    cond_samples = {
        "vehicle": ["GSM8797509_SS001_", "GSM8797513_AS001_"],
        "polyIC": ["GSM8797511_SS002_", "GSM8797515_AS002_"],
    }
    artifacts: List[CohortArtifact] = []
    for cond, prefixes in cond_samples.items():
        xs, ts = [], []
        genes_ref: Optional[List[str]] = None
        for pfx in prefixes:
            mat, bc, fnames, _, ftypes = read_10x_mtx_prefix(ext, pfx)
            gex_mask = ftypes == "Gene Expression"
            guide_mask = ftypes == "CRISPR Guide Capture"
            if int(np.sum(guide_mask)) == 0:
                raise RuntimeError(f"[GSE289721 {pfx}] no 'CRISPR Guide Capture' features in {pfx}features.tsv.gz")
            unmapped = sorted({n for n in fnames[guide_mask] if n not in name_to_target})
            if unmapped:
                raise KeyError(f"[GSE289721 {pfx}] guide features missing from feature_ref4.csv: {unmapped[:10]}")
            gx = mat[:, gex_mask]
            gnames = fnames[gex_mask]
            if genes_ref is None:
                genes_ref = list(gnames)
            sx = mat[:, guide_mask]
            snames = fnames[guide_mask]
            bc_assign = assign_single_guide_targets(sx, bc, snames, min_umi=5, min_frac=0.70, name_to_target=name_to_target)
            targets = [bc_assign.get(str(b), "Unassigned") for b in bc]
            _log_assignment(f"GSE289721 {cond} {pfx.rstrip('_')}", targets)
            keep = np.array([t != "Unassigned" for t in targets])
            xs.append(gx[keep])
            ts.extend([t for t, k in zip(targets, keep) if k])
        assert genes_ref is not None
        artifacts.append(
            aggregate_perturbation_cohort(
                cohort_id=f"GSE289721_iMGL_{cond}",
                geo_accession="GSE289721",
                cell_type="human_iMGL_microglia",
                condition=cond,
                modality="CRISPRi",
                gex_csr=sparse.vstack(xs, format="csr"),
                gene_names=genes_ref,
                cell_targets=ts,
                min_cells=min_cells,
            )
        )
    return artifacts


def _strip_gem_suffix(bc: str) -> str:
    """Drop the 10x GEM-well suffix ('-1') so h5 barcodes match suffix-less sgRNA count tables."""
    return re.sub(r"-\d+$", "", str(bc))


def _log_threshold_yields(tag: str, guide_csr: sparse.csr_matrix, min_frac: float = 0.70) -> None:
    """Audit: confident single-guide yield among real (GEX-called) cells at several UMI floors."""
    g = guide_csr.tocsr()
    tot = np.asarray(g.sum(axis=1)).ravel()
    mx = g.max(axis=1).toarray().ravel() if g.shape[1] else np.zeros(g.shape[0])
    dom = mx / np.maximum(tot, 1.0)
    ys = {u: int(np.sum((tot >= u) & (dom >= min_frac))) for u in (1, 2, 3, 5, 10)}
    med = float(np.median(tot)) if len(tot) else 0.0
    print(f"[audit] {tag}: {g.shape[0]} GEX cells, median guide UMI={med:.0f}, confident(dom>={min_frac}) by min_umi {ys}")


# GSE182308 real cells: median guide UMI 63-124 but a diffuse ambient background (~1/33 per target) caps
# dominance (median 0.42), so the dom>=0.70 rule keeps ~1% of cells. Use a top1 >= 3 x top2 (and >= 5 UMI) call:
# ~54% of cells per well, ~500 NTC / ~450 per target (GEMwell1, checked offline).
GSE182308_MIN_UMI = 5
GSE182308_MIN_RATIO = 3.0


def parse_gse182308(raw_dir: Path, min_cells: int = 30, min_umi: int = GSE182308_MIN_UMI,
                    min_ratio: float = GSE182308_MIN_RATIO) -> List[CohortArtifact]:
    """Parse Leng & Kampmann (Nat. Neurosci. 2022) GSE182308 human iAstrocyte CROP-seq (Veh vs IL-1a+TNF+C1q).

    GEO layout (filelist.txt): per GEM well a CellRanger `*_filtered_feature_bc_matrix.h5` (Gene Expression
    only) plus `*_sgRNAcounts.csv.gz`, a dense targets x barcodes UMI table (rows = `sgRNA_target`, already
    collapsed to 32 target genes incl. NTC_1/NTC_2 and an `unknown` row; ~208k columns = all droplets,
    barcodes WITHOUT the '-1' suffix). Barcodes are matched suffix-less to the filtered GEX cells.
    """
    ext = extract_tar_once(raw_dir / "GSE182308_RAW.tar", raw_dir / "extracted")
    cond_pairs = {
        "Veh": ["GSM5526487_10xRNA_Veh_GEMwell1", "GSM5526488_10xRNA_Veh_GEMwell2"],
        "ITC": ["GSM5526489_10xRNA_ITC_GEMwell3", "GSM5526490_10xRNA_ITC_GEMwell4"],
    }
    artifacts: List[CohortArtifact] = []
    for cond, stems in cond_pairs.items():
        cid = f"GSE182308_iAstrocytes_{cond}"
        try:
            xs, ts = [], []
            genes_ref: Optional[List[str]] = None
            for stem in stems:
                gx, gbc, gnames, _, gtypes = read_10x_h5(ext / f"{stem}_filtered_feature_bc_matrix.h5")
                gex_mask = gtypes == "Gene Expression"
                gx, gnames = gx[:, gex_mask], gnames[gex_mask]
                if genes_ref is None:
                    genes_ref = list(gnames)
                elif list(gnames) != genes_ref:
                    raise ValueError(f"[{cid}] gene order differs between GEM wells ({stem})")
                sg_df = pd.read_csv(ext / f"{stem}_sgRNAcounts.csv.gz", index_col=0)
                gbc_key = [_strip_gem_suffix(b) for b in gbc]
                key_set = set(gbc_key)
                idx_overlap = len(key_set & {_strip_gem_suffix(b) for b in sg_df.index.astype(str)})
                col_overlap = len(key_set & {_strip_gem_suffix(b) for b in sg_df.columns.astype(str)})
                if col_overlap > idx_overlap:
                    sg_df = sg_df.T  # -> barcodes x targets
                sg_df.index = [_strip_gem_suffix(b) for b in sg_df.index.astype(str)]
                sg_df = sg_df[~sg_df.index.duplicated(keep="first")]
                print(f"[parser] {cid} {stem}: {len(gbc)} GEX cells, {max(idx_overlap, col_overlap)} matched in sgRNA table "
                      f"({sg_df.shape[1]} guide/target columns: {list(sg_df.columns)[:40]})")
                # Restrict to the real (GEX-filtered) cells, in GEX order; missing barcodes -> zero guide counts.
                sg_cells = sg_df.reindex(gbc_key).fillna(0.0)
                sx = sparse.csr_matrix(sg_cells.to_numpy(dtype=np.float32))
                _log_threshold_yields(f"{cid} {stem}", sx)
                bc_assign = assign_single_guide_targets(
                    sx, gbc_key, sg_df.columns.astype(str).tolist(), min_umi=min_umi, min_ratio=min_ratio
                )
                targets = [bc_assign.get(k, "Unassigned") for k in gbc_key]
                _log_assignment(f"{cid} {stem}", targets)
                keep = np.array([t != "Unassigned" for t in targets])
                xs.append(gx[keep])
                ts.extend([t for t, k in zip(targets, keep) if k])
            assert genes_ref is not None
            artifacts.append(
                aggregate_perturbation_cohort(
                    cohort_id=cid,
                    geo_accession="GSE182308",
                    cell_type="human_iAstrocyte",
                    condition=cond,
                    modality="CRISPRi",
                    gex_csr=sparse.vstack(xs, format="csr"),
                    gene_names=genes_ref,
                    cell_targets=ts,
                    min_cells=min_cells,
                )
            )
        except Exception as exc:  # keep other cohorts alive; the gap is reported by the builder
            print(f"[warn] {cid} skipped: {type(exc).__name__}: {exc}")
            PARSE_GAPS.append({"cohort_id": cid, "geo_accession": "GSE182308", "reason": f"{type(exc).__name__}: {exc}"})
    return artifacts


def parse_gse152988(raw_dir: Path, min_cells: int = 30) -> List[CohortArtifact]:
    """Parse Tian & Kampmann (Nat. Neurosci. 2021) GSE152988 human iPSC-neuron CROP-seq (CRISPRi 4 libs, CRISPRa 2 libs).

    Each library is one CellRanger `*_filtered_feature_bc_matrix_lib*.h5`. Guide identity must come from
    non-'Gene Expression' features (e.g. 'CRISPR Guide Capture') in the same h5; files without them are
    skipped and reported as a gap.
    """
    ext = extract_tar_once(raw_dir / "GSE152988_RAW.tar", raw_dir / "extracted")
    modes = {
        "CRISPRi": sorted(ext.glob("*_CRISPRi_filtered_feature_bc_matrix_lib*.h5")),
        "CRISPRa": sorted(ext.glob("*_CRISPRa_filtered_feature_bc_matrix_lib*.h5")),
    }
    artifacts: List[CohortArtifact] = []
    for mod, files in modes.items():
        cid = f"GSE152988_iNeurons_{mod}"
        if not files:
            PARSE_GAPS.append({"cohort_id": cid, "geo_accession": "GSE152988", "reason": "no matching h5 files in RAW.tar"})
            continue
        try:
            xs, ts = [], []
            genes_ref: Optional[List[str]] = None
            for h5f in files:
                mat, bc, fnames, _, ftypes = read_10x_h5(h5f)
                uniq_types = {str(t): int(np.sum(ftypes == t)) for t in np.unique(ftypes)}
                gex_mask = ftypes == "Gene Expression"
                guide_mask = ~gex_mask
                print(f"[parser] {cid} {h5f.name}: {mat.shape[0]} cells, feature types {uniq_types}, "
                      f"example guide features {list(fnames[guide_mask][:5])}")
                if int(np.sum(guide_mask)) == 0:
                    print(f"[warn] {h5f.name} has 0 non-GEX CRISPR guide features; skipping file")
                    PARSE_GAPS.append({"cohort_id": cid, "geo_accession": "GSE152988", "file": h5f.name,
                                       "reason": "no CRISPR guide features in h5 (gene expression only)"})
                    continue
                gx = mat[:, gex_mask]
                gnames = list(fnames[gex_mask])
                if genes_ref is None:
                    genes_ref = gnames
                elif gnames != genes_ref:
                    raise ValueError(f"[{cid}] gene order differs between libraries ({h5f.name})")
                _log_threshold_yields(f"{cid} {h5f.name}", mat[:, guide_mask])
                bc_assign = assign_single_guide_targets(mat[:, guide_mask], bc, fnames[guide_mask], min_umi=5, min_frac=0.70)
                targets = [bc_assign.get(str(b), "Unassigned") for b in bc]
                _log_assignment(f"{cid} {h5f.name}", targets)
                keep = np.array([t != "Unassigned" for t in targets])
                xs.append(gx[keep])
                ts.extend([t for t, k in zip(targets, keep) if k])
            if xs and genes_ref is not None:
                artifacts.append(
                    aggregate_perturbation_cohort(
                        cohort_id=cid,
                        geo_accession="GSE152988",
                        cell_type="human_iNeuron",
                        condition="baseline",
                        modality=mod,
                        gex_csr=sparse.vstack(xs, format="csr"),
                        gene_names=genes_ref,
                        cell_targets=ts,
                        min_cells=min_cells,
                    )
                )
        except Exception as exc:
            print(f"[warn] {cid} skipped: {type(exc).__name__}: {exc}")
            PARSE_GAPS.append({"cohort_id": cid, "geo_accession": "GSE152988", "reason": f"{type(exc).__name__}: {exc}"})
    return artifacts


# ---------------------------------------------------------------------------------------------------------
# scPerturb (Peidli et al., Nat. Methods 2024; Zenodo record 13350497 = v1.4) harmonized .h5ad files.
# Conventions: obs['perturbation'] (gene symbol, 'control' for NTC, multi-target joined by '_' with
# obs['nperts'] > 1), obs['perturbation_type'], obs['celltype'] / obs['cell_line'] / obs['organism'],
# optional condition-like columns; X holds raw UMI counts (verified per file, never assumed).
# ---------------------------------------------------------------------------------------------------------

SCPERTURB_CONTROL_LABELS = {"control", "ctrl", "non-targeting", "non_targeting", "nontargeting", "ntc",
                            "safe-targeting", "safe_targeting", "negative_control", "neg_ctrl", "scramble"}
SCPERTURB_MODALITY = {"crispri": "CRISPRi", "crispra": "CRISPRa", "crispr": "CRISPR-KO", "crispr-cas9": "CRISPR-KO",
                      "crispr-ko": "CRISPR-KO", "knockout": "CRISPR-KO", "drug": "drug", "chemical": "drug"}
# obs columns whose distinct values define separate biological contexts -> separate NTC-matched cohorts
SCPERTURB_SPLIT_COLS = ("perturbation_type", "celltype", "cell_type", "cell_line", "condition", "tissue_type",
                        "time", "timepoint", "treatment")
SYMBOL_VAR_COLS = ("gene_symbol", "gene_symbols", "gene_name", "gene_names", "feature_name", "symbol")


@dataclass
class ScPerturbSpec:
    """Registry entry: how to turn one scPerturb file into cohorts."""

    key: str                    # EXTRA_FILES key / raw sub-directory, e.g. scPerturb_TianKampmann2021_CRISPRi
    filename: str
    geo_accession: str
    cell_type: str              # must contain a lineage keyword (neuron / astrocyte / microglia / organoid ...)
    cohort_prefix: str
    modality: Optional[str] = None   # override when obs['perturbation_type'] is missing / generic
    split_cols: Optional[Tuple[str, ...]] = None  # None -> auto (SCPERTURB_SPLIT_COLS that vary)
    label_col: str = "perturbation"
    min_counts: int = 0         # cell QC on total UMI of the chosen count matrix
    min_genes: int = 0          # cell QC on detected genes
    guide_umi_col: Optional[str] = None  # per-cell guide UMI column ('3' or '3-1' style); total must be >= guide_umi_min
    guide_umi_min: int = 0
    nperts_col: Optional[str] = "nperts"
    label_map: Optional[Dict[str, str]] = None  # raw label -> HGNC / 'control' before scperturb_label
    obs_filter: Optional[Dict[str, Tuple[str, ...]]] = None  # keep cells whose obs[col] is in the allowed values
    label_regex: Optional[str] = None  # applied to raw labels; group(1) = gene (e.g. r"^(.+?)_i\d+$" for 'PTEN_i2')
    cell_type_by: Optional[Tuple[str, Dict[str, str]]] = None  # (obs col, value -> cell_type) per split group


def scperturb_label(raw: str, nperts: Optional[float] = None) -> str:
    """Map one scPerturb perturbation label to an HGNC target, 'Non-Targeting' or 'Unassigned'.

    Labels are already gene symbols, so (unlike normalize_gene_target) no guide-suffix stripping is done:
    'NKX2-1' stays 'NKX2-1'. Multi-target cells (nperts > 1 or '_'/'+'/','-joined) become 'Unassigned'.
    """
    s = str(raw).strip()
    low = s.lower()
    if not s or low in ("nan", "none", "na", "unassigned", "unknown", "multiplet", "doublet", ""):
        return "Unassigned"
    if low in SCPERTURB_CONTROL_LABELS or low.startswith(("non-targeting", "nontargeting", "control_", "ntc_", "safe-targeting")):
        return "Non-Targeting"
    if nperts is not None and not np.isnan(nperts) and nperts > 1:
        return "Unassigned"
    if any(sep in s for sep in ("_", "+", ",", "|", ";")):
        return "Unassigned"
    up = s.upper()
    return GENE_ALIASES.get(up, up)


def _is_raw_counts(x: sparse.csr_matrix, n_rows: int = 2000) -> Tuple[bool, dict]:
    """Integer-valued, non-negative, max > 25 on a row sample -> raw UMI counts.

    Samples rows with >= 200 detected genes when available, so unfiltered droplet matrices (mostly empty
    barcodes with tiny counts) are judged on real cells.
    """
    x = x.tocsr()
    nnz_row = np.diff(x.indptr)
    rich = np.flatnonzero(nnz_row >= 200)
    rows = rich[:n_rows] if rich.size else np.arange(min(n_rows, x.shape[0]))
    sub = x[rows]
    d = sub.data
    if d.size == 0:
        return False, {"nnz": 0}
    frac_int = float(np.mean(np.isclose(d, np.round(d))))
    info = {"max": float(d.max()), "min": float(d.min()), "frac_integer": round(frac_int, 5)}
    return bool(frac_int > 0.999 and d.min() >= 0 and d.max() > 25), info


def scperturb_counts(adata: ad.AnnData) -> Tuple[sparse.csr_matrix, List[str], str, dict]:
    """Pick the raw-count matrix: layers['counts'|'raw_counts'|'raw'] > raw.X > X; must pass _is_raw_counts."""
    cands = []
    for lay in ("counts", "raw_counts", "raw", "umi"):
        if lay in adata.layers:
            cands.append((adata.layers[lay], list(adata.var_names), f"layers['{lay}']", adata.var))
    if adata.raw is not None and adata.raw.shape[0] == adata.shape[0]:
        cands.append((adata.raw.X, list(adata.raw.var_names), "raw.X", adata.raw.var))
    cands.append((adata.X, list(adata.var_names), "X", adata.var))
    audits = {}
    for mat, names, src, var in cands:
        csr = mat.tocsr() if sparse.issparse(mat) else sparse.csr_matrix(np.asarray(mat))
        ok, info = _is_raw_counts(csr)
        audits[src] = info
        if ok:
            return csr, _symbols_from_var(names, var), src, audits
    raise ValueError(f"no raw-count matrix found (all candidates look normalized): {audits}")


def _symbols_from_var(var_names: List[str], var: pd.DataFrame) -> List[str]:
    """Ensembl var_names -> HGNC symbols from a symbol var column when available (unmapped -> '' -> dropped)."""
    vn = pd.Index([str(v) for v in var_names])
    if float(np.mean(vn.str.startswith("ENSG"))) < 0.5:
        return list(vn)
    for c in SYMBOL_VAR_COLS:
        if c in var.columns and len(var) == len(vn):
            sym = var[c].astype(str).tolist()
            return [s if s and s.lower() != "nan" and not s.startswith("ENSG") else "" for s in sym]
    raise ValueError("var_names are Ensembl IDs and no gene-symbol var column was found")


def _check_human(adata: ad.AnnData, genes: Sequence[str], tag: str) -> None:
    if "organism" in adata.obs.columns:
        orgs = {str(o).lower() for o in adata.obs["organism"].astype(str).unique()}
        if orgs - {"human", "homo sapiens", "homo_sapiens", "nan"}:
            raise ValueError(f"[{tag}] non-human organism in obs['organism']: {sorted(orgs)}")
    g = [str(x) for x in genes if x][:5000]
    # Mouse symbols are title-case (Gapdh); human HGNC are upper-case. Require most alphabetic symbols upper-case.
    alpha = [x for x in g if any(ch.isalpha() for ch in x)]
    frac_upper = float(np.mean([x == x.upper() for x in alpha])) if alpha else 0.0
    if frac_upper < 0.8:
        raise ValueError(f"[{tag}] gene symbols look non-human (upper-case fraction {frac_upper:.2f})")


def parse_scperturb_h5ad(spec: ScPerturbSpec, raw_root: Path, min_cells: int = 30) -> List[CohortArtifact]:
    """Parse one scPerturb .h5ad into NTC-matched cohorts (one per distinct split-column context)."""
    path = raw_root / spec.key / spec.filename
    adata = ad.read_h5ad(path)
    obs = adata.obs
    x_all, genes, src, audits = scperturb_counts(adata)
    _check_human(adata, genes, spec.key)
    print(f"[parser] {spec.key}: {adata.n_obs} cells x {len(genes)} genes, counts from {src} {audits}")
    if spec.label_col not in obs.columns:
        raise KeyError(f"[{spec.key}] obs has no '{spec.label_col}' column: {list(obs.columns)}")
    ncol = spec.nperts_col
    nperts = pd.to_numeric(obs[ncol], errors="coerce").to_numpy() if ncol and ncol in obs.columns else None
    lab_col = obs[spec.label_col].astype(object)
    raw_labels = lab_col.where(lab_col.notna(), "nan").astype(str)  # pandas>=3 astype(str) keeps NaN
    if spec.label_map:
        raw_labels = raw_labels.map(lambda v: spec.label_map.get(v, v))
    if spec.label_regex:
        rx = re.compile(spec.label_regex)
        raw_labels = raw_labels.map(lambda v: (rx.match(v).group(1) if rx.match(v) else v))
    vc = raw_labels.value_counts()
    print(f"[parser] {spec.key}: {vc.size} raw labels, top {dict(vc.head(8))}")
    labels = np.array([scperturb_label(v, None if nperts is None else nperts[i])
                       for i, v in enumerate(raw_labels)], dtype=object)
    # cell QC + guide-UMI floor: failing cells -> 'Unassigned' (dropped before aggregation)
    qc = np.ones(adata.n_obs, dtype=bool)
    if spec.min_counts or spec.min_genes:
        tot = np.asarray(x_all.sum(axis=1)).ravel()
        ngen = np.diff(x_all.indptr)
        qc &= (tot >= spec.min_counts) & (ngen >= spec.min_genes)
    if spec.guide_umi_col and spec.guide_umi_min:
        gu = obs[spec.guide_umi_col].astype(str).map(
            lambda v: sum(float(t) for t in re.split(r"[-,;|]", v) if t.replace(".", "", 1).isdigit()))
        qc &= gu.to_numpy() >= spec.guide_umi_min
    if spec.obs_filter:
        for col, allowed in spec.obs_filter.items():
            qc &= obs[col].astype(str).isin(list(allowed)).to_numpy()
    print(f"[parser] {spec.key}: {int(qc.sum())}/{adata.n_obs} cells pass cell/guide QC "
          f"(min_counts={spec.min_counts}, min_genes={spec.min_genes}, {spec.guide_umi_col}>={spec.guide_umi_min})")
    labels = np.where(qc, labels, "Unassigned").astype(object)

    cols = spec.split_cols if spec.split_cols is not None else tuple(
        c for c in SCPERTURB_SPLIT_COLS if c in obs.columns and obs[c].astype(str).nunique() > 1)
    groups = obs[list(cols)].astype(str).agg("|".join, axis=1).to_numpy() if cols else np.array(["all"] * adata.n_obs)
    in_scope = np.ones(adata.n_obs, dtype=bool)
    for col, allowed in (spec.obs_filter or {}).items():
        in_scope &= obs[col].astype(str).isin(list(allowed)).to_numpy()
    artifacts: List[CohortArtifact] = []
    for gval in sorted(set(groups[in_scope])):
        m = groups == gval
        ctx = dict(zip(cols, gval.split("|"))) if cols else {}
        suffix = "_".join(re.sub(r"[^A-Za-z0-9]+", "", v) for v in ctx.values())
        cid = spec.cohort_prefix + (f"_{suffix}" if suffix else "")
        ptype = ctx.get("perturbation_type") or (str(obs["perturbation_type"].astype(str)[m].iloc[0])
                                                 if "perturbation_type" in obs.columns else "")
        modality = spec.modality or SCPERTURB_MODALITY.get(ptype.lower(), ptype or "CRISPRi")
        cond = ";".join(f"{k}={v}" for k, v in ctx.items() if k != "perturbation_type") or "baseline"
        cell_type = spec.cell_type
        if spec.cell_type_by is not None:
            col, cmap = spec.cell_type_by
            cell_type = cmap.get(ctx.get(col, ""), spec.cell_type)
        try:
            _log_assignment(cid, labels[m])
            keep = m & (labels != "Unassigned")
            artifacts.append(
                aggregate_perturbation_cohort(
                    cohort_id=cid, geo_accession=spec.geo_accession, cell_type=cell_type, condition=cond,
                    modality=modality, gex_csr=x_all[keep], gene_names=genes, cell_targets=labels[keep].tolist(),
                    min_cells=min_cells,
                )
            )
            artifacts[-1].source_key = spec.key
        except Exception as exc:
            print(f"[warn] {cid} skipped: {type(exc).__name__}: {exc}")
            PARSE_GAPS.append({"cohort_id": cid, "geo_accession": spec.geo_accession, "source": spec.key,
                               "reason": f"{type(exc).__name__}: {exc}"})
    return artifacts


# Human neural scPerturb files. TianKampmann2019_iPSC is downloaded/inspected but NOT registered: undifferentiated
# iPSCs are pluripotent, not a brain lineage (catalogued as excluded). perturbation_type is the generic 'CRISPR'
# in all Tian files, so the dCas9 modality is set from the paper (CRISPRi = dCas9-KRAB, CRISPRa = dCas9-VPH).
SCPERTURB_SPECS: List[ScPerturbSpec] = [
    ScPerturbSpec("scPerturb_TianKampmann2021_CRISPRi", "TianKampmann2021_CRISPRi.h5ad", "GSE152988",
                  "human_iPSC_neuron", "Tian2021_iNeurons_CRISPRi", modality="CRISPRi", split_cols=()),
    ScPerturbSpec("scPerturb_TianKampmann2021_CRISPRa", "TianKampmann2021_CRISPRa.h5ad", "GSE152988",
                  "human_iPSC_neuron", "Tian2021_iNeurons_CRISPRa", modality="CRISPRa", split_cols=()),
    # GSE124703: scPerturb keeps every guide-called barcode (median ~100 UMI, many 1-UMI guide calls). With
    # >= 1000 UMI / >= 2 guide UMI only 36% of targets were knocked down (ambient guide calls), so require
    # >= 2000 UMI, >= 800 genes and >= 3 guide UMI; the on-target gate in 01_build decides inclusion.
    # GSE284197 (Nature 2025) primary human fetal cortical RG culture CRISPRi. Gene_target_single = single-target
    # cells ('NA' = multi-guide / unassigned, 'WT' = untransduced -> excluded, never used as control). Split by
    # timepoint x annotated class so each cohort has its own NT baseline; Technical / small classes dropped.
    ScPerturbSpec("GSE284197", "GSE284197_screen.h5ad", "GSE284197", "human_fetal_cortical_cell",
                  "GSE284197_fetalCortex_CRISPRi", modality="CRISPRi", split_cols=("timepoint", "class"),
                  label_col="Gene_target_single", nperts_col=None, label_map={"WT": "nan", "NA": "nan"},
                  obs_filter={"class": ("Radial Glia", "Excitatory Neurons", "Inhibitory Neurons")},
                  cell_type_by=("class", {"Radial Glia": "human_fetal_cortical_radial_glia_progenitor",
                                          "Excitatory Neurons": "human_fetal_cortical_excitatory_neuron",
                                          "Inhibitory Neurons": "human_fetal_cortical_inhibitory_neuron"})),
    # GSE289235 EXP224: 1.51M unfiltered barcodes; obs['guide'] = '<GENE>_i<k>' on guide-called cells only.
    ScPerturbSpec("GSE289235", "GSM8787485_EXP224.h5ad", "GSE289235", "human_iPSC_NGN2_neuron_day21",
                  "GSE289235_iNeurons_CRISPRi", modality="CRISPRi", split_cols=(), label_col="guide",
                  nperts_col=None, label_regex=r"^(.+?)_i\d+$", min_counts=1000, min_genes=500),
    ScPerturbSpec("scPerturb_TianKampmann2019_day7neuron", "TianKampmann2019_day7neuron.h5ad", "GSE124703",
                  "human_iPSC_neuron_day7", "Tian2019_iNeurons_day7_CRISPRi", modality="CRISPRi", split_cols=(),
                  min_counts=2000, min_genes=800, guide_umi_col="sgRNA_umi_count", guide_umi_min=3),
]


def parse_scperturb_all(raw_root: Path, min_cells: int = 30, specs: Sequence[ScPerturbSpec] = SCPERTURB_SPECS) -> List[CohortArtifact]:
    out: List[CohortArtifact] = []
    for spec in specs:
        if not (raw_root / spec.key / spec.filename).exists():
            continue
        try:
            out.extend(parse_scperturb_h5ad(spec, raw_root, min_cells=min_cells))
        except Exception as exc:
            print(f"[warn] {spec.key} skipped: {type(exc).__name__}: {exc}")
            PARSE_GAPS.append({"source": spec.key, "geo_accession": spec.geo_accession, "reason": f"{type(exc).__name__}: {exc}"})
    return out


# ---------------------------------------------------------------------------------------------------------
# Expanded human neural GEO CROP-seq / Perturb-seq / ECCITE-seq parsers (2026-12-02)
# ---------------------------------------------------------------------------------------------------------

def read_mtx_any(directory: Path, prefix: str = "") -> Tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """10x mtx triplet with features.tsv.gz (v3) or genes.tsv.gz (v2). Returns (cells x feats csr, barcodes, names, types)."""
    ft = directory / f"{prefix}features.tsv.gz"
    if not ft.exists():
        ft = directory / f"{prefix}genes.tsv.gz"
    with gzip.open(directory / f"{prefix}barcodes.tsv.gz", "rt", encoding="utf-8") as f:
        barcodes = np.array([ln.strip().split("\t")[0] for ln in f if ln.strip()])
    names, types = [], []
    with gzip.open(ft, "rt", encoding="utf-8") as f:
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            names.append(parts[1] if len(parts) > 1 else parts[0])
            types.append(parts[2] if len(parts) > 2 else "Gene Expression")
    with gzip.open(directory / f"{prefix}matrix.mtx.gz", "rb") as f:
        m = scipy_io.mmread(f)
    m = sparse.csr_matrix(m)
    if m.shape[0] == len(names) and m.shape[1] == len(barcodes):
        m = m.T.tocsr()
    return m, barcodes, np.array(names), np.array(types)


def _cell_qc_mask(x: sparse.csr_matrix, min_counts: int, min_genes: int) -> np.ndarray:
    x = x.tocsr()
    return (np.asarray(x.sum(axis=1)).ravel() >= min_counts) & (np.diff(x.indptr) >= min_genes)


def _call_guides(guide_csr: sparse.csr_matrix, keys: Sequence[str], guide_names: Sequence[str], tag: str,
                 name_to_target: Optional[Dict[str, str]] = None, min_umi: int = 3, min_frac: float = 0.70,
                 min_ratio: Optional[float] = None, collapse: bool = True,
                 max_diffuse_dom: float = 0.30) -> List[str]:
    """Per-cell single-target call (collapsing guides per gene); logs yields; 'ENH:*' targets -> Unassigned.

    'unmapped' / 'unknown' read-bin columns (CITE-seq-Count) are dropped first so they never dilute dominance.
    """
    names = list(guide_names)
    mapped = [(name_to_target or {}).get(g, g) for g in names]
    keep_cols = np.array([str(m).lower() not in ("unmapped", "unknown") for m in mapped])
    if not keep_cols.all():
        guide_csr = guide_csr.tocsc()[:, np.flatnonzero(keep_cols)].tocsr()
        guide_names = [g for g, k in zip(names, keep_cols) if k]
    _log_threshold_yields(tag, guide_csr, min_frac=min_frac)
    g = guide_csr.tocsr()
    tot = np.asarray(g.sum(axis=1)).ravel()
    rich = tot >= 10
    if min_ratio is None and rich.sum() >= 200:
        dom = (g[rich].max(axis=1).toarray().ravel() / tot[rich])
        med = float(np.median(dom))
        if med < max_diffuse_dom:
            raise ValueError(f"guide signal diffuse/ambient in {tag}: median top-guide fraction {med:.3f} "
                             f"(< {max_diffuse_dom}) over {int(rich.sum())} cells with >= 10 guide UMI; no single-guide identity")
    called = assign_single_guide_targets(guide_csr, keys, guide_names, min_umi=min_umi, min_frac=min_frac,
                                         name_to_target=name_to_target, min_ratio=min_ratio, collapse=collapse)
    out = [called.get(str(k), "Unassigned") for k in keys]
    out = ["Unassigned" if t.startswith("ENH:") or t == "UNMAPPED" else t for t in out]
    _log_assignment(tag, out)
    return out


def _gap(cid: str, acc: str, exc: Exception) -> None:
    print(f"[warn] {cid} skipped: {type(exc).__name__}: {exc}")
    PARSE_GAPS.append({"cohort_id": cid, "geo_accession": acc, "reason": f"{type(exc).__name__}: {exc}"})


def _build(cid: str, acc: str, cell_type: str, cond: str, modality: str, xs: List[sparse.csr_matrix],
           genes: List[str], ts: List[str], min_cells: int) -> CohortArtifact:
    art = aggregate_perturbation_cohort(cohort_id=cid, geo_accession=acc, cell_type=cell_type, condition=cond,
                                        modality=modality, gex_csr=sparse.vstack(xs, format="csr"), gene_names=genes,
                                        cell_targets=ts, min_cells=min_cells)
    art.source_key = acc
    return art


def _align_genes(genes_ref: Optional[List[str]], names: Sequence[str], x: sparse.csr_matrix, tag: str
                 ) -> Tuple[List[str], sparse.csr_matrix]:
    names = list(names)
    if genes_ref is None or names == genes_ref:
        return names, x
    idx = {g: i for i, g in enumerate(names)}
    missing = [g for g in genes_ref if g not in idx]
    if len(missing) > 0.01 * len(genes_ref):
        raise ValueError(f"[{tag}] gene panels differ ({len(missing)} of reference genes missing)")
    cols = np.array([idx.get(g, -1) for g in genes_ref])
    x = x.tocsc()
    out = sparse.hstack([x[:, [c]] if c >= 0 else sparse.csc_matrix((x.shape[0], 1), dtype=x.dtype) for c in cols]).tocsr() \
        if missing else x[:, cols].tocsr()
    return genes_ref, out


# GSE142078 — Lalli et al., Genome Res 2020: LUHMES day-8 neurons, 3 runs, Cell_Guide_Lookup (one guide per cell).
def parse_gse142078(raw_dir: Path, min_cells: int = 30) -> List[CohortArtifact]:
    ext = extract_tar_once(raw_dir / "GSE142078_RAW.tar", raw_dir / "extracted")
    cid = "GSE142078_LUHMES_neurons"
    try:
        xs, ts, genes_ref = [], [], None
        for run in ("GSM4219575_Run1_", "GSM4219576_Run2_", "GSM4219577_Run3_"):
            x, bc, names, types = read_mtx_any(ext, run)
            gx = x[:, types == "Gene Expression"]
            genes_ref, gx = _align_genes(genes_ref, names[types == "Gene Expression"], gx, cid)
            lk = pd.read_csv(ext / f"{run}Cell_Guide_Lookup.csv.gz")
            lk = lk.drop_duplicates("CellBarcode", keep=False)  # any barcode listed twice = multi-guide
            g2t = {r.CellBarcode: normalize_gene_target(str(r.sgRNA).split("_")[0]) if not str(r.sgRNA).lower().startswith("nontargeting")
                   else "Non-Targeting" for r in lk.itertuples()}
            t = [g2t.get(_strip_gem_suffix(b), "Unassigned") for b in bc]
            _log_assignment(f"{cid} {run}", t)
            keep = np.array([v != "Unassigned" for v in t])
            xs.append(gx[keep]); ts.extend(np.array(t, dtype=object)[keep].tolist())
        return [_build(cid, "GSE142078", "human_LUHMES_dopaminergic_neuron_day8", "baseline", "CRISPRi", xs, genes_ref, ts, min_cells)]
    except Exception as exc:
        _gap(cid, "GSE142078", exc)
        return []


# GSE250378 — Sun et al. 2024 hcASD CRISPRi CROP-seq across NPC->neuron differentiation (D0/D2/D4, 3 libs each).
# 10X h5ad.gz = unfiltered droplets (~2M) with X == layers['spliced'] raw counts, Ensembl var + var['gene_name'];
# *_pcr.h5ad.gz = droplets x 91 guide-target features (gene symbols + NTC_####, already collapsed per target).
def _gunzip_to(src: Path, tmp_dir: Path) -> Path:
    import shutil

    tmp_dir.mkdir(parents=True, exist_ok=True)
    dst = tmp_dir / src.name[:-3]
    if not dst.exists():
        with gzip.open(src, "rb") as fi, open(dst.with_suffix(".part"), "wb") as fo:
            shutil.copyfileobj(fi, fo, 16 << 20)
        dst.with_suffix(".part").replace(dst)
    return dst


def parse_gse250378(raw_dir: Path, min_cells: int = 30, tmp_dir: Optional[Path] = None,
                    min_counts: int = 1500, min_genes: int = 700) -> List[CohortArtifact]:
    import os

    ext = extract_tar_once(raw_dir / "GSE250378_RAW.tar", raw_dir / "extracted")
    tmp_dir = tmp_dir or Path(os.environ.get("TMPDIR") or raw_dir) / "gse250378_tmp"
    out: List[CohortArtifact] = []
    for day in ("D0", "D2", "D4"):
        cid = f"GSE250378_NPC_neurogenesis_{day}"
        try:
            xs, ts, genes_ref = [], [], None
            for lib in ("Lib1", "Lib2", "Lib3"):
                tenx = next(ext.glob(f"*_{day}_{lib}_10X.h5ad.gz"))
                pcr = next(ext.glob(f"*_{day}_{lib}_pcr.h5ad.gz"))
                a = ad.read_h5ad(_gunzip_to(tenx, tmp_dir))
                x = a.X.tocsr() if sparse.issparse(a.X) else sparse.csr_matrix(a.X)
                ok, info = _is_raw_counts(x[np.flatnonzero(np.diff(x.indptr) > 200)[:2000]])
                if not ok:
                    raise ValueError(f"{tenx.name}: X does not look like raw counts {info}")
                qc = _cell_qc_mask(x, min_counts, min_genes)
                names = _symbols_from_var(list(a.var_names), a.var)
                bc = np.array([_strip_gem_suffix(b) for b in a.obs_names[qc]])
                x = x[qc]
                del a
                g = ad.read_h5ad(_gunzip_to(pcr, tmp_dir))
                gdf_idx = {_strip_gem_suffix(b): i for i, b in enumerate(g.obs_names)}
                gx = g.X.tocsr() if sparse.issparse(g.X) else sparse.csr_matrix(g.X)
                rows = np.array([gdf_idx.get(b, -1) for b in bc], dtype=np.int64)
                hit = rows >= 0
                sel = _take_rows(gx, rows)
                print(f"[parser] {cid} {lib}: {len(bc)} cells pass QC (>= {min_counts} UMI, >= {min_genes} genes), "
                      f"{int(hit.sum())} found in guide-PCR table ({gx.shape[1]} guide targets)")
                # Diffuse ambient guide background (median top-target fraction ~0.17): call per guide column with
                # top1 >= 5 UMI and >= 3 x second guide (NTC_* columns compete individually, not summed).
                t = _call_guides(sel, list(bc), list(g.var_names.astype(str)), f"{cid} {lib}", min_umi=5,
                                 min_ratio=3.0, collapse=False)
                keep = np.array([v != "Unassigned" for v in t])
                genes_ref, xa = _align_genes(genes_ref, names, x[keep], cid)
                xs.append(xa); ts.extend(np.array(t, dtype=object)[keep].tolist())
            out.append(_build(cid, "GSE250378", "human_NPC_neurogenesis_progenitor", f"differentiation_day={day}",
                              "CRISPRi", xs, genes_ref, ts, min_cells))
        except Exception as exc:
            _gap(cid, "GSE250378", exc)
    return out


def _take_rows(m: sparse.csr_matrix, rows: np.ndarray) -> sparse.csr_matrix:
    """Row gather where rows == -1 yields an all-zero row."""
    m = m.tocsr()
    safe = np.where(rows >= 0, rows, 0)
    out = m[safe].tocsr()
    if np.any(rows < 0):
        d = sparse.diags((rows >= 0).astype(m.dtype))
        out = (d @ out).tocsr()
        out.eliminate_zeros()
    return out


# GSE272093 — Leng et al., Neuron 2024: PSA-NCAM-enriched iNeurons, 2D monoculture vs iAssembloid, CRISPRi CROP-seq.
# GEX = 10x mtx; guides = long *_mapped.csv.gz (barcode, gRNA, cell, read_count, umi_count).
GSE272093_LANES = {
    "Monoculture_EL1": [("GSM8392917_EL1_Day14_", "GSM8392920_EL1_Monoculture_1_mapped.csv.gz")],
    "iAssembloid": [("GSM8392918_EL2_Day14_3D_Culture1_", "GSM8392921_EL2_iAssembloid_1_mapped.csv.gz"),
                    ("GSM8392919_EL3_Day14_3D_Culture2_", "GSM8392922_EL3_iAssembloid_2_mapped.csv.gz")],
    "Monoculture_2DCROP": [("GSM8392923_EL7_Lane1_2D_CROP_", "GSM8392924_EL7_Monoculture_2_mapped.csv.gz"),
                           ("GSM8392925_EL8_Lane2_2D_CROP_", "GSM8392926_EL8_Monoculture_3_mapped.csv.gz")],
}


def _long_guide_table_to_csr(df: pd.DataFrame, cells: Sequence[str], cell_col: str, guide_col: str, umi_col: str
                             ) -> Tuple[sparse.csr_matrix, List[str]]:
    df = df[df[umi_col] > 0]
    cidx = {c: i for i, c in enumerate(cells)}
    df = df[df[cell_col].isin(cidx)]
    guides = sorted(df[guide_col].astype(str).unique())
    gidx = {g: i for i, g in enumerate(guides)}
    m = sparse.coo_matrix((df[umi_col].to_numpy(np.float32), (df[cell_col].map(cidx).to_numpy(), df[guide_col].astype(str).map(gidx).to_numpy())),
                          shape=(len(cells), len(guides))).tocsr()
    m.sum_duplicates()
    return m, guides


def parse_gse272093(raw_dir: Path, min_cells: int = 30, min_counts: int = 800, min_genes: int = 400) -> List[CohortArtifact]:
    ext = extract_tar_once(raw_dir / "GSE272093_RAW.tar", raw_dir / "extracted")
    out: List[CohortArtifact] = []
    for cond, lanes in GSE272093_LANES.items():
        cid = f"GSE272093_iNeurons_{cond}"
        try:
            xs, ts, genes_ref = [], [], None
            for pfx, mapped in lanes:
                x, bc, names, types = read_mtx_any(ext, pfx)
                gex = types == "Gene Expression"
                x = x[:, gex].tocsr()
                qc = _cell_qc_mask(x, min_counts, min_genes)
                x, bc = x[qc], bc[qc]
                df = pd.read_csv(ext / mapped)
                # umi_count is ~1 for nearly every (cell, guide) row (mean 1.1) and carries no identity; the
                # enrichment-PCR read_count is bimodal (90th pct top-guide fraction 0.999) -> call on reads.
                gm, guides = _long_guide_table_to_csr(df, list(bc), "cell", "gRNA", "read_count")
                g_names = [re.sub(r"^guide_", "", g) for g in guides]
                print(f"[parser] {cid} {pfx}: {len(bc)} QC cells; {gm.shape[1]} guides, e.g. {g_names[:4]}")
                t = _call_guides(gm, list(bc), g_names, f"{cid} {pfx}", min_umi=10, min_frac=0.80)
                keep = np.array([v != "Unassigned" for v in t])
                genes_ref, xa = _align_genes(genes_ref, names[gex], x[keep], cid)
                xs.append(xa); ts.extend(np.array(t, dtype=object)[keep].tolist())
            ctype = "human_iPSC_neuron_in_iAssembloid" if cond == "iAssembloid" else "human_iPSC_neuron_monoculture"
            out.append(_build(cid, "GSE272093", ctype, cond, "CRISPRi", xs, genes_ref, ts, min_cells))
        except Exception as exc:
            _gap(cid, "GSE272093", exc)
    return out


# GSE311359 — iPSC microglia (iMGL) CRISPRi (dCas9-KRAB-ZIM3) Perturb-seq of MS risk loci; 7 lanes; mtx with
# 381 'CRISPR Guide Capture' features. Gene-level benchmark: only '<GENE>_tss_g<k>' and 'non-targeting_*'
# guides become labels; enhancer / gene-body-control guides map to 'ENH:*' -> cells dominated by them are dropped.
def _gse311359_target(name: str) -> str:
    m = re.match(r"^(.+?)_tss_g\d+$", name)
    if m:
        return m.group(1)
    if name.lower().startswith("non-targeting"):
        return "Non-Targeting"
    return f"ENH:{name}"


def parse_gse311359(raw_dir: Path, min_cells: int = 30, min_counts: int = 1000, min_genes: int = 500) -> List[CohortArtifact]:
    ext = extract_tar_once(raw_dir / "GSE311359_RAW.tar", raw_dir / "extracted")
    cid = "GSE311359_iMGL_CRISPRi_TSS"
    try:
        xs, ts, genes_ref = [], [], None
        for mtx in sorted(ext.glob("GSM*_S*_matrix.mtx.gz")):
            pfx = mtx.name[: -len("matrix.mtx.gz")]
            x, bc, names, types = read_mtx_any(ext, pfx)
            gex, gd = types == "Gene Expression", types == "CRISPR Guide Capture"
            qc = _cell_qc_mask(x[:, gex], min_counts, min_genes)
            gnames = list(names[gd])
            t = _call_guides(x[qc][:, gd], list(bc[qc]), gnames, f"{cid} {pfx}",
                             name_to_target={g: _gse311359_target(g) for g in gnames}, min_umi=3, min_frac=0.70)
            keep = np.array([v != "Unassigned" for v in t])
            genes_ref, xa = _align_genes(genes_ref, names[gex], x[qc][keep][:, gex], cid)
            xs.append(xa); ts.extend(np.array(t, dtype=object)[keep].tolist())
        return [_build(cid, "GSE311359", "human_iPSC_iMGL_microglia", "baseline", "CRISPRi", xs, genes_ref, ts, min_cells)]
    except Exception as exc:
        _gap(cid, "GSE311359", exc)
        return []


def _grna_target(name: str) -> str:
    """'CHD8_GRNA3' -> 'CHD8'; 'SCRAMBLE_GRNA' / 'negCONTROL_GRNA1' -> Non-Targeting; 'unmapped' -> UNMAPPED."""
    low = name.lower()
    if low in ("unmapped", "unknown"):
        return "UNMAPPED"
    if "scramble" in low or "negcontrol" in low or "non-targeting" in low or "nontargeting" in low:
        return "Non-Targeting"
    return re.sub(r"_GRNA\d*$", "", name, flags=re.IGNORECASE)


# GSE200774 — Brennand lab NGN2 iGLUT CRISPRa ECCITE-seq (SCZ eGenes): per-sample tar.gz with 10x cDNA and GDO
# (guide) matrices. Low-MOI samples only (the '-10' high-MOI samples carry multiple guides per cell).
GSE200774_SAMPLES = {
    "D7": [("GSM6043512_D7_2607-690_cDNA", "GSM6043513_D7_2607-690_GDO")],
    "D21": [("GSM6043515_D21_553_cDNA", "GSM6043516_D21_553_GDO"), ("GSM6043517_D21_2607_cDNA", "GSM6043518_D21_2607_GDO")],
}


def _extract_inner_tgz(tgz: Path, out_root: Path) -> Path:
    d = out_root / tgz.name.replace(".tar.gz", "")
    marker = d / ".extracted_ok"
    if not marker.exists():
        d.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(d, filter="data")
        marker.write_text("ok", encoding="utf-8")
    hits = sorted(p.parent for p in d.rglob("matrix.mtx.gz"))
    if not hits:
        raise FileNotFoundError(f"no matrix.mtx.gz inside {tgz.name}")
    return hits[0]


def parse_gse200774(raw_dir: Path, min_cells: int = 30, min_counts: int = 1000, min_genes: int = 500) -> List[CohortArtifact]:
    ext = extract_tar_once(raw_dir / "GSE200774_RAW.tar", raw_dir / "extracted")
    out: List[CohortArtifact] = []
    for day, pairs in GSE200774_SAMPLES.items():
        cid = f"GSE200774_iGLUT_CRISPRa_{day}"
        try:
            xs, ts, genes_ref = [], [], None
            for cdna, gdo in pairs:
                cdir = _extract_inner_tgz(ext / f"{cdna}_Filtered_Feature_BC_Matrix.tar.gz", ext / "inner")
                gdir = _extract_inner_tgz(ext / f"{gdo}_Filtered_Feature_BC_Matrix.tar.gz", ext / "inner")
                x, bc, names, types = read_mtx_any(cdir)
                gex = types == "Gene Expression"
                x = x[:, gex].tocsr()
                qc = _cell_qc_mask(x, min_counts, min_genes)
                x, bc = x[qc], bc[qc]
                gm, gbc, gnames, _ = read_mtx_any(gdir)
                pos = {_strip_gem_suffix(b): i for i, b in enumerate(gbc)}
                rows = np.array([pos.get(_strip_gem_suffix(b), -1) for b in bc], dtype=np.int64)
                sel = _take_rows(gm.tocsr(), rows)
                gl = list(gnames)
                t = _call_guides(sel, list(bc), gl, f"{cid} {gdo}", name_to_target={g: _grna_target(g) for g in gl},
                                 min_umi=3, min_frac=0.70)
                keep = np.array([v != "Unassigned" for v in t])
                genes_ref, xa = _align_genes(genes_ref, names[gex], x[keep], cid)
                xs.append(xa); ts.extend(np.array(t, dtype=object)[keep].tolist())
            out.append(_build(cid, "GSE200774", "human_iPSC_NGN2_glutamatergic_neuron", f"day={day}", "CRISPRa",
                              xs, genes_ref, ts, min_cells))
        except Exception as exc:
            _gap(cid, "GSE200774", exc)
    return out


# GSE319096 — Brennand lab NDD-gene CRISPR-KO (Cas9) screen: GEX lanes MG<n> + CITE-seq-Count GDO matrices
# (GSM*_MG<n>_GDO_cells_x_features.{mtx,barcodes.txt,genes.txt}.gz, suffix-less barcodes). Cell type per lane
# from GEO sample characteristics.
GSE319096_GROUPS = {
    "NPC": ("human_iPSC_NPC_neural_progenitor", ["MG1", "MG2", "MG3", "MG4"]),
    "iGLUT_D7": ("human_iPSC_iGLUT_glutamatergic_neuron_day7", ["MG5", "MG6", "MG7", "MG8"]),
    "iGABA_D36": ("human_iPSC_iGABA_gabaergic_neuron_day36", ["MG9", "MG10", "MG11", "MG12"]),
    "iGLUT_D21": ("human_iPSC_iGLUT_glutamatergic_neuron_day21", ["MG28", "MG29", "MG30", "MG31"]),
}


def _read_citeseq_count(ext: Path, lane: str) -> Tuple[sparse.csr_matrix, np.ndarray, List[str]]:
    stem = next(ext.glob(f"GSM*_{lane}_GDO_cells_x_features.mtx.gz")).name[: -len(".mtx.gz")]
    with gzip.open(ext / f"{stem}.barcodes.txt.gz", "rt") as f:
        bc = np.array([ln.strip() for ln in f if ln.strip()])
    with gzip.open(ext / f"{stem}.genes.txt.gz", "rt") as f:
        feats = [ln.strip() for ln in f if ln.strip()]
    with gzip.open(ext / f"{stem}.mtx.gz", "rb") as f:
        m = sparse.csr_matrix(scipy_io.mmread(f))
    if m.shape == (len(feats), len(bc)):
        m = m.T.tocsr()
    if m.shape != (len(bc), len(feats)):
        raise ValueError(f"{stem}: matrix {m.shape} vs {len(bc)} barcodes x {len(feats)} features")
    return m, bc, feats


def parse_gse319096(raw_dir: Path, min_cells: int = 30, min_counts: int = 1000, min_genes: int = 500) -> List[CohortArtifact]:
    ext = extract_tar_once(raw_dir / "GSE319096_RAW.tar", raw_dir / "extracted")
    out: List[CohortArtifact] = []
    for grp, (ctype, lanes) in GSE319096_GROUPS.items():
        cid = f"GSE319096_{grp}_CRISPRko"
        try:
            xs, ts, genes_ref = [], [], None
            for lane in lanes:
                mtx = next(p for p in ext.glob(f"GSM*_{lane}_matrix.mtx.gz"))
                x, bc, names, types = read_mtx_any(ext, mtx.name[: -len("matrix.mtx.gz")])
                gex = types == "Gene Expression"
                x = x[:, gex].tocsr()
                qc = _cell_qc_mask(x, min_counts, min_genes)
                x, bc = x[qc], bc[qc]
                gm, gbc, feats = _read_citeseq_count(ext, lane)
                pos = {_strip_gem_suffix(b): i for i, b in enumerate(gbc)}
                rows = np.array([pos.get(_strip_gem_suffix(b), -1) for b in bc], dtype=np.int64)
                sel = _take_rows(gm, rows)
                print(f"[parser] {cid} {lane}: {len(bc)} QC cells, {int((rows >= 0).sum())} in GDO table")
                t = _call_guides(sel, list(bc), feats, f"{cid} {lane}", name_to_target={g: _grna_target(g) for g in feats},
                                 min_umi=3, min_frac=0.70)
                keep = np.array([v != "Unassigned" for v in t])
                genes_ref, xa = _align_genes(genes_ref, names[gex], x[keep], cid)
                xs.append(xa); ts.extend(np.array(t, dtype=object)[keep].tolist())
            out.append(_build(cid, "GSE319096", ctype, grp, "CRISPR-KO", xs, genes_ref, ts, min_cells))
        except Exception as exc:
            _gap(cid, "GSE319096", exc)
    return out


ON_TARGET_MIN_FRAC = 0.60
ON_TARGET_MIN_TARGETS = 5


def on_target_gate(art: CohortArtifact, min_frac: float = ON_TARGET_MIN_FRAC,
                   min_targets: int = ON_TARGET_MIN_TARGETS) -> Tuple[bool, str]:
    """CRISPRi must lower and CRISPRa must raise the target's own mRNA in most targets (in-panel, >= min_cells).

    Cas9 knockout (CRISPR-KO) and drug cohorts are exempt (mRNA need not change). Cohorts with fewer than
    ``min_targets`` in-panel targets pass with a note.
    """
    if art.modality not in ("CRISPRi", "CRISPRa"):
        return True, f"exempt ({art.modality})"
    lfc = [art.gt_degs[t]["target_log2fc"] for t in art.targets if art.gt_degs[t]["target_log2fc"] is not None]
    if len(lfc) < min_targets:
        return True, f"only {len(lfc)} in-panel targets"
    good = np.mean([(v < 0) if art.modality == "CRISPRi" else (v > 0) for v in lfc])
    msg = f"{good:.2f} of {len(lfc)} targets in expected {art.modality} direction (median log2FC {np.median(lfc):+.3f})"
    return bool(good >= min_frac), msg


EXPANDED_GEO_PARSERS = {
    "GSE142078": parse_gse142078,
    "GSE250378": parse_gse250378,
    "GSE272093": parse_gse272093,
    "GSE311359": parse_gse311359,
    "GSE200774": parse_gse200774,
    "GSE319096": parse_gse319096,
}


def save_cohort_artifact(art: CohortArtifact, out_dir: Path) -> Path:
    """Persist processed cohort arrays and QC metadata cleanly to disk."""
    cdir = out_dir / art.cohort_id
    cdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cdir / "pseudobulks.npz",
        genes=np.array(art.genes),
        targets=np.array(art.targets),
        ntc_expr=art.ntc_expr,
        mean_delta_global=art.mean_delta_global,
        lfc_matrix=art.lfc_matrix,
        fdr_matrix=art.fdr_matrix,
    )
    pd.DataFrame(art.qc_rows).to_csv(cdir / "qc_table.csv", index=False)
    with open(cdir / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "cohort_id": art.cohort_id,
                "geo_accession": art.geo_accession,
                "cell_type": art.cell_type,
                "condition": art.condition,
                "modality": art.modality,
                "n_ntc": art.n_ntc,
                "n_targets": len(art.targets),
                "degs": art.gt_degs,
            },
            f,
            indent=2,
        )
    mean_delta_map = {g: float(v) for g, v in zip(art.genes, art.mean_delta_global)}
    with open(cdir / "mean_delta_global.json", "w", encoding="utf-8") as f:
        json.dump(mean_delta_map, f)
    return cdir
