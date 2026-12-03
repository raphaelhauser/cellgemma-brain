"""Synthetic checks for multi-lineage GEO parsers (GSE182308 astrocyte layout, guide-name normalization)."""

import gzip
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cellgemma_brain import geo_parsers as gp  # noqa: E402


def test_normalize_gene_target():
    n = gp.normalize_gene_target
    assert n("NTC_1") == "Non-Targeting" and n("non-targeting_00042") == "Non-Targeting"
    assert n("unknown") == "Unassigned"
    assert n("ADRBK1") == "GRK2"  # retired symbol in the GSE182308 library
    assert n("ATF4_+_39916262.23-P1P2") == "ATF4"
    assert n("ATF4_-_39916262.23-P1P2|ATF4_+_1.2-P1") == "ATF4"
    assert n("TREM2-1") == "TREM2" and n("HLA-DRA") == "HLA-DRA"


def test_ratio_assignment_handles_ambient_background():
    from scipy import sparse

    # cell0: diffuse ambient + dominant target (dom ~0.45 < 0.7, ratio 9) -> assigned only by ratio rule
    # cell1: two comparable targets -> never assigned
    m = np.array([[18, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
                  [10, 9] + [0] * 20], dtype=np.float32)
    names = ["STAT3"] + [f"T{i}" for i in range(20)] + ["NTC_1"]
    x = sparse.csr_matrix(m)
    assert gp.assign_single_guide_targets(x, ["a", "b"], names, min_umi=5, min_frac=0.7) == {}
    assert gp.assign_single_guide_targets(x, ["a", "b"], names, min_umi=5, min_ratio=3.0) == {"a": "STAT3"}


def _write_10x_h5(path: Path, x_cells_by_genes: np.ndarray, barcodes, genes):
    from scipy import sparse

    csc = sparse.csc_matrix(x_cells_by_genes.T)  # feats x cells
    with h5py.File(path, "w") as f:
        g = f.create_group("matrix")
        g["data"], g["indices"], g["indptr"] = csc.data, csc.indices, csc.indptr
        g["shape"] = np.array(csc.shape)
        g["barcodes"] = np.array([b.encode() for b in barcodes])
        ft = g.create_group("features")
        ft["name"] = np.array([x.encode() for x in genes])
        ft["id"] = np.array([f"ENSG{i:011d}".encode() for i in range(len(genes))])
        ft["feature_type"] = np.array([b"Gene Expression"] * len(genes))


def test_parse_gse182308_layout(tmp_path):
    rng = np.random.default_rng(0)
    raw = tmp_path / "GSE182308"
    ext = raw / "extracted"
    ext.mkdir(parents=True)
    (ext / ".extracted_ok").write_text("synthetic")
    genes = [f"G{i}" for i in range(60)] + ["GRK2", "STAT3"]
    rows = ["STAT3", "ADRBK1", "unknown", "NTC_1", "NTC_2"]
    stems = ["GSM5526487_10xRNA_Veh_GEMwell1", "GSM5526488_10xRNA_Veh_GEMwell2",
             "GSM5526489_10xRNA_ITC_GEMwell3", "GSM5526490_10xRNA_ITC_GEMwell4"]
    for w, stem in enumerate(stems):
        n = 400
        bcs = [f"{''.join(rng.choice(list('ACGT'), 14))}{w:02d}" for _ in range(n)]
        lab = rng.integers(0, len(rows), n)
        x = rng.poisson(2.0, (n, len(genes))).astype(np.float32)
        _write_10x_h5(ext / f"{stem}_filtered_feature_bc_matrix.h5", x, [b + "-1" for b in bcs], genes)
        # targets x barcodes table, suffix-less barcodes, plus empty droplets
        empties = [f"E{w}{i:013d}" for i in range(300)]
        counts = np.zeros((len(rows), n + len(empties)), dtype=np.int64)
        counts[lab, np.arange(n)] = rng.integers(3, 40, n)
        counts[:, n:] = rng.integers(0, 2, (len(rows), len(empties)))
        df = pd.DataFrame(counts, index=pd.Index(rows, name="sgRNA_target"), columns=bcs + empties)
        with gzip.open(ext / f"{stem}_sgRNAcounts.csv.gz", "wt") as f:
            df.to_csv(f)
    gp.PARSE_GAPS.clear()
    arts = gp.parse_gse182308(raw, min_cells=30)
    assert [a.cohort_id for a in arts] == ["GSE182308_iAstrocytes_Veh", "GSE182308_iAstrocytes_ITC"], gp.PARSE_GAPS
    for a in arts:
        assert set(a.targets) == {"STAT3", "GRK2"}  # 'unknown' never becomes a target; ADRBK1 -> GRK2
        assert a.n_ntc > 200
    assert gp.PARSE_GAPS == []


def test_scperturb_label():
    lab = gp.scperturb_label
    assert lab("control") == "Non-Targeting" and lab("Non-Targeting") == "Non-Targeting"
    assert lab("NKX2-1") == "NKX2-1"  # no guide-suffix stripping for symbol labels
    assert lab("ADRBK1") == "GRK2"
    assert lab("CBL_CNN1") == "Unassigned" and lab("TP53", nperts=2) == "Unassigned"
    assert lab("nan") == "Unassigned"


def _write_scperturb(path: Path, x, obs: pd.DataFrame, genes, layers=None, var=None):
    import anndata as ad
    from scipy import sparse

    a = ad.AnnData(X=sparse.csr_matrix(x), obs=obs, var=var if var is not None else pd.DataFrame(index=genes))
    for k, v in (layers or {}).items():
        a.layers[k] = sparse.csr_matrix(v)
    path.parent.mkdir(parents=True, exist_ok=True)
    a.write_h5ad(path)


def _synthetic_scperturb(rng, n=900, conds=("day7",), ptype="CRISPRi"):
    genes = [f"G{i}" for i in range(80)] + ["MAPT", "GRN", "NKX2-1"]
    labs = rng.choice(["control", "MAPT", "GRN", "NKX2-1", "MAPT_GRN"], n)
    x = rng.poisson(3.0, (n, len(genes))).astype(np.float32)
    x[:, 0] += 40  # ensure max > 25
    for g in ("MAPT", "GRN", "NKX2-1"):
        x[labs == g, genes.index(g)] = 0  # perfect knockdown of the target
    obs = pd.DataFrame({
        "perturbation": labs,
        "perturbation_type": ptype,
        "organism": "human",
        "celltype": "neurons",
        "nperts": np.where(labs == "control", 0, np.where(np.char.find(labs.astype(str), "_") >= 0, 2, 1)),
        "condition": rng.choice(list(conds), n),
    }, index=[f"c{i}" for i in range(n)])
    return x, obs, genes


def test_parse_scperturb_splits_conditions_and_checks_counts(tmp_path):
    rng = np.random.default_rng(1)
    x, obs, genes = _synthetic_scperturb(rng, n=1200, conds=("A", "B"))
    spec = gp.ScPerturbSpec(key="scPerturb_Synth", filename="Synth.h5ad", geo_accession="GSE0",
                            cell_type="human_iPSC_neuron", cohort_prefix="Synth_iNeurons")
    _write_scperturb(tmp_path / spec.key / spec.filename, x, obs, genes)
    gp.PARSE_GAPS.clear()
    arts = gp.parse_scperturb_h5ad(spec, tmp_path, min_cells=30)
    assert [a.cohort_id for a in arts] == ["Synth_iNeurons_A", "Synth_iNeurons_B"]  # NTC matched per condition
    for a in arts:
        assert set(a.targets) == {"MAPT", "GRN", "NKX2-1"}  # multi-target MAPT_GRN cells dropped
        assert a.modality == "CRISPRi" and a.condition.startswith("condition=")
        assert all(a.gt_degs[t]["target_log2fc"] < 0 for t in a.targets)
    assert gp.PARSE_GAPS == []


def test_parse_scperturb_prefers_counts_layer_and_rejects_lognorm(tmp_path):
    rng = np.random.default_rng(2)
    x, obs, genes = _synthetic_scperturb(rng, ptype="CRISPRa")
    lognorm = np.log1p(x / x.sum(1, keepdims=True) * 1e4)
    spec = gp.ScPerturbSpec(key="scPerturb_L", filename="L.h5ad", geo_accession="GSE0",
                            cell_type="human_iPSC_neuron", cohort_prefix="L")
    _write_scperturb(tmp_path / spec.key / spec.filename, lognorm, obs, genes, layers={"counts": x})
    arts = gp.parse_scperturb_h5ad(spec, tmp_path, min_cells=30)
    assert len(arts) == 1 and arts[0].modality == "CRISPRa"
    # log-normalized only -> refuse (never double-log)
    spec2 = gp.ScPerturbSpec(key="scPerturb_L2", filename="L2.h5ad", geo_accession="GSE0",
                             cell_type="human_iPSC_neuron", cohort_prefix="L2")
    _write_scperturb(tmp_path / spec2.key / spec2.filename, lognorm, obs, genes)
    import pytest

    with pytest.raises(ValueError, match="raw-count"):
        gp.parse_scperturb_h5ad(spec2, tmp_path, min_cells=30)


def test_scperturb_rejects_mouse_and_maps_ensembl(tmp_path):
    import pytest

    rng = np.random.default_rng(3)
    x, obs, genes = _synthetic_scperturb(rng)
    mouse = [g.capitalize() for g in genes]
    spec = gp.ScPerturbSpec(key="scPerturb_M", filename="M.h5ad", geo_accession="GSE0",
                            cell_type="neuron", cohort_prefix="M")
    _write_scperturb(tmp_path / spec.key / spec.filename, x, obs.assign(organism="mouse"), mouse)
    with pytest.raises(ValueError, match="non-human"):
        gp.parse_scperturb_h5ad(spec, tmp_path, min_cells=30)
    ens = [f"ENSG{i:011d}" for i in range(len(genes))]
    spec2 = gp.ScPerturbSpec(key="scPerturb_E", filename="E.h5ad", geo_accession="GSE0",
                             cell_type="neuron", cohort_prefix="E")
    _write_scperturb(tmp_path / spec2.key / spec2.filename, x, obs, ens,
                     var=pd.DataFrame({"gene_symbol": genes}, index=ens))
    arts = gp.parse_scperturb_h5ad(spec2, tmp_path, min_cells=30)
    assert "MAPT" in arts[0].genes and set(arts[0].targets) == {"MAPT", "GRN", "NKX2-1"}


def test_guide_name_mappers():
    assert gp._grna_target("CHD8_GRNA3") == "CHD8" and gp._grna_target("SCRAMBLE_GRNA") == "Non-Targeting"
    assert gp._grna_target("negCONTROL_GRNA1") == "Non-Targeting" and gp._grna_target("unmapped") == "UNMAPPED"
    assert gp._gse311359_target("ELMO1_tss_g2") == "ELMO1"
    assert gp._gse311359_target("non-targeting_00012") == "Non-Targeting"
    assert gp._gse311359_target("ELMO1_sig_e1").startswith("ENH:")
    assert gp.normalize_gene_target(gp._gse311359_target("MAF_genebodyctrl")).startswith("ENH:")
    assert gp.normalize_gene_target("SUV420H1") == "KMT5B"
    assert gp.normalize_gene_target("AAK1_+_69870290.23-P1P2") == "AAK1"


def test_take_rows_and_long_table():
    from scipy import sparse

    m = sparse.csr_matrix(np.array([[1, 0], [0, 2]], dtype=np.float32))
    out = gp._take_rows(m, np.array([1, -1, 0])).toarray()
    assert out.tolist() == [[0, 2], [0, 0], [1, 0]]
    df = pd.DataFrame({"cell": ["a", "a", "b", "z"], "gRNA": ["g1", "g1", "g2", "g1"], "umi_count": [2, 3, 4, 9]})
    mm, guides = gp._long_guide_table_to_csr(df, ["a", "b"], "cell", "gRNA", "umi_count")
    assert guides == ["g1", "g2"] and mm.toarray().tolist() == [[5, 0], [0, 4]]


def _write_mtx_triplet(d: Path, prefix: str, x_cells_by_feats, barcodes, names, types=None, genes_file=False):
    from scipy import io as sio, sparse

    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / f"{prefix}barcodes.tsv.gz", "wt") as f:
        f.write("\n".join(barcodes) + "\n")
    fn = "genes.tsv.gz" if genes_file else "features.tsv.gz"
    with gzip.open(d / f"{prefix}{fn}", "wt") as f:
        for i, n in enumerate(names):
            t = types[i] if types is not None else "Gene Expression"
            f.write(f"ENSG{i:011d}\t{n}" + ("" if genes_file else f"\t{t}") + "\n")
    with gzip.open(d / f"{prefix}matrix.mtx.gz", "wb") as f:
        sio.mmwrite(f, sparse.csr_matrix(np.asarray(x_cells_by_feats).T))  # feats x cells (10x orientation)


def test_parse_gse319096_layout(tmp_path):
    from scipy import io as sio, sparse

    rng = np.random.default_rng(4)
    raw = tmp_path / "GSE319096"
    ext = raw / "extracted"
    ext.mkdir(parents=True)
    (ext / ".extracted_ok").write_text("synthetic")
    genes = [f"G{i}" for i in range(50)] + ["CHD8", "KMT5B"]
    feats = ["CHD8_GRNA1", "CHD8_GRNA2", "SUV420H1_GRNA1", "negCONTROL_GRNA1", "unmapped"]
    n_gsm = 100
    for grp, (_, lanes) in gp.GSE319096_GROUPS.items():
        for lane in lanes:
            n = 150
            bcs = [f"{''.join(rng.choice(list('ACGT'), 16))}" for _ in range(n)]
            x = rng.poisson(30.0, (n, len(genes))).astype(np.int64)
            lab = rng.integers(0, 4, n)  # guide feature index (never 'unmapped')
            _write_mtx_triplet(ext, f"GSM{n_gsm}_{lane}_", x, [b + "-1" for b in bcs], genes)
            g = np.zeros((n, len(feats)), dtype=np.int64)
            g[np.arange(n), lab] = rng.integers(5, 30, n)
            g[:, 4] = rng.integers(0, 50, n)  # 'unmapped' reads must never be a target or dilute the call
            stem = f"GSM{n_gsm + 1000}_{lane}_GDO_cells_x_features"
            with gzip.open(ext / f"{stem}.barcodes.txt.gz", "wt") as f:
                f.write("\n".join(bcs) + "\n")
            with gzip.open(ext / f"{stem}.genes.txt.gz", "wt") as f:
                f.write("\n".join(feats) + "\n")
            with gzip.open(ext / f"{stem}.mtx.gz", "wb") as f:
                sio.mmwrite(f, sparse.csr_matrix(g.T))  # CITE-seq-Count: features x cells
            n_gsm += 1
    gp.PARSE_GAPS.clear()
    arts = gp.parse_gse319096(raw, min_cells=30, min_counts=100, min_genes=20)
    assert [a.cohort_id for a in arts] == [f"GSE319096_{k}_CRISPRko" for k in gp.GSE319096_GROUPS], gp.PARSE_GAPS
    for a in arts:
        assert set(a.targets) == {"CHD8", "KMT5B"} and a.modality == "CRISPR-KO" and a.n_ntc >= 30


def test_parse_gse142078_layout(tmp_path):
    rng = np.random.default_rng(5)
    raw = tmp_path / "GSE142078"
    ext = raw / "extracted"
    ext.mkdir(parents=True)
    (ext / ".extracted_ok").write_text("synthetic")
    genes = [f"G{i}" for i in range(40)] + ["CHD8", "MYT1L"]
    for run in ("GSM4219575_Run1_", "GSM4219576_Run2_", "GSM4219577_Run3_"):
        n = 200
        bcs = [f"{''.join(rng.choice(list('ACGT'), 16))}" for _ in range(n)]
        _write_mtx_triplet(ext, run, rng.poisson(5.0, (n, len(genes))), [b + "-1" for b in bcs], genes, genes_file=True)
        guides = rng.choice(["Nontargeting_3", "CHD8_G3", "MYT1L_G1"], n)
        lk = pd.DataFrame({"CellBarcode": bcs + [bcs[0]], "sgRNA": list(guides) + ["CHD8_G1"]})  # bcs[0] multi-guide
        lk.to_csv(ext / f"{run}Cell_Guide_Lookup.csv.gz", index=False)
    gp.PARSE_GAPS.clear()
    arts = gp.parse_gse142078(raw, min_cells=30)
    assert len(arts) == 1 and set(arts[0].targets) == {"CHD8", "MYT1L"}, gp.PARSE_GAPS
    assert sum(r["n_cells"] for r in arts[0].qc_rows) == 3 * 200 - 3  # multi-guide barcode dropped in each run



def test_uncollapsed_ratio_call_resists_multi_guide_ntc_ambient():
    from scipy import sparse

    # ambient-only cell: 4 NTC guides x 3 UMI vs 2 UMI per gene; collapsed NTC=12 vs 2 would be called NTC
    names = ["NTC_1", "NTC_2", "NTC_3", "NTC_4", "SOX2", "PAX6"]
    amb = np.array([[3, 3, 3, 3, 2, 2]], dtype=np.float32)
    real = np.array([[1, 0, 1, 0, 30, 2]], dtype=np.float32)
    x = sparse.csr_matrix(np.vstack([amb, real]))
    assert gp.assign_single_guide_targets(x, ["a", "b"], names, min_umi=5, min_ratio=3.0)["a"] == "Non-Targeting"
    out = gp.assign_single_guide_targets(x, ["a", "b"], names, min_umi=5, min_ratio=3.0, collapse=False)
    assert out == {"b": "SOX2"}


def test_diffuse_guides_rejected():
    import pytest
    from scipy import sparse

    rng = np.random.default_rng(6)
    x = sparse.csr_matrix(rng.poisson(5.0, (400, 20)).astype(np.float32))
    with pytest.raises(ValueError, match="diffuse"):
        gp._call_guides(x, [str(i) for i in range(400)], [f"G{i}_GRNA1" for i in range(20)], "t")


def test_on_target_gate():
    def art(mod, lfcs):
        tg = [f"T{i}" for i in range(len(lfcs))]
        return gp.CohortArtifact("c", "G", "neuron", "b", mod, [], np.zeros(0), 50, np.zeros(0), tg, np.zeros((0, 0)),
                                 np.zeros((0, 0)), [], {t: {"target_log2fc": v} for t, v in zip(tg, lfcs)})
    assert gp.on_target_gate(art("CRISPRi", [-0.5, -0.2, -0.1, 0.1, -0.3]))[0]
    assert not gp.on_target_gate(art("CRISPRi", [0.1, 0.2, -0.1, 0.1, 0.05, 0.3]))[0]
    assert gp.on_target_gate(art("CRISPRa", [0.5, 0.2, 0.1, 0.1, -0.3]))[0]
    assert gp.on_target_gate(art("CRISPR-KO", [0.5, 0.2, 0.1, 0.1, 0.3]))[0]  # KO exempt


if __name__ == "__main__":
    import tempfile

    test_normalize_gene_target()
    with tempfile.TemporaryDirectory() as d:
        test_parse_gse182308_layout(Path(d))
    print("PASS")
