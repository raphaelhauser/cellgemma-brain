"""Write results/dataset_catalog.json: every human brain/neural/glial perturbation candidate checked (2026-12-02).

Static discovery metadata (URLs, decisions, reasons) is merged with per-dataset build statistics from
results/multilineage_cohort_index.json (cohorts, cells, NTCs, targets, active targets). A candidate listed as
"ingest" whose build produced 0 cohorts is reported as status="excluded" with the parse gap as reason.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ZEN = "https://zenodo.org/records/13350497/files"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series"

# decision: ingest (expected to build) | excluded | unavailable
CANDIDATES = [
    # ---- Gate 1 / earlier multilineage sources ----
    dict(id="GSE335887", source="GEO", citation="McQuade & Kampmann, Neuron 2026", lineage="microglia", modality="CRISPRi",
         urls=[f"{GEO}/GSE335nnn/GSE335887/suppl/"], decision="ingest", reason="Gate 1 microglia (iTF/iMG CROP-seq)"),
    dict(id="GSE289721", source="GEO", citation="Cardona et al. 2025", lineage="microglia", modality="CRISPRi",
         urls=[f"{GEO}/GSE289nnn/GSE289721/suppl/"], decision="ingest", reason="Gate 1 microglia (iMGL vehicle/polyIC)"),
    dict(id="GSE178317", source="GEO", citation="Drager et al., Nat Neurosci 2022 (DragerKampmann2022)", lineage="microglia",
         modality="CRISPRi", urls=[f"{GEO}/GSE178nnn/GSE178317/suppl/GSE178317_RAW.tar"], decision="unavailable",
         reason="sgRNAenrichment h5 files hold only 33,538 Gene Expression features (no guide features); not in scPerturb "
                "v1.4; no per-cell sgRNA table on CRISPRbrain/Figshare/Zenodo. Needs re-processing of SRA guide FASTQs."),
    dict(id="GSE182308", source="GEO", citation="Leng et al., Nat Neurosci 2022", lineage="astrocytes", modality="CRISPRi",
         urls=[f"{GEO}/GSE182nnn/GSE182308/suppl/GSE182308_RAW.tar"], decision="ingest", reason="iAstrocyte CROP-seq Veh/ITC"),
    dict(id="GSE152988_GEO", source="GEO", citation="Tian et al., Nat Neurosci 2021", lineage="neurons", modality="CRISPRi/CRISPRa",
         urls=[f"{GEO}/GSE152nnn/GSE152988/suppl/GSE152988_RAW.tar"], decision="excluded",
         reason="GEO h5 files are Gene Expression only; superseded by the scPerturb TianKampmann2021 h5ad files (per-cell labels)"),
    # ---- scPerturb v1.4 (Zenodo 13350497) ----
    dict(id="scPerturb_TianKampmann2021_CRISPRi", source="scPerturb v1.4 (Zenodo 13350497)", geo="GSE152988",
         citation="Tian et al., Nat Neurosci 2021", lineage="neurons", modality="CRISPRi",
         urls=[f"{ZEN}/TianKampmann2021_CRISPRi.h5ad"], decision="ingest",
         reason="raw integer counts in X; single-guide labels; 437 controls"),
    dict(id="scPerturb_TianKampmann2021_CRISPRa", source="scPerturb v1.4 (Zenodo 13350497)", geo="GSE152988",
         citation="Tian et al., Nat Neurosci 2021", lineage="neurons", modality="CRISPRa",
         urls=[f"{ZEN}/TianKampmann2021_CRISPRa.h5ad"], decision="ingest",
         reason="raw integer counts in X; single-guide labels; 434 controls"),
    dict(id="scPerturb_TianKampmann2019_day7neuron", source="scPerturb v1.4 (Zenodo 13350497)", geo="GSE124703",
         citation="Tian et al., Neuron 2019", lineage="neurons", modality="CRISPRi",
         urls=[f"{ZEN}/TianKampmann2019_day7neuron.h5ad"], decision="ingest",
         reason="raw counts, but scPerturb keeps every guide-called barcode (median ~100 UMI) with mostly 1-UMI guide calls. "
                "Lenient filter (>=1000 UMI, >=500 genes, >=2 guide UMI, nperts==1; 1,270 cells, 110 NTC): only 36% of 11 "
                "targets knocked down (median target log2FC +0.07) -> ambient guide calls, fails on-target gate. Strict filter "
                "(>=2000 UMI, >=800 genes, >=3 guide UMI): 15 NTC cells < 30."),
    dict(id="scPerturb_TianKampmann2019_iPSC", source="scPerturb v1.4 (Zenodo 13350497)", geo="GSE124703",
         citation="Tian et al., Neuron 2019", lineage="iPSC (pluripotent)", modality="CRISPRi",
         urls=[f"{ZEN}/TianKampmann2019_iPSC.h5ad"], decision="excluded",
         reason="undifferentiated iPSCs are pluripotent, not a brain/neural lineage; downloaded and inspected only "
                "(275,708 barcodes, 10,687 controls)"),
    dict(id="scPerturb_SantinhaPlatt2023", source="scPerturb v1.4 (Zenodo 13350497)", citation="Santinha et al. 2023",
         lineage="brain (mouse)", modality="CRISPR-KO in vivo", urls=[f"{ZEN}/SantinhaPlatt2023.h5ad"], decision="excluded",
         reason="mouse"),
    dict(id="scPerturb_other_49_files", source="scPerturb v1.4 (Zenodo 13350497)", citation="various", lineage="non-neural",
         modality="various", urls=["https://zenodo.org/records/13350497"], decision="excluded",
         reason="K562/RPE1/Jurkat/HepG2/A549/MCF7/T cells/monocytes/hESC TF atlas etc.: non-brain lines"),
    dict(id="DragerKampmann2022_scPerturb", source="scPerturb", citation="Drager 2022", lineage="microglia", modality="CRISPRi",
         urls=[], decision="unavailable", reason="not present in scPerturb v1.4 RNA (or ATAC) records"),
    dict(id="Lalli2020_scPerturb", source="scPerturb", citation="Lalli 2020", lineage="neurons", modality="CRISPR",
         urls=[], decision="unavailable", reason="not present in scPerturb v1.4; ingested from GEO GSE142078 instead"),
    # ---- GEO beyond scPerturb ----
    dict(id="GSE142078", source="GEO", citation="Lalli et al., Genome Res 2020", lineage="neurons", modality="CRISPR (LUHMES)",
         urls=[f"{GEO}/GSE142nnn/GSE142078/suppl/GSE142078_RAW.tar"], decision="ingest",
         reason="LUHMES day-8 neurons; per-run mtx + Cell_Guide_Lookup (one guide per cell; Nontargeting controls)"),
    dict(id="GSE284197", source="GEO", citation="Cortical cell-fate TF CRISPRi screen, Nature 2025 (PMID 41565813)",
         lineage="neural_progenitors", modality="CRISPRi",
         urls=[f"{GEO}/GSE284nnn/GSE284197/suppl/GSE284197_screen.h5ad"], decision="ingest",
         reason="primary human fetal cortical radial glia culture; per-cell Gene_target_single; NT controls"),
    dict(id="GSE289235", source="GEO", citation="CRISPRi screen for modifiers of neuronal activity (PMID 42669708)",
         lineage="neurons", modality="CRISPRi",
         urls=["https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8787nnn/GSM8787485/suppl/GSM8787485_EXP224.h5ad"],
         decision="ingest", reason="iPSC-NGN2 neurons day 21; obs guide labels"),
    dict(id="GSE250378", source="GEO", citation="Sun et al. 2024 (Kampmann/Willsey), hcASD CROP-seq", lineage="neural_progenitors",
         modality="CRISPRi", urls=[f"{GEO}/GSE250nnn/GSE250378/suppl/GSE250378_RAW.tar"], decision="ingest",
         reason="NPC differentiation D0/D2/D4; 10X h5ad + guide-PCR h5ad per library"),
    dict(id="GSE272093", source="GEO", citation="Leng et al., Neuron 2024 (iAssembloids)", lineage="neurons", modality="CRISPRi",
         urls=[f"{GEO}/GSE272nnn/GSE272093/suppl/GSE272093_RAW.tar",
               f"{GEO}/GSE272nnn/GSE272093/suppl/GSE272093_sgRNA_assignments.txt.gz"], decision="ingest",
         reason="iNeurons in 2D monoculture vs iAssembloid (neuron+astrocyte+microglia); neuron-enriched libraries"),
    dict(id="GSE311359", source="GEO", citation="MS risk loci Perturb-seq in iPSC microglia (2025)", lineage="microglia",
         modality="CRISPRi", urls=[f"{GEO}/GSE311nnn/GSE311359/suppl/GSE311359_RAW.tar"], decision="ingest",
         reason="iMGL; CRISPR Guide Capture features in mtx; TSS-targeting guides only (enhancer guides excluded)"),
    dict(id="GSE200774", source="GEO", citation="Townsley/Deans et al. (Brennand lab), Nat Commun 2025", lineage="neurons",
         modality="CRISPRa", urls=[f"{GEO}/GSE200nnn/GSE200774/suppl/GSE200774_RAW.tar"], decision="ingest",
         reason="iGLUT D7/D21 ECCITE-seq; GDO guide matrices called in-house"),
    dict(id="GSE319096", source="GEO", citation="Brennand lab NDD-gene CRISPR screen (2026)", lineage="neurons/neural_progenitors",
         modality="CRISPR-KO", urls=[f"{GEO}/GSE319nnn/GSE319096/suppl/GSE319096_RAW.tar"], decision="ingest",
         reason="NPC, iGLUT D7, iGLUT D21, iGABA D36; GDO guide matrices called in-house"),
    dict(id="CHOOSE_Li2023", source="Zenodo 8074791", citation="Li et al., Nature 2023 (CHOOSE)", lineage="organoids",
         modality="CRISPR-KO", urls=["https://zenodo.org/records/8074791"], decision="unavailable",
         reason="counts only inside a 7.4 GB Seurat .rds (CHOOSE_full_dataset_srt.rds); no h5ad/mtx; needs an R/Seurat "
                "conversion step not available in the cellgemma-brain container (metadata.tsv has per-cell gRNA)"),
    dict(id="Fleck2023_Pando", source="Zenodo 7687749", citation="Fleck et al., Nature 2023", lineage="organoids",
         modality="CRISPR-KO", urls=["https://zenodo.org/records/7687749"], decision="unavailable",
         reason="CROP-seq object only as Seurat .rds inside an 18 GB tar.gz; RNA_data.h5ad is the unperturbed timecourse"),
    dict(id="GSE271853", source="GEO", citation="Geschwind lab ASD TF CRISPRi in NPCs (PMID 41611887)", lineage="neural_progenitors",
         modality="CRISPRi", urls=[f"{GEO}/GSE271nnn/GSE271853/suppl/"], decision="unavailable",
         reason="counts only in a 10 GB Seurat v5 .rds; needs R conversion"),
    dict(id="GSE236057", source="GEO", citation="Green et al. 2025, NHA enhancer CRISPRi", lineage="astrocytes", modality="CRISPRi",
         urls=[f"{GEO}/GSE236nnn/GSE236057/suppl/"], decision="excluded",
         reason="high-MOI enhancer screen (up to ~17 guides/cell): no clean single-perturbation cells or guide-free NTC baseline"),
    dict(id="GSE225814", source="GEO", citation="Rummel et al. 2023", lineage="neurons", modality="CRISPRi (enhancers)",
         urls=[f"{GEO}/GSE225nnn/GSE225814/suppl/"], decision="excluded", reason="non-coding regulatory-element targets, not genes"),
    dict(id="GSE292632/GSE270828", source="GEO", citation="NPC non-coding CRISPRi (HARs)", lineage="neural_progenitors",
         modality="CRISPRi (non-coding)", urls=[], decision="excluded", reason="non-coding targets, not genes"),
    dict(id="GSE354698", source="GEO", citation="arrayed TF-iMG screen", lineage="microglia", modality="arrayed CRISPR",
         urls=[], decision="excluded", reason="Seurat .rds only; most target labels masked"),
    dict(id="GSE207099", source="GEO", citation="AD/PSP regulatory regions CROP-seq", lineage="neurons/microglia",
         modality="CRISPRi", urls=[], decision="unavailable", reason="guide assignments only, no count matrices"),
    dict(id="GSE175721", source="GEO", citation="Cakir et al. 2022", lineage="organoids", modality="CRISPRi",
         urls=[], decision="unavailable", reason="GEX-only matrices; no guide features"),
    dict(id="GSE272094", source="GEO", citation="Leng 2024 sister series", lineage="neurons", modality="CRISPRi",
         urls=[], decision="unavailable", reason="no guide data"),
    dict(id="Jin2020_GSE157977", source="GEO", citation="Jin et al., Science 2020", lineage="brain (mouse)",
         modality="in vivo Perturb-seq", urls=[], decision="excluded", reason="mouse"),
    dict(id="GSE249416/GSE274058/GSE218732", source="GEO", citation="in vivo Perturb-seq / SPEAC-seq", lineage="brain (mouse)",
         modality="various", urls=[], decision="excluded", reason="mouse"),
    dict(id="GSE253842", source="GEO", citation="SH-SY5Y screen", lineage="neuroblastoma", modality="CRISPR",
         urls=[], decision="excluded", reason="cancer cell line"),
    dict(id="PerturBase", source="http://www.perturbase.cn", citation="PerturBase", lineage="-", modality="-",
         urls=["http://www.perturbase.cn"], decision="excluded",
         reason="human neural entries (Tian 2019/2021, Lalli 2020, teratoma) link back to GEO/scPerturb; nothing new"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--index", type=Path, default=Path("results/multilineage_cohort_index.json"))
    ap.add_argument("--out", type=Path, default=Path("results/dataset_catalog.json"))
    args = ap.parse_args()
    idx = json.loads(args.index.read_text(encoding="utf-8"))
    cohorts = idx["cohorts"]
    gaps = idx.get("parse_gaps", [])
    import pandas as pd

    qc = pd.read_csv(args.index.parent / "multilineage_qc_summary.csv")
    tq = qc[(qc["target"] != "Non-Targeting") & qc["passed_min_cells"].astype(bool)]

    def cohorts_for(c: dict) -> list:
        keys = {c["id"], c.get("geo", "")} - {""}
        return [k for k in cohorts if k.get("source_key") in keys or (k["geo_accession"] in keys and not k.get("source_key"))]

    out = []
    for c in CANDIDATES:
        rec = dict(c)
        built = cohorts_for(c) if c["decision"] == "ingest" else []
        g_all = [x for x in gaps if x.get("geo_accession") in (c["id"], c.get("geo")) or x.get("source") == c["id"]]
        if c["id"].startswith("scPerturb_"):  # scPerturb files share a GEO id with the guide-less GEO h5 files
            g_all = [x for x in g_all if x.get("source") == c["id"]]
        if c["decision"] == "ingest":
            sub = [{"cohort_id": x.get("cohort_id", x.get("file", "")), "reason": x.get("reason")} for x in g_all
                   if "Insufficient NTC cells: 0 < 30" not in str(x.get("reason"))]
            if sub:
                rec["excluded_subcohorts"] = sub
            if built:
                ids = [k["cohort_id"] for k in built]
                t = tq[tq["cohort_id"].isin(ids)]
                rec.update(status="ingested", cohorts=ids, lineages=sorted({k["lineage"] for k in built}),
                           cells=int(sum(k["n_cells_used"] for k in built)), ntc_cells=int(sum(k["n_ntc"] for k in built)),
                           targets=int(t["target"].nunique()), cohort_target_pairs=int(len(t)),
                           active_targets_fdr05_ge100=int(t[t["n_sig_fdr05"] >= 100]["target"].nunique()))
            else:
                g = [x for x in gaps if x.get("geo_accession") in (c["id"], c.get("geo")) or x.get("source") == c["id"]]
                rec.update(status="excluded", reason=f"{c['reason']} | build produced 0 cohorts: "
                           + "; ".join(str(x.get("reason")) for x in g)[:800])
        else:
            rec["status"] = c["decision"]
        rec.pop("decision")
        out.append(rec)
    args.out.write_text(json.dumps({"generated": "2026-12-02", "inclusion_criteria": [
        "human only (HGNC symbols); no mouse, no non-brain cancer lines",
        "public direct download (no login)", "per-cell perturbation labels + >=30 NTC/vehicle cells and >=30 cells/perturbation",
        "raw UMI counts verified (integer X or counts layer) before log1p-CP10k"], "datasets": out}, indent=2), encoding="utf-8")
    from collections import Counter

    print(Counter(r["status"] for r in out))
    print(f"[done] {args.out}")


if __name__ == "__main__":
    main()
