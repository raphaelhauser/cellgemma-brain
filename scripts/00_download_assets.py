"""Download Hugging Face CellGemma model/assets and GEO brain Perturb-seq datasets (run on a machine with internet access)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import requests
from huggingface_hub import hf_hub_download, snapshot_download

MODEL_ID = "google/cellgemma-e4b"

CELLGEMMA_FILES = [
    "controls_sample.json",
    "kg_sentences.json",
    "decoders/k562/config.json",
    "decoders/k562/model.safetensors",
    "decoders/k562/mean_delta_global.json",
    "decoders/tahoe/config.json",
    "decoders/tahoe/model.safetensors",
    "decoders/tahoe/mean_delta_global.json",
    "decoders/parse/config.json",
    "decoders/parse/model.safetensors",
    "decoders/parse/mean_delta_global.json",
]

GEO_FILES: Dict[str, List[tuple[str, str]]] = {
    "GSE335887": [
        ("GSE335887_iTF_processed_merged_crop.h5ad", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE335nnn/GSE335887/suppl/GSE335887_iTF_processed_merged_crop.h5ad"),
        ("GSE335887_iMG_processed_cite_crop.h5mu", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE335nnn/GSE335887/suppl/GSE335887_iMG_processed_cite_crop.h5mu"),
        ("GSE335887_iTF_processed_cite_crop.h5mu", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE335nnn/GSE335887/suppl/GSE335887_iTF_processed_cite_crop.h5mu"),
    ],
    "GSE178317": [
        ("GSE178317_RAW.tar", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE178nnn/GSE178317/suppl/GSE178317_RAW.tar"),
    ],
    "GSE289721": [
        ("GSE289721_feature_ref4.csv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE289nnn/GSE289721/suppl/GSE289721_feature_ref4.csv.gz"),
        ("GSE289721_RAW.tar", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE289nnn/GSE289721/suppl/GSE289721_RAW.tar"),
    ],
    "GSE182308": [
        ("GSE182308_RAW.tar", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE182nnn/GSE182308/suppl/GSE182308_RAW.tar"),
    ],
    "GSE152988": [
        ("GSE152988_RAW.tar", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE152nnn/GSE152988/suppl/GSE152988_RAW.tar"),
    ],
}

MICROGLIA_ACCESSIONS = ["GSE335887", "GSE178317", "GSE289721"]
ALL_ACCESSIONS = MICROGLIA_ACCESSIONS + ["GSE182308", "GSE152988"]

# scPerturb (Peidli et al., Nat. Methods 2024) Zenodo concept 7041848 -> latest version v1.4 = record 13350497
# (checked 2026-12-02). Only human neural datasets; md5 is verified against the Zenodo file checksum.
# Excluded from this record (see results/dataset_catalog.json): SantinhaPlatt2023 (mouse brain in vivo) and all
# non-neural cell lines (K562, RPE1, Jurkat, HepG2, A549, MCF7, T cells, ...).
SCPERTURB_RECORD = "13350497"
SCPERTURB_DATASETS = [
    "TianKampmann2021_CRISPRi",   # GSE152988 iPSC-neurons, CRISPRi (GEO h5 files carry no guide features)
    "TianKampmann2021_CRISPRa",   # GSE152988 iPSC-neurons, CRISPRa
    "TianKampmann2019_day7neuron",  # GSE124703 day-7 iPSC-neurons, CRISPRi
    "TianKampmann2019_iPSC",      # GSE124703 undifferentiated iPSCs (inspected; excluded from the neural bench)
]
EXTRA_FILES: Dict[str, List[tuple[str, str]]] = {
    f"scPerturb_{name}": [(f"{name}.h5ad", f"https://zenodo.org/records/{SCPERTURB_RECORD}/files/{name}.h5ad?download=1")]
    for name in SCPERTURB_DATASETS
}
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series"
# Human neural Perturb-seq / CROP-seq GEO series beyond the Gate 1 set (discovered 2026-12-02; see
# results/dataset_catalog.json for the full candidate list incl. excluded/unavailable ones).
EXTRA_FILES.update({
    "GSE284197": [  # primary human fetal cortical radial glia CRISPRi (44 TFs), Nature 2025
        ("GSE284197_screen.h5ad", f"{GEO}/GSE284nnn/GSE284197/suppl/GSE284197_screen.h5ad"),
        ("GSE284197_feature_ref.csv.gz", f"{GEO}/GSE284nnn/GSE284197/suppl/GSE284197_feature_ref.csv.gz"),
    ],
    "GSE289235": [  # iPSC-NGN2 neurons CRISPRi, neuronal-activity modifiers
        ("GSM8787485_EXP224.h5ad",
         "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8787nnn/GSM8787485/suppl/GSM8787485_EXP224.h5ad"),
    ],
    "GSE142078": [  # Lalli 2020 LUHMES neurons, ASD genes
        ("GSE142078_RAW.tar", f"{GEO}/GSE142nnn/GSE142078/suppl/GSE142078_RAW.tar"),
    ],
    "GSE250378": [  # Sun 2024 hcASD CRISPRi CROP-seq in NPC->neuron differentiation (D0/D2/D4)
        ("GSE250378_RAW.tar", f"{GEO}/GSE250nnn/GSE250378/suppl/GSE250378_RAW.tar"),
    ],
    "GSE272093": [  # Leng 2024 iNeuron monoculture / iAssembloid CRISPRi CROP-seq
        ("GSE272093_RAW.tar", f"{GEO}/GSE272nnn/GSE272093/suppl/GSE272093_RAW.tar"),
        ("GSE272093_sgRNA_assignments.txt.gz", f"{GEO}/GSE272nnn/GSE272093/suppl/GSE272093_sgRNA_assignments.txt.gz"),
    ],
    "GSE311359": [  # iPSC microglia (iMGL) CRISPRi Perturb-seq of MS risk loci
        ("GSE311359_RAW.tar", f"{GEO}/GSE311nnn/GSE311359/suppl/GSE311359_RAW.tar"),
    ],
    "GSE200774": [  # Brennand lab iGLUT neurons CRISPRa ECCITE-seq (SCZ eGenes)
        ("GSE200774_RAW.tar", f"{GEO}/GSE200nnn/GSE200774/suppl/GSE200774_RAW.tar"),
    ],
    "GSE319096": [  # Brennand lab NDD-gene CRISPR-KO in NPC / iGLUT / iGABA
        ("GSE319096_RAW.tar", f"{GEO}/GSE319nnn/GSE319096/suppl/GSE319096_RAW.tar"),
        ("GSE319096_feature_README.txt", f"{GEO}/GSE319nnn/GSE319096/suppl/GSE319096_feature_README.txt"),
    ],
})
EXPANDED_KEYS = list(EXTRA_FILES)


def zenodo_md5(record: str, key: str) -> Optional[str]:
    """Return the md5 Zenodo publishes for one file of a record (None if the API is unreachable)."""
    try:
        r = requests.get(f"https://zenodo.org/api/records/{record}", timeout=60)
        r.raise_for_status()
        for f in r.json().get("files", []):
            if f.get("key") == key and str(f.get("checksum", "")).startswith("md5:"):
                return f["checksum"].split(":", 1)[1]
    except Exception as exc:  # best effort; sha256 is still recorded
        print(f"[warn] zenodo checksum lookup failed for {key}: {exc}")
    return None


def md5_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk_size), b""):
            h.update(b)
    return h.hexdigest()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_url(url: str, dest: Path) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    head_len = None
    try:
        r_head = requests.head(url, allow_redirects=True, timeout=30)
        if r_head.ok and r_head.headers.get("Content-Length"):
            head_len = int(r_head.headers["Content-Length"])
    except Exception:
        pass

    if dest.exists() and head_len is not None and dest.stat().st_size == head_len:
        print(f"[skip] {dest.name} already complete ({head_len / 1e6:.1f} MB)")
        return {
            "url": url,
            "path": str(dest),
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }

    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    size = 0
    print(f"[download] {url} -> {dest}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                h.update(chunk)
                size += len(chunk)
    tmp.replace(dest)
    digest = h.hexdigest()
    print(f"[ok] {dest.name}: {size / 1e6:.1f} MB | sha256={digest[:16]}...")
    return {"url": url, "path": str(dest), "size_bytes": size, "sha256": digest}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download HF CellGemma assets and GEO Perturb-seq data.")
    default_root = Path(os.environ.get("SCRATCH", ".")) / "cellgemma-brain" / "data" if os.environ.get("SCRATCH") else Path("data")
    parser.add_argument("--data-root", type=Path, default=default_root)
    parser.add_argument("--hf-home", type=Path, default=None)
    parser.add_argument("--datasets", choices=["microglia", "all", "expanded"], default="microglia",
                        help="expanded = all GEO accessions + scPerturb human neural h5ad files (EXTRA_FILES)")
    parser.add_argument("--only", nargs="*", default=None,
                        help="Restrict downloads to these accession / EXTRA_FILES keys (e.g. scPerturb_TianKampmann2021_CRISPRi)")
    parser.add_argument("--skip-hf", action="store_true", help="Skip all Hugging Face downloads (assets already cached).")
    parser.add_argument("--skip-model", action="store_true", help="Skip downloading full CellGemma model weights.")
    args = parser.parse_args()

    if args.hf_home is not None:
        os.environ["HF_HOME"] = str(args.hf_home)

    assets_dir = args.data_root / "cellgemma_assets"
    raw_dir = args.data_root / "raw"
    assets_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict = {"model_id": MODEL_ID, "datasets": args.datasets, "cellgemma_assets": [], "geo": {}}

    model_snapshot_dir = None
    if not args.skip_model and not args.skip_hf:
        print(f"[hf] Caching full {MODEL_ID} snapshot (HF_HOME={os.environ.get('HF_HOME', 'default')})...")
        model_snapshot_dir = snapshot_download(repo_id=MODEL_ID)
        print(f"[hf] Model snapshot cached at: {model_snapshot_dir}")
        manifest["model_snapshot_dir"] = model_snapshot_dir

    for rel in ([] if args.skip_hf else CELLGEMMA_FILES):
        local = hf_hub_download(repo_id=MODEL_ID, filename=rel, local_dir=str(assets_dir))
        p = Path(local)
        manifest["cellgemma_assets"].append(
            {"filename": rel, "path": str(p), "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
        )

    accessions = MICROGLIA_ACCESSIONS if args.datasets == "microglia" else ALL_ACCESSIONS
    extra_keys = EXPANDED_KEYS if args.datasets == "expanded" else []
    if args.only is not None:
        unknown = set(args.only) - set(GEO_FILES) - set(EXTRA_FILES)
        if unknown:
            raise SystemExit(f"unknown --only keys: {sorted(unknown)}")
        accessions = [a for a in ALL_ACCESSIONS if a in args.only]
        extra_keys = [k for k in EXTRA_FILES if k in args.only]
    for acc in accessions:
        manifest["geo"][acc] = []
        for fname, url in GEO_FILES[acc]:
            rec = download_url(url, raw_dir / acc / fname)
            manifest["geo"][acc].append(rec)

    manifest["extra"] = {}
    for key in extra_keys:
        manifest["extra"][key] = []
        for fname, url in EXTRA_FILES[key]:
            dest = raw_dir / key / fname
            rec = download_url(url, dest)
            if key.startswith("scPerturb_"):
                want = zenodo_md5(SCPERTURB_RECORD, fname)
                got = md5_file(dest)
                rec["md5"] = got
                rec["md5_zenodo"] = want
                if want is not None and want != got:
                    dest.unlink()
                    raise RuntimeError(f"md5 mismatch for {fname}: zenodo={want} local={got} (deleted; rerun)")
                print(f"[md5] {fname}: {got} ({'verified' if want else 'unverified'})")
            manifest["extra"][key].append(rec)

    # A partial (--only / --skip-hf) run must not clobber the full manifest that GPU jobs read.
    partial = args.only is not None or args.skip_hf
    manifest_path = args.data_root / ("download_manifest_extra.json" if partial else "download_manifest.json")
    tmp_path = manifest_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp_path, manifest_path)  # atomic: concurrent readers (GPU jobs) never see a partial file
    print(f"[done] Download manifest written to {manifest_path}")


if __name__ == "__main__":
    main()
