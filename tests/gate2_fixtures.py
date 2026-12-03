"""Synthetic cohorts and a synthetic-outcome Gate 2 run root for unit and end-to-end tests.

Everything here is synthetic: outcomes, priors, generations and adapters are random or derived from random inputs,
and every lock written here is flagged ``synthetic_outcomes: true`` so the scorer can never treat it as a real lock
(docs/gate2_design.md Section 6.7). Real assets are used only where a test says so and skips without them.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cellgemma_brain import gate2 as G  # noqa: E402
from cellgemma_brain import gate2_audit as GA  # noqa: E402

DEV = ROOT / "cache" / "dev"
TOKENIZER = DEV / "tokenizer"
K562_DIR = DEV / "cellgemma_assets"
SCREENER_ASSETS = Path(os.environ.get("CELLGEMMA_MICROGLIA_EVAL", ROOT.parent / "cellgemma-microglia-eval")) / "data" / "cellgemma_assets"
SANITY_TASKS = ROOT / "data" / "sanity" / "sanity_tasks.jsonl"

GENES = [f"G{i:03d}" for i in range(60)]
EOS = [1, 106]

# (cohort_id, accession, lineage, modality, targets)
LAYOUT = [
    ("MG1_a", "GSE335887", "microglia", "CRISPRi", ["T1", "T2", "T3", "SHARED1"]),
    ("MG1_b", "GSE335887", "microglia", "CRISPRi", ["T1", "T4", "T5"]),
    ("MGA", "GSE311359", "microglia", "CRISPRi", ["T6", "T7", "SHARED1"]),
    ("BV", "GSE289721", "microglia", "CRISPRi", list(G.B_TARGETS)),
    ("BP", "GSE289721", "microglia", "CRISPRi", list(G.B_TARGETS)),
    ("AST_V", "GSE182308", "astrocytes", "CRISPRi", ["T8", "T9", "SHARED2"]),
    ("AST_I", "GSE182308", "astrocytes", "CRISPRi", ["T8", "T9", "SHARED2"]),
    ("NEU", "GSE289235", "neurons", "CRISPRi", ["T10", "T11", "SHARED2"]),
    ("TIAN_I", "GSE152988", "neurons", "CRISPRi", ["T12", "T13", "SHARED1", "INPP5D"]),
    ("TIAN_A", "GSE152988", "neurons", "CRISPRa", ["T14", "T15"]),
    ("NPC", "GSE250378", "neural_progenitors", "CRISPRi", ["T16", "T17", "T10"]),
    ("KO", "GSE319096", "neurons", "CRISPR-KO", ["T18", "T16"]),
    ("QUAR", "GSE272093", "neurons", "CRISPRi", ["T19", "T1"]),
    ("AUD", "GSE142078", "neurons", "CRISPRi", ["T20"]),
]
# deterministic activity for every outer test cohort; B's union of actives is exactly INPP5D, MS4A6A, RABEP1
N_SIG = {
    "BV": {"INPP5D": 150, "MS4A6A": 160},
    "BP": {"INPP5D": 250, "MS4A6A": 150, "RABEP1": 170},
    "MGA": {"T6": 150, "T7": 220},
    "AST_V": {"T8": 150, "SHARED2": 300},
    "AST_I": {"T9": 180},
    "NEU": {"T10": 140, "T11": 260},
}


def panel_for(cid: str, rng) -> list:
    """Unequal and permuted gene panels: subsets and non-sorted orders exercise symbol-based alignment."""
    if cid == "NEU":
        return list(rng.permutation(GENES[:50]))
    if cid == "NPC":
        return list(reversed(GENES))
    if cid == "MG1_b":
        return GENES[10:]
    return list(GENES)


def make_cohorts(seed: int = 0, varied_panels: bool = False) -> Dict[str, G.Cohort]:
    rng = np.random.default_rng(seed)
    out = {}
    for cid, acc, lin, mod, targets in LAYOUT:
        n = len(targets)
        genes = panel_for(cid, rng) if varied_panels else list(GENES)
        ntc = np.abs(rng.normal(1.0, 0.5, len(genes))).astype(np.float32)
        ntc[:3] = 0.0
        lfc = rng.normal(0, 0.3, (n, len(genes))).astype(np.float32)
        fdr = rng.uniform(0, 0.2, (n, len(genes))).astype(np.float32)
        if cid in N_SIG:
            n_sig = np.array([N_SIG[cid].get(t, 20) for t in targets])
        else:
            n_sig = rng.choice([20, 150, 250], size=n)
        out[cid] = G.Cohort(cohort_id=cid, accession=acc, lineage=lin, modality=mod, condition="c", genes=genes,
                            ntc=ntc, targets=list(targets), raw_targets=list(targets), lfc=lfc, fdr=fdr,
                            n_sig=n_sig, n_cells=np.full(n, 50), n_ntc=100)
    return out


def load_script(name: str):
    path = ROOT / "scripts" / "gate2" / name
    spec = importlib.util.spec_from_file_location(f"gate2_script_{name[:-3]}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeTok:
    """Whitespace tokenizer: enough for token budgets on 60-gene synthetic panels."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def write_assets(d: Path, genes=GENES) -> Path:
    import torch
    from safetensors.torch import save_file

    from cellgemma_brain.cellgemma_core import ExpressionDecoder

    (d / "decoders" / "k562").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    dec = ExpressionDecoder(12, [32, 32, 32])
    save_file({k: v.detach().clone().contiguous() for k, v in dec.state_dict().items()}, str(d / "decoders/k562/model.safetensors"))
    (d / "decoders/k562/config.json").write_text(json.dumps({"input_dim": 12, "hidden_dims": [32, 32, 32]}))
    rng = np.random.default_rng(1)
    (d / "decoders/k562/mean_delta_global.json").write_text(json.dumps({g: float(rng.normal(0, 0.1)) for g in genes}))
    kg = {f"T{i}": f"T{i} regulates transcription and signalling pathway {i % 4}" for i in range(1, 21)}
    kg.update({t: f"{t} immune receptor signalling" for t in G.B_TARGETS})
    (d / "kg_sentences.json").write_text(json.dumps(kg))
    return d


def write_snapshot(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"model_type": "synthetic"}))
    (d / "tokenizer.json").write_text(json.dumps({"synthetic": True}))
    (d / "tokenizer_config.json").write_text(json.dumps({"synthetic": True}))
    return d


def synthetic_text(rng, vocab: list, k: int, n_invalid: int = 0) -> str:
    gs = rng.choice(len(vocab), size=min(k, len(vocab)), replace=False) if k else []
    words = [("+" if i % 2 == 0 else "-") + vocab[g] for i, g in enumerate(gs)]
    words += ["junk"] * n_invalid
    return " ".join(words)


def write_adapter(run_root: Path, fit_id: str, ident: dict) -> str:
    d = GA.adapter_dir(run_root, fit_id)
    d.mkdir(parents=True, exist_ok=True)
    payload = G.sha256_text(f"synthetic adapter {fit_id}").encode()
    (d / "adapter_model.safetensors").write_bytes(payload)
    write_adapter_config(d)
    sha = G.sha256_file(d / "adapter_model.safetensors")
    dg = GA.adapter_digest(d)
    lr = G.lr_sequence()
    meta = {"fit_id": fit_id, "debug": False, "n_updates": G.N_UPDATES, "selection": f"epoch {G.N_EPOCHS} checkpoint",
            "adapter_sha256": sha, "adapter_config_sha256": dg["adapter_config_sha256"], "adapter_digest": dg["digest"],
            "epoch_adapter_sha256": {"1": "x" * 64, "2": "y" * 64, "3": sha},
            "lineage": GA.expected_lineage(run_root, fit_id, ident),
            "history": [{"update": u, "lr": lr[u - 1], "loss": 1.0} for u in range(1, G.N_UPDATES + 1)],
            "adam_moments_fp32": True}
    (d / "train_meta.json").write_text(json.dumps(meta))
    (d / "DONE").write_text("ok")
    return dg["digest"]


def write_adapter_config(d: Path, **override) -> None:
    """The adapter_config.json PEFT 0.22 writes for the locked configuration (defaults for every other field)."""
    cfg = {**GA.LORA_CONFIG, "alpha_pattern": {}, "rank_pattern": {}, "use_rslora": False, "use_dora": False,
           "modules_to_save": None, "layers_to_transform": None, "fan_in_fan_out": False, "inference_mode": True,
           "init_lora_weights": True, "base_model_name_or_path": None, "peft_version": "0.22.0", **override}
    (Path(d) / "adapter_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True))


def write_generations(run_root: Path, ident: dict, assets_dir: Path, split_c_assets: Path = None,
                      split_c_reference: bool = True) -> None:
    g08 = load_script("08_generate.py")
    manifest = json.loads((run_root / "lock" / "manifest.json").read_text())
    inv = GA.expected_inventory(manifest)
    vocab = GA.brain_vocab(run_root / "lock")
    ref = json.loads((ROOT / "data" / "sanity" / "gate1_sherlock_reference.json").read_text())["records"]
    for gen, sets in GA.expected_generator_sets(manifest).items():
        canon, sha, errs = GA.resolve_generator(run_root, gen, ident)
        assert not errs, errs
        identity = GA.record_identity(gen, canon, sha, ident, EOS)
        for sid in sets:
            if sid == "split_c":
                if split_c_assets is None:
                    continue
                prompts, errs = GA.split_c_prompts(manifest, SANITY_TASKS)
                assert not errs, errs
            else:
                prompts, errs = GA.verify_prompt_file(run_root, sid, inv[sid])
                assert not errs, errs
            out = run_root / "generations" / gen / f"{sid}.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w") as f:
                for rid, p in sorted(prompts.items()):
                    rng = np.random.default_rng(G.stable_seed(gen, rid))
                    if sid == "split_c":
                        genes = GA.split_c_vocab(split_c_assets, p["decoder"])
                        ve = ({g: i for i, g in enumerate(genes)}, G.vocab_digest(genes))
                        txt = ref[rid]["raw_output"] if split_c_reference else synthetic_text(rng, genes, 30)
                        temp = float(p["temperature"])
                    else:
                        ve = vocab[p["cohort_id"]]
                        k = 0 if (p["is_ntc"] and gen != GA.FROZEN) else (12 if gen == GA.FROZEN else 8)
                        txt = synthetic_text(rng, sorted(ve[0]), k, n_invalid=int(rng.integers(0, 2)) if k else 0)
                        temp = 0.0
                    n_gen = min(2 * len(txt.split()), G.MAX_NEW_TOKENS - 1)
                    f.write(json.dumps(g08.make_record(p, temp, txt, True, n_gen, 100, identity, ve)) + "\n")


def link_split_c_assets(assets: Path, src: Path = SCREENER_ASSETS) -> Path:
    """Add the real Gate 1 Split C vocabularies (controls_sample.json, parse and tahoe decoders) to synthetic assets."""
    (assets / "controls_sample.json").symlink_to(src / "controls_sample.json")
    for dec in ("parse", "tahoe"):
        (assets / "decoders" / dec).symlink_to(src / "decoders" / dec)
    return assets


def build_synthetic_run(tmp: Path, mode: str = "2fold", with_split_c: bool = False, varied_panels: bool = True) -> dict:
    """Lock (05 write_lock), identity, examples (06 main), plan, adapters and generations for a synthetic run."""
    s05, s06 = load_script("05_lock_data.py"), load_script("06_build_examples.py")
    run = tmp / "run"
    assets = write_assets(tmp / "assets")
    if with_split_c:
        link_split_c_assets(assets)
    snap = write_snapshot(tmp / "snapshot")
    cohorts = make_cohorts(varied_panels=varied_panels)
    specs = G.build_fit_specs(cohorts, mode)
    lock = run / "lock"
    s05.fresh_run_root(run)
    s05.write_lock(lock, cohorts, specs, mode, SANITY_TASKS, synthetic_outcomes=True, extra={})
    ident = GA.build_run_identity(ROOT, mode, snap, assets, lock / "manifest.json", SANITY_TASKS,
                                  synthetic_outcomes=True, eos_ids=EOS)
    G.atomic_write_json(lock / "run_identity.json", ident)
    s06.main(["--run-root", str(run), "--assets-dir", str(assets), "--tokenizer", str(snap)], tok=FakeTok())
    load_script("plan_jobs.py").main(["--run-root", str(run)])
    for fid in json.loads((run / "examples" / "summary.json").read_text())["unique_trainings"]:
        write_adapter(run, fid, ident)
    write_generations(run, ident, assets, split_c_assets=assets if with_split_c else None)
    return {"run": run, "assets": assets, "snapshot": snap, "ident": ident, "cohorts": cohorts}
