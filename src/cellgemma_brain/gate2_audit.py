"""Gate 2 provenance and integrity layer (docs/gate2_design.md Section 6.7).

One implementation, shared by every numbered step in ``scripts/gate2/`` and by the unit tests, of:

* the **run identity**: code digest, design digest, data lock, branch, model snapshot, tokenizer and its EOS IDs,
  assets, Split C inputs (tasks, the IFNG truth file, the saved Gate 1 cluster parity reference and the parse
  vocabulary), generation configuration and training schedule, sealed in ``lock/run_identity.json`` by 05 and
  re-verified by every later step;
* **checkpoint lineage**: the schedule, examples, fit exclusions, update count (96), applied LR sequence and
  epoch-3 digest each production adapter must carry, plus verified training aliases; the canonical adapter digest
  covers ``adapter_model.safetensors`` AND ``adapter_config.json``, whose LoRA parameters must equal the lock;
* the **expected generation inventory**, derived from the lock manifest alone (never from producer outputs);
* **generation-record validation**: exact 1-to-1 ID sets, prompt bytes (unwrapped and wrapped), generator identity,
  canonical fit, adapter and base-snapshot digests, tokenizer, panel, decoding configuration and completion status,
  with every list **reparsed from raw text**;
* the **prediction seal** written once, before evaluation outcomes are opened or hashed; a retry must reproduce
  it byte for byte;
* the **authoritative preflight record**, rewritten atomically on every attempt (pass, fail or crash).

Every ``validate_*`` / ``verify_*`` function returns a list of human-readable errors; callers convert any error into
an abort (producers) or an ``INVALID`` verdict (the scorer) before outcomes are read.
"""

from __future__ import annotations

import contextlib
import functools
import io
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from cellgemma_brain import gate2 as G
from cellgemma_brain.cellgemma_core import parse_genes, wrap_gemma4_turn

SCHEMA = 3
CODE_FILES = (
    "src/cellgemma_brain/gate2.py",
    "src/cellgemma_brain/gate2_audit.py",
    "src/cellgemma_brain/cellgemma_core.py",
    "src/cellgemma_brain/geo_parsers.py",
    "scripts/gate2/05_lock_data.py",
    "scripts/gate2/06_build_examples.py",
    "scripts/gate2/07_train_lora.py",
    "scripts/gate2/08_generate.py",
    "scripts/gate2/09_fit_decoders_and_ridge.py",
    "scripts/gate2/10_score_gate2.py",
    "scripts/gate2/plan_jobs.py",
    "scripts/02b_sanity_check_runner.py",
    "slurm/gate2_task.sh",
    "slurm/submit_gate2.sh",
)
DESIGN_FILE = "docs/gate2_design.md"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model",
                   "chat_template.jinja", "chat_template.json")
TOP_P, TOP_K = 0.95, 64  # Gate 1 runner sampling settings (scripts/02_run_gate1.py)
FROZEN = "frozen"
FINISH_REASONS = ("stop", "length")
STATUSES = ("ok", "empty_stop", "truncated")
HEX64 = re.compile(r"^[0-9a-f]{64}$")

# Locked PEFT configuration (docs/gate2_design.md Section 2.2). 07 builds the adapter from it and every consumer
# requires the saved adapter_config.json to carry exactly these values.
LORA_TARGET_REGEX = r".*\blayers\.\d+\.self_attn\.(q_proj|o_proj)"
LORA_CONFIG = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
               "bias": "none", "target_modules": LORA_TARGET_REGEX}
# Every other behavior, scaling, layer or initialization field PEFT writes, with the exact value the locked adapter
# must carry (the PEFT LoraConfig default). A key absent from adapter_config.json takes this default when PEFT loads
# it, so absence is accepted; a present key must equal its value exactly (type-strict: 0 is not None, 0 is not False).
LORA_EXPECTED_DEFAULTS = {
    "init_lora_weights": True, "layers_to_transform": None, "layers_pattern": None, "use_rslora": False,
    "use_dora": False, "rank_pattern": {}, "alpha_pattern": {}, "modules_to_save": None, "fan_in_fan_out": False,
    "megatron_config": None, "megatron_core": "megatron.core", "layer_replication": None, "lora_bias": False,
    "trainable_token_indices": None, "exclude_modules": None, "target_parameters": None, "use_qalora": False,
    "qalora_group_size": 16, "alora_invocation_tokens": None, "loftq_config": {}, "eva_config": None,
    "corda_config": None, "arrow_config": None, "astra_config": None, "kasa_config": None, "lora_ga_config": None,
    "monteclora_config": None, "velora_config": None, "use_bdlora": None, "ensure_weight_tying": False,
}
# Bookkeeping fields that never change the adapter's computation.
LORA_INFORMATIONAL_FIELDS = ("base_model_name_or_path", "revision", "peft_version", "inference_mode", "auto_mapping")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")

# The complete check inventory Step 07 emits in preflight.json. Submission (slurm/submit_gate2.sh, which reads this
# tuple from this file's source without importing it) and scoring (10_score_gate2.py) require exactly this key set,
# every value True. Step 07 asserts that the checks it emits are exactly this tuple.
REQUIRED_PREFLIGHT_CHECKS = (
    "finite_loss_and_grads", "adam_moments_fp32_after_step", "lr_first_update", "resume_equivalence",
    "same_gpu_base_vs_adapter_disabled_token_parity", "save_reload_identical", "adapter_config_locked",
    "q_o_counts", "timing_projection_finite",
)
N_FIT_SPECS = {"2fold": 13, "7030": 9}

# Per-target held-out activity (n_sig_fdr05, active flag) lives only on the scoring side; the shared manifest keeps
# its digest and cohort-level aggregates. Read only by Step 10, after the prediction seal.
TARGET_ACTIVITY_FILE = "scoring/target_activity.json"

# Prep inputs Step 05 reads from results/ (staged and SHA-256 verified by slurm/stage_from_local.sh).
PREP_INPUTS = {"catalog": "results/dataset_catalog.json", "lineage_index": "results/multilineage_cohort_index.json"}

# Split C inputs bound by the run identity (relative to the repository root).
SPLIT_C_INPUTS = {"sanity_tasks": "data/sanity/sanity_tasks.jsonl",
                  "sanity_ground_truth": "data/sanity/sanity_ground_truth.json",
                  "sanity_reference": "data/sanity/gate1_sherlock_reference.json",
                  "parse_vocab": "data/sanity/parse_vocab.json"}


# ----------------------------------------------------------------------------------------------
# Digests
# ----------------------------------------------------------------------------------------------
def code_digest(root: Path) -> dict:
    files = {rel: G.sha256_file(Path(root) / rel) for rel in CODE_FILES}
    return {"files": files, "combined": G.sha256_text("".join(f"{k}\t{v}\n" for k, v in sorted(files.items())))}


def design_digest(root: Path) -> str:
    return G.sha256_file(Path(root) / DESIGN_FILE)


def source_rev(root: Path) -> dict:
    """Informational git revision (the binding identity is ``code_digest``). cluster copies carry GATE2_SOURCE_REV."""
    try:
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"git_sha": sha, "dirty": dirty, "source": "git"}
    except (OSError, subprocess.CalledProcessError):
        p = Path(root) / "GATE2_SOURCE_REV"
        if p.exists():
            return {**json.loads(p.read_text()), "source": "GATE2_SOURCE_REV"}
        return {"git_sha": None, "dirty": None, "source": "unavailable"}


def file_digest_entry(path: Path) -> str:
    """HF hub snapshots symlink each file to a content-addressed blob; LFS blobs are named by their SHA-256."""
    if path.is_symlink():
        tgt = Path(os.readlink(path)).name
        if HEX64.match(tgt):
            return tgt
    return G.sha256_file(path)


def snapshot_digest(model_dir: Path) -> dict:
    """Digest of every file in a local model snapshot (weights, config, tokenizer)."""
    model_dir = Path(model_dir)
    files = {}
    for p in sorted(model_dir.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            files[str(p.relative_to(model_dir))] = file_digest_entry(p)
    assert files, f"empty model snapshot {model_dir}"
    return {"digest": G.sha256_text("".join(f"{k}\t{v}\n" for k, v in files.items())), "n_files": len(files),
            "snapshot_name": model_dir.name, "tokenizer_sha256": tokenizer_digest(model_dir)}


def tokenizer_digest(model_dir: Path) -> str:
    parts = []
    for name in TOKENIZER_FILES:
        p = Path(model_dir) / name
        if p.exists():
            parts.append(f"{name}\t{G.sha256_file(p)}\n")
    assert parts, f"no tokenizer files in {model_dir}"
    return G.sha256_text("".join(parts))


@functools.lru_cache(maxsize=16)
def _split_c_vocab(assets_dir: str, dec: str, stamp: tuple) -> Tuple[str, ...]:
    p = Path(assets_dir) / "controls_sample.json"
    if p.exists():
        controls = json.loads(p.read_text(encoding="utf-8"))
        if dec in controls:
            return tuple(g.upper() for g in controls[dec]["genes"])
    md = json.loads((Path(assets_dir) / "decoders" / dec / "mean_delta_global.json").read_text(encoding="utf-8"))
    return tuple(k.upper() for k in md.keys())


def split_c_vocab(assets_dir: Path, dec: str) -> List[str]:
    """Identical to 02b_sanity_check_runner.decoder_vocab (controls_sample.json, else mean_delta_global keys)."""
    stamp = tuple((f, os.stat(Path(assets_dir) / f).st_mtime_ns) for f in
                  ("controls_sample.json", f"decoders/{dec}/mean_delta_global.json") if (Path(assets_dir) / f).exists())
    return list(_split_c_vocab(str(Path(assets_dir).resolve()), dec, stamp))


def assets_digest(assets_dir: Path, split_c: bool = True) -> dict:
    out = {rel: G.sha256_file(Path(assets_dir) / rel) for rel in
           ("kg_sentences.json", "decoders/k562/model.safetensors", "decoders/k562/config.json",
            "decoders/k562/mean_delta_global.json")}
    if split_c:
        out["split_c_vocab"] = {d: G.vocab_digest(split_c_vocab(assets_dir, d)) for d in G.SPLIT_C_VOCAB_SHA256}
    return out


def eos_token_ids(tok) -> List[int]:
    """Terminator IDs, identical to the Gate 1 runner (scripts/02_run_gate1.py eos_token_ids)."""
    ids: List[int] = []
    for cand in [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>"), tok.convert_tokens_to_ids("<eos>")]:
        if isinstance(cand, int) and cand >= 0 and cand != tok.unk_token_id and cand not in ids:
            ids.append(cand)
    return ids


def snapshot_eos_ids(model_dir: Path) -> List[int]:
    from transformers import AutoTokenizer

    return eos_token_ids(AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True))


def decoding_config(temperature: float) -> dict:
    """The complete sampling configuration recorded on and required of every generation record."""
    t = float(temperature)
    cfg = {"backend": "hf", "dtype": "bfloat16", "attn_implementation": "sdpa", "padding_side": "left",
           "max_new_tokens": G.MAX_NEW_TOKENS, "temperature": t, "do_sample": t > 0}
    if t > 0:
        cfg.update(top_p=TOP_P, top_k=TOP_K, seed_convention="torch.manual_seed(seed + chunk start index), Gate 1 runner")
    return cfg


def training_config() -> dict:
    return {"seed": G.SEED, "n_updates": G.N_UPDATES, "n_draws": G.N_EPOCHS * G.DRAWS_PER_EPOCH,
            "effective_batch": G.EFFECTIVE_BATCH, "lr_peak": G.LR_PEAK, "warmup_updates": G.WARMUP_UPDATES,
            "lr_sequence_sha256": G.canonical_sha(G.lr_sequence()),
            "lora": dict(LORA_CONFIG), "lora_expected_defaults": dict(LORA_EXPECTED_DEFAULTS),
            "optimizer": {"name": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01, "clip": 1.0}}


def budgets() -> dict:
    return {"n_perm": G.N_PERM, "n_boot": G.N_BOOT, "n_shuffle_A": G.N_SHUFFLE_A, "n_perm_B": G.N_PERM_B,
            "n_expected_checks": G.N_EXPECTED_CHECKS}


# ----------------------------------------------------------------------------------------------
# Single-read verified access to locked files
# ----------------------------------------------------------------------------------------------
class LockedFileError(Exception):
    pass


def read_verified(path: Path, expected_sha256: Optional[str], what: str) -> bytes:
    """Read ``path`` exactly once and return those bytes only if their SHA-256 equals the locked digest.

    Callers deserialize the returned buffer (``load_npz_bytes``, ``json.loads``) and never reopen the path, so no
    replacement of the file between the digest check and the parse can change what is scored."""
    if not isinstance(expected_sha256, str) or not HEX64.match(expected_sha256):
        raise LockedFileError(f"no locked digest bound for {what}")
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        raise LockedFileError(f"missing {what}") from None
    if G.sha256_bytes(raw) != expected_sha256:
        raise LockedFileError(f"{what} hash mismatch")
    return raw


def load_npz_bytes(raw: bytes) -> Dict[str, np.ndarray]:
    """Deserialize a verified ``.npz`` buffer in memory (no pickles) into fully materialized arrays."""
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}


# ----------------------------------------------------------------------------------------------
# Run identity
# ----------------------------------------------------------------------------------------------
IDENTITY_EXCLUDED = ("run_id", "source_rev", "created")


def identity_id(ident: dict) -> str:
    return G.canonical_sha({k: v for k, v in ident.items() if k not in IDENTITY_EXCLUDED})


def split_c_inputs_digest(root: Path, sanity_tasks: Optional[Path] = None, sanity_gt: Optional[Path] = None,
                          sanity_reference: Optional[Path] = None, parse_vocab: Optional[Path] = None) -> dict:
    """SHA-256 of every Split C input that can change a Split C decision or preflight admission."""
    given = {"sanity_tasks": sanity_tasks, "sanity_ground_truth": sanity_gt, "sanity_reference": sanity_reference,
             "parse_vocab": parse_vocab}
    out = {}
    for k, rel in SPLIT_C_INPUTS.items():
        p = Path(given[k]) if given[k] is not None else Path(root) / rel
        out[f"{k}_sha256"] = G.sha256_file(p)
    return out


def verify_split_c_inputs(ident: dict, **paths: Optional[Path]) -> List[str]:
    """Compare each supplied Split C input (sanity_tasks, sanity_ground_truth, sanity_reference, parse_vocab) with the
    digest bound in the run identity. A missing binding or file is an error, never a pass."""
    errs: List[str] = []
    bound = ident.get("split_c_inputs") or {}
    for k, p in paths.items():
        if p is None:
            continue
        assert k in SPLIT_C_INPUTS, k
        exp = bound.get(f"{k}_sha256")
        if not exp:
            errs.append(f"run identity binds no {k} digest")
        elif not Path(p).is_file():
            errs.append(f"{k} file {p} is missing")
        elif G.sha256_file(Path(p)) != exp:
            errs.append(f"{k} file {p} differs from the digest bound in lock/run_identity.json")
    return errs


def build_run_identity(root: Path, mode: str, model_dir: Path, assets_dir: Path, manifest_path: Path,
                       sanity_tasks: Path, synthetic_outcomes: bool, *, sanity_gt: Optional[Path] = None,
                       sanity_reference: Optional[Path] = None, parse_vocab: Optional[Path] = None,
                       eos_ids: Optional[Sequence[int]] = None) -> dict:
    eos = list(eos_ids) if eos_ids is not None else snapshot_eos_ids(model_dir)
    assert eos and all(isinstance(i, int) and i >= 0 for i in eos), eos
    sc_inputs = split_c_inputs_digest(root, sanity_tasks, sanity_gt, sanity_reference, parse_vocab)
    ident = {
        "schema": SCHEMA, "mode": mode, "synthetic_outcomes": bool(synthetic_outcomes),
        "code": code_digest(root), "design_sha256": design_digest(root),
        "manifest_sha256": G.sha256_file(manifest_path),
        "model": snapshot_digest(model_dir), "assets": assets_digest(assets_dir, split_c=not synthetic_outcomes),
        "sanity_tasks_sha256": sc_inputs["sanity_tasks_sha256"], "split_c_inputs": sc_inputs,
        "generation": {"brain": decoding_config(0.0), "max_new_tokens": G.MAX_NEW_TOKENS, "eos_token_ids": eos},
        "training": training_config(), "budgets": budgets(), "source_rev": source_rev(root),
    }
    ident["run_id"] = identity_id(ident)
    return ident


def load_run_identity(run_root: Path) -> dict:
    p = Path(run_root) / "lock" / "run_identity.json"
    return strict_json_loads(p.read_bytes(), str(p))


def load_verified_run(run_root: Path, root: Path, model_dir: Optional[Path] = None,
                      assets_dir: Optional[Path] = None) -> Tuple[dict, Optional[dict], List[str]]:
    """(run identity, verified lock manifest, errors).

    ``lock/run_identity.json`` is read once and parsed from those bytes. ``lock/manifest.json`` is read once with
    ``read_verified`` against ``ident["manifest_sha256"]`` and parsed from the same verified buffer. Callers hand that
    dict to ``StoreReader(..., verified_manifest=manifest)`` and to the lineage checks, so nothing reopens the manifest
    path after its digest check: a replacement manifest can never supply the digests of the store or scoring archives.
    The manifest is ``None`` whenever its digest cannot be verified (the error is in the list)."""
    errs: List[str] = []
    p = Path(run_root) / "lock" / "run_identity.json"
    try:
        ident = strict_json_loads(p.read_bytes(), f"run identity {p}")
    except FileNotFoundError:
        return {}, None, [f"missing run identity {p}"]
    except StrictJSONError as e:
        return {}, None, [str(e)]
    if not isinstance(ident, dict):
        return {}, None, [f"run identity {p} is not a JSON object"]
    if ident.get("schema") != SCHEMA:
        errs.append(f"run identity schema {ident.get('schema')} != {SCHEMA}")
    if identity_id(ident) != ident.get("run_id"):
        errs.append("run identity content does not match its run_id")
    cur = code_digest(root)
    if cur["combined"] != ident["code"]["combined"]:
        changed = sorted(k for k in cur["files"] if cur["files"][k] != ident["code"]["files"].get(k))
        errs.append(f"code changed since the lock: {changed}")
    if design_digest(root) != ident["design_sha256"]:
        errs.append("docs/gate2_design.md changed since the lock")
    manifest: Optional[dict] = None
    try:
        manifest = strict_json_loads(read_verified(Path(run_root) / "lock" / "manifest.json",
                                                   ident.get("manifest_sha256"), "lock/manifest.json"),
                                     "lock/manifest.json")
    except (LockedFileError, StrictJSONError) as e:
        errs.append(f"lock manifest digest mismatch ({e})")
    if model_dir is not None:
        sd = snapshot_digest(model_dir)
        if sd["digest"] != ident["model"]["digest"] or sd["tokenizer_sha256"] != ident["model"]["tokenizer_sha256"]:
            errs.append(f"model snapshot {model_dir} differs from the run identity")
    if assets_dir is not None:
        ad = assets_digest(assets_dir, split_c="split_c_vocab" in ident["assets"])
        if ad != ident["assets"]:
            errs.append("assets differ from the run identity")
    if ident.get("training") != training_config():
        errs.append("training configuration differs from the run identity")
    if ident.get("budgets") != budgets():
        errs.append("statistical budgets differ from the run identity")
    sc = ident.get("split_c_inputs") or {}
    if sorted(sc) != sorted(f"{k}_sha256" for k in SPLIT_C_INPUTS) or sc.get("sanity_tasks_sha256") != ident.get("sanity_tasks_sha256"):
        errs.append("run identity does not bind every Split C input (tasks, truth, parity reference, parse vocabulary)")
    eos = (ident.get("generation") or {}).get("eos_token_ids")
    if not eos or not all(isinstance(i, int) for i in eos):
        errs.append("run identity does not bind the tokenizer EOS IDs")
    return ident, manifest, errs


def verify_run_identity(run_root: Path, root: Path, model_dir: Optional[Path] = None,
                        assets_dir: Optional[Path] = None) -> Tuple[dict, List[str]]:
    """``load_verified_run`` without the manifest (for steps that do not read the lock manifest)."""
    ident, _, errs = load_verified_run(run_root, root, model_dir=model_dir, assets_dir=assets_dir)
    return ident, errs


def require(errs: List[str], what: str) -> None:
    if errs:
        raise SystemExit(f"[gate2] {what} failed:\n  " + "\n  ".join(errs))


# ----------------------------------------------------------------------------------------------
# Manifest-derived inventories
# ----------------------------------------------------------------------------------------------
def meta_cohorts(manifest: dict) -> Dict[str, G.Cohort]:
    """Outcome-free Cohort stand-ins (targets, accession, lineage, modality) from the manifest."""
    out = {}
    for m in manifest["cohorts"]:
        out[m["cohort_id"]] = G.Cohort(cohort_id=m["cohort_id"], accession=m["accession"], lineage=m["lineage"],
                                       modality=m["modality"], condition=m["condition"], genes=[],
                                       ntc=np.zeros(0, np.float32), targets=list(m["targets"]), raw_targets=[],
                                       lfc=np.zeros((0, 0)), fdr=np.zeros((0, 0)), n_sig=np.zeros(0),
                                       n_cells=np.zeros(0))
    return out


def specs_by_id(manifest: dict) -> Dict[str, G.FitSpec]:
    return {d["fit_id"]: G.FitSpec(**d) for d in manifest["fits"]}


def gen_set_plan(manifest: dict) -> List[Tuple[str, str, str, str, Optional[str]]]:
    """(set_id, predicting fit, prior kind, cohort source, prior fit) for every brain generation set."""
    specs = specs_by_id(manifest)
    sets = []
    for fold in G.PRIMARY_OUTER_FOLDS:
        o = f"outer_{fold}"
        sets.append((f"test_{fold}", o, "transfer", "bundle", None))
        sets.append((f"test_{fold}_k562prior", o, "k562", "bundle", None))
        for s in specs.values():
            if s.kind == "inner" and s.outer_fold == fold:
                sets.append((f"xfit_{fold}_k{s.inner_index}", s.fit_id, "transfer", "store", None))
    sets.append(("test_B_columbia_mgprior", "outer_B_columbia", "transfer", "bundle", G.ARM4_FIT))
    return sets


def expected_inventory(manifest: dict) -> Dict[str, Dict[str, dict]]:
    """{set_id: {run_id: {cohort_id, target, is_ntc}}} derived from the lock manifest alone (plus Split C)."""
    co = meta_cohorts(manifest)
    specs = specs_by_id(manifest)
    inv: Dict[str, Dict[str, dict]] = {}
    for set_id, fit_id, _, src, _ in gen_set_plan(manifest):
        spec = specs[fit_id]
        if src == "bundle":
            rows = [(cid, t) for cid in sorted(co) if co[cid].accession in spec.heldout_accessions
                    for t in [G.NTC] + co[cid].targets]
        else:
            _, outer_purged = G.outer_pool(co, spec.outer_fold)
            rows = G.pool_rows(co, spec.heldout_accessions, outer_purged)
        recs = {}
        for cid, t in rows:
            rid = f"{set_id}__{cid}__{t}"
            assert rid not in recs, rid
            recs[rid] = {"cohort_id": cid, "target": t, "is_ntc": t == G.NTC}
        inv[set_id] = recs
    inv["split_c"] = {c["run_id"]: {"cohort_id": c["cohort_id"], "target": c["target"], "is_ntc": False}
                      for c in manifest["split_c"]}
    assert sorted(inv["split_c"]) == sorted(G.SPLIT_C_RUN_IDS), sorted(inv["split_c"])
    return inv


def expected_generator_sets(manifest: dict) -> Dict[str, List[str]]:
    """Which generator must produce which sets (frozen, every fit spec)."""
    specs = specs_by_id(manifest)
    plan = gen_set_plan(manifest)
    out: Dict[str, List[str]] = {FROZEN: sorted([s for s, *_ in plan if not s.endswith("mgprior")] + ["split_c"])}
    for fid, s in specs.items():
        if s.kind == "inner":
            out[fid] = [f"xfit_{s.outer_fold}_k{s.inner_index}"]
        elif s.kind == "outer":
            sets = [f"test_{s.outer_fold}", f"test_{s.outer_fold}_k562prior", "split_c"]
            if s.outer_fold == "B_columbia":
                sets.append("test_B_columbia_mgprior")
            out[fid] = sorted(sets)
        else:
            out[fid] = sorted(["test_B_columbia_mgprior", "split_c"])
    return out


def verify_prompt_file(run_root: Path, set_id: str, expected: Dict[str, dict]) -> Tuple[Dict[str, dict], List[str]]:
    """Load examples/gen/<set>.jsonl and require exactly the expected run IDs, once each, with self-consistent hashes."""
    errs: List[str] = []
    path = Path(run_root) / "examples" / "gen" / f"{set_id}.jsonl"
    recs: Dict[str, dict] = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["run_id"] in recs:
            errs.append(f"{set_id}: duplicate prompt {r['run_id']}")
        recs[r["run_id"]] = r
    if set(recs) != set(expected):
        errs.append(f"{set_id}: prompt inventory differs from the lock (missing {sorted(set(expected) - set(recs))[:3]}, "
                    f"extra {sorted(set(recs) - set(expected))[:3]})")
    for rid, r in recs.items():
        e = expected.get(rid)
        if e and (r["cohort_id"], r["target"], bool(r["is_ntc"])) != (e["cohort_id"], e["target"], e["is_ntc"]):
            errs.append(f"{set_id}/{rid}: prompt row identity differs from the lock")
        if G.sha256_text(r["prompt"]) != r["prompt_sha256"] or \
                G.sha256_text(wrap_gemma4_turn(r["prompt"])) != r["wrapped_prompt_sha256"]:
            errs.append(f"{set_id}/{rid}: prompt bytes do not match their recorded hashes")
    return recs, errs


def split_c_prompts(manifest: dict, sanity_tasks) -> Tuple[Dict[str, dict], List[str]]:
    """``sanity_tasks`` is a path or the already-verified file bytes (parsed in memory, never reopened)."""
    errs: List[str] = []
    sealed = {c["run_id"]: c for c in manifest["split_c"]}
    tasks: Dict[str, dict] = {}
    raw = sanity_tasks if isinstance(sanity_tasks, bytes) else Path(sanity_tasks).read_bytes()
    for line in raw.decode("utf-8").splitlines():
        if line.strip():
            t = json.loads(line)
            if t["run_id"] in tasks:
                errs.append(f"split_c: duplicate task {t['run_id']}")
            tasks[t["run_id"]] = t
    if set(tasks) != set(sealed):
        errs.append("split_c: task inventory differs from the sealed manifest")
    for rid, t in tasks.items():
        s = sealed.get(rid)
        if not s:
            continue
        if G.sha256_text(t["prompt"]) != s["prompt_sha256"] or \
                G.sha256_text(wrap_gemma4_turn(t["prompt"])) != s["wrapped_prompt_sha256"]:
            errs.append(f"split_c/{rid}: prompt bytes differ from the sealed hashes")
        if float(t["temperature"]) != float(s["temperature"]) or t["decoder"] != s["decoder"]:
            errs.append(f"split_c/{rid}: temperature or decoder routing differs from the seal")
        t["prompt_sha256"] = s["prompt_sha256"]
        t["wrapped_prompt_sha256"] = s["wrapped_prompt_sha256"]
        t["set_id"] = "split_c"
    return tasks, errs


# ----------------------------------------------------------------------------------------------
# Checkpoint lineage and aliases
# ----------------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def training_content_hash(recs: Sequence[dict], sched: dict) -> str:
    """Hash of everything that determines a fit (prompts, replies, draw order) independent of the fit id."""
    by_id = {r["example_id"]: r for r in recs}
    parts = [f"{by_id[i]['cohort_id']}|{by_id[i]['target']}|{by_id[i]['wrapped_prompt_sha256']}|"
             f"{G.sha256_text(by_id[i]['reply'])}" for i in sched["example_ids"]]
    return G.sha256_text("\n".join(parts))


def fit_files(run_root: Path, fit_id: str) -> Tuple[Path, Path]:
    d = Path(run_root) / "examples" / "fits" / fit_id
    return d / "train_examples.jsonl", d / "schedule.json"


def expected_lineage(run_root: Path, fit_id: str, ident: dict, manifest: Optional[dict] = None) -> dict:
    """The lineage a production checkpoint of ``fit_id`` must carry (computed from the lock and 06 outputs).

    Production callers pass the manifest verified by ``load_verified_run``; only tests fall back to the path."""
    if manifest is None:
        manifest = json.loads((Path(run_root) / "lock" / "manifest.json").read_bytes())
    spec = specs_by_id(manifest)[fit_id]
    ex_p, sc_p = fit_files(run_root, fit_id)
    recs = read_jsonl(ex_p)
    sched = json.loads(sc_p.read_text(encoding="utf-8"))
    return {
        "gate2_run_id": ident["run_id"], "fit_id": fit_id, "spec": spec.to_json(), "spec_sha256": G.canonical_sha(spec.to_json()),
        "examples_sha256": G.sha256_file(ex_p), "schedule_sha256": G.sha256_file(sc_p),
        "training_content_sha256": training_content_hash(recs, sched),
        "train_accessions_used": sorted({r["accession"] for r in recs}),
        "train_targets_used_sha256": G.canonical_sha(sorted({r["target"] for r in recs if not r["is_ntc"]})),
        "n_updates": G.N_UPDATES, "n_draws": len(sched["example_ids"]), "seed": G.SEED,
        "lr_sequence_sha256": G.canonical_sha(G.lr_sequence()),
        "base_model_digest": ident["model"]["digest"], "tokenizer_sha256": ident["model"]["tokenizer_sha256"],
    }


def alias_map(run_root: Path) -> Dict[str, str]:
    """fit_id -> canonical (trained) fit id, from the 06 summary."""
    summ = json.loads((Path(run_root) / "examples" / "summary.json").read_text(encoding="utf-8"))
    out = {f: f for f in summ["unique_trainings"]}
    for canon, aliases in summ.get("training_aliases", {}).items():
        for a in aliases:
            out[a] = canon
    return out


def verify_alias(run_root: Path, fit_id: str, canonical: str) -> List[str]:
    """An alias is valid only if its own examples and schedule reproduce the canonical training content exactly."""
    if fit_id == canonical:
        return []
    h = []
    for f in (fit_id, canonical):
        ex_p, sc_p = fit_files(run_root, f)
        h.append(training_content_hash(read_jsonl(ex_p), json.loads(sc_p.read_text(encoding="utf-8"))))
    return [] if h[0] == h[1] else [f"alias {fit_id} -> {canonical}: training content differs"]


def adapter_dir(run_root: Path, canonical: str) -> Path:
    return Path(run_root) / "adapters" / canonical / "adapter_final"


def _exactly(got, exp) -> bool:
    """Type-strict equality: None and booleans by identity, everything else by type and value (so 0 != None,
    0 != False, 1 != True, 16.0 != 16)."""
    if exp is None or isinstance(exp, bool):
        return got is exp
    if type(got) is not type(exp):
        return False
    if isinstance(exp, dict):
        return sorted(got) == sorted(exp) and all(_exactly(got[k], exp[k]) for k in exp)
    if isinstance(exp, (list, tuple)):
        return len(got) == len(exp) and all(_exactly(a, b) for a, b in zip(got, exp))
    return got == exp


def validate_adapter_config(cfg: dict, where: str = "adapter") -> List[str]:
    """The saved PEFT configuration must equal the locked LoRA configuration (every locked field present and exactly
    equal) and every other behavior, scaling, layer or initialization field must carry its explicit expected value.
    An unknown field is accepted only if it is null; anything else is rejected."""
    if not isinstance(cfg, dict):
        return [f"{where}: adapter_config.json is not a JSON object"]
    errs = []
    for k, v in LORA_CONFIG.items():
        if k not in cfg or not _exactly(cfg[k], v):
            errs.append(f"{where}: adapter_config.json {k}={cfg.get(k)!r} != locked {v!r}")
    for k, v in LORA_EXPECTED_DEFAULTS.items():
        if k in cfg and not _exactly(cfg[k], v):
            errs.append(f"{where}: adapter_config.json {k}={cfg[k]!r} != expected {v!r} (changes the effective adapter)")
    if "inference_mode" in cfg and not isinstance(cfg["inference_mode"], bool):
        errs.append(f"{where}: adapter_config.json inference_mode={cfg['inference_mode']!r} is not a boolean")
    known = set(LORA_CONFIG) | set(LORA_EXPECTED_DEFAULTS) | set(LORA_INFORMATIONAL_FIELDS)
    for k in sorted(set(cfg) - known):
        if cfg[k] is not None:
            errs.append(f"{where}: adapter_config.json carries unknown non-null field {k}={cfg[k]!r}")
    return errs


def adapter_digest(d: Path) -> dict:
    """Canonical adapter digest over BOTH files PEFT loads: weights and configuration."""
    files = {f: G.sha256_file(Path(d) / f) for f in ADAPTER_FILES}
    return {"adapter_model_sha256": files["adapter_model.safetensors"],
            "adapter_config_sha256": files["adapter_config.json"],
            "digest": G.sha256_text("".join(f"{k}\t{v}\n" for k, v in sorted(files.items())))}


def load_adapter_config(d: Path) -> dict:
    return json.loads((Path(d) / "adapter_config.json").read_text(encoding="utf-8"))


def verify_checkpoint(run_root: Path, canonical: str, ident: dict,
                      manifest: Optional[dict] = None) -> Tuple[Optional[str], List[str]]:
    """Return (canonical adapter digest over weights + config, errors) for a production adapter of ``canonical``."""
    errs: List[str] = []
    d = adapter_dir(run_root, canonical)
    if not (d / "DONE").exists() or not (d / "train_meta.json").exists():
        return None, [f"{canonical}: no completed adapter_final"]
    missing = [f for f in ADAPTER_FILES if not (d / f).is_file()]
    if missing:
        return None, [f"{canonical}: adapter_final lacks {missing}"]
    meta = json.loads((d / "train_meta.json").read_text(encoding="utf-8"))
    dg = adapter_digest(d)
    sha = dg["adapter_model_sha256"]
    try:
        errs += validate_adapter_config(load_adapter_config(d), canonical)
    except json.JSONDecodeError:
        errs.append(f"{canonical}: adapter_config.json is not valid JSON")
    if meta.get("adapter_config_sha256") != dg["adapter_config_sha256"]:
        errs.append(f"{canonical}: adapter_config.json bytes differ from train_meta")
    if meta.get("adapter_digest") != dg["digest"]:
        errs.append(f"{canonical}: canonical adapter digest differs from train_meta")
    exp = expected_lineage(run_root, canonical, ident, manifest)
    for k, v in exp.items():
        if meta.get("lineage", {}).get(k) != v:
            errs.append(f"{canonical}: lineage field {k} differs from the lock")
    if meta.get("debug"):
        errs.append(f"{canonical}: debug adapter in the production namespace")
    if meta.get("n_updates") != G.N_UPDATES:
        errs.append(f"{canonical}: {meta.get('n_updates')} updates != {G.N_UPDATES}")
    hist = meta.get("history", [])
    if [h.get("update") for h in hist] != list(range(1, G.N_UPDATES + 1)):
        errs.append(f"{canonical}: update history is not exactly 1..{G.N_UPDATES}")
    elif [h.get("lr") for h in hist] != G.lr_sequence():
        errs.append(f"{canonical}: applied LR sequence differs from the locked schedule")
    if meta.get("adapter_sha256") != sha:
        errs.append(f"{canonical}: adapter_final bytes differ from train_meta")
    if meta.get("epoch_adapter_sha256", {}).get(str(G.N_EPOCHS)) != sha:
        errs.append(f"{canonical}: adapter_final is not the epoch-{G.N_EPOCHS} checkpoint")
    if meta.get("selection") != f"epoch {G.N_EPOCHS} checkpoint":
        errs.append(f"{canonical}: selection {meta.get('selection')!r}")
    if not meta.get("adam_moments_fp32"):
        errs.append(f"{canonical}: FP32 Adam moments not verified after a real step")
    return dg["digest"], errs


def resolve_generator(run_root: Path, generator_id: str, ident: dict, _cache: Optional[dict] = None,
                      manifest: Optional[dict] = None) -> Tuple[Optional[str], Optional[str], List[str]]:
    """(canonical fit, canonical adapter digest (weights + config), errors). Frozen -> (None, None)."""
    if generator_id == FROZEN:
        return None, None, []
    key = (str(run_root), generator_id)
    if _cache is not None and key in _cache:
        return _cache[key]
    am = alias_map(run_root)
    if generator_id not in am:
        res = (None, None, [f"{generator_id}: not a fit with a planned training"])
    else:
        canon = am[generator_id]
        errs = verify_alias(run_root, generator_id, canon)
        sha, e2 = verify_checkpoint(run_root, canon, ident, manifest)
        res = (canon, sha, errs + e2)
    if _cache is not None:
        _cache[key] = res
    return res


def trained_rows(run_root: Path, canonical: str) -> Tuple[set, set]:
    """Accessions and target identities that actually reached the canonical checkpoint's training examples."""
    recs = read_jsonl(fit_files(run_root, canonical)[0])
    return {r["accession"] for r in recs}, {r["target"] for r in recs if not r["is_ntc"]}


# ----------------------------------------------------------------------------------------------
# Generation records
# ----------------------------------------------------------------------------------------------
def generation_status(stopped: bool, text: str) -> Tuple[str, str]:
    """(finish_reason, status): a terminator seen -> stop (empty_stop if no text at all), else length/truncated."""
    if stopped:
        return "stop", ("empty_stop" if not text.strip() else "ok")
    return "length", "truncated"


def record_identity(generator_id: str, canonical: Optional[str], adapter_sha: Optional[str], ident: dict,
                    eos_ids: Sequence[int]) -> dict:
    """``adapter_sha256`` carries the canonical adapter digest (weights + adapter_config.json)."""
    return {"generator_id": generator_id, "canonical_fit_id": canonical, "adapter_sha256": adapter_sha,
            "gate2_run_id": ident["run_id"], "base_model_digest": ident["model"]["digest"],
            "tokenizer_sha256": ident["model"]["tokenizer_sha256"], "eos_token_ids": list(eos_ids)}


def validate_record(r: dict, prompt: dict, *, generator_id: str, canonical: Optional[str],
                    adapter_sha: Optional[str], ident: dict, vocab: Dict[str, int], panel_sha256: str,
                    temperature: float, parser: str = "gate2") -> Tuple[Optional[dict], List[str]]:
    """Validate one generation record against its prompt and the run identity; return reparsed lists."""
    rid = prompt["run_id"]
    errs: List[str] = []

    def bad(msg):
        errs.append(f"{generator_id}/{rid}: {msg}")

    if r.get("run_id") != rid:
        bad("run_id mismatch")
    for k in ("cohort_id", "target"):
        if r.get(k) != prompt[k]:
            bad(f"{k} {r.get(k)!r} != {prompt[k]!r}")
    if r.get("set_id") != prompt.get("set_id"):
        bad("set_id mismatch")
    if bool(r.get("is_ntc", False)) != bool(prompt.get("is_ntc", False)):
        bad("is_ntc mismatch")
    if r.get("prompt_sha256") != prompt["prompt_sha256"] or r.get("wrapped_prompt_sha256") != prompt["wrapped_prompt_sha256"]:
        bad("prompt bytes (unwrapped or wrapped) differ from the sealed prompt")
    if r.get("generator_id") != generator_id:
        bad(f"generator_id {r.get('generator_id')!r}")
    if r.get("gate2_run_id") != ident["run_id"]:
        bad("record belongs to a different run identity")
    if generator_id == FROZEN:
        if r.get("adapter_sha256") is not None or r.get("canonical_fit_id") is not None:
            bad("frozen record carries an adapter")
    else:
        if not adapter_sha or r.get("adapter_sha256") != adapter_sha:
            bad(f"adapter sha {r.get('adapter_sha256')!r} is not the verified checkpoint")
        if r.get("canonical_fit_id") != canonical:
            bad(f"canonical fit {r.get('canonical_fit_id')!r} != {canonical!r}")
    if r.get("base_model_digest") != ident["model"]["digest"]:
        bad("base snapshot digest mismatch")
    if r.get("tokenizer_sha256") != ident["model"]["tokenizer_sha256"]:
        bad("tokenizer digest mismatch")
    if r.get("panel_sha256") != panel_sha256:
        bad("parse panel digest mismatch")
    if r.get("eos_token_ids") != (ident.get("generation") or {}).get("eos_token_ids"):
        bad(f"eos_token_ids {r.get('eos_token_ids')!r} differ from the run identity")
    if r.get("temperature") != float(temperature) or r.get("decoding_config") != decoding_config(temperature):
        bad("decoding configuration differs from the locked configuration")
    text = r.get("raw_output")
    if not isinstance(text, str):
        bad("raw_output missing")
        return None, errs
    fr, st = r.get("finish_reason"), r.get("status")
    n_gen = r.get("n_gen_tokens")
    if fr not in FINISH_REASONS or st not in STATUSES or not isinstance(n_gen, int):
        bad(f"finish_reason/status {fr!r}/{st!r} invalid")
    else:
        if generation_status(fr == "stop", text) != (fr, st):
            bad(f"status {st!r} inconsistent with finish_reason {fr!r} and raw text")
        if fr == "length" and n_gen != G.MAX_NEW_TOKENS:
            bad("truncated record without the full token budget")
        if fr == "stop" and not (0 <= n_gen < G.MAX_NEW_TOKENS):
            bad("stopped record with an impossible token count")
        if st == "empty_stop" and n_gen != 0:
            bad("empty reply with generated tokens")
        if st == "ok" and n_gen < 1:
            bad("nonempty 'ok' reply claims zero generated tokens")
    g2 = G.parse_gate2(text, vocab)
    if "gate2_parse" in r and {k: r["gate2_parse"].get(k) for k in g2} != g2:
        bad("stored Gate 2 parse disagrees with the raw text")
    up1, dn1, inv1 = parse_genes(text, vocab)
    if "up_genes" in r and (r["up_genes"] != up1 or r["down_genes"] != dn1 or r.get("n_invalid_tokens") != inv1):
        bad("stored Gate 1 parse disagrees with the raw text")
    if parser == "gate2":
        lists = {"up": g2["up"], "down": g2["down"], "parse": g2}
    else:
        lists = {"up": up1, "down": dn1, "n_invalid": inv1, "n_valid": len(up1) + len(dn1)}
    lists.update(status=st, finish_reason=fr, n_gen_tokens=n_gen, raw_output=text)
    return lists, errs


def load_generations(run_root: Path, generator_id: str, set_id: str, prompts: Dict[str, dict], *, ident: dict,
                     canonical: Optional[str], adapter_sha: Optional[str],
                     vocab_for: Callable[[dict], Tuple[Dict[str, int], str]],
                     temperature_for: Callable[[dict], float], parser: str = "gate2",
                     info: Optional[dict] = None) -> Tuple[Dict[str, dict], List[str]]:
    """Exactly one valid record per expected prompt; any duplicate (even identical), extra or missing ID is an error.
    The file is read once; ``info['file_sha256']`` receives the digest of exactly the bytes that were validated."""
    errs: List[str] = []
    path = Path(run_root) / "generations" / generator_id / f"{set_id}.jsonl"
    if not path.exists():
        return {}, [f"{generator_id}/{set_id}: generation file missing"]
    raw = path.read_bytes()
    if info is not None:
        info["file_sha256"] = G.sha256_bytes(raw)
    recs: Dict[str, dict] = {}
    for n, line in enumerate(raw.decode("utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            errs.append(f"{generator_id}/{set_id}: unparseable line {n}")
            continue
        rid = r.get("run_id")
        if rid in recs:
            errs.append(f"{generator_id}/{set_id}: duplicate record {rid}")
            continue
        recs[rid] = r
    if set(recs) != set(prompts):
        errs.append(f"{generator_id}/{set_id}: record IDs differ from the expected inventory (missing "
                    f"{len(set(prompts) - set(recs))}, extra {len(set(recs) - set(prompts))})")
    out = {}
    for rid, p in prompts.items():
        if rid not in recs:
            continue
        vocab, panel = vocab_for(p)
        lists, e = validate_record(recs[rid], p, generator_id=generator_id, canonical=canonical,
                                   adapter_sha=adapter_sha, ident=ident, vocab=vocab, panel_sha256=panel,
                                   temperature=temperature_for(p), parser=parser)
        errs += e
        if lists is not None:
            out[rid] = lists
    return out, errs


def brain_vocab(lock: Path) -> Dict[str, Tuple[Dict[str, int], str]]:
    """Per-cohort parse vocabulary (measured panel, membership) and its digest from the lock."""
    universe = json.loads((Path(lock) / "universe_genes.json").read_text(encoding="utf-8"))
    z = np.load(Path(lock) / "panel_masks.npz")
    arr = np.array(universe)
    out = {}
    for cid in z.files:
        genes = [str(g) for g in arr[z[cid]]]
        out[cid] = ({g: i for i, g in enumerate(genes)}, G.vocab_digest(genes))
    return out


# ----------------------------------------------------------------------------------------------
# Prediction seal
# ----------------------------------------------------------------------------------------------
def seal_entry(total: np.ndarray, transfer: np.ndarray, genes: Sequence[str], up, down) -> dict:
    return {"total_sha256": G.array_sha(np.asarray(total, dtype=np.float64)),
            "transfer_sha256": G.array_sha(np.asarray(transfer, dtype=np.float64)),
            "genes_sha256": G.vocab_digest(genes),
            "raw_lists_sha256": None if up is None else G.canonical_sha([list(up), list(down)])}


def seal_digest(seal: dict) -> str:
    return G.canonical_sha({k: v for k, v in seal.items() if k != "seal_sha256"})


def seal_bytes(seal: dict) -> bytes:
    """The exact serialization written to disk (same encoder as gate2.atomic_write_json)."""
    return json.dumps(seal, indent=1, sort_keys=False, default=G._json_default).encode("utf-8")


def publish_seal_once(path: Path, seal: dict) -> List[str]:
    """Write the first prediction seal of a run without ever replacing it. If a seal already exists, the recomputed
    seal must match it byte for byte; a mismatch is an error and the original file is left untouched."""
    path = Path(path)
    data = seal_bytes(seal)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)  # atomic and never overwrites: a concurrent first writer wins
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    old = path.read_bytes()
    if old == data:
        return []
    try:
        old_sha = json.loads(old).get("seal_sha256")
    except (json.JSONDecodeError, AttributeError):
        old_sha = "unreadable"
    return [f"prediction seal differs from the first seal of this run ({path}: {old_sha} != recomputed "
            f"{seal.get('seal_sha256')}); the original seal is preserved"]


# ----------------------------------------------------------------------------------------------
# Decoder ancestry
# ----------------------------------------------------------------------------------------------
def consumed_records_digest(recs: Sequence[Tuple[str, Sequence[str], Sequence[str]]]) -> str:
    """Content digest of the (run_id, up list, down list) records a decoder was trained on."""
    return G.canonical_sha(sorted([str(r), list(u), list(d)] for r, u, d in recs))


# ----------------------------------------------------------------------------------------------
# Authoritative preflight record
# ----------------------------------------------------------------------------------------------
PREFLIGHT_ATTEMPT_ENV = "GATE2_PREFLIGHT_ATTEMPT_ID"
PREFLIGHT_LOCK_DIR = ".preflight.lock.d"  # mkdir lock shared with slurm/submit_gate2.sh and slurm/gate2_task.sh
PREFLIGHT_LOCK_TIMEOUT_S = 120.0  # then fail closed: a held lock is never broken or stolen, however old
PREFLIGHT_LOCK_OWNER = "owner"  # the holder's token inside the lockdir, written only after mkdir succeeded


class PreflightSuperseded(SystemExit):
    """A newer preflight attempt owns ``preflight.json``; this worker must not overwrite it (nonzero exit)."""


class PreflightLockTimeout(TimeoutError):
    """The run root's preflight lock is held (by a live or dead holder); nothing was read, written or removed."""


def new_attempt_id() -> str:
    import secrets
    import time as _time

    return f"{_time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}-{secrets.token_hex(8)}"


@contextlib.contextmanager
def preflight_lock(preflight_dir: Path, timeout_s: Optional[float] = None):
    """Strict mutual exclusion over ``preflight.json`` per run root (same protocol as the shell ``preflight_lock``).

    The lockdir is created atomically with ``mkdir`` (portable to Lustre and NFS); only then is this holder's random
    owner token written inside it. A held lock is never broken or stolen, however old: on timeout this raises
    ``PreflightLockTimeout`` without touching ``preflight.json`` or the existing lockdir (an operator removes a dead
    holder's lock by hand). The lock is released after the body (and so after its ``os.replace``) completed, and only
    if the lockdir still carries this holder's token."""
    import secrets
    import time as _time

    timeout_s = PREFLIGHT_LOCK_TIMEOUT_S if timeout_s is None else timeout_s
    lock = Path(preflight_dir) / PREFLIGHT_LOCK_DIR
    owner = lock / PREFLIGHT_LOCK_OWNER
    token = f"python {os.getpid()} {os.uname().nodename} {secrets.token_hex(16)}"
    deadline = _time.monotonic() + timeout_s
    while True:
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            if _time.monotonic() > deadline:
                try:
                    holder = owner.read_text().strip() or "unknown"
                except OSError:
                    holder = "unknown"
                raise PreflightLockTimeout(f"could not acquire {lock} within {timeout_s:.0f}s (holder: {holder}); "
                                           "preflight.json and the lock were left untouched") from None
            _time.sleep(0.2)
    try:
        owner.write_text(token + "\n")
    except OSError as e:  # we created the lockdir a moment ago but hold no token: undo and fail
        with contextlib.suppress(OSError):
            owner.unlink()
        with contextlib.suppress(OSError):
            lock.rmdir()
        raise PreflightLockTimeout(f"could not write the owner token of {lock}: {e}") from e
    try:
        yield lock
    finally:
        try:
            cur = owner.read_text().strip()
        except OSError:
            cur = None
        if cur == token:
            owner.unlink()
            lock.rmdir()
        else:
            print(f"[gate2] warning: preflight lock {lock} is not owned by this process; left in place", file=sys.stderr)


ATTEMPT_ID_RE = re.compile(r"[A-Za-z0-9._:-]+")  # same alphabet as the shell invalidate_preflight / preflight_owner


class StrictJSONError(ValueError):
    """A run record is not strict JSON (corrupt, non-UTF-8, a duplicate key at any level, or NaN / Infinity)."""


class PreflightRecordError(StrictJSONError):
    """``preflight.json`` is not one strict JSON object."""


def _reject_duplicate_keys(pairs) -> dict:
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate key {k!r}")
        d[k] = v
    return d


def _reject_constant(c: str):
    raise ValueError(f"non-standard JSON constant {c!r}")


def strict_json_loads(raw: bytes, what: str = "record", exc: type = StrictJSONError):
    """Parse ``raw`` as strict UTF-8 JSON: any duplicate key at any nesting level and the non-standard constants
    ``NaN`` / ``Infinity`` / ``-Infinity`` are rejected (same rules as the shell ``preflight_owner`` and
    submit_gate2.sh ``verify_ready``). Raises ``exc`` (a ``StrictJSONError``) on any violation."""
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys,
                          parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError) as e:  # JSONDecodeError is a ValueError
        raise exc(f"{what} is not strict JSON: {e}") from e


def load_preflight_record(path: Path) -> dict:
    """Strictly parse ``preflight.json``: one JSON object, no duplicate key at any nesting level and no NaN / Infinity
    (same rule as the shell ``preflight_owner``). Raises ``FileNotFoundError`` if absent and ``PreflightRecordError``
    otherwise."""
    rec = strict_json_loads(Path(path).read_bytes(), str(path), PreflightRecordError)
    if not isinstance(rec, dict):
        raise PreflightRecordError(f"{path} is not a JSON object")
    return rec


def current_attempt_id(out: Path) -> Optional[str]:
    """Top-level ``attempt_id`` of the record in ``preflight.json``; None if absent, unreadable, not strict JSON (any
    duplicate key), or if the ID is missing, not a string, empty or malformed. Nested fields are never consulted."""
    try:
        rec = load_preflight_record(out)
    except (OSError, PreflightRecordError):
        return None
    aid = rec.get("attempt_id")
    return aid if type(aid) is str and ATTEMPT_ID_RE.fullmatch(aid) else None


def publish_preflight(out: Path, rep: dict, *, attempt_id: Optional[str] = None, owner_check: bool = False,
                      lock_timeout_s: Optional[float] = None) -> Path:
    """Atomically replace ``preflight.json`` with the latest attempt (pass, fail or in progress), then keep a trace.

    ``preflight.json`` is the only record that submission and scoring read, so a failed or interrupted retry can
    never leave an earlier pass eligible. The write holds the run root's strict preflight lock; if the lock cannot be
    acquired, ``PreflightLockTimeout`` is raised and nothing is written (there is no unlocked fallback). With
    ``owner_check`` the record is replaced only if it still carries ``attempt_id``; otherwise a newer attempt
    superseded this one and ``PreflightSuperseded`` is raised without writing. The canonical record is written first;
    the history trace in ``preflight_attempts/`` is best effort and can never block or undo the canonical write."""
    import time as _time

    out = Path(out)
    aid = attempt_id if attempt_id is not None else rep.get("attempt_id")
    rep = {**rep, "attempt_id": aid, "all_ok": rep.get("all_ok") is True, "authoritative": True,
           "written_at": _time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    out.parent.mkdir(parents=True, exist_ok=True)
    with preflight_lock(out.parent, timeout_s=lock_timeout_s):  # a timeout raises before any read or write
        if owner_check:
            cur = current_attempt_id(out)
            if not aid or cur != aid:
                raise PreflightSuperseded(f"[gate2] preflight attempt {aid!r} was superseded by {cur!r}; "
                                          f"refusing to overwrite {out}")
        G.atomic_write_json(out, rep)  # its os.replace completes before the lock is released
    tag = ("pass" if rep["all_ok"] else "fail") if rep.get("status") in (None, "complete") else rep["status"]
    try:
        G.atomic_write_json(out.parent / "preflight_attempts" /
                            f"{_time.strftime('%Y%m%dT%H%M%S')}_{os.getpid()}_{tag}.json", rep)
    except OSError as e:
        print(f"[gate2] warning: preflight history trace not written ({type(e).__name__}: {e})", file=sys.stderr)
    return out


def validate_preflight_checks(checks) -> List[str]:
    """The record must carry exactly REQUIRED_PREFLIGHT_CHECKS, every value True (mirrored by submit_gate2.sh)."""
    if not isinstance(checks, dict):
        return ["preflight record carries no check inventory"]
    errs = []
    missing = [k for k in REQUIRED_PREFLIGHT_CHECKS if k not in checks]
    extra = sorted(set(checks) - set(REQUIRED_PREFLIGHT_CHECKS))
    if missing:
        errs.append(f"preflight check inventory incomplete: missing {missing}")
    if extra:
        errs.append(f"preflight check inventory has unknown checks {extra}")
    failed = [k for k in REQUIRED_PREFLIGHT_CHECKS if k in checks and checks[k] is not True]
    if failed:
        errs.append(f"a preflight check failed: {failed}")
    return errs


def validate_plan(run_root: Path, ident: dict, manifest: dict, pf: dict) -> List[str]:
    """plan/plan.json is mandatory and must agree with the run identity, the manifest, the preflight branch and the
    exact bytes of both task tables (mirrored by submit_gate2.sh verify_ready)."""
    run_root = Path(run_root)
    p = run_root / "plan" / "plan.json"
    if not p.is_file():
        return ["missing plan/plan.json"]
    try:
        plan = strict_json_loads(p.read_bytes(), "plan/plan.json")
    except StrictJSONError as e:
        return [f"plan/plan.json is unreadable: {e}"]
    if not isinstance(plan, dict):
        return ["plan/plan.json is not a JSON object"]
    errs = []
    mode = manifest.get("mode")
    if plan.get("gate2_run_id") != ident.get("run_id"):
        errs.append("plan/plan.json belongs to a different run identity")
    if not (plan.get("mode") == mode == ident.get("mode") == pf.get("branch")):
        errs.append(f"branch disagreement: preflight={pf.get('branch')} manifest={mode} plan={plan.get('mode')}")
    for name in ("train_tasks", "frozen_tasks"):
        t = run_root / "plan" / f"{name}.tsv"
        if not t.is_file():
            errs.append(f"missing plan/{name}.tsv")
            continue
        raw = t.read_bytes()
        if G.sha256_bytes(raw) != plan.get(f"{name}_sha256"):
            errs.append(f"{name}.tsv differs from plan.json")
        n = sum(1 for l in raw.decode("utf-8").splitlines() if l.strip())
        if n != plan.get(f"n_{name}"):
            errs.append(f"{name} count differs from plan.json")
    nspec = len(manifest.get("fits") or [])
    if nspec != plan.get("n_fit_specs") or nspec != N_FIT_SPECS.get(mode):
        errs.append(f"{nspec} fit specs for {mode}")
    return errs


def validate_preflight_record(pf: dict, ident: dict, mode: str) -> List[str]:
    errs = []
    if pf.get("all_ok") is not True:
        errs.append(f"preflight all_ok is not true (status {pf.get('status')!r})")
    aid = pf.get("attempt_id")  # the same rule as current_attempt_id and the shell preflight_owner / verify_ready
    if not (type(aid) is str and bool(ATTEMPT_ID_RE.fullmatch(aid))):
        errs.append("preflight record carries no well-formed attempt_id")
    if pf.get("status") != "complete" or pf.get("authoritative") is not True:
        errs.append("preflight record is not a complete authoritative attempt")
    errs += validate_preflight_checks(pf.get("checks"))
    if pf.get("gate2_run_id") != ident.get("run_id"):
        errs.append("preflight belongs to a different run identity")
    if pf.get("branch") != mode:
        errs.append(f"preflight branch {pf.get('branch')} != locked mode {mode}")
    if pf.get("split_c_inputs") != ident.get("split_c_inputs"):
        errs.append("preflight ran against different Split C inputs than the run identity")
    return errs
