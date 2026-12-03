"""Gate 2 step 07: Stage 1 LoRA training (and the GPU preflight) for one fit.

Locked configuration (docs/gate2_design.md Section 2.2): PEFT LoRA r=16, alpha=32, dropout=0.05, bias none, on
every text-decoder ``self_attn.q_proj`` and ``self_attn.o_proj``; frozen embeddings, per-layer embeddings, LM head,
MLPs and norms; AdamW (FP32 state) lr 1e-4, betas (0.9, 0.999), eps 1e-8, wd 0.01, clip 1.0; LR multiplier u/10 on
updates 1..10, then cosine to exactly zero on update 96 (gate2.lr_sequence, Section 6.7); Accelerate BF16 mixed
precision; gradient checkpointing (use_reentrant=False); microbatch 1 x accumulation 16 = 96 updates over the
1,536-draw schedule; loss = mean token CE over reply and terminator per example, then mean over examples.

Reproducibility (Section 6.7): Python, NumPy, torch CPU and CUDA RNGs are seeded with 42 before the backbone and the
adapter are built; cuDNN determinism and deterministic algorithms (warn-only) are on; all settings are recorded.
Every checkpoint carries the fit lineage (run ID, fit spec and exclusions, examples and schedule digests, training
content digest, LR sequence digest, base snapshot) and is rejected on resume if any field differs. ``adapter_final``
is always the epoch-3 checkpoint after exactly 96 updates; ``--max-updates`` writes only to ``<out>/debug/``.

Inputs (Section 6.7): the sealed Split C tasks and the saved Gate 1 cluster parity reference must match the digests
bound in ``lock/run_identity.json``, and the tokenizer EOS IDs must equal the bound IDs, before any model is built.
The saved ``adapter_config.json`` must carry the locked LoRA parameters; the canonical adapter digest covers it and
``adapter_model.safetensors``.

--preflight-only: module/dtype audit, one full optimizer update with finite-loss/gradient and FP32 Adam moment
checks, checkpoint-resume equivalence on update 2, save/reload adapter generation parity, the locked adapter
configuration, generation throughput, and the outcome-independent timing projection that chooses the Section 6.2
branch: 16 fixed 8,192-token sequences tiled from the sealed IFNG prompt; projected hours = 1,536 draws x 8,192
tokens / measured tokens per second, compared unrounded with 1.5 h.

Adapter-disabled parity (runtime flag 3) is gated on the SAME allocated GPU: one fresh BF16 / SDPA base generates the
sealed T=0 Split C batch unwrapped, then the same object wrapped by PEFT with the saved adapter generates the identical
batch (left padding, same EOS stopping rule, same token cap) with the adapter disabled. ``all_ok`` requires identical
token IDs. The comparison with the saved historical cluster H100 text is recorded descriptively and never gates,
so benign BF16 reduction-order drift on an H200 or A100 cannot fail a correct model.

``<run-root>/preflight/preflight.json`` (fixed; ``--preflight-out`` and ``--out-dir`` cannot redirect it) is the
single authoritative record of the latest attempt: it is replaced atomically by an
``in_progress`` record when an attempt starts, then by the complete result (``all_ok`` true or false) or by an
``error`` record if the attempt raises. Every record carries the attempt's ``attempt_id`` (GATE2_PREFLIGHT_ATTEMPT_ID,
minted by submit_gate2.sh). Each write holds the run root's preflight lock, and the result or error is written only
if ``preflight.json`` still carries this attempt's ID: a superseded worker exits nonzero without overwriting a newer
attempt. A best-effort trace of every attempt is kept in ``preflight_attempts/``. Exit 3 on fail.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cellgemma_brain import gate2 as G  # noqa: E402
from cellgemma_brain import gate2_audit as GA  # noqa: E402
from cellgemma_brain.cellgemma_core import wrap_gemma4_turn  # noqa: E402

LORA_TARGET_REGEX = GA.LORA_TARGET_REGEX
LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.(q_proj|o_proj)$")
FROZEN_PATTERNS = ("embed_tokens", "embed_tokens_per_layer", "lm_head", ".mlp.", "norm")
LR = G.LR_PEAK
WARMUP = G.WARMUP_UPDATES
FIT_BUDGET_HOURS = 1.5
TIMING_SEQ_TOKENS = G.TOKEN_BUDGET
TIMING_REPLY_TOKENS = 512
PARITY_MIN_WORDS = 10
PARITY_NEW_TOKENS = 64
RESUME_REL_TOL = 1e-2


def lr_lambda(step: int) -> float:
    """LambdaLR multiplier after ``step`` scheduler steps, i.e. for optimizer update ``step + 1``."""
    return G.lr_multiplier(step + 1)


def log(msg: str) -> None:
    print(f"[07 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


eos_ids = GA.eos_token_ids


def seed_everything(seed: int = G.SEED) -> dict:
    """Seed every RNG that touches initialization or dropout, and record the determinism settings."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    return {"seed": seed, "python_random": True, "numpy": True, "torch": True, "torch_cuda": torch.cuda.is_available(),
            "cudnn_deterministic": True, "cudnn_benchmark": False, "deterministic_algorithms": "warn_only",
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


# ----------------------------------------------------------------------------------------------
# Model construction and audits
# ----------------------------------------------------------------------------------------------
def load_base(model_path: str, device: str, tiny: bool = False):
    from transformers import AutoModelForCausalLM

    if tiny:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_path)
        d = cfg.to_dict()
        d.update(hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=2,
                 num_key_value_heads=1, head_dim=16, global_head_dim=16, hidden_size_per_layer_input=8,
                 num_kv_shared_layers=2, layer_types=["sliding_attention", "sliding_attention", "full_attention",
                                                                 "sliding_attention", "sliding_attention", "full_attention"])
        d.pop("per_layer_config", None)
        return AutoModelForCausalLM.from_config(type(cfg).from_dict(d)).to(device)
    return AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                local_files_only=True).to(device)


def module_audit(model) -> dict:
    n_layers = model.config.num_hidden_layers
    found = {"q_proj": {}, "o_proj": {}}
    for name, mod in model.named_modules():
        m = LAYER_RE.search(name)
        if m and isinstance(mod, torch.nn.Linear):
            found[m.group(2)][int(m.group(1))] = {"name": name, "in": mod.in_features, "out": mod.out_features,
                                                  "dtype": str(mod.weight.dtype)}
    for k in ("q_proj", "o_proj"):
        assert sorted(found[k]) == list(range(n_layers)), f"{k}: layers {sorted(found[k])} != 0..{n_layers - 1}"
    return {"n_layers": n_layers, "n_q_proj": len(found["q_proj"]), "n_o_proj": len(found["o_proj"]),
            "q_shapes": sorted({(v["in"], v["out"]) for v in found["q_proj"].values()}),
            "o_shapes": sorted({(v["in"], v["out"]) for v in found["o_proj"].values()}),
            "base_dtypes": sorted({v["dtype"] for d in found.values() for v in d.values()}),
            "example_names": [found["q_proj"][0]["name"], found["o_proj"][n_layers - 1]["name"]]}


def wrap_lora(model):
    from peft import LoraConfig, get_peft_model

    c = GA.LORA_CONFIG
    cfg = LoraConfig(task_type=c["task_type"], r=c["r"], lora_alpha=c["lora_alpha"], lora_dropout=c["lora_dropout"],
                     bias=c["bias"], target_modules=c["target_modules"])
    return get_peft_model(model, cfg)


def trainable_audit(peft_model, n_layers: int) -> dict:
    trainable = [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad]
    assert trainable, "no trainable parameters"
    bad = [n for n, _ in trainable if "lora_A" not in n and "lora_B" not in n]
    assert not bad, f"non-LoRA trainable params: {bad[:5]}"
    for n, _ in trainable:
        assert LAYER_RE.search(n.split(".lora_")[0]) or re.search(r"layers\.\d+\.self_attn\.(q_proj|o_proj)\.lora_", n), n
    q = sum(1 for n, _ in trainable if ".q_proj.lora_A" in n)
    o = sum(1 for n, _ in trainable if ".o_proj.lora_A" in n)
    assert q == n_layers and o == n_layers, (q, o, n_layers)
    frozen_violations = [n for n, p in peft_model.named_parameters()
                         if p.requires_grad and any(f in n for f in FROZEN_PATTERNS)]
    assert not frozen_violations, frozen_violations[:5]
    n_tr = sum(p.numel() for _, p in trainable)
    n_all = sum(p.numel() for p in peft_model.parameters())
    return {"n_trainable_params": int(n_tr), "n_total_params": int(n_all), "n_lora_q_layers": q, "n_lora_o_layers": o,
            "trainable_dtypes": sorted({str(p.dtype) for _, p in trainable}),
            "trainable_names_head": [n for n, _ in trainable[:4]],
            "frozen_checked": list(FROZEN_PATTERNS)}


def adam_moment_audit(opt) -> dict:
    """After a real optimizer step: every trainable tensor has FP32 exp_avg / exp_avg_sq and step >= 1."""
    st = list(opt.state.values())
    assert st, "optimizer state is empty after a step"
    ok = all(s["exp_avg"].dtype == torch.float32 and s["exp_avg_sq"].dtype == torch.float32 for s in st)
    steps = sorted({int(float(s["step"])) for s in st})
    assert ok, "Adam moments are not FP32"
    assert steps and steps[0] >= 1, steps
    return {"n_state_tensors": len(st), "moment_dtypes": ["torch.float32"], "steps": steps}


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
def load_fit(run_root: Path, fit_id: str):
    ex_p, sc_p = GA.fit_files(run_root, fit_id)
    ex = {}
    with open(ex_p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ex[r["example_id"]] = r
    sched = json.loads(sc_p.read_text(encoding="utf-8"))
    assert len(sched["example_ids"]) == G.N_UPDATES * G.EFFECTIVE_BATCH
    return ex, sched


def loss_from_ids(model, ids, n_prompt: int, device) -> torch.Tensor:
    n_reply = len(ids) - n_prompt
    assert n_reply >= 1 and len(ids) <= G.TOKEN_BUDGET, (n_reply, len(ids))
    inp = torch.tensor([ids], device=device)
    attn = torch.ones_like(inp)
    out = model(input_ids=inp, attention_mask=attn, logits_to_keep=n_reply + 1, use_cache=False)
    logits = out.logits[0, :-1, :].float()  # positions predicting reply tokens
    tgt = torch.tensor(ids[n_prompt:], device=device)
    assert logits.shape[0] == tgt.shape[0], (logits.shape, tgt.shape)
    return torch.nn.functional.cross_entropy(logits, tgt, reduction="mean")


def example_loss(model, tok, rec, device) -> tuple:
    ids, labels = G.tokenize_example(tok, rec["prompt"], rec["reply"])
    n_prompt = labels.count(-100)
    return loss_from_ids(model, ids, n_prompt, device), len(ids), len(ids) - n_prompt


def run_update(u: int, model, tok, examples, ids, params, opt, sched, accel, device) -> dict:
    """One optimizer update ``u`` (0-based) over its 16 scheduled draws."""
    t_u = time.perf_counter()
    batch = ids[u * G.EFFECTIVE_BATCH:(u + 1) * G.EFFECTIVE_BATCH]
    losses, ntoks = [], 0
    for eid in batch:
        with accel.autocast():
            loss, n_tok, _ = example_loss(model, tok, examples[eid], device)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss {eid}")
        accel.backward(loss / G.EFFECTIVE_BATCH)
        losses.append(float(loss.detach()))
        ntoks += n_tok
    grads = [p.grad for p in params if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise FloatingPointError("non-finite or missing gradients")
    gnorm = float(accel.clip_grad_norm_(params, 1.0))
    lr_now = sched.get_last_lr()[0]
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    dt = time.perf_counter() - t_u
    rec = {"update": u + 1, "loss": float(np.mean(losses)), "grad_norm": gnorm, "lr": lr_now, "tokens": ntoks,
           "sec": round(dt, 2), "tok_per_s": round(ntoks / dt, 1)}
    if device == "cuda":
        rec["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        rec["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    return rec


# ----------------------------------------------------------------------------------------------
# Checkpointing
# ----------------------------------------------------------------------------------------------
def rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def save_ckpt(out: Path, name: str, peft_model, opt, sched, cursor: int, history: list, lineage: dict) -> Path:
    tmp = out / f".{name}.tmp"
    final = out / name
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    peft_model.save_pretrained(tmp / "adapter")
    torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "cursor": cursor,
                "rng": rng_state(), "history": history, "lineage": lineage}, tmp / "state.pt")
    (tmp / "lineage.json").write_text(json.dumps(lineage, indent=1, sort_keys=True))
    (tmp / "DONE").write_text(str(cursor))
    old = out / f".{name}.old"
    if final.exists():
        if old.exists():
            shutil.rmtree(old)
        os.replace(final, old)
    os.replace(tmp, final)
    if old.exists():
        shutil.rmtree(old)
    return final


def load_ckpt(ckdir: Path, peft_model, opt, sched, lineage: dict):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    st = torch.load(ckdir / "state.pt", map_location="cpu", weights_only=False)
    if st.get("lineage") != lineage:
        diff = sorted(k for k in set(lineage) | set(st.get("lineage") or {})
                      if (st.get("lineage") or {}).get(k) != lineage.get(k))
        raise SystemExit(f"[07] refusing to resume {ckdir}: lineage differs in {diff}")
    sd = load_file(str(ckdir / "adapter" / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(peft_model, sd)
    unexpected = getattr(res, "unexpected_keys", [])
    assert not unexpected, unexpected[:5]
    opt.load_state_dict(st["optimizer"])
    sched.load_state_dict(st["scheduler"])
    set_rng_state(st["rng"])
    return st["cursor"], st["history"]


def adapter_sha(adir: Path) -> str:
    return G.sha256_file(adir / "adapter_model.safetensors")


def lora_vector(peft_model) -> torch.Tensor:
    return torch.cat([p.detach().float().flatten().cpu() for n, p in sorted(peft_model.named_parameters())
                      if "lora_" in n])


# ----------------------------------------------------------------------------------------------
# Generation helper (shared with the preflight)
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def greedy(model, tok, prompts, max_new_tokens: int, device) -> tuple:
    tok.padding_side = "left"
    texts = [wrap_gemma4_turn(p) for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    t0 = time.perf_counter()
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                         top_k=None, eos_token_id=eos_ids(tok), pad_token_id=tok.pad_token_id, use_cache=True)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    new = out[:, enc["input_ids"].shape[1]:]
    eos = set(eos_ids(tok)) | {tok.pad_token_id}
    n_tok = [int(next((i for i, t in enumerate(row.tolist()) if t in eos), len(row))) for row in new]
    return [row.tolist() for row in new], tok.batch_decode(new, skip_special_tokens=True), dt, n_tok


def word_prefix_parity(generated: str, reference: str) -> dict:
    """Compare every complete generated word (the last may be cut by the token cap) with the reference."""
    g, r = generated.split(), reference.split()
    n_cmp = min(len(g) - 1, len(r))
    ok = n_cmp >= PARITY_MIN_WORDS and g[:n_cmp] == r[:n_cmp]
    return {"n_words_compared": max(0, n_cmp), "min_words": PARITY_MIN_WORDS, "identical_prefix": bool(ok),
            "generated_head": generated[:160], "reference_head": reference[:160]}


def timing_workload(tok, sanity_tasks: Path) -> list:
    """Outcome-independent fixed workload: the sealed IFNG prompt tiled to exactly TOKEN_BUDGET tokens."""
    ifng = next(json.loads(l) for l in open(sanity_tasks, encoding="utf-8")
                if l.strip() and json.loads(l)["run_id"].endswith("IFNG__T0"))
    base = tok(wrap_gemma4_turn(ifng["prompt"]), add_special_tokens=False)["input_ids"]
    ids = (base * (TIMING_SEQ_TOKENS // len(base) + 1))[:TIMING_SEQ_TOKENS]
    return [ids] * G.EFFECTIVE_BATCH


# ----------------------------------------------------------------------------------------------
def preflight_path(args) -> Path:
    """The one authoritative preflight record of a run root. No flag can redirect it."""
    return Path(args.run_root) / "preflight" / "preflight.json"


def check_preflight_destination(args) -> None:
    canon = preflight_path(args)
    if args.preflight_out is not None and Path(args.preflight_out).resolve() != canon.resolve():
        raise SystemExit(f"[07] --preflight-out {args.preflight_out} is not the canonical record {canon}")
    if Path(args.out_dir).resolve() != canon.parent.resolve():
        raise SystemExit(f"[07] preflight --out-dir {args.out_dir} must be the canonical {canon.parent}")


def publish_result(args, rep: dict) -> Path:
    """Publish this attempt's complete result, under the run root's preflight lock and only while this worker still
    owns the current attempt. If a newer attempt has replaced ``preflight.json`` (another ``attempt_id``), nothing is
    written and ``GA.PreflightSuperseded`` exits nonzero; if the lock is held, ``GA.PreflightLockTimeout`` is raised and
    nothing is written either."""
    out = GA.publish_preflight(preflight_path(args), rep, attempt_id=args.preflight_attempt_id, owner_check=True)
    args.preflight_published = True
    return out


def main(argv=None) -> None:
    args = parse_args(argv)
    if not args.preflight_only:
        run(args)
        return
    # The canonical authoritative record is invalidated first, so a crash, kill, timeout or bad flag never leaves an
    # older pass in place (the cluster worker and submitter also invalidate it before any shell setup). The attempt ID
    # comes from submit_gate2.sh -> gate2_task.sh (GATE2_PREFLIGHT_ATTEMPT_ID), which already claimed preflight.json
    # for it; then this worker must still own the record, checked under the strict lock before its first write
    # (a superseded ID exits nonzero via GA.PreflightSuperseded, a held lock via GA.PreflightLockTimeout, and neither
    # touches preflight.json). Run by hand (no ID), 07 claims a fresh attempt itself.
    out = preflight_path(args)
    inherited = os.environ.get(GA.PREFLIGHT_ATTEMPT_ENV, "").strip()
    args.preflight_attempt_id = inherited or GA.new_attempt_id()
    args.preflight_published = False
    GA.publish_preflight(out, {"status": "in_progress", "all_ok": False, "fit_id": args.fit_id, "stage": "step07_started",
                               "slurm_job": os.environ.get("SLURM_JOB_ID")},
                         attempt_id=args.preflight_attempt_id, owner_check=bool(inherited))
    try:
        check_preflight_destination(args)
        run(args)
    except GA.PreflightSuperseded:
        args.preflight_published = True  # a newer attempt owns preflight.json; never overwrite it
        raise
    except BaseException as e:  # noqa: BLE001 - every failure must be recorded, then re-raised
        if not args.preflight_published:
            try:
                GA.publish_preflight(out, {"status": "error", "all_ok": False, "fit_id": args.fit_id,
                                           "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(),
                                           "slurm_job": os.environ.get("SLURM_JOB_ID")},
                                     attempt_id=args.preflight_attempt_id, owner_check=True)
                log(f"PREFLIGHT ERROR -> {out}: {type(e).__name__}: {e}")
            except (GA.PreflightSuperseded, GA.PreflightLockTimeout) as sup:
                log(f"PREFLIGHT ERROR not recorded: {sup}")
        raise


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--fit-id", required=True)
    ap.add_argument("--model", required=True, help="local snapshot directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="<adapters>/<fit_id> (or <run>/preflight)")
    ap.add_argument("--ckpt-every", type=int, default=8)
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--preflight-out", type=Path, default=None,
                    help="optional; must equal the canonical <run-root>/preflight/preflight.json")
    ap.add_argument("--sanity-tasks", type=Path, default=ROOT / "data" / "sanity" / "sanity_tasks.jsonl")
    ap.add_argument("--sanity-reference", type=Path, default=ROOT / "data" / "sanity" / "gate1_sherlock_reference.json")
    ap.add_argument("--max-updates", type=int, default=None, help="debug only; writes to <out-dir>/debug/")
    ap.add_argument("--tiny", action="store_true", help="CPU unit test with a tiny random Gemma4 config")
    return ap.parse_args(argv)


def run(args) -> None:
    ident, manifest, errs = GA.load_verified_run(args.run_root, ROOT, model_dir=None if args.tiny else Path(args.model))
    GA.require(errs, "run identity")
    GA.require(GA.verify_split_c_inputs(ident, sanity_tasks=args.sanity_tasks, sanity_reference=args.sanity_reference),
               "Split C inputs (sealed tasks and Gate 1 cluster parity reference)")

    from accelerate import Accelerator
    from transformers import AutoTokenizer

    if not args.preflight_only:
        am = GA.alias_map(args.run_root)
        assert am.get(args.fit_id) == args.fit_id, f"{args.fit_id} is not a canonical training (aliases {am})"
    lineage = GA.expected_lineage(args.run_root, args.fit_id, ident, manifest)
    debug = args.max_updates is not None
    out_dir = args.out_dir / "debug" if debug else args.out_dir

    determinism = seed_everything(G.SEED)
    device = "cpu" if args.tiny else "cuda"
    accel = Accelerator(mixed_precision="no" if args.tiny else "bf16", cpu=args.tiny)
    env = {"torch": torch.__version__, "cuda": torch.version.cuda, "host": os.uname().nodename,
           "slurm_job": os.environ.get("SLURM_JOB_ID"), "restart": os.environ.get("SLURM_RESTART_COUNT", "0")}
    if not args.tiny:
        import peft
        import transformers
        import accelerate

        env.update(transformers=transformers.__version__, peft=peft.__version__, accelerate=accelerate.__version__,
                   gpu=torch.cuda.get_device_name(0), bf16=torch.cuda.is_bf16_supported(),
                   vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
    log(f"env {env} determinism {determinism}")

    final = out_dir / "adapter_final"
    if not args.preflight_only and not debug and (final / "DONE").exists():
        _, errs = GA.verify_checkpoint(args.run_root, args.fit_id, ident, manifest)
        GA.require(errs, f"existing adapter_final of {args.fit_id} (stale or incomplete lineage)")
        log("adapter_final already complete and its lineage verified; nothing to do")
        return

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if eos_ids(tok) != ident["generation"]["eos_token_ids"]:
        raise SystemExit(f"[07] tokenizer EOS IDs {eos_ids(tok)} != run identity {ident['generation']['eos_token_ids']}")
    examples, schedule = load_fit(args.run_root, args.fit_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    base = load_base(args.model, device, args.tiny)
    audit = module_audit(base)
    log(f"module audit {audit}")
    model = wrap_lora(base)
    tr_audit = trainable_audit(model, audit["n_layers"])
    init_sha = G.sha256_bytes(lora_vector(model).numpy().tobytes())
    log(f"trainable audit {tr_audit} init_lora_sha={init_sha[:12]} (load {time.perf_counter() - t_load:.0f}s)")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    model, opt, sched = accel.prepare(model, opt, sched)

    ids = schedule["example_ids"]
    n_updates = G.N_UPDATES if not debug else min(args.max_updates, G.N_UPDATES)
    cursor, history = 0, []
    latest = out_dir / "ckpt_latest"
    if not args.preflight_only and (latest / "DONE").exists():
        cursor, history = load_ckpt(latest, accel.unwrap_model(model), opt, sched, lineage)
        log(f"resumed from {latest} at update {cursor} (lineage verified)")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    moments = None
    epoch_sha = {}
    for e in range(1, G.N_EPOCHS + 1):
        ep = out_dir / f"ckpt_epoch{e}"
        if (ep / "DONE").exists():
            if json.loads((ep / "lineage.json").read_text()) != json.loads(json.dumps(lineage, sort_keys=True)):
                raise SystemExit(f"[07] {ep} belongs to a different lineage; refusing to reuse it")
            epoch_sha[str(e)] = adapter_sha(ep / "adapter")
    for u in range(cursor, n_updates if not args.preflight_only else 1):
        rec = run_update(u, model, tok, examples, ids, params, opt, sched, accel, device)
        if moments is None:
            moments = adam_moment_audit(opt)
        history.append(rec)
        log(json.dumps(rec))
        if args.preflight_only:
            break
        done = u + 1
        epoch_end = done % (G.N_UPDATES // G.N_EPOCHS) == 0
        if epoch_end or done % args.ckpt_every == 0 or done == n_updates:
            save_ckpt(out_dir, "ckpt_latest", accel.unwrap_model(model), opt, sched, done, history, lineage)
            if epoch_end:
                e = done // (G.N_UPDATES // G.N_EPOCHS)
                ep = save_ckpt(out_dir, f"ckpt_epoch{e}", accel.unwrap_model(model), opt, sched, done, history, lineage)
                epoch_sha[str(e)] = adapter_sha(ep / "adapter")
                log(f"epoch {e} checkpoint saved sha={epoch_sha[str(e)][:12]}")
    if moments is None and cursor:  # resumed past the last update: moments still verifiable from restored state
        moments = adam_moment_audit(opt)

    pm = accel.unwrap_model(model)
    if args.preflight_only:
        preflight(args, ident, lineage, pm, tok, examples, schedule, history, audit, tr_audit, env, determinism,
                  moments, device, params, opt, sched, accel, init_sha)
        return

    assert len(history) == n_updates and [h["update"] for h in history] == list(range(1, n_updates + 1))
    tmp = out_dir / ".adapter_final.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    if debug:
        src = latest / "adapter"
        final = out_dir / f"adapter_debug_u{n_updates}"
    else:
        assert str(G.N_EPOCHS) in epoch_sha, "epoch-3 checkpoint missing"
        assert [h["lr"] for h in history] == G.lr_sequence(), "applied LR sequence differs from the locked schedule"
        src = out_dir / f"ckpt_epoch{G.N_EPOCHS}" / "adapter"
    shutil.copytree(src, tmp)
    GA.require(GA.validate_adapter_config(GA.load_adapter_config(tmp), args.fit_id), "saved adapter_config.json")
    dg = GA.adapter_digest(tmp)
    meta = {"fit_id": args.fit_id, "debug": debug, "n_updates": len(history),
            "selection": f"epoch {G.N_EPOCHS} checkpoint" if not debug else f"DEBUG update {n_updates}",
            "adapter_sha256": adapter_sha(tmp), "adapter_config_sha256": dg["adapter_config_sha256"],
            "adapter_digest": dg["digest"], "epoch_adapter_sha256": epoch_sha, "lineage": lineage,
            "history": history, "module_audit": audit, "trainable_audit": tr_audit, "env": env,
            "determinism": determinism, "init_lora_sha256": init_sha,
            "adam_moments_fp32": bool(moments), "adam_moment_audit": moments,
            "lora": {**GA.LORA_CONFIG, "lr": LR, "warmup": WARMUP}}
    if not debug:
        assert meta["adapter_sha256"] == epoch_sha[str(G.N_EPOCHS)]
    (tmp / "train_meta.json").write_text(json.dumps(meta, indent=1))
    (tmp / "DONE").write_text("ok")
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)
    if not debug:
        _, errs = GA.verify_checkpoint(args.run_root, args.fit_id, ident, manifest)
        GA.require(errs, "freshly written adapter_final")
    log(f"TRAIN_DONE {args.fit_id} updates={len(history)} digest={meta['adapter_digest'][:12]} debug={debug}")


def preflight(args, ident, lineage, pm, tok, examples, schedule, history, audit, tr_audit, env, determinism,
              moments, device, params, opt, sched, accel, init_sha) -> None:
    from peft import PeftModel

    h = history[0]
    rep = {"gate2_run_id": ident["run_id"], "fit_id": args.fit_id, "mode": ident["mode"], "env": env,
           "status": "running",
           "determinism": determinism, "init_lora_sha256": init_sha, "module_audit": audit,
           "trainable_audit": tr_audit, "one_update": h, "adam_moment_audit": moments}

    # ---- checkpoint-resume equivalence on update 2: continue in memory vs restore the saved state and redo it
    ck = args.out_dir / "preflight_ckpt"
    save_ckpt(args.out_dir, "preflight_ckpt", pm, opt, sched, 1, history, lineage)
    pm.train()
    run_update(1, pm, tok, examples, schedule["example_ids"], params, opt, sched, accel, device)
    v_cont = lora_vector(pm)
    load_ckpt(ck, pm, opt, sched, lineage)
    run_update(1, pm, tok, examples, schedule["example_ids"], params, opt, sched, accel, device)
    v_res = lora_vector(pm)
    rel = float((v_cont - v_res).norm() / max(v_cont.norm(), 1e-12))
    rep["resume_equivalence"] = {"update": 2, "relative_l2_diff": rel, "tolerance": RESUME_REL_TOL,
                                 "bitwise_identical": bool(torch.equal(v_cont, v_res))}

    # ---- outcome-independent timing workload (Section 6.7): fixed-length sealed-prompt sequences
    pm.train()
    work = timing_workload(tok, args.sanity_tasks)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for ids in work:
        with accel.autocast():
            loss = loss_from_ids(pm, ids, len(ids) - TIMING_REPLY_TOKENS, device)
        accel.backward(loss / G.EFFECTIVE_BATCH)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    opt.zero_grad(set_to_none=True)
    tps = sum(len(x) for x in work) / dt
    n_draws = G.N_EPOCHS * G.DRAWS_PER_EPOCH
    proj_h = n_draws * TIMING_SEQ_TOKENS / tps / 3600.0
    rep["timing_workload"] = {"n_sequences": len(work), "seq_tokens": TIMING_SEQ_TOKENS,
                              "supervised_tokens": TIMING_REPLY_TOKENS, "sec": dt, "tokens_per_s": tps,
                              "source": "sealed Split C IFNG prompt tiled; no training row or outcome"}
    rep["projected_fit_hours"] = proj_h
    rep["branch"] = "2fold" if proj_h <= FIT_BUDGET_HOURS else "7030"
    rep["branch_rule"] = (f"2fold if {n_draws} draws x {TIMING_SEQ_TOKENS} tokens / measured fixed-workload "
                          f"tokens per second <= {FIT_BUDGET_HOURS} h (unrounded), else 7030 (Section 6.2, 6.7)")
    rep["descriptive_scheduled_token_projection_hours"] = schedule["scheduled_tokens"] / tps / 3600.0

    # ---- save/reload parity (adapter enabled; in-memory training model vs adapter reloaded from disk)
    pm.eval()
    pm.config.use_cache = True
    sample = [examples[i]["prompt"] for i in schedule["example_ids"][:2]]
    greedy(pm, tok, sample[:1], 4, device)  # warmup
    ids_mem, txt_mem, _, _ = greedy(pm, tok, sample, 48, device)
    adir = args.out_dir / "preflight_adapter"
    if adir.exists():
        shutil.rmtree(adir)
    pm.save_pretrained(adir)
    cfg_errs = GA.validate_adapter_config(GA.load_adapter_config(adir), "preflight_adapter")
    rep["adapter_config"] = {"errors": cfg_errs, **GA.adapter_digest(adir)}
    del pm
    torch.cuda.empty_cache() if device == "cuda" else None

    # ---- runtime flag 3: same-GPU parity gate on the sealed T=0 Split C batch. One fresh base is loaded on this GPU
    # and generates unwrapped; the same object is then wrapped by PEFT with the saved adapter and generates the
    # identical batch with the adapter disabled (same padding, precision, attention backend, stopping rule, cap).
    sanity = [json.loads(l) for l in open(args.sanity_tasks, encoding="utf-8") if l.strip()]
    t0_tasks = sorted([t for t in sanity if float(t["temperature"]) == 0.0], key=lambda t: len(t["prompt"]))
    t0_prompts = [t["prompt"] for t in t0_tasks]
    base2 = load_base(args.model, device, args.tiny)
    base2.eval()
    attn = getattr(base2.config, "_attn_implementation", None)
    dtype = str(next(base2.parameters()).dtype)
    ids_plain, txt_plain, _, n_plain = greedy(base2, tok, t0_prompts, PARITY_NEW_TOKENS, device)
    re_model = PeftModel.from_pretrained(base2, str(adir)).eval()
    with re_model.disable_adapter():
        ids_dis, txt_dis, _, n_dis = greedy(re_model, tok, t0_prompts, PARITY_NEW_TOKENS, device)
    ids_on, _, _, _ = greedy(re_model, tok, t0_prompts, PARITY_NEW_TOKENS, device)
    rep["same_gpu_parity"] = {
        "rule": "token IDs of the unwrapped base == PEFT adapter-disabled model, same GPU, same batch (gating)",
        "gpu": env.get("gpu"), "dtype": dtype, "attn_implementation": attn, "padding_side": tok.padding_side,
        "eos_token_ids": eos_ids(tok), "max_new_tokens": PARITY_NEW_TOKENS, "batch_run_ids": [t["run_id"] for t in t0_tasks],
        "identical_token_ids": ids_plain == ids_dis,
        "per_task": {t["run_id"]: {"identical": a == b, "n_tokens_base": na, "n_tokens_disabled": nb}
                     for t, a, b, na, nb in zip(t0_tasks, ids_plain, ids_dis, n_plain, n_dis)},
        "adapter_enabled_differs_descriptive": ids_on != ids_dis}
    # ---- historical comparison with the saved Gate 1 cluster H100 text (descriptive only, never gates all_ok)
    ref = json.loads(args.sanity_reference.read_text())["records"]
    rep["historical_h100_reference_parity_descriptive"] = {
        "note": "descriptive reproducibility record; BF16 reduction order may differ across GPU SKUs",
        "per_task": {t["run_id"]: word_prefix_parity(txt, ref[t["run_id"]]["raw_output"])
                     for t, txt in zip(t0_tasks, txt_dis)}}

    ids_re, txt_re, _, _ = greedy(re_model, tok, sample, 48, device)
    rep["save_reload_parity"] = {"identical_tokens": ids_mem == ids_re, "n_prompts": len(sample),
                                 "head_mem": txt_mem[0][:120], "head_reloaded": txt_re[0][:120]}

    # ---- generation throughput (descriptive; adapter enabled and disabled)
    gen_prompts = [examples[i]["prompt"] for i in schedule["example_ids"][:16]]
    thr = {}
    for label in ("lora", "frozen"):
        if label == "frozen":
            with re_model.disable_adapter():
                _, _, dt, nt = greedy(re_model, tok, gen_prompts, 512, device)
        else:
            _, _, dt, nt = greedy(re_model, tok, gen_prompts, 512, device)
        bs = len(gen_prompts)
        thr[f"{label}_bs{bs}"] = {"sec": round(dt, 1), "max_new_tokens": 512, "steps": max(nt),
                                  "gen_tokens": int(sum(nt)), "seq_per_s": round(bs / dt, 3),
                                  "est_sec_per_prompt_2048": round(dt / bs * 2048 / max(1, max(nt)), 2)}
    rep["generation_throughput"] = thr
    if device == "cuda":
        rep["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    rep["checks"] = {
        "finite_loss_and_grads": bool(np.isfinite(h["loss"]) and np.isfinite(h["grad_norm"]) and h["grad_norm"] > 0),
        "adam_moments_fp32_after_step": bool(moments),
        "lr_first_update": h["lr"] == G.lr_sequence()[0],
        "resume_equivalence": rel <= RESUME_REL_TOL,
        "same_gpu_base_vs_adapter_disabled_token_parity": bool(rep["same_gpu_parity"]["identical_token_ids"]),
        "save_reload_identical": rep["save_reload_parity"]["identical_tokens"],
        "adapter_config_locked": not cfg_errs,
        "q_o_counts": audit["n_q_proj"] == audit["n_o_proj"] == audit["n_layers"],
        "timing_projection_finite": bool(np.isfinite(proj_h) and proj_h > 0),
    }
    assert tuple(rep["checks"]) == GA.REQUIRED_PREFLIGHT_CHECKS, "preflight check inventory drifted from the lock"
    rep["all_ok"] = all(v is True for v in rep["checks"].values())
    rep["status"] = "complete"
    rep["split_c_inputs"] = ident["split_c_inputs"]
    out = publish_result(args, rep)
    log(f"PREFLIGHT {'OK' if rep['all_ok'] else 'FAIL'} branch={rep['branch']} -> {out}")
    log(json.dumps({k: rep[k] for k in ("projected_fit_hours", "branch", "checks")}))
    if not rep["all_ok"]:
        sys.exit(3)


if __name__ == "__main__":
    main()
