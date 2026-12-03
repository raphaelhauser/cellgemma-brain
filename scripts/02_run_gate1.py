"""BrainPerturbBench Gate 1 runner for CellGemma (native bfloat16) on CUDA GPUs.

Backends
--------
* ``hf``   : PyTorch + transformers (>=5.x, ``Gemma4ForCausalLM``) batched greedy ``generate()``
             with SDPA attention. Works on every cluster GPU node with CUDA driver >= 12.4
             (driver ``12040``), using the container's ``torch==2.6.0+cu124`` stack.
* ``vllm`` : used only if ``vllm`` is importable AND CUDA initialises on this node. PyPI
             ``vllm>=0.34`` wheels are built for CUDA 13.0 and fail on the cluster's 12.4 driver,
             so the default container does not ship vLLM.
* ``auto`` : (default) vllm if usable, otherwise hf.

Outputs are appended per batch to a JSONL file (fsync'd); on restart (e.g. after a Slurm
preemption with ``--requeue``) completed ``run_id``s are skipped and a torn trailing line is
repaired atomically.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Set, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

from cellgemma_brain.cellgemma_core import MODEL_ID, parse_genes, wrap_gemma4_turn

TOP_P = 0.95
TOP_K = 64


def resolve_model_path(data_root: Path) -> str:
    """Resolve local cached HF snapshot path when running offline on compute nodes."""
    manifest_path = data_root / "download_manifest.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        snap = m.get("model_snapshot_dir")
        if snap and Path(snap).exists():
            return snap
    return MODEL_ID


def load_done_ids(path: Path) -> Set[str]:
    """Read completed run_ids; atomically drop a torn/corrupt trailing line left by preemption."""
    if not path.exists():
        return set()
    good: List[str] = []
    done: Set[str] = set()
    dropped = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                rid = rec["run_id"]
            except (json.JSONDecodeError, KeyError, TypeError):
                dropped += 1
                continue
            if rid in done:
                continue
            done.add(rid)
            good.append(line if line.endswith("\n") else line + "\n")
    if dropped:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(good)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        print(f"[resume] dropped {dropped} corrupt line(s) from {path}")
    return done


def append_records(path: Path, records: Sequence[dict]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def eos_token_ids(tok) -> List[int]:
    ids: List[int] = []
    for cand in [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>"), tok.convert_tokens_to_ids("<eos>")]:
        if isinstance(cand, int) and cand >= 0 and cand != tok.unk_token_id and cand not in ids:
            ids.append(cand)
    return ids


def cuda_ready() -> Tuple[bool, str]:
    try:
        if not torch.cuda.is_available():
            return False, "torch.cuda.is_available() is False"
        torch.cuda.init()
        return True, torch.cuda.get_device_name(0)
    except Exception as exc:  # driver too old, no device, ...
        return False, f"{type(exc).__name__}: {exc}"


def vllm_usable() -> Tuple[bool, str]:
    try:
        import vllm  # noqa: F401
    except Exception as exc:
        return False, f"vllm not importable ({type(exc).__name__}: {exc})"
    return True, f"vllm {vllm.__version__}"


# --------------------------------------------------------------------------------------
# Backends: each returns generate(texts, temperature) -> List[str]
# --------------------------------------------------------------------------------------


def build_hf_backend(model_ref: str, tok, local_only: bool, eos_ids: List[int], max_tokens: int) -> Callable:
    from transformers import AutoModelForCausalLM

    attn = os.environ.get("CGBRAIN_ATTN", "sdpa")
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=attn,
        local_files_only=local_only,
    ).eval()
    print(f"[hf] loaded {type(model).__name__} bf16 attn={attn} in {time.perf_counter() - t0:.1f}s")

    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id

    def generate(texts: List[str], temperature: float, seed: int) -> List[str]:
        # wrap_gemma4_turn already contains <bos>; do not add a second one.
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen_kwargs = dict(max_new_tokens=max_tokens, eos_token_id=eos_ids, pad_token_id=pad_id)
        if temperature > 0.0:
            torch.manual_seed(seed)
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=TOP_P, top_k=TOP_K)
        else:
            gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.inference_mode():
            out = model.generate(**enc, **gen_kwargs)
        new_tokens = out[:, enc["input_ids"].shape[1]:]
        return tok.batch_decode(new_tokens, skip_special_tokens=True)

    return generate


def build_vllm_backend(model_ref: str, tok, vram_gb: float, eos_ids: List[int], max_tokens: int) -> Callable:
    from vllm import LLM, SamplingParams

    high_mem = vram_gb >= 70.0
    llm = LLM(
        model=model_ref,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=0.92 if high_mem else 0.90,
        max_num_seqs=64 if high_mem else 24,
        enforce_eager=not high_mem,
        disable_log_stats=True,
    )

    def generate(texts: List[str], temperature: float, seed: int) -> List[str]:
        if temperature > 0.0:
            sp = SamplingParams(temperature=temperature, top_p=TOP_P, top_k=TOP_K, seed=seed,
                                max_tokens=max_tokens, stop_token_ids=eos_ids)
        else:
            sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, stop_token_ids=eos_ids)
        prompts = [{"prompt_token_ids": tok(t, add_special_tokens=False)["input_ids"]} for t in texts]
        outs = llm.generate(prompts, sp)
        return [o.outputs[0].text for o in outs]

    return generate


# --------------------------------------------------------------------------------------


def make_record(t: dict, temp: float, gen_text: str, gmap: Dict[str, int], backend: str) -> dict:
    up, dn, n_inv = parse_genes(gen_text, gmap)
    n_out = len(up) + len(dn)
    return {
        "run_id": t["run_id"],
        "cohort_id": t["cohort_id"],
        "geo_accession": t["geo_accession"],
        "cell_type": t["cell_type"],
        "condition": t["condition"],
        "modality": t["modality"],
        "baseline_mode": t["baseline_mode"],
        "target": t["target"],
        "is_ntc": t["is_ntc"],
        "temperature": temp,
        "backend": backend,
        "up_genes": up,
        "down_genes": dn,
        "n_invalid_tokens": n_inv,
        "valid_token_ratio": round(n_out / max(1, n_out + n_inv), 4),
        "raw_output": gen_text,
    }


def main() -> None:
    default_root = Path(os.environ["SCRATCH"]) / "cellgemma-brain" / "data" if os.environ.get("SCRATCH") else Path("data")
    parser = argparse.ArgumentParser(description="Run CellGemma Gate 1 inference in native bfloat16 (vLLM or transformers).")
    parser.add_argument("--data-root", type=Path, default=default_root)
    parser.add_argument("--tasks", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("results/gate1_predictions.jsonl"))
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--backend", choices=["auto", "hf", "vllm"], default=os.environ.get("CGBRAIN_BACKEND", "auto"))
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto (16 on >=70 GB GPUs, 8 otherwise; vllm: 64)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tasks_path = args.tasks or (args.data_root / "processed" / "gate1_tasks.jsonl")
    all_tasks = [json.loads(line) for line in open(tasks_path, encoding="utf-8") if line.strip()]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done_ids = load_done_ids(args.output)
    pending = [t for t in all_tasks if t["run_id"] not in done_ids]
    print(f"[gate1] Total={len(all_tasks)} | Done={len(done_ids)} | Pending={len(pending)}")
    if not pending:
        print("[gate1] All tasks already completed.")
        return

    ok, info = cuda_ready()
    print(f"[cuda] torch={torch.__version__} built_for_cuda={torch.version.cuda} ready={ok} ({info})")
    if not ok:
        raise SystemExit(
            f"[cuda] CUDA unusable: {info}\n"
            "cluster GPU drivers are CUDA 12.4 (12040): use torch +cu124 wheels, never cu128/cu130."
        )
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[gpu] device={info} | vram={vram_gb:.1f} GB")

    backend = args.backend
    if backend in ("auto", "vllm"):
        v_ok, v_info = vllm_usable()
        print(f"[backend] {v_info}")
        if not v_ok:
            if backend == "vllm":
                raise SystemExit("[backend] --backend vllm requested but vllm is unusable")
            backend = "hf"
        else:
            backend = "vllm"
    print(f"[backend] using {backend}")

    model_ref = args.model or resolve_model_path(args.data_root)
    local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1" or Path(model_ref).exists()
    tok = AutoTokenizer.from_pretrained(model_ref, local_files_only=local_only)
    eos_ids = eos_token_ids(tok)
    print(f"[tok] eos_ids={eos_ids}")

    cohort_idx = json.loads((args.data_root / "processed" / "cohort_index.json").read_text(encoding="utf-8"))
    assert isinstance(cohort_idx, list)
    cohort_vocabs: Dict[str, Dict[str, int]] = {}
    for entry in cohort_idx:
        npz = np.load(Path(entry["path"]) / "pseudobulks.npz")
        cohort_vocabs[entry["cohort_id"]] = {str(g): i for i, g in enumerate(npz["genes"])}

    if backend == "vllm":
        generate = build_vllm_backend(model_ref, tok, vram_gb, eos_ids, args.max_tokens)
        batch_size = args.batch_size or 64
    else:
        generate = build_hf_backend(model_ref, tok, local_only, eos_ids, args.max_tokens)
        batch_size = args.batch_size or (16 if vram_gb >= 70.0 else 8)

    # Group by temperature (sampling params are per batch); sort by prompt length to minimise padding.
    groups: Dict[float, List[dict]] = {}
    for t in pending:
        groups.setdefault(float(t.get("temperature", 0.0)), []).append(t)

    t0 = time.perf_counter()
    n_saved = len(done_ids)
    for temp, items in sorted(groups.items()):
        items.sort(key=lambda t: len(t["prompt"]))
        i = 0
        while i < len(items):
            chunk = items[i : i + batch_size]
            texts = [wrap_gemma4_turn(t["prompt"]) for t in chunk]
            try:
                gens = generate(texts, temp, args.seed + i)
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                torch.cuda.empty_cache()
                batch_size = max(1, batch_size // 2)
                print(f"[oom] reducing batch_size to {batch_size} and retrying")
                continue
            recs = [make_record(t, temp, g, cohort_vocabs[t["cohort_id"]], backend) for t, g in zip(chunk, gens)]
            append_records(args.output, recs)
            n_saved += len(recs)
            i += len(chunk)
            print(f"[progress] {n_saved}/{len(all_tasks)} saved | temp={temp} bs={batch_size} "
                  f"({time.perf_counter() - t0:.1f}s elapsed)", flush=True)

    print(f"[gate1] done: {n_saved}/{len(all_tasks)} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
