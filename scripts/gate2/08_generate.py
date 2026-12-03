"""Gate 2 step 08: Stage 1 generation with an explicit local backbone and an optional PEFT adapter.

HF transformers BF16 + SDPA, greedy (or the sealed Split C sampling temperature), exactly 2,048 new tokens maximum,
EOS and ``<turn|>`` terminators, left padding. Brain prompt sets come from ``<run-root>/examples/gen/<set>.jsonl``
and must equal the inventory derived from the lock manifest; they are parsed against the cohort's measured panel.
Split C prompts come from the sealed ``data/sanity/sanity_tasks.jsonl`` (hashes checked against the manifest) and are
parsed against the vocabulary of their own decoder (``parse``, ``k562``, ``tahoe``) whose digests are pinned.

Every record carries its full identity (run ID, generator, canonical fit, canonical adapter digest over
``adapter_model.safetensors`` and ``adapter_config.json``, base-snapshot digest, tokenizer and EOS IDs bound in the
run identity, panel digest, decoding configuration, unwrapped and wrapped prompt hashes), the raw text, the
``finish_reason`` (stop or length) and ``status`` (ok, empty_stop for an immediate terminator, truncated). The
adapter configuration must equal the locked LoRA configuration on disk and, after loading, in every LoRA layer.
Sampling follows the Gate 1 runner: ``torch.manual_seed(seed + chunk start index)`` within each temperature group.

Resumable: one writer per output JSONL, fsync per batch, a torn trailing line is repaired, and every existing record
is re-validated against the current identity; a stale or conflicting record aborts the job instead of being skipped.
Sharding: ``--shard i --n-shards n`` takes every n-th prompt (after a stable sort by run_id).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cellgemma_brain import gate2 as G  # noqa: E402
from cellgemma_brain import gate2_audit as GA  # noqa: E402
from cellgemma_brain.cellgemma_core import parse_genes, wrap_gemma4_turn  # noqa: E402


def log(msg: str) -> None:
    print(f"[08 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_existing(path: Path) -> Dict[str, dict]:
    """Existing records; a torn trailing line is dropped, any other corruption or duplicate aborts."""
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    recs: Dict[str, dict] = {}
    good = []
    for n, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            if n == len(lines) - 1:
                log(f"resume: dropping torn trailing line in {path}")
                continue
            raise SystemExit(f"[08] corrupt line {n} in {path}")
        if r.get("run_id") in recs:
            raise SystemExit(f"[08] duplicate record {r.get('run_id')} in {path}")
        recs[r["run_id"]] = r
        good.append(line if line.endswith("\n") else line + "\n")
    if len(good) != sum(1 for l in lines if l.strip()):
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(good)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    return recs


def append(path: Path, recs: List[dict]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())


eos_ids = GA.eos_token_ids


def check_loaded_lora(model) -> None:
    """The loaded PEFT model must use exactly the locked rank and scaling (alpha / r) in every LoRA layer."""
    pc = model.peft_config["default"]
    c = GA.LORA_CONFIG
    got = {"r": pc.r, "lora_alpha": pc.lora_alpha, "lora_dropout": pc.lora_dropout, "bias": pc.bias,
           "target_modules": pc.target_modules, "task_type": str(getattr(pc.task_type, "value", pc.task_type))}
    exp = {k: c[k] for k in got}
    assert got == exp, f"loaded LoRA configuration {got} != locked {exp}"
    scal = {float(m.scaling["default"]) for _, m in model.named_modules() if isinstance(getattr(m, "scaling", None), dict)}
    assert scal == {c["lora_alpha"] / c["r"]}, f"LoRA scaling {scal} != {c['lora_alpha'] / c['r']}"


def make_record(t: dict, temp: float, txt: str, stopped: bool, n_gen: int, n_prompt_tokens: int,
                identity: dict, vocab_entry) -> dict:
    """The one generation-record schema (validated by gate2_audit.validate_record)."""
    finish_reason, status = GA.generation_status(stopped, txt)
    gv, panel = vocab_entry
    up, dn, n_inv = parse_genes(txt, gv)
    return {
        "run_id": t["run_id"], "set_id": t["set_id"], "cohort_id": t["cohort_id"], "target": t["target"],
        "is_ntc": bool(t.get("is_ntc", False)), "temperature": float(temp),
        "prompt_sha256": t["prompt_sha256"], "wrapped_prompt_sha256": t["wrapped_prompt_sha256"],
        **identity, "panel_sha256": panel, "decoding_config": GA.decoding_config(temp),
        "n_prompt_tokens": int(n_prompt_tokens), "n_gen_tokens": int(n_gen), "finish_reason": finish_reason,
        "status": status, "raw_output": txt,
        "up_genes": up, "down_genes": dn, "n_invalid_tokens": n_inv,
        "valid_token_ratio": (len(up) + len(dn)) / max(1, len(up) + len(dn) + n_inv),
        "gate2_parse": G.parse_gate2(txt, gv),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--model", required=True, help="local backbone snapshot directory")
    ap.add_argument("--adapter", type=Path, default=None, help="PEFT adapter_final directory (omit for frozen)")
    ap.add_argument("--generator-id", required=True, help="frozen or a fit id (aliases use their canonical adapter)")
    ap.add_argument("--sets", nargs="*", default=[], help="gen set ids under examples/gen/")
    ap.add_argument("--split-c", action="store_true", help="also run the sealed Split C prompts")
    ap.add_argument("--tasks", type=Path, default=ROOT / "data" / "sanity" / "sanity_tasks.jsonl")
    ap.add_argument("--assets-dir", type=Path, default=None, help="Split C vocabulary routing (cellgemma_assets)")
    ap.add_argument("--out-dir", type=Path, required=True, help="<run-root>/generations/<generator-id>")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="Gate 1 runner default")
    args = ap.parse_args(argv)

    lock = args.run_root / "lock"
    ident, manifest, errs = GA.load_verified_run(args.run_root, ROOT, model_dir=Path(args.model),
                                                 assets_dir=args.assets_dir if args.split_c else None)
    GA.require(errs, "run identity")
    assert args.out_dir.resolve() == (args.run_root / "generations" / args.generator_id).resolve(), args.out_dir
    canonical, adapter_sha, errs = GA.resolve_generator(args.run_root, args.generator_id, ident, manifest=manifest)
    GA.require(errs, f"generator {args.generator_id}")
    if args.generator_id == GA.FROZEN:
        assert args.adapter is None, "the frozen generator never loads an adapter"
    else:
        assert args.adapter is not None and args.adapter.resolve() == GA.adapter_dir(args.run_root, canonical).resolve(), \
            f"{args.generator_id} must use adapters/{canonical}/adapter_final"
    allowed = GA.expected_generator_sets(manifest).get(args.generator_id)
    assert allowed is not None, f"unknown generator {args.generator_id}"
    requested = sorted(args.sets + (["split_c"] if args.split_c else []))
    assert set(requested) <= set(allowed), f"{args.generator_id} may not generate {set(requested) - set(allowed)}"

    inventory = GA.expected_inventory(manifest)
    tasks: List[dict] = []
    for sid in args.sets:
        recs, errs = GA.verify_prompt_file(args.run_root, sid, inventory[sid])
        GA.require(errs, f"prompt set {sid}")
        tasks.extend(recs.values())
    vocab = GA.brain_vocab(lock) if args.sets else {}
    if args.split_c:
        assert args.assets_dir, "--split-c requires --assets-dir (explicit vocabulary routing)"
        sc, errs = GA.split_c_prompts(manifest, args.tasks)
        GA.require(errs, "Split C prompts")
        for t in sc.values():
            genes = GA.split_c_vocab(args.assets_dir, t["decoder"])
            assert G.vocab_digest(genes) == G.SPLIT_C_VOCAB_SHA256[t["decoder"]], t["decoder"]
            vocab[t["cohort_id"]] = ({g: i for i, g in enumerate(genes)}, G.vocab_digest(genes))
            tasks.append(t)
    tasks.sort(key=lambda t: t["run_id"])
    assert len({t["run_id"] for t in tasks}) == len(tasks), "duplicate run_ids"
    tasks = [t for i, t in enumerate(tasks) if i % args.n_shards == args.shard]
    missing_vocab = {t["cohort_id"] for t in tasks} - set(vocab)
    assert not missing_vocab, f"no vocabulary for {missing_vocab}"

    def out_path(t: dict) -> Path:
        return args.out_dir / f"{t['set_id']}.jsonl"

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tok.padding_side = "left"
    eos = eos_ids(tok)
    if eos != ident["generation"]["eos_token_ids"]:
        raise SystemExit(f"[08] tokenizer EOS IDs {eos} != run identity {ident['generation']['eos_token_ids']}")
    rid_identity = GA.record_identity(args.generator_id, canonical, adapter_sha, ident, eos)

    # ---- resume: every existing record must validate against the current identity and prompt
    paths = sorted({out_path(t) for t in tasks})
    existing: Dict[str, dict] = {}
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        existing.update(load_existing(p))
    by_id = {t["run_id"]: t for t in tasks}
    stale = []
    for rid, r in existing.items():
        t = by_id.get(rid)
        if t is None:
            continue  # another shard's record
        _, e = GA.validate_record(r, t, generator_id=args.generator_id, canonical=canonical, adapter_sha=adapter_sha,
                                  ident=ident, vocab=vocab[t["cohort_id"]][0], panel_sha256=vocab[t["cohort_id"]][1],
                                  temperature=float(t.get("temperature", 0.0)), parser="gate2")
        if e or r.get("eos_token_ids") != list(eos):
            stale.append((rid, e[:2]))
    if stale:
        raise SystemExit(f"[08] {len(stale)} existing record(s) do not match this run identity; first: {stale[0]}. "
                         "Remove the stale generation files explicitly before resuming.")
    pending = [t for t in tasks if t["run_id"] not in existing]
    log(f"generator={args.generator_id} canonical={canonical} shard={args.shard}/{args.n_shards} total={len(tasks)} "
        f"done={len(tasks) - len(pending)} pending={len(pending)}")
    if not pending:
        log("GENERATE_DONE (nothing pending; existing records verified)")
        return

    from transformers import AutoModelForCausalLM

    log(f"torch={torch.__version__} cuda={torch.version.cuda} gpu={torch.cuda.get_device_name(0)}")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 local_files_only=True).to("cuda")
    if args.adapter:
        from peft import PeftModel

        GA.require(GA.validate_adapter_config(GA.load_adapter_config(args.adapter), args.generator_id),
                   "adapter_config.json")
        assert GA.adapter_digest(args.adapter)["digest"] == adapter_sha, "adapter weights or config changed"
        model = PeftModel.from_pretrained(model, str(args.adapter))
        check_loaded_lora(model)
        assert GA.adapter_digest(args.adapter)["digest"] == adapter_sha, "adapter changed while loading"
        log(f"adapter {args.adapter} digest={adapter_sha[:12]} (weights + config)")
    model.eval()
    stop = set(eos)

    groups: Dict[float, List[dict]] = {}
    for t in pending:
        groups.setdefault(float(t.get("temperature", 0.0)), []).append(t)
    bs = args.batch_size
    t0 = time.perf_counter()
    n_new_total, n_done = 0, 0
    for temp, items in sorted(groups.items()):
        items.sort(key=lambda t: len(t["prompt"]))
        i = 0
        while i < len(items):
            chunk = items[i:i + bs]
            texts = [wrap_gemma4_turn(t["prompt"]) for t in chunk]
            for t, txt in zip(chunk, texts):
                assert G.sha256_text(t["prompt"]) == t["prompt_sha256"], f"prompt hash mismatch {t['run_id']}"
                assert G.sha256_text(txt) == t["wrapped_prompt_sha256"], f"wrapped prompt hash mismatch {t['run_id']}"
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            kw = dict(max_new_tokens=G.MAX_NEW_TOKENS, eos_token_id=eos, pad_token_id=tok.pad_token_id, use_cache=True)
            if temp > 0:
                torch.manual_seed(args.seed + i)  # Gate 1 runner convention (scripts/02_run_gate1.py)
                kw.update(do_sample=True, temperature=temp, top_p=GA.TOP_P, top_k=GA.TOP_K)
            else:
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            try:
                with torch.inference_mode():
                    out = model.generate(**enc, **kw)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                log(f"OOM: batch size -> {bs}")
                continue
            new = out[:, enc["input_ids"].shape[1]:]
            texts_out = tok.batch_decode(new, skip_special_tokens=True)
            recs = []
            for t, row, txt, p_ids in zip(chunk, new.tolist(), texts_out, enc["attention_mask"].sum(dim=1).tolist()):
                first_stop = next((j for j, x in enumerate(row) if x in stop), None)
                stopped = first_stop is not None
                n_gen = first_stop if stopped else len(row)
                if not stopped:
                    assert n_gen == G.MAX_NEW_TOKENS, (t["run_id"], n_gen)
                recs.append(make_record(t, temp, txt, stopped, n_gen, p_ids, rid_identity, vocab[t["cohort_id"]]))
                n_new_total += n_gen
            by_path: Dict[Path, List[dict]] = {}
            for t, r in zip(chunk, recs):
                by_path.setdefault(out_path(t), []).append(r)
            for p, rs in by_path.items():
                append(p, rs)
            n_done += len(recs)
            i += len(chunk)
            el = time.perf_counter() - t0
            log(f"{n_done}/{len(pending)} bs={bs} temp={temp} gen_tok={n_new_total} {el:.0f}s "
                f"({n_new_total / max(el, 1e-9):.0f} tok/s)")
    final = {}
    for p in paths:
        final.update(load_existing(p))
    missing = {t["run_id"] for t in tasks} - set(final)
    assert not missing, f"missing {len(missing)} run_ids"
    log(f"GENERATE_DONE generator={args.generator_id} n={len(tasks)} {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
