"""Write Slurm array task tables for the Gate 2 Fast-Track run from the lock manifest and 06 summary.

plan/train_tasks.tsv   one line per unique training: <fit_id>\\t<generator=set,set;generator=set...>
plan/frozen_tasks.tsv  one line per frozen-backbone generation task: frozen\\t<set,set,...>
plan/plan.json         run ID, branch, alias map, generator->set coverage and digests of both tables; checked by
                       slurm/submit_gate2.sh against the preflight report and the manifest before submission
Identical training sets (same training_content_sha256 and full-pool digest) are trained once; aliases generate their
own sets with the shared adapter under their own generator id, so every fit spec keeps its own ancestry checks.
Every generator's planned sets must equal the inventory derived from the lock (gate2_audit.expected_generator_sets).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cellgemma_brain import gate2 as G  # noqa: E402
from cellgemma_brain import gate2_audit as GA  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    args = ap.parse_args(argv)
    ident, manifest, errs = GA.load_verified_run(args.run_root, ROOT)
    GA.require(errs, "run identity")
    summ = json.loads((args.run_root / "examples" / "summary.json").read_text())
    assert summ["gate2_run_id"] == ident["run_id"], "examples summary belongs to a different run"
    expected = GA.expected_generator_sets(manifest)
    gen_sets = summ["gen_sets"]
    aliases = summ.get("training_aliases", {})
    for canon, al in aliases.items():
        for a in al:
            GA.require(GA.verify_alias(args.run_root, a, canon), f"alias {a}")

    lines, coverage = [], {}
    for fid in summ["unique_trainings"]:
        gens = [fid] + aliases.get(fid, [])
        for g in gens:
            coverage[g] = expected[g]
        lines.append(f"{fid}\t" + ";".join(f"{g}=" + ",".join(expected[g]) for g in gens))
    fit_ids = {f for f in expected if f != GA.FROZEN}
    assert set(coverage) == fit_ids, f"plan does not cover every fit spec exactly once: {fit_ids ^ set(coverage)}"
    for sets in coverage.values():
        for s in sets:
            assert s == "split_c" or s in gen_sets, s

    # frozen: one task per cross-fitted set; test and Split C sets ride along on the smallest tasks
    xf = sorted([s for s in expected[GA.FROZEN] if s.startswith("xfit_")], key=lambda s: gen_sets[s]["n_prompts"])
    small = sorted(s for s in expected[GA.FROZEN] if not s.startswith("xfit_") and s != "split_c") + ["split_c"]
    tasks = [[s] for s in xf]
    for i, s in enumerate(small):
        tasks[i % len(tasks)].append(s)
    assert sorted(s for t in tasks for s in t) == sorted(expected[GA.FROZEN])
    plan = args.run_root / "plan"
    plan.mkdir(exist_ok=True)
    (plan / "train_tasks.tsv").write_text("\n".join(lines) + "\n")
    (plan / "frozen_tasks.tsv").write_text("\n".join("frozen\t" + ",".join(t) for t in tasks) + "\n")
    G.atomic_write_json(plan / "plan.json", {
        "gate2_run_id": ident["run_id"], "mode": manifest["mode"], "n_fit_specs": len(fit_ids),
        "n_train_tasks": len(lines), "n_frozen_tasks": len(tasks), "unique_trainings": summ["unique_trainings"],
        "aliases": aliases, "generator_sets": {**coverage, GA.FROZEN: expected[GA.FROZEN]},
        "train_tasks_sha256": G.sha256_file(plan / "train_tasks.tsv"),
        "frozen_tasks_sha256": G.sha256_file(plan / "frozen_tasks.tsv")})
    print(f"[plan] {len(lines)} training tasks ({len(fit_ids)} fit specs, aliases={aliases}); {len(tasks)} frozen tasks")
    print((plan / "train_tasks.tsv").read_text())
    print((plan / "frozen_tasks.tsv").read_text())


if __name__ == "__main__":
    main()
