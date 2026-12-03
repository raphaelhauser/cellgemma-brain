#!/bin/bash
# Submit Gate 2 Fast-Track stages to Slurm (run on a login node; submission and light JSON checks only).
#   bash slurm/submit_gate2.sh prep                       CPU lock + run identity + examples + plan
#   AFTER=<jid> bash slurm/submit_gate2.sh preflight      one GPU preflight bound to this run
#   TRAIN_TIME=hh:mm:ss FROZEN_TIME=hh:mm:ss bash slurm/submit_gate2.sh main
#        -> training/generation array, frozen generation array, then 09+10 CPU job (afterok on both arrays)
# The default run root is namespaced by the Gate 2 code digest, the design document and the branch, so editing any
# of them starts a fresh namespace. 'preflight' invalidates preflight.json (in_progress) before submitting, and the
# worker invalidates it again before its own setup, so a failed or pending retry never leaves an earlier pass. Each
# attempt carries a unique attempt_id (GATE2_PREFLIGHT_ATTEMPT_ID: submitter -> worker -> 07 -> preflight.json); every
# write holds the run root's preflight lock (strict: never stolen, a timeout fails closed without writing), the worker
# starts and 07 publishes only while preflight.json still carries its own attempt_id, so a superseded or delayed worker
# can never overwrite or reclaim a newer attempt. 'main' refuses to submit unless
# preflight.json (the authoritative latest attempt, rewritten on every pass, fail or crash) is complete with
# all_ok == true and a well-formed attempt_id, and carries exactly gate2_audit.REQUIRED_PREFLIGHT_CHECKS, every one true
# (including the same-GPU base vs adapter-disabled token parity); plan/plan.json exists; the run IDs of preflight, plan and
# lock/run_identity.json agree; both task tables match their plan digests and counts; its branch equals the locked mode
# and the plan; and it ran against the Split C inputs bound in the run identity. 10_score_gate2.py enforces the same.
# All GPU jobs: --requeue, -G 1, a >= 80 GB GPU constraint from GPU_CONSTRAINT, explicit --time. No duplicates.
set -euo pipefail
cd "$(dirname "$0")/.."
source ./slurm/config.sh
STAGE="${1:?usage: submit_gate2.sh prep|preflight|main}"
MODE="${GATE2_MODE:-2fold}"

# keep in sync with cellgemma_brain.gate2_audit.CODE_FILES (the binding check is the run identity inside the jobs)
CODE_FILES=(src/cellgemma_brain/gate2.py src/cellgemma_brain/gate2_audit.py src/cellgemma_brain/cellgemma_core.py
  src/cellgemma_brain/geo_parsers.py scripts/gate2/05_lock_data.py scripts/gate2/06_build_examples.py
  scripts/gate2/07_train_lora.py scripts/gate2/08_generate.py scripts/gate2/09_fit_decoders_and_ridge.py
  scripts/gate2/10_score_gate2.py scripts/gate2/plan_jobs.py scripts/02b_sanity_check_runner.py
  slurm/gate2_task.sh slurm/submit_gate2.sh docs/gate2_design.md)
RUN_KEY="$( (sha256sum ${CODE_FILES[@]+"${CODE_FILES[@]}"}; echo "mode=$MODE") | sha256sum | cut -c1-12)"
export GATE2_RUN_ROOT="${GATE2_RUN_ROOT:-$CGB_SCRATCH/gate2/fasttrack_${MODE}_$RUN_KEY}"
GPU_C="${GPU_CONSTRAINT:?set GPU_CONSTRAINT to a Slurm constraint for GPUs with at least 80 GB}"  # 40 GB GPUs run out of memory (41.9 GB peak)
LOGS="$CGB_BASE/logs/gate2"
mkdir -p "$LOGS" "$GATE2_RUN_ROOT"
TASK="$CGB_BASE/slurm/gate2_task.sh"
EXPORTS="ALL,GATE2_RUN_ROOT=$GATE2_RUN_ROOT,GATE2_MODE=$MODE,GEN_BS=${GEN_BS:-16}"
COMMON=(--partition="$SL_PARTITION" --requeue --export="$EXPORTS")

guard() {
  if squeue --me -h -o "%j" | grep -qx "$1"; then
    echo "job '$1' is already queued/running; not submitting a duplicate" >&2; exit 3
  fi
}
dep() { [ -n "${1:-}" ] && echo "--dependency=afterok:$1" || true; }

# >>> preflight invalidation (keep byte-identical in submit_gate2.sh and gate2_task.sh; the lock protocol mirrors
# cellgemma_brain.gate2_audit.preflight_lock / publish_preflight, which Step 07 uses for its own writes)
new_attempt_id() {  # unique per preflight attempt; carried as GATE2_PREFLIGHT_ATTEMPT_ID submit -> worker -> 07
  printf '%s-%s-%s' "$(date +%Y%m%dT%H%M%S)" "$$" "$(od -An -N8 -tx1 /dev/urandom | tr -d ' \n')"
}
PREFLIGHT_LOCK_TOKEN=""
preflight_lock() {  # $1 preflight dir. Strict mutual exclusion per run root: atomic mkdir, THEN this holder's owner
  # token inside the lockdir. A held lock is never broken or stolen, however old, and a timeout never falls back to an
  # unlocked write: it fails closed and leaves both preflight.json and the holder's lockdir untouched. A lock left by
  # a dead holder is removed by an operator by hand, never automatically.
  local l="$1/.preflight.lock.d" tok i
  tok="shell $$ $(hostname) $(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"
  for i in $(seq 1 "${GATE2_PREFLIGHT_LOCK_TRIES:-600}"); do
    if mkdir "$l" 2>/dev/null; then
      if printf '%s\n' "$tok" > "$l/owner" 2>/dev/null; then PREFLIGHT_LOCK_TOKEN="$tok"; return 0; fi
      rm -f "$l/owner"; rmdir "$l" 2>/dev/null || true  # we created it a moment ago and hold no token: undo, fail
      echo "could not write the owner token of $l" >&2; return 1
    fi
    sleep 0.2
  done
  echo "could not acquire the preflight lock $l (holder: $(cat "$l/owner" 2>/dev/null || echo unknown)); preflight.json and the lock were left untouched (an operator removes a dead holder's lock by hand)" >&2
  return 1
}
preflight_unlock() {  # $1 preflight dir. Removes the lockdir only if it still carries this process's owner token.
  local l="$1/.preflight.lock.d" cur
  cur="$(cat "$l/owner" 2>/dev/null || true)"
  if [ -n "$PREFLIGHT_LOCK_TOKEN" ] && [ "$cur" = "$PREFLIGHT_LOCK_TOKEN" ]; then
    PREFLIGHT_LOCK_TOKEN=""
    rm -f "$l/owner" && rmdir "$l" && return 0
    echo "could not release the preflight lock $l" >&2; return 1
  fi
  echo "preflight lock $l is not owned by this process; left in place" >&2; return 1
}
preflight_owner() {  # $1 preflight.json. Prints its top-level attempt_id; fails (prints nothing) if missing, corrupt or ambiguous.
  # Strict real JSON parsing (python3 stdlib, no container): any duplicate key at any nesting level, a non-object
  # top level, or a missing, non-string, empty or malformed top-level attempt_id fails, as does a missing or failing
  # python3, as does a non-standard NaN / Infinity / -Infinity constant anywhere in the record. Only the top-level
  # attempt_id counts; nested fields of the same name are never consulted.
  [ -f "$1" ] || return 1
  command -v python3 >/dev/null 2>&1 || return 1
  python3 -I -c '
import json, re, sys
def pairs(kv):
    d = {}
    for k, v in kv:
        if k in d:
            raise ValueError("duplicate key %r" % k)
        d[k] = v
    return d
def _reject_constant(c):
    raise ValueError("non-standard JSON constant %r" % c)
try:
    with open(sys.argv[1], "rb") as f:
        obj = json.loads(f.read().decode("utf-8"), object_pairs_hook=pairs, parse_constant=_reject_constant)
except Exception:
    sys.exit(1)
aid = obj.get("attempt_id") if isinstance(obj, dict) else None
if type(aid) is not str or not re.fullmatch(r"[A-Za-z0-9._:-]+", aid):
    sys.exit(1)
sys.stdout.write(aid)
' "$1" 2>/dev/null
}
invalidate_preflight() {  # $1 stage, $2 attempt_id, $3 "owned" if this attempt must already own preflight.json.
  # Shell plus stdlib python3 for the ownership parse only (no container, no GPU). FIRST, under the run root's
  # preflight lock, atomically replace the
  # authoritative preflight.json with an in_progress record (all_ok false) of this attempt, so a failure at any later
  # point leaves no earlier pass; the lock is released only AFTER that replacement. With "owned" (a worker that
  # inherited its attempt ID), preflight.json must still carry exactly $2, checked under the lock BEFORE any write: if
  # it is missing, corrupt or owned by another (newer) attempt, nothing is written and this fails. On a lock timeout
  # nothing is written either. Only THEN, best effort, copy the record into preflight_attempts/: an unwritable
  # history can never block or skip the invalidation.
  local d="$GATE2_RUN_ROOT/preflight" tmp rec cur rc=0
  case "${2:-}" in ""|*[!A-Za-z0-9._:-]*) echo "invalidate_preflight: empty or malformed attempt_id '${2:-}'" >&2; return 2 ;; esac
  mkdir -p "$d" || return 1
  rec="$(printf '{"status": "in_progress", "all_ok": false, "authoritative": true, "attempt_id": "%s", "stage": "%s", "slurm_job": "%s", "written_at": "%s"}' \
    "$2" "$1" "${SLURM_JOB_ID:-none}" "$(date +%Y-%m-%dT%H:%M:%S%z)")"
  tmp="$d/.preflight.json.$$.tmp"
  preflight_lock "$d" || return 1
  if [ "${3:-}" = owned ]; then
    cur="$(preflight_owner "$d/preflight.json" || true)"
    if [ "$cur" != "$2" ]; then
      preflight_unlock "$d" || true
      echo "preflight attempt $2 was superseded (preflight.json carries '${cur:-missing or unreadable}'); not touching it" >&2
      return 4
    fi
  fi
  if printf '%s\n' "$rec" > "$tmp" && mv -f "$tmp" "$d/preflight.json"; then :; else rc=1; rm -f "$tmp"; fi
  preflight_unlock "$d" || rc=1
  [ "$rc" = 0 ] || { echo "could not invalidate $d/preflight.json" >&2; return 1; }
  { mkdir -p "$d/preflight_attempts" &&
    printf '%s\n' "$rec" > "$d/preflight_attempts/$(date +%Y%m%dT%H%M%S)_$$_in_progress_$1.json"; } 2>/dev/null ||
    echo "warning: preflight history trace not written ($d/preflight.json was invalidated)" >&2
}
# <<< preflight invalidation

verify_ready() {  # stdlib-only JSON agreement checks (no compute on the login node)
  python3 - "$GATE2_RUN_ROOT" "$MODE" "$PWD" <<'PY'
import ast, hashlib, json, re, sys
from pathlib import Path
run, mode, repo = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
# the one canonical inventories, read from gate2_audit.py source (stdlib only; never imported on the login node)
_lits = {t.id: ast.literal_eval(n.value) for n in ast.parse((repo / "src/cellgemma_brain/gate2_audit.py").read_text()).body
         if isinstance(n, ast.Assign) for t in n.targets
         if isinstance(t, ast.Name) and t.id in ("REQUIRED_PREFLIGHT_CHECKS", "N_FIT_SPECS")}
REQUIRED, N_FIT_SPECS = tuple(_lits["REQUIRED_PREFLIGHT_CHECKS"]), dict(_lits["N_FIT_SPECS"])
def _nodup(kv):  # strict: a duplicate key at any nesting level is rejected (as in gate2_audit.load_preflight_record)
    d = {}
    for k, v in kv:
        if k in d:
            sys.exit(f"NOT READY: duplicate key {k!r} in a run record")
        d[k] = v
    return d
def _reject_constant(c):  # strict: NaN / Infinity / -Infinity are not JSON (as in gate2_audit.strict_json_loads)
    raise ValueError(f"non-standard JSON constant {c!r}")
def j(p):
    p = run / p
    if not p.exists():
        sys.exit(f"missing {p}")
    try:
        return json.loads(p.read_bytes().decode("utf-8"), object_pairs_hook=_nodup, parse_constant=_reject_constant)
    except ValueError as e:
        sys.exit(f"NOT READY: {p} is not valid JSON ({e})")
ident, man, plan, pf = j("lock/run_identity.json"), j("lock/manifest.json"), j("plan/plan.json"), j("preflight/preflight.json")
sha = lambda p: hashlib.sha256((run / p).read_bytes()).hexdigest()
errs = []
if pf.get("all_ok") is not True: errs.append(f"preflight all_ok is not true (status {pf.get('status')!r})")
if pf.get("status") != "complete" or pf.get("authoritative") is not True:
    errs.append("preflight.json is not a complete authoritative attempt")
_aid = pf.get("attempt_id")  # same rule as preflight_owner and gate2_audit.ATTEMPT_ID_RE
if not (type(_aid) is str and bool(re.fullmatch(r"[A-Za-z0-9._:-]+", _aid))):
    errs.append("preflight record carries no well-formed attempt_id")
chk = pf.get("checks") if isinstance(pf.get("checks"), dict) else {}
missing = [k for k in REQUIRED if k not in chk]
if missing: errs.append(f"preflight check inventory incomplete: missing {missing}")
if sorted(set(chk) - set(REQUIRED)): errs.append(f"preflight check inventory has unknown checks {sorted(set(chk) - set(REQUIRED))}")
failed = [k for k in REQUIRED if k in chk and chk[k] is not True]
if failed: errs.append(f"a preflight check failed: {failed}")
if pf.get("split_c_inputs") != ident.get("split_c_inputs") or not ident.get("split_c_inputs"):
    errs.append("preflight Split C inputs differ from the run identity")
if not (pf.get("gate2_run_id") == plan.get("gate2_run_id") == ident.get("run_id")): errs.append("run IDs disagree")
if not (pf.get("branch") == man.get("mode") == plan.get("mode") == ident.get("mode") == mode):
    errs.append(f"branch disagreement: preflight={pf.get('branch')} manifest={man.get('mode')} plan={plan.get('mode')} "
                f"GATE2_MODE={mode}; re-run prep with GATE2_MODE={pf.get('branch')} (fresh run root)")
if sha("lock/manifest.json") != ident.get("manifest_sha256"): errs.append("manifest digest differs from run identity")
if sha("plan/train_tasks.tsv") != plan.get("train_tasks_sha256"): errs.append("train_tasks.tsv differs from plan.json")
if sha("plan/frozen_tasks.tsv") != plan.get("frozen_tasks_sha256"): errs.append("frozen_tasks.tsv differs from plan.json")
nt = sum(1 for l in (run / "plan/train_tasks.tsv").read_text().splitlines() if l.strip())
if nt != plan.get("n_train_tasks"): errs.append("train_tasks count differs from plan.json")
nf = sum(1 for l in (run / "plan/frozen_tasks.tsv").read_text().splitlines() if l.strip())
if nf != plan.get("n_frozen_tasks"): errs.append("frozen_tasks count differs from plan.json")
nspec = len(man["fits"])
if nspec != plan.get("n_fit_specs") or nspec != N_FIT_SPECS.get(mode): errs.append(f"{nspec} fit specs for {mode}")
if errs:
    sys.exit("NOT READY: " + "; ".join(errs))
print(f"ready: run_id={ident['run_id'][:16]} branch={mode} train_tasks={nt} preflight projected_h={pf.get('projected_fit_hours')}")
PY
}

case "$STAGE" in
  prep)
    guard cgb2-prep
    [ -e "$GATE2_RUN_ROOT/lock/run_identity.json" ] && { echo "$GATE2_RUN_ROOT already locked" >&2; exit 3; }
    JID=$(sbatch --parsable ${COMMON[@]+"${COMMON[@]}"} $(dep "${AFTER:-}") --job-name=cgb2-prep --cpus-per-task=8 --mem=48G \
      --time="${PREP_TIME:-01:30:00}" --output="$LOGS/prep_%j.out" --wrap="bash $TASK prep")
    echo "prep=$JID run_root=$GATE2_RUN_ROOT"
    ;;
  preflight)
    guard cgb2-preflight
    # never touch preflight/ of an un-prepped run root: prep must have written the run identity first
    [ -f "$GATE2_RUN_ROOT/lock/run_identity.json" ] || { echo "run prep first before submitting preflight ($GATE2_RUN_ROOT/lock/run_identity.json missing)" >&2; exit 3; }
    # invalidate any earlier pass now, under a fresh attempt ID that the worker and Step 07 inherit: until the worker
    # that still owns this attempt publishes a complete passing record, 'main' refuses
    export GATE2_PREFLIGHT_ATTEMPT_ID="$(new_attempt_id)"
    invalidate_preflight submitted "$GATE2_PREFLIGHT_ATTEMPT_ID"
    JID=$(sbatch --parsable --partition="$SL_PARTITION" --requeue \
      --export="$EXPORTS,GATE2_PREFLIGHT_ATTEMPT_ID=$GATE2_PREFLIGHT_ATTEMPT_ID" \
      $(dep "${AFTER:-}") --job-name=cgb2-preflight -G 1 -C "$GPU_C" \
      --cpus-per-task=8 --mem=96G --time="${PREFLIGHT_TIME:-01:30:00}" --output="$LOGS/preflight_%j.out" \
      --wrap="bash $TASK preflight")
    echo "preflight=$JID attempt_id=$GATE2_PREFLIGHT_ATTEMPT_ID run_root=$GATE2_RUN_ROOT"
    ;;
  main)
    guard cgb2-train; guard cgb2-frozen; guard cgb2-fitscore
    verify_ready
    NT=$(grep -c . "$GATE2_RUN_ROOT/plan/train_tasks.tsv"); NF=$(grep -c . "$GATE2_RUN_ROOT/plan/frozen_tasks.tsv")
    TJ=$(sbatch --parsable ${COMMON[@]+"${COMMON[@]}"} --job-name=cgb2-train --array=0-$((NT - 1)) -G 1 -C "$GPU_C" \
      --cpus-per-task=8 --mem=96G --time="${TRAIN_TIME:?set TRAIN_TIME from the preflight}" \
      --output="$LOGS/train_%A_%a.out" --wrap="bash $TASK train")
    FJ=$(sbatch --parsable ${COMMON[@]+"${COMMON[@]}"} --job-name=cgb2-frozen --array=0-$((NF - 1)) -G 1 -C "$GPU_C" \
      --cpus-per-task=8 --mem=64G --time="${FROZEN_TIME:?set FROZEN_TIME from the preflight}" \
      --output="$LOGS/frozen_%A_%a.out" --wrap="bash $TASK frozen")
    SJ=$(sbatch --parsable ${COMMON[@]+"${COMMON[@]}"} --dependency=afterok:$TJ:$FJ --job-name=cgb2-fitscore \
      --cpus-per-task=16 --mem=96G --time="${SCORE_TIME:-06:00:00}" --output="$LOGS/fitscore_%j.out" \
      --wrap="bash $TASK fit_score")
    echo "train=$TJ (array 0-$((NT - 1))) frozen=$FJ (array 0-$((NF - 1))) fitscore=$SJ run_root=$GATE2_RUN_ROOT"
    ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
