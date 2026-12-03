#!/bin/bash
# Gate 2 Fast-Track worker, run INSIDE a Slurm allocation by slurm/submit_gate2.sh (never on a login node).
#   gate2_task.sh prep        CPU: 05_lock_data (+ run identity) -> 06_build_examples -> plan_jobs
#   gate2_task.sh preflight   GPU: 07 --preflight-only on outer_B_columbia (audit, 1 update, resume equivalence,
#                             same-GPU base vs adapter-disabled parity, fixed-workload timing); preflight/preflight.json
#                             is the authoritative latest attempt (all_ok true or false), rewritten on every attempt;
#                             it is invalidated (in_progress) before any setup step of this worker can fail, but
#                             only while it still carries the inherited attempt_id (checked under the lock before
#                             the first write; otherwise exit 4, untouched), and 07 publishes the result only
#                             while preflight.json still carries this attempt_id
#   gate2_task.sh train       GPU array: 07 training for plan/train_tasks.tsv[$SLURM_ARRAY_TASK_ID], then 08 for every
#                             generator that shares the adapter (aliases), adapter enabled
#   gate2_task.sh frozen      GPU array: 08 frozen backbone for plan/frozen_tasks.tsv[$SLURM_ARRAY_TASK_ID]
#   gate2_task.sh fit_score   CPU: 09 decoders + Ridge -> 10 locked scoring -> reproducibility bundle with checksums
set -euo pipefail
MODE="$1"
cd "$(dirname "$0")/.."
source ./slurm/config.sh
: "${GATE2_RUN_ROOT:?GATE2_RUN_ROOT must be set}"
RUN="$GATE2_RUN_ROOT"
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
# preflight: invalidate the authoritative record FIRST, before the Slurm, container, model-snapshot and GPU checks,
# under the attempt ID minted by submit_gate2.sh (a fresh one if this worker was started some other way)
# an inherited ID must still own preflight.json (checked under the lock before the first write): a delayed worker
# of a superseded attempt exits nonzero and never reclaims a newer attempt's record
if [ "$MODE" = "preflight" ]; then
  if [ -n "${GATE2_PREFLIGHT_ATTEMPT_ID:-}" ]; then
    invalidate_preflight worker_started "$GATE2_PREFLIGHT_ATTEMPT_ID" owned || exit $?
  else
    export GATE2_PREFLIGHT_ATTEMPT_ID="$(new_attempt_id)"
    invalidate_preflight worker_started "$GATE2_PREFLIGHT_ATTEMPT_ID" || exit $?
  fi
fi
echo "mode=$MODE host=$(hostname) job=${SLURM_JOB_ID:-none} array=${SLURM_ARRAY_TASK_ID:-none} restarts=${SLURM_RESTART_COUNT:-0} date=$(date)"
[ -n "${SLURM_JOB_ID:-}" ] || { echo "refusing to run outside a Slurm allocation" >&2; exit 2; }
[ -s "$CGB_SIF" ] || { echo "missing $CGB_SIF" >&2; exit 2; }

RUNTIME="$(command -v apptainer || command -v singularity)"
BIND="$CGB_GROUP_ROOT:$CGB_GROUP_ROOT,$CGB_SCRATCH:$CGB_SCRATCH"
ENVS=(--env PYTHONPATH="$CGB_BASE/src" --env PYTHONNOUSERSITE=1 --env HF_HOME="$CGB_HF_HOME"
      --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env TOKENIZERS_PARALLELISM=false
      --env OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" --env CGBRAIN_BACKEND=hf --env CUBLAS_WORKSPACE_CONFIG=:4096:8)
if [ -n "${GATE2_PREFLIGHT_ATTEMPT_ID:-}" ]; then ENVS+=(--env "GATE2_PREFLIGHT_ATTEMPT_ID=$GATE2_PREFLIGHT_ATTEMPT_ID"); fi
PY=("$RUNTIME" exec --bind "$BIND" ${ENVS[@]+"${ENVS[@]}"} "$CGB_SIF" /opt/cgbrain/bin/python)
GPY=("$RUNTIME" exec --nv --bind "$BIND" ${ENVS[@]+"${ENVS[@]}"} "$CGB_SIF" /opt/cgbrain/bin/python)
S="$CGB_BASE/scripts/gate2"
ASSETS="$CGB_DATA/cellgemma_assets"
SNAP="$(${PY[@]+"${PY[@]}"} -c "import json;print(json.load(open('$CGB_DATA/download_manifest.json'))['model_snapshot_dir'])")"
GEN_BS="${GEN_BS:-16}"
if [ "$MODE" != "prep" ] && [ "$MODE" != "fit_score" ]; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
fi

run_generation() {  # $1 generator id, $2 comma-separated sets, $3 adapter dir or "-"
  local gen="$1" sets="$2" adapter="$3" brain=() extra=()
  IFS=',' read -r -a arr <<< "$sets"
  for s in ${arr[@]+"${arr[@]}"}; do
    if [ "$s" = "split_c" ]; then extra=(--split-c --assets-dir "$ASSETS"); else brain+=("$s"); fi
  done
  local ad=()
  [ "$adapter" != "-" ] && ad=(--adapter "$adapter")
  ${GPY[@]+"${GPY[@]}"} "$S/08_generate.py" --run-root "$RUN" --model "$SNAP" ${ad[@]+"${ad[@]}"} --generator-id "$gen" \
    --sets ${brain[@]+"${brain[@]}"} ${extra[@]+"${extra[@]}"} --out-dir "$RUN/generations/$gen" --batch-size "$GEN_BS"
}

case "$MODE" in
  prep)
    ${PY[@]+"${PY[@]}"} "$S/05_lock_data.py" --processed "$CGB_DATA/processed_all" --assets-dir "$ASSETS" \
      --run-root "$RUN" --mode "${GATE2_MODE:-2fold}" --model "$SNAP"
    ${PY[@]+"${PY[@]}"} "$S/06_build_examples.py" --run-root "$RUN" --assets-dir "$ASSETS" --tokenizer "$SNAP"
    ${PY[@]+"${PY[@]}"} "$S/plan_jobs.py" --run-root "$RUN"
    echo "GATE2_PREP_DONE $(date)"
    ;;
  preflight)
    ${GPY[@]+"${GPY[@]}"} "$S/07_train_lora.py" --run-root "$RUN" --fit-id outer_B_columbia --model "$SNAP" \
      --out-dir "$RUN/preflight" --preflight-only  # 07 writes only the canonical $RUN/preflight/preflight.json
    ${PY[@]+"${PY[@]}"} -c "import sys; from cellgemma_brain import gate2_audit as GA; pf=GA.load_preflight_record(sys.argv[1]); \
sys.exit(0 if pf.get('all_ok') is True and pf.get('status') == 'complete' and pf.get('attempt_id') == sys.argv[2] else 3)" \
      "$RUN/preflight/preflight.json" "$GATE2_PREFLIGHT_ATTEMPT_ID" \
      || { echo "preflight did not pass for attempt $GATE2_PREFLIGHT_ATTEMPT_ID (see $RUN/preflight/preflight.json)" >&2; exit 3; }
    echo "GATE2_PREFLIGHT_DONE $(date)"
    ;;
  train)
    LINE="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$RUN/plan/train_tasks.tsv")"
    FIT="$(cut -f1 <<< "$LINE")"; GENS="$(cut -f2 <<< "$LINE")"
    [ -n "$FIT" ] || { echo "no task line $SLURM_ARRAY_TASK_ID" >&2; exit 2; }
    ${GPY[@]+"${GPY[@]}"} "$S/07_train_lora.py" --run-root "$RUN" --fit-id "$FIT" --model "$SNAP" --out-dir "$RUN/adapters/$FIT"
    IFS=';' read -r -a parts <<< "$GENS"
    for part in ${parts[@]+"${parts[@]}"}; do
      run_generation "${part%%=*}" "${part#*=}" "$RUN/adapters/$FIT/adapter_final"
    done
    echo "GATE2_TRAIN_TASK_DONE $FIT $(date)"
    ;;
  frozen)
    LINE="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$RUN/plan/frozen_tasks.tsv")"
    run_generation frozen "$(cut -f2 <<< "$LINE")" -
    echo "GATE2_FROZEN_TASK_DONE $(date)"
    ;;
  fit_score)
    ${PY[@]+"${PY[@]}"} "$S/09_fit_decoders_and_ridge.py" --run-root "$RUN" --assets-dir "$ASSETS"
    ${PY[@]+"${PY[@]}"} "$S/10_score_gate2.py" --run-root "$RUN" --assets-dir "$ASSETS" --out-dir "$RUN/results"
    ART="$CGB_BASE/gate2_artifacts/$(basename "$RUN")"
    mkdir -p "$ART"
    # reproducibility bundle: everything except evaluation labels and bulky training stores, plus a checksum manifest.
    # lock/bundles holds the outcome-free inference bundles (genes, NTC, targets) the scorer reconstructs from; their
    # digests are in lock/manifest.json. sealed/ holds the first prediction seal. inputs/ holds the Split C inputs.
    for d in lock/manifest.json lock/run_identity.json lock/universe_genes.json lock/panel_masks.npz lock/bundles \
             examples plan preflight/preflight.json preflight/preflight_attempts sealed fitted generations results; do
      [ -e "$RUN/$d" ] && mkdir -p "$ART/$(dirname "$d")" && cp -r "$RUN/$d" "$ART/$(dirname "$d")/"
    done
    mkdir -p "$ART/inputs/data"
    cp -r "$CGB_BASE/data/sanity" "$ART/inputs/data/"
    for d in "$RUN"/adapters/*/adapter_final; do
      mkdir -p "$ART/adapters/$(basename "$(dirname "$d")")" && cp -r "$d" "$ART/adapters/$(basename "$(dirname "$d")")/"
    done
    (cd "$ART" && find . -type f ! -name BUNDLE_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > BUNDLE_SHA256SUMS)
    echo "GATE2_FIT_SCORE_DONE $(date) bundle=$ART"
    ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
