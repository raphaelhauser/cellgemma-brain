"""Gate 2 shared library: locked constants, splits, transfer priors, Stage 1 serialization, Gate 2 parsing,
numerically safe brain decoder, and scoring metrics.

Everything here is pure (no file system side effects) so the numbered entry points in ``scripts/gate2/`` and
the unit tests in ``tests/test_gate2_*.py`` share one implementation of the locked specification in
``docs/gate2_design.md`` (Sections 1 to 3 plus the Section 6 Fast-Track cross-fitting protocol).

Units: ``lfc`` (``y``) is stored on the log2 scale, ``y = (p - c) / ln 2`` with ``c`` the NTC mean log1p
expression. Prompt baselines ``b`` and decoder residuals ``d`` are native log1p units.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from cellgemma_brain.cellgemma_core import (
    MEAN_GLOBAL_TASK_ONE_HOT,
    ExpressionDecoder,
    build_prompt,
    compute_signed_score,
    perm_z,
    top_genes,
    wrap_gemma4_turn,
    PREAMBLE,
)

LN2 = math.log(2.0)

# ----------------------------------------------------------------------------------------------
# Locked constants (docs/gate2_design.md Sections 1.2 to 2.4 and Section 6)
# ----------------------------------------------------------------------------------------------
SEED = 42
ACTIVE_MIN_SIG = 100
ACTIVE_SENS_SIG = 200
LINEAGES = ("microglia", "astrocytes", "neurons", "neural_progenitors")
LINEAGE_WEIGHTS = {"microglia": 0.40, "astrocytes": 0.20, "neurons": 0.20, "neural_progenitors": 0.20}
CLASSES = ("active", "below", "ntc")
CLASS_WEIGHTS = {"active": 0.65, "below": 0.20, "ntc": 0.15}
N_EPOCHS = 3
DRAWS_PER_EPOCH = 512
EFFECTIVE_BATCH = 16
N_UPDATES = N_EPOCHS * DRAWS_PER_EPOCH // EFFECTIVE_BATCH  # 96
TOKEN_BUDGET = 8192
MAX_NEW_TOKENS = 2048
RESID_FDR = 0.05
RESID_MIN_ABS = 0.05
RESID_CAP_PER_SIGN = 150
PROMPT_TOPK = 1000
TERMINATOR = "<turn|>"
NTC = "Non-Targeting"

QUARANTINE_ACCESSIONS = frozenset({"GSE272093"})
AUDIT_ACCESSIONS = frozenset({"GSE142078"})
B_ACCESSION = "GSE289721"
B_TARGETS = ("AGFG2", "EED", "INPP5D", "MS4A6A", "PVR", "RABEP1")
B_ACTIVE_GENES_EXPECTED = ("INPP5D", "MS4A6A", "RABEP1")
RESERVED_TARGETS = frozenset({"MYC", "IFNG"})
OUTER_TEST_ACCESSIONS = {
    "A_microglia": ("GSE311359",),
    "A_astrocytes": ("GSE182308",),
    "A_neurons": ("GSE289235",),
    "B_columbia": (B_ACCESSION,),
}
A_FOLDS = ("A_microglia", "A_astrocytes", "A_neurons")
PRIMARY_OUTER_FOLDS = A_FOLDS + ("B_columbia",)
ARM4_FIT = "arm4_B_microglia_only"
SPLIT_C_TASKS = ("GSE255658_iMGL_IFNG", "MYC_KD", "Panobinostat")
SPLIT_C_RUN_IDS = ("sanity__smoke__k562_MYC_KD", "sanity__smoke__tahoe_Panobinostat_0.5uM",
                   "sanity__wetlab__GSE255658_iMGL_IFNG__IFNG__T0", "sanity__wetlab__GSE255658_iMGL_IFNG__IFNG__rep0")
# Ordered-vocabulary digests (vocab_digest) of the Gate 1 parse assets routed by 02b_sanity_check_runner.py
SPLIT_C_VOCAB_SHA256 = {
    "parse": "a148c1b16384678e683eab0c759453506fe3a9aa88061aa2e97251e5ae3a4362",
    "k562": "06befa9caeaaf2c0cd0da9ae41b47a2398ab14b01a6c13545e7144eefea61ebe",
    "tahoe": "aa9c8489eaeee309d01937905182dd6a9342e3a54317015a9f74cba33925014e",
}
GATE1_IFNG_SHERLOCK = {"wetlab_concordance_z": 27.58, "sign_accuracy": 0.8484, "n_up": 510, "n_down": 505}
IFNG_Z_MIN = 0.80 * GATE1_IFNG_SHERLOCK["wetlab_concordance_z"]  # 22.064
IFNG_ACC_MIN = 0.80
SMOKE_MIN_UP = SMOKE_MIN_DOWN = 20

# Production statistical budgets (Section 3); the production scorer rejects any override.
N_PERM = 1000
N_BOOT = 10000
N_SHUFFLE_A = 1000
N_PERM_B = 720  # 6! identity permutations of the six B targets
N_EXPECTED_CHECKS = 64

# Learning-rate schedule (Section 2.2): linear warmup over the first ceil(10%) updates, then cosine to exactly zero
LR_PEAK = 1e-4
WARMUP_UPDATES = math.ceil(0.10 * N_UPDATES)  # 10
LOG1P_CP10K_MAX = math.log1p(1e4)  # upper bound of a log1p CP10K mean

# Documented HGNC renames resolved before assigning rows (frozen; applied to intervention identities only).
TARGET_ALIASES = {
    "H2AFZ": "H2AZ1",
    "H2AFV": "H2AZ2",
    "H2AFX": "H2AX",
    "MARCH1": "MARCHF1",
    "MARCH2": "MARCHF2",
    "MARCH5": "MARCHF5",
    "MARCH6": "MARCHF6",
    "MARCH7": "MARCHF7",
    "MARCH8": "MARCHF8",
    "SEPT7": "SEPTIN7",
    "SEPT9": "SEPTIN9",
    "WARS": "WARS1",
    "KIAA1109": "BLTP1",
}

MODALITY_PREFIX = {"CRISPRi": "Gene knockdown", "CRISPRa": "Gene activation", "CRISPR-KO": "Gene knockout"}


def canonical_target(symbol: str) -> str:
    s = symbol.strip().upper()
    return TARGET_ALIASES.get(s, s)


def stable_seed(*parts: object) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:16], 16) % (2**32 - 1)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def vocab_digest(genes: Sequence[str]) -> str:
    """Digest of an ordered gene list (panel or vocabulary)."""
    return sha256_text("\n".join(str(g) for g in genes))


def canonical_sha(obj: object) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default))


def array_sha(a: np.ndarray) -> str:
    """Digest of an array's dtype, shape and raw bytes."""
    a = np.ascontiguousarray(a)
    return sha256_bytes(f"{a.dtype.str}|{a.shape}|".encode() + a.tobytes())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: object) -> None:
    atomic_write_text(path, json.dumps(obj, indent=1, sort_keys=False, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ----------------------------------------------------------------------------------------------
# Data model
# ----------------------------------------------------------------------------------------------
@dataclass
class Cohort:
    cohort_id: str
    accession: str
    lineage: str
    modality: str
    condition: str
    genes: List[str]
    ntc: np.ndarray  # (G,) mean NTC log1p
    targets: List[str]  # canonical target keys, row order of lfc
    raw_targets: List[str]
    lfc: np.ndarray  # (T, G) log2
    fdr: np.ndarray  # (T, G)
    n_sig: np.ndarray  # (T,)
    n_cells: np.ndarray  # (T,)
    n_ntc: int = 0
    gene_idx: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        if not self.gene_idx:
            self.gene_idx = {g: i for i, g in enumerate(self.genes)}

    def row(self, target: str) -> int:
        return self.targets.index(target)

    def is_active(self, target: str) -> bool:
        return int(self.n_sig[self.row(target)]) >= ACTIVE_MIN_SIG


def row_class(n_sig: Optional[int], is_ntc: bool) -> str:
    if is_ntc:
        return "ntc"
    return "active" if int(n_sig) >= ACTIVE_MIN_SIG else "below"


# ----------------------------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------------------------
@dataclass
class FitSpec:
    fit_id: str
    kind: str  # outer | inner | arm4
    outer_fold: str
    train_accessions: List[str]
    purged_targets: List[str]
    heldout_accessions: List[str]  # accessions this fit predicts (test or inner held-out half)
    lineage_restrict: Optional[str] = None
    inner_index: Optional[int] = None

    def to_json(self) -> dict:
        return self.__dict__.copy()


def fitting_accessions(cohorts: Dict[str, Cohort]) -> List[str]:
    accs = sorted({c.accession for c in cohorts.values()})
    return [a for a in accs if a not in QUARANTINE_ACCESSIONS and a not in AUDIT_ACCESSIONS]


def accession_targets(cohorts: Dict[str, Cohort], accessions: Iterable[str]) -> Set[str]:
    accs = set(accessions)
    out: Set[str] = set()
    for c in cohorts.values():
        if c.accession in accs:
            out.update(c.targets)
    return out


def outer_pool(cohorts: Dict[str, Cohort], fold: str) -> Tuple[List[str], Set[str]]:
    """Return (training accessions, globally purged target identities) for an outer fold."""
    test = set(OUTER_TEST_ACCESSIONS[fold])
    accs = [a for a in fitting_accessions(cohorts) if a not in test]
    purged = set(RESERVED_TARGETS) | set(B_TARGETS) | accession_targets(cohorts, test)
    if fold != "B_columbia":
        accs = [a for a in accs if a != B_ACCESSION]
    return accs, purged


def pool_rows(cohorts: Dict[str, Cohort], accessions: Iterable[str], purged: Set[str],
              lineage_restrict: Optional[str] = None) -> List[Tuple[str, str]]:
    """(cohort_id, target) rows usable by a fit, NTC rows included as (cohort_id, NTC)."""
    accs = set(accessions)
    rows: List[Tuple[str, str]] = []
    for cid in sorted(cohorts):
        c = cohorts[cid]
        if c.accession not in accs:
            continue
        if lineage_restrict and c.lineage != lineage_restrict:
            continue
        rows.append((cid, NTC))
        rows.extend((cid, t) for t in c.targets if t not in purged)
    return rows


def accession_primary_lineage(cohorts: Dict[str, Cohort], acc: str) -> str:
    counts = {l: 0 for l in LINEAGES}
    for c in cohorts.values():
        if c.accession == acc and c.lineage in counts:
            counts[c.lineage] += 1
    return max(LINEAGES, key=lambda l: (counts[l], -LINEAGES.index(l)))


def _effective_train_rows(cohorts: Dict[str, Cohort], train: Sequence[str], held: Sequence[str],
                          purged: Set[str]) -> int:
    held_t = {t for _, t in pool_rows(cohorts, held, purged) if t != NTC}
    return len(pool_rows(cohorts, train, purged | held_t))


def _lineages_of(cohorts: Dict[str, Cohort], accs: Iterable[str]) -> Set[str]:
    a = set(accs)
    return {c.lineage for c in cohorts.values() if c.accession in a and c.lineage in LINEAGES}


def inner_partition_2fold(cohorts: Dict[str, Cohort], accessions: Sequence[str], purged: Set[str]) -> List[List[str]]:
    """Deterministic 2-fold accession partition by exhaustive search (Section 6.2).

    Key, minimized lexicographically: (lineages of the pool missing from either half, minus the smaller of the
    two inner fits' effective training-row counts after purging the held-out half's targets, absolute difference
    in held-out rows, sorted accession names). The first accession is pinned to half 0 to remove mirror duplicates.
    """
    accs = sorted(accessions)
    pool_lins = _lineages_of(cohorts, accs)
    n_rows = {a: len(pool_rows(cohorts, [a], purged)) for a in accs}
    best = None
    for r in range(0, len(accs) - 1):
        for combo in itertools.combinations(accs[1:], r):
            h0 = sorted([accs[0], *combo])
            h1 = sorted(a for a in accs if a not in h0)
            if not h1:
                continue
            missing = len(pool_lins - _lineages_of(cohorts, h0)) + len(pool_lins - _lineages_of(cohorts, h1))
            eff = min(_effective_train_rows(cohorts, h1, h0, purged), _effective_train_rows(cohorts, h0, h1, purged))
            diff = abs(sum(n_rows[a] for a in h0) - sum(n_rows[a] for a in h1))
            key = (missing, -eff, diff, tuple(h0))
            if best is None or key < best[0]:
                best = (key, [h0, h1])
    return best[1]


def inner_partition_7030(cohorts: Dict[str, Cohort], accessions: Sequence[str], purged: Set[str]) -> List[str]:
    """Fallback single split: held-out accession set with row share closest to 30% (Section 6.2)."""
    n_rows = {a: len(pool_rows(cohorts, [a], purged)) for a in accessions}
    total = sum(n_rows.values())
    best = None
    accs = sorted(accessions)
    for r in range(1, len(accs)):
        for combo in itertools.combinations(accs, r):
            share = sum(n_rows[a] for a in combo) / total
            train_lins = _lineages_of(cohorts, [a for a in accs if a not in combo])  # every lineage, not primary only
            key = (abs(share - 0.30), -len(train_lins), combo)
            if best is None or key < best[0]:
                best = (key, list(combo))
    return sorted(best[1])


def build_fit_specs(cohorts: Dict[str, Cohort], mode: str = "2fold") -> List[FitSpec]:
    specs: List[FitSpec] = []
    for fold in PRIMARY_OUTER_FOLDS:
        accs, purged = outer_pool(cohorts, fold)
        specs.append(FitSpec(f"outer_{fold}", "outer", fold, sorted(accs), sorted(purged),
                             list(OUTER_TEST_ACCESSIONS[fold])))
        if mode == "2fold":
            halves = inner_partition_2fold(cohorts, accs, purged)
        elif mode == "7030":
            held = inner_partition_7030(cohorts, accs, purged)
            halves = [held]
        else:
            raise ValueError(mode)
        for k, held in enumerate(halves):
            train = sorted(a for a in accs if a not in held)
            held_targets = {t for (cid, t) in pool_rows(cohorts, held, purged) if t != NTC}
            specs.append(FitSpec(f"inner_{fold}_k{k}", "inner", fold, train, sorted(purged | held_targets),
                                 sorted(held), inner_index=k))
    b_accs, b_purged = outer_pool(cohorts, "B_columbia")
    mg = sorted(a for a in b_accs if any(c.accession == a and c.lineage == "microglia" for c in cohorts.values()))
    specs.append(FitSpec(ARM4_FIT, "arm4", "B_columbia", mg, sorted(b_purged), [B_ACCESSION],
                         lineage_restrict="microglia"))
    return specs


def assert_fit_disjoint(cohorts: Dict[str, Cohort], spec: FitSpec, predicted_rows: Sequence[Tuple[str, str]]) -> dict:
    """Machine-verifiable exclusions: empty accession and target intersections between a fit and what it predicts."""
    train_rows = pool_rows(cohorts, spec.train_accessions, set(spec.purged_targets), spec.lineage_restrict)
    train_accs = {cohorts[cid].accession for cid, _ in train_rows}
    train_targets = {t for _, t in train_rows if t != NTC}
    pred_accs = {cohorts[cid].accession for cid, _ in predicted_rows}
    pred_targets = {t for _, t in predicted_rows if t != NTC}
    acc_overlap = train_accs & pred_accs
    tgt_overlap = train_targets & pred_targets
    quarantine = train_accs & (QUARANTINE_ACCESSIONS | AUDIT_ACCESSIONS)
    reserved = train_targets & RESERVED_TARGETS
    assert not acc_overlap, f"{spec.fit_id}: accession overlap {acc_overlap}"
    assert not tgt_overlap, f"{spec.fit_id}: target overlap {sorted(tgt_overlap)[:10]}"
    assert not quarantine, f"{spec.fit_id}: quarantined accessions in training {quarantine}"
    assert not reserved, f"{spec.fit_id}: reserved targets in training {reserved}"
    if spec.outer_fold in A_FOLDS:
        assert B_ACCESSION not in train_accs, f"{spec.fit_id}: B accession in an A fit"
    assert not (train_targets & set(B_TARGETS)), f"{spec.fit_id}: B targets in training"
    return {"fit_id": spec.fit_id, "n_train_rows": len(train_rows), "n_train_accessions": len(train_accs),
            "n_train_targets": len(train_targets), "n_predicted_rows": len(predicted_rows),
            "accession_overlap": 0, "target_overlap": 0}


# ----------------------------------------------------------------------------------------------
# Transfer prior (Section 1.4.2)
# ----------------------------------------------------------------------------------------------
class PriorPool:
    """Fitting-row effects for one fit; answers leave-accession-and-target-out transfer-prior queries."""

    SOURCES = ("lineage_modality", "modality", "all_fitting", "zero")

    def __init__(self, cohorts: Dict[str, Cohort], rows: Sequence[Tuple[str, str]], universe: Sequence[str]):
        self.universe = list(universe)
        self.uidx = {g: i for i, g in enumerate(self.universe)}
        self.cohorts = cohorts
        by_c: Dict[str, List[str]] = {}
        for cid, t in rows:
            if t != NTC:
                by_c.setdefault(cid, []).append(t)
        self.entries = []
        for cid in sorted(by_c):
            c = cohorts[cid]
            ridx = [c.row(t) for t in by_c[cid]]
            sub = c.lfc[ridx].astype(np.float64)
            self.entries.append({
                "cohort_id": cid, "accession": c.accession, "lineage": c.lineage, "modality": c.modality,
                "panel": np.array([self.uidx[g] for g in c.genes], dtype=np.int64),
                "sum": sub.sum(axis=0), "n": len(ridx), "targets": {t: i for i, t in enumerate(by_c[cid])},
                "rows": sub,
            })

    def contributing(self, exclude_accession: Optional[str], exclude_targets: Iterable[str]) -> List[dict]:
        ex = set(exclude_targets)
        out = []
        for e in self.entries:
            if e["accession"] == exclude_accession:
                continue
            drop = [i for t, i in e["targets"].items() if t in ex]
            n = e["n"] - len(drop)
            if n <= 0:
                continue
            s = e["sum"] - (e["rows"][drop].sum(axis=0) if drop else 0.0)
            out.append({**e, "mean": s / n, "n_used": n})
        return out

    def query(self, lineage: str, modality: str, exclude_accession: Optional[str],
              exclude_targets: Iterable[str]) -> Tuple[np.ndarray, np.ndarray, dict]:
        """Return (mu over universe [log2], source code per gene [0..3], provenance)."""
        contrib = self.contributing(exclude_accession, exclude_targets)
        U = len(self.universe)
        strata = [
            [e for e in contrib if e["lineage"] == lineage and e["modality"] == modality],
            [e for e in contrib if e["modality"] == modality],
            list(contrib),
        ]
        mu = np.zeros(U, dtype=np.float64)
        src = np.full(U, 3, dtype=np.int8)
        ncoh = np.zeros(U, dtype=np.int16)
        filled = np.zeros(U, dtype=bool)
        for s_i, st in enumerate(strata):
            if not st:
                continue
            ssum = np.zeros(U, dtype=np.float64)
            scnt = np.zeros(U, dtype=np.int32)
            for e in st:
                ssum[e["panel"]] += e["mean"]
                scnt[e["panel"]] += 1
            new = (scnt > 0) & ~filled
            mu[new] = ssum[new] / scnt[new]
            src[new] = s_i
            ncoh[new] = scnt[new]
            filled |= new
        assert np.isfinite(mu).all(), "non-finite transfer prior"
        prov = {
            "lineage": lineage, "modality": modality, "exclude_accession": exclude_accession,
            "contributing": [{"cohort_id": e["cohort_id"], "accession": e["accession"], "n_targets": e["n_used"]}
                             for e in contrib],
            "stratum_cohorts": [[e["cohort_id"] for e in st] for st in strata],
            "n_cohorts_per_gene": ncoh,  # per-gene support on the universe (cohort means averaged)
        }
        return mu, src, prov


def prior_from_baseline(ctrl: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The one canonical prior: m = (b - c)/ln2 in float64 from the stored float32 baseline ``b``.

    ``total_from_correction(ctrl, b, zeros)`` reproduces this vector bitwise, so an empty reply equals Mean-Shift."""
    assert b.dtype == np.float32, b.dtype
    return (b.astype(np.float64) - ctrl.astype(np.float64)) / LN2


def total_from_correction(ctrl: np.ndarray, b: np.ndarray, d: np.ndarray) -> np.ndarray:
    """y_hat = (b + d - c)/ln2 (float64). Coordinates with d == 0 equal prior_from_baseline bitwise."""
    assert b.dtype == np.float32, b.dtype
    return (b.astype(np.float64) + np.asarray(d, dtype=np.float64) - ctrl.astype(np.float64)) / LN2


def clip_prior(ctrl: np.ndarray, mu_log2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """b = max(0, c + ln2 mu) native, stored float32 (the prompt ranks this array); m derived from that b."""
    b = np.maximum(0.0, ctrl.astype(np.float64) + LN2 * np.asarray(mu_log2, dtype=np.float64)).astype(np.float32)
    return b, prior_from_baseline(ctrl, b)


def k562_prior(ctrl: np.ndarray, genes: Sequence[str], k562_md: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray]:
    """Frozen K562 prior sensitivity: native mean_delta added directly to c, clipped, then converted to log2."""
    md = np.array([k562_md.get(g, 0.0) for g in genes], dtype=np.float64)
    b = np.maximum(0.0, ctrl.astype(np.float64) + md).astype(np.float32)
    return b, prior_from_baseline(ctrl, b)


def heldout_reference(lfc: np.ndarray, row: int, ctrl: np.ndarray) -> np.ndarray:
    """h_t: clipped leave-one-target-out cohort mean on the log2 scale, float64 (evaluation-only, Section 3.1)."""
    T = lfc.shape[0]
    if T < 2:
        mbar = np.zeros(lfc.shape[1], dtype=np.float64)
    else:
        mbar = (lfc.astype(np.float64).sum(axis=0) - lfc[row].astype(np.float64)) / (T - 1)
    c = ctrl.astype(np.float64)
    return (np.maximum(0.0, c + LN2 * mbar) - c) / LN2


# ----------------------------------------------------------------------------------------------
# Stage 1 serialization (Section 2.1)
# ----------------------------------------------------------------------------------------------
def perturbation_text(target: str, modality: str, kg: Dict[str, str]) -> str:
    prefix = MODALITY_PREFIX[modality]
    if target == NTC:
        return f"{prefix}: {NTC}"
    desc = kg.get(target.upper(), "").strip()
    return f"{prefix}: {desc}" if desc else f"{prefix}: {target}"


def build_prompt_k(ptext: str, genes: Sequence[str], ctrl: np.ndarray, base: np.ndarray,
                   k_src: int = PROMPT_TOPK, k_base: int = PROMPT_TOPK) -> str:
    if k_src >= PROMPT_TOPK and k_base >= PROMPT_TOPK:
        return build_prompt(ptext, genes, ctrl, base)
    return (
        f"{PREAMBLE}\n\n{ptext.strip()}\n\n"
        f"Source: {top_genes(ctrl, genes, k_src)}\n\n"
        f"Mean Global prediction: {top_genes(base, genes, k_base)}\n"
        "Target: "
    )


def residual_reply_genes(genes: Sequence[str], ctrl: np.ndarray, y: np.ndarray, fdr: np.ndarray,
                         m: np.ndarray) -> Tuple[List[str], List[str]]:
    """Signed residual training genes: c>0, total FDR<0.05, |r|>=0.05, residual sign, cap 150 per sign."""
    r = y.astype(np.float64) - m.astype(np.float64)
    ok = (ctrl > 0) & (fdr < RESID_FDR) & (np.abs(r) >= RESID_MIN_ABS) & np.isfinite(r)
    pos = [i for i in np.flatnonzero(ok & (r > 0))]
    neg = [i for i in np.flatnonzero(ok & (r < 0))]
    pos.sort(key=lambda i: (-abs(r[i]), genes[i].upper()))
    neg.sort(key=lambda i: (-abs(r[i]), genes[i].upper()))
    return [genes[i] for i in pos[:RESID_CAP_PER_SIGN]], [genes[i] for i in neg[:RESID_CAP_PER_SIGN]]


def interleave_signed(up: Sequence[str], down: Sequence[str]) -> str:
    """+A -D +B +C ordering (strongest positive, strongest negative, ..., then the longer tail)."""
    words: List[str] = []
    for i in range(max(len(up), len(down))):
        if i < len(up):
            words.append(f"+{up[i]}")
        if i < len(down):
            words.append(f"-{down[i]}")
    return " ".join(words)


def reply_text(up: Sequence[str], down: Sequence[str]) -> str:
    return interleave_signed(up, down) + TERMINATOR


def fit_prompt_to_budget(tok, ptext: str, genes: Sequence[str], ctrl: np.ndarray, base: np.ndarray,
                         reply: str, budget: int = TOKEN_BUDGET) -> Tuple[str, int, int, dict]:
    """Return (user prompt, n_prompt_tokens, n_reply_tokens, trim info); trims the longer ranked list alternately."""
    n_reply = len(tok(reply, add_special_tokens=False)["input_ids"]) if reply else 0
    k_src, k_base = PROMPT_TOPK, PROMPT_TOPK
    n_src_avail = int(np.sum(ctrl > 0))
    n_base_avail = int(np.sum(base > 0))
    k_src, k_base = min(k_src, n_src_avail), min(k_base, n_base_avail)
    prompt = build_prompt(ptext, genes, ctrl, base)
    n_prompt = len(tok(wrap_gemma4_turn(prompt), add_special_tokens=False)["input_ids"])
    trims = 0
    step = 10
    while n_prompt + n_reply > budget:
        if k_src <= 0 and k_base <= 0:
            raise ValueError("row cannot fit the token budget")
        if k_src >= k_base:
            k_src = max(0, k_src - step)
        else:
            k_base = max(0, k_base - step)
        trims += 1
        prompt = build_prompt_k(ptext, genes, ctrl, base, k_src, k_base)
        n_prompt = len(tok(wrap_gemma4_turn(prompt), add_special_tokens=False)["input_ids"])
    if not trims:
        k_src, k_base = PROMPT_TOPK, PROMPT_TOPK  # untrimmed: the ordinary builder (rebuild_prompt) applies
    return prompt, n_prompt, n_reply, {"trim_steps": trims, "k_src": k_src, "k_base": k_base}


def rebuild_prompt(ptext: str, genes: Sequence[str], ctrl: np.ndarray, base: np.ndarray, trim: dict) -> str:
    """Reconstruct a (possibly budget-trimmed) prompt from its saved trim record (Section 6.7, LOW 14)."""
    if not trim.get("trim_steps"):
        return build_prompt(ptext, genes, ctrl, base)
    return build_prompt_k(ptext, genes, ctrl, base, int(trim["k_src"]), int(trim["k_base"]))


def tokenize_example(tok, prompt: str, reply: str) -> Tuple[List[int], List[int]]:
    """Token ids and labels: prompt (wrapped, BOS supplied by the wrapper) masked with -100."""
    p_ids = tok(wrap_gemma4_turn(prompt), add_special_tokens=False)["input_ids"]
    r_ids = tok(reply, add_special_tokens=False)["input_ids"]
    return list(p_ids) + list(r_ids), [-100] * len(p_ids) + list(r_ids)


# ----------------------------------------------------------------------------------------------
# Sampling schedule (Section 2.2)
# ----------------------------------------------------------------------------------------------
def lr_multiplier(update: int) -> float:
    """LR multiplier applied on optimizer update ``update`` (1-based, 1..96): (u/W) for u <= W, then
    0.5 (1 + cos(pi (u - W) / (N - W))), so update W is the single peak and update N applies exactly zero."""
    if update < 1:
        raise ValueError(update)
    if update <= WARMUP_UPDATES:
        return update / WARMUP_UPDATES
    if update > N_UPDATES:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (update - WARMUP_UPDATES) / (N_UPDATES - WARMUP_UPDATES)))


def lr_sequence(peak: float = LR_PEAK) -> List[float]:
    return [peak * lr_multiplier(u) for u in range(1, N_UPDATES + 1)]


def sampling_schedule(examples: Sequence[dict], n_draws: int = N_EPOCHS * DRAWS_PER_EPOCH, seed: int = SEED,
                      lineage_weights: Optional[Dict[str, float]] = None) -> List[str]:
    """examples: dicts with example_id, lineage, cls, cohort_id. Returns ordered example ids."""
    lw = dict(lineage_weights or LINEAGE_WEIGHTS)
    tree: Dict[str, Dict[str, Dict[str, List[str]]]] = {}
    for ex in sorted(examples, key=lambda e: e["example_id"]):
        tree.setdefault(ex["lineage"], {}).setdefault(ex["cls"], {}).setdefault(ex["cohort_id"], []).append(ex["example_id"])
    rng = np.random.default_rng(seed)
    lins = [l for l in LINEAGES if l in tree and lw.get(l, 0) > 0]
    if not lins:
        raise ValueError("no lineage available")
    lp = np.array([lw[l] for l in lins], dtype=np.float64)
    lp /= lp.sum()
    out: List[str] = []
    for _ in range(n_draws):
        lin = lins[int(rng.choice(len(lins), p=lp))]
        cls_av = [c for c in CLASSES if c in tree[lin]]
        cp = np.array([CLASS_WEIGHTS[c] for c in cls_av], dtype=np.float64)
        cp /= cp.sum()
        cls = cls_av[int(rng.choice(len(cls_av), p=cp))]
        cohorts = sorted(tree[lin][cls])
        coh = cohorts[int(rng.integers(len(cohorts)))]
        ids = tree[lin][cls][coh]
        out.append(ids[int(rng.integers(len(ids)))])
    return out


# ----------------------------------------------------------------------------------------------
# Gate 2 parsing (Section 2.3): ordinary parser plus first-textual-occurrence cross-sign resolution
# ----------------------------------------------------------------------------------------------
def parse_gate2(text: str, vocab: Dict[str, int]) -> dict:
    up: List[str] = []
    down: List[str] = []
    seen: Dict[str, str] = {}
    n_invalid = n_conflict = n_dup = 0
    words = text.strip().split()
    for tok in words:
        if len(tok) > 1 and tok[0] in "+-":
            g = tok[1:].upper()
            if g not in vocab:
                n_invalid += 1
                continue
            sign = tok[0]
            if g in seen:
                if seen[g] == sign:
                    n_dup += 1
                else:
                    n_conflict += 1
                continue
            seen[g] = sign
            (up if sign == "+" else down).append(g)
        else:
            n_invalid += 1
    n_valid = len(up) + len(down)
    return {"up": up, "down": down, "n_raw_words": len(words), "n_invalid": n_invalid,
            "n_both_sign_conflicts": n_conflict, "n_same_sign_dups": n_dup, "n_valid_unique": n_valid,
            "valid_token_ratio": n_valid / max(1, n_valid + n_invalid)}


# ----------------------------------------------------------------------------------------------
# Brain decoder (Section 2.3)
# ----------------------------------------------------------------------------------------------
class SafeExpressionDecoder(ExpressionDecoder):
    """Released forward values with a branchwise-safe exponential so the unused branch never yields inf/NaN grads."""

    def forward(self, features, control_expression):  # type: ignore[override]
        """x > 0: x + eps. x < 0: (b + eps)(exp(x / (b + eps)) - 1) + eps, the released branch value. x == 0: eps,
        the limit of both branches. The exponential only ever sees strictly negative x over a positive denominator,
        so the released 0/0 at x == 0, b == eps cannot occur and no unused branch produces inf or NaN gradients."""
        import torch

        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        neg = x < 0
        den = ctrl + eps
        x_neg = torch.where(neg, x, torch.zeros_like(x))
        exp_term = (x_neg / den).clamp(max=self.max_exp_arg)
        neg_delta = den * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, torch.where(neg, neg_delta, torch.zeros_like(x))) + eps


def decoder_features(up: Sequence[str], down: Sequence[str], gene_idx: Dict[str, int],
                     base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[1_up, j (within-sign rank), n_up, n_down, onehot8] features, baseline b_g, and panel indices."""
    feats, ctrl, idx = [], [], []
    nu, nd = float(len(up)), float(len(down))
    for is_up, lst in ((1.0, up), (0.0, down)):
        for j, g in enumerate(lst):
            i = gene_idx.get(g)
            if i is None:
                continue
            feats.append([is_up, float(j), nu, nd] + list(MEAN_GLOBAL_TASK_ONE_HOT))
            ctrl.append(float(base[i]))
            idx.append(i)
    return (np.asarray(feats, dtype=np.float32).reshape(-1, 12), np.asarray(ctrl, dtype=np.float32),
            np.asarray(idx, dtype=np.int64))


def decode_correction(decoder, up: Sequence[str], down: Sequence[str], gene_idx: Dict[str, int],
                      base: np.ndarray) -> np.ndarray:
    """Native decoded correction d (float64); exactly 0.0 on every unlisted coordinate."""
    import torch

    d = np.zeros(len(base), dtype=np.float64)
    f, b_g, idx = decoder_features(up, down, gene_idx, base)
    if len(idx):
        decoder.eval()
        with torch.no_grad():
            out = decoder(torch.from_numpy(f), torch.from_numpy(b_g)).cpu().numpy().ravel()
        if not np.isfinite(out).all():
            raise FloatingPointError("non-finite decoder output")
        d[idx] = out.astype(np.float64)
    return d


def decode_total_log2(decoder, up: Sequence[str], down: Sequence[str], gene_idx: Dict[str, int],
                      ctrl: np.ndarray, base: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(y_hat, d): y_hat = (b + d - c)/ln2 in float64 and the native correction d in float64."""
    d = decode_correction(decoder, up, down, gene_idx, base)
    return total_from_correction(ctrl, base, d), d


# ----------------------------------------------------------------------------------------------
# Metrics (Section 3.1)
# ----------------------------------------------------------------------------------------------
def safe_corr(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """(Spearman, Pearson). Constant vectors receive zero (Section 3.1); any other non-finite input or result raises."""
    from scipy import stats

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise FloatingPointError("non-finite vector passed to a correlation")
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0, 0.0
    sp = float(stats.spearmanr(a, b).statistic)
    pe = float(stats.pearsonr(a, b).statistic)
    if not (np.isfinite(sp) and np.isfinite(pe)):
        raise FloatingPointError("non-finite correlation on non-constant finite vectors")
    return sp, pe


def vector_lists(v: np.ndarray, genes: Sequence[str], k: int = 150) -> Tuple[List[str], List[str]]:
    """Up to k strictly positive and k strictly negative genes by descending |v| (ties by symbol)."""
    v = np.asarray(v, dtype=np.float64)
    if not np.isfinite(v).all():
        raise FloatingPointError("non-finite vector passed to vector_lists")
    pos = np.flatnonzero(v > 0)
    neg = np.flatnonzero(v < 0)
    pos = sorted(pos, key=lambda i: (-abs(v[i]), genes[i]))[:k]
    neg = sorted(neg, key=lambda i: (-abs(v[i]), genes[i]))[:k]
    return [genes[i] for i in pos], [genes[i] for i in neg]


def sign_accuracy(up: Sequence[str], down: Sequence[str], truth: np.ndarray,
                  gene_idx: Dict[str, int]) -> Tuple[Optional[float], int]:
    n_ok = n_eval = 0
    if not np.isfinite(truth).all():
        raise FloatingPointError("non-finite truth passed to sign_accuracy")
    for g in up:
        i = gene_idx.get(g)
        if i is not None and truth[i] != 0:
            n_eval += 1
            n_ok += int(truth[i] > 0)
    for g in down:
        i = gene_idx.get(g)
        if i is not None and truth[i] != 0:
            n_eval += 1
            n_ok += int(truth[i] < 0)
    return (n_ok / n_eval if n_eval else None), n_eval


def signed_z(up: Sequence[str], down: Sequence[str], truth_up: Sequence[str], truth_dn: Sequence[str],
             vocab: np.ndarray, seed_parts: Sequence[object], n_perm: int = 1000) -> Tuple[float, float]:
    if len(up) + len(down) == 0:
        return 0.0, 0.0
    tu, td = list(truth_up), list(truth_dn)
    obs = compute_signed_score(up, down, tu, td)
    rng = np.random.default_rng(stable_seed(*seed_parts, len(up), len(down)))
    z, _ = perm_z(obs, len(up), len(down), vocab, tu, td, cache=None, rng=rng, n_perm=n_perm)
    return float(z), float(obs)


def view_metrics(pred_vec: np.ndarray, truth_vec: np.ndarray, genes: Sequence[str], gene_idx: Dict[str, int],
                 vocab: np.ndarray, seed_parts: Sequence[object], raw_up: Optional[Sequence[str]] = None,
                 raw_down: Optional[Sequence[str]] = None, n_perm: int = 1000) -> dict:
    """Full-panel correlations plus vector-derived (and optionally raw-list) signed metrics for one view."""
    sp, pe = safe_corr(pred_vec, truth_vec)
    pu, pd_ = vector_lists(pred_vec, genes)
    tu, td = vector_lists(truth_vec, genes)
    z, sc = signed_z(pu, pd_, tu, td, vocab, list(seed_parts) + ["vec"], n_perm)
    acc, n_eval = sign_accuracy(pu, pd_, truth_vec, gene_idx)
    out = {"spearman": sp, "pearson": pe, "z": z, "signed_score": sc, "sign_acc": acc, "sign_n": n_eval,
           "n_pred_genes": len(pu) + len(pd_)}
    if raw_up is not None:
        rz, rsc = signed_z(raw_up, raw_down, tu, td, vocab, list(seed_parts) + ["raw"], n_perm)
        racc, rn = sign_accuracy(raw_up, raw_down, truth_vec, gene_idx)
        out.update({"raw_z": rz, "raw_signed_score": rsc, "raw_sign_acc": racc, "raw_sign_n": rn,
                    "raw_n_genes": len(raw_up) + len(raw_down)})
    return out


def rms(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=np.float64)
    return float(np.sqrt(np.mean(v * v))) if v.size else 0.0


def decision_value(x: Optional[float], chance: float = 0.5) -> float:
    """Chance credit only for the documented NA case (zero sign denominator, ``None``); NaN or inf raises."""
    if x is None:
        return chance
    if not np.isfinite(x):
        raise FloatingPointError(f"non-finite metric value {x!r} where only None (NA) may receive chance credit")
    return float(x)


def macro_by_target(rows: Sequence[dict], key: str, chance: Optional[float] = None) -> Tuple[float, Dict[str, float]]:
    """Average repeated conditions within target, then weight targets equally."""
    per_t: Dict[str, List[float]] = {}
    for r in rows:
        v = r.get(key)
        if chance is not None:
            v = decision_value(v, chance)
        elif v is None:
            continue
        per_t.setdefault(r["target"], []).append(float(v))
    tvals = {t: float(np.mean(v)) for t, v in per_t.items()}
    return (float(np.mean(list(tvals.values()))) if tvals else float("nan")), tvals


# ----------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------
def load_cohorts(processed_dir: Path, lineage_index: Path) -> Dict[str, Cohort]:
    """Join pseudobulks.npz + ground_truth.json + qc_table.csv by cohort and canonical target key."""
    import pandas as pd

    idx = json.loads((processed_dir / "cohort_index.json").read_text(encoding="utf-8"))
    lin = {c["cohort_id"]: c["lineage"] for c in json.loads(lineage_index.read_text(encoding="utf-8"))["cohorts"]}
    out: Dict[str, Cohort] = {}
    for e in idx:
        cid = e["cohort_id"]
        cdir = processed_dir / cid
        z = np.load(cdir / "pseudobulks.npz")
        gt = json.loads((cdir / "ground_truth.json").read_text(encoding="utf-8"))
        raw_t = [str(t) for t in z["targets"]]
        canon = [canonical_target(t) for t in raw_t]
        assert len(set(canon)) == len(canon), f"{cid}: canonical target collision"
        lfc = np.asarray(z["lfc_matrix"], dtype=np.float32)
        fdr = np.asarray(z["fdr_matrix"], dtype=np.float32)
        genes = [str(g) for g in z["genes"]]
        assert lfc.shape == (len(raw_t), len(genes)) == fdr.shape, cid
        assert np.isfinite(lfc).all() and np.isfinite(fdr).all(), f"{cid}: non-finite outcomes"
        assert len(set(genes)) == len(genes), f"{cid}: duplicate genes"
        n_sig = np.array([gt["degs"][t]["n_sig_fdr05"] for t in raw_t], dtype=np.int64)
        n_cells = np.array([gt["degs"][t]["n_cells"] for t in raw_t], dtype=np.int64)
        qc = pd.read_csv(cdir / "qc_table.csv")
        qc_ok = qc[(qc["passed_min_cells"]) & (qc["target"] != NTC)]
        assert sorted(qc_ok["target"].astype(str)) == sorted(raw_t), f"{cid}: QC/pseudobulk target mismatch"
        assert int(gt["n_ntc"]) == int(e["n_ntc"]), f"{cid}: NTC count mismatch"
        validate_row_activity(cid, raw_t, fdr, n_sig, n_cells, qc_ok)
        validate_row_identity(cid, raw_t, canon, genes, lfc, gt, qc_ok)
        ntc = np.asarray(z["ntc_expr"], dtype=np.float32)
        validate_ntc_vector(cid, ntc, len(genes))
        out[cid] = Cohort(cohort_id=cid, accession=e["geo_accession"], lineage=lin[cid], modality=e["modality"],
                          condition=str(e["condition"]), genes=genes, ntc=ntc,
                          targets=canon, raw_targets=raw_t, lfc=lfc, fdr=fdr, n_sig=n_sig, n_cells=n_cells,
                          n_ntc=int(e["n_ntc"]))
    return out


def validate_row_activity(cid: str, raw_targets: Sequence[str], fdr: np.ndarray, n_sig: np.ndarray,
                          n_cells: np.ndarray, qc_ok) -> None:
    """Every row's DEG count must equal its own FDR row (float32 storage may move a value within 1e-6 of 0.05) and
    the QC record; a same-sized permutation of matrix rows therefore fails the lock (Section 6.7, MEDIUM 11)."""
    lo = (fdr < np.float32(0.05) - np.float32(1e-6)).sum(axis=1)
    hi = (fdr <= np.float32(0.05) + np.float32(1e-6)).sum(axis=1)
    bad = [raw_targets[i] for i in range(len(raw_targets)) if not (lo[i] <= n_sig[i] <= hi[i])]
    assert not bad, f"{cid}: n_sig_fdr05 disagrees with the FDR row for {bad[:5]}"
    q = {str(r.target): r for r in qc_ok.itertuples()}
    for i, t in enumerate(raw_targets):
        if hasattr(q[t], "n_sig_fdr05"):
            assert int(q[t].n_sig_fdr05) == int(n_sig[i]), f"{cid}/{t}: QC n_sig_fdr05 mismatch"
        if hasattr(q[t], "n_cells"):
            assert int(q[t].n_cells) == int(n_cells[i]), f"{cid}/{t}: QC n_cells mismatch"


def validate_row_identity(cid: str, raw_targets: Sequence[str], targets: Sequence[str], genes: Sequence[str],
                          lfc: np.ndarray, gt: dict, qc_ok, tol: float = 1e-5) -> None:
    """Bind every LFC row to its own target (Section 6.7, MEDIUM 11): ``ground_truth.json`` lists each row's top and
    bottom genes and the on-target log2 fold change, so an exchange of two LFC rows (with or without their FDR rows)
    fails here even when every activity count still agrees."""
    assert set(gt["degs"]) == set(raw_targets), f"{cid}: ground_truth targets differ from the pseudobulk rows"
    gi = {g: i for i, g in enumerate(genes)}
    q = {str(r.target): r for r in qc_ok.itertuples()}
    bad = []
    for i, (t, ct) in enumerate(zip(raw_targets, targets)):
        d, row = gt["degs"][t], lfc[i].astype(np.float64)
        up, dn = d.get("up_genes") or [], d.get("down_genes") or []
        if any(g not in gi for g in up + dn):
            bad.append(f"{t}: listed genes outside the panel")
            continue
        for lst, sign in ((up, 1.0), (dn, -1.0)):
            if lst and len(lst) < len(genes):
                m = np.zeros(len(genes), dtype=bool)
                m[[gi[g] for g in lst]] = True
                if (sign * row[m]).min() < (sign * row[~m]).max() - tol:
                    bad.append(f"{t}: {'up' if sign > 0 else 'down'}_genes are not the row's extreme genes")
        j = gi.get(t, gi.get(ct))
        tl = d.get("target_log2fc")
        if j is not None and tl is not None and abs(float(row[j]) - float(tl)) > tol:
            bad.append(f"{t}: on-target LFC {float(row[j]):.6g} != ground_truth target_log2fc {tl}")
        if tl is not None and hasattr(q.get(t), "target_log2fc") and abs(float(q[t].target_log2fc) - float(tl)) > 1e-3:
            bad.append(f"{t}: QC target_log2fc differs from ground_truth")
    assert not bad, f"{cid}: LFC rows do not match their targets: {bad[:5]}"


def validate_ntc_vector(cid: str, ntc: np.ndarray, n_genes: int) -> None:
    """NTC mean must be a finite, nonnegative log1p CP10K vector on the cohort panel (normalization provenance)."""
    assert ntc.shape == (n_genes,), f"{cid}: NTC vector shape {ntc.shape} != ({n_genes},)"
    assert np.isfinite(ntc).all(), f"{cid}: non-finite NTC expression"
    assert (ntc >= 0).all(), f"{cid}: negative NTC expression"
    assert float(ntc.max()) <= LOG1P_CP10K_MAX + 1e-4, f"{cid}: NTC expression above log1p(1e4); not log1p CP10K"


# ----------------------------------------------------------------------------------------------
# Locked store access (05 writes; 06/09 read train_store only for permitted accessions; 10 reads scoring/)
# ----------------------------------------------------------------------------------------------
class StoreReader:
    """Reads lock/train_store and lock/bundles; records every file opened for the isolation audit.

    Production steps pass ``verified_manifest``: the dict ``gate2_audit.load_verified_run`` parsed from the bytes it
    verified against the run identity. The reader then never opens ``lock/manifest.json`` itself, so the store and
    scoring digests it hands out are exactly the verified ones. Without it (unit tests only) the path is read once.
    Every archive is read once, hashed, and deserialized from that in-memory buffer."""

    def __init__(self, lock: Path, verify_hashes: bool = True, verified_manifest: Optional[dict] = None):
        self.lock = Path(lock)
        if verified_manifest is not None:
            assert isinstance(verified_manifest, dict), "verified_manifest must be the parsed manifest dict"
            self.manifest = verified_manifest
        else:
            self.manifest = json.loads((self.lock / "manifest.json").read_bytes())
        self.universe = json.loads((self.lock / "universe_genes.json").read_text(encoding="utf-8"))
        assert vocab_digest(self.universe) == self.manifest["universe_sha256"], "universe digest mismatch"
        self.uidx = {g: i for i, g in enumerate(self.universe)}
        self.meta = {c["cohort_id"]: c for c in self.manifest["cohorts"]}
        self.train_store_accessions = set(self.manifest["train_store_accessions"])
        self.verify_hashes = verify_hashes
        self.opened: List[str] = []
        self._cache: Dict[str, Cohort] = {}

    def specs(self) -> List[FitSpec]:
        return [FitSpec(**d) for d in self.manifest["fits"]]

    def spec(self, fit_id: str) -> FitSpec:
        return next(s for s in self.specs() if s.fit_id == fit_id)

    def cohort_ids(self, accessions: Iterable[str]) -> List[str]:
        a = set(accessions)
        return sorted(cid for cid, m in self.meta.items() if m["accession"] in a)

    def _load(self, sub: str, cid: str) -> Cohort:
        key = f"{sub}/{cid}"
        if key in self._cache:
            return self._cache[key]
        assert sub in ("train_store", "bundles"), f"StoreReader never opens {sub}/"
        p = self.lock / sub / f"{cid}.npz"
        self.opened.append(key)
        raw = p.read_bytes()  # single read: the hashed bytes are the deserialized bytes
        if self.verify_hashes:
            assert sha256_bytes(raw) == self.manifest["store_hashes"][f"{sub}/{cid}.npz"], f"store hash mismatch {key}"
        with np.load(io.BytesIO(raw), allow_pickle=False) as zf:
            z = {k: np.asarray(zf[k]) for k in zf.files}
        genes = [str(g) for g in z["genes"]]
        assert vocab_digest(genes) == self.meta[cid]["genes_sha256"], f"{key}: ordered gene panel digest mismatch"
        targets = [str(t) for t in z["targets"]]
        G_ = len(genes)
        has = "lfc" in z
        c = Cohort(cohort_id=cid, accession=str(z["accession"]), lineage=str(z["lineage"]),
                   modality=str(z["modality"]), condition=str(z["condition"]), genes=genes,
                   ntc=np.asarray(z["ntc"], dtype=np.float32), targets=targets,
                   raw_targets=[str(t) for t in z["raw_targets"]],
                   lfc=np.asarray(z["lfc"], dtype=np.float32) if has else np.zeros((0, G_), np.float32),
                   fdr=np.asarray(z["fdr"], dtype=np.float32) if has else np.zeros((0, G_), np.float32),
                   n_sig=np.asarray(z["n_sig"]) if has else np.zeros(0, np.int64),
                   n_cells=np.asarray(z["n_cells"]) if has else np.zeros(0, np.int64), n_ntc=int(z["n_ntc"]))
        self._cache[key] = c
        return c

    def train_cohorts(self, accessions: Iterable[str]) -> Dict[str, Cohort]:
        accs = set(accessions)
        assert not accs & (QUARANTINE_ACCESSIONS | AUDIT_ACCESSIONS), accs
        assert accs <= self.train_store_accessions, f"accessions outside the training store: {accs - self.train_store_accessions}"
        return {cid: self._load("train_store", cid) for cid in self.cohort_ids(accs)}

    def bundle(self, cid: str) -> Cohort:
        return self._load("bundles", cid)

    def prior_pool(self, spec: FitSpec) -> Tuple[PriorPool, Dict[str, Cohort]]:
        co = self.train_cohorts(spec.train_accessions)
        rows = pool_rows(co, spec.train_accessions, set(spec.purged_targets), spec.lineage_restrict)
        return PriorPool(co, rows, self.universe), co


def cohort_panel_index(cohort: Cohort, uidx: Dict[str, int]) -> np.ndarray:
    return np.array([uidx[g] for g in cohort.genes], dtype=np.int64)


def row_prompt(pool: PriorPool, cohort: Cohort, target: str, kg: Dict[str, str], uidx: Dict[str, int],
               exclude_targets: Iterable[str], prior_kind: str = "transfer",
               k562_md: Optional[Dict[str, float]] = None) -> dict:
    """Prompt text plus clipped baseline b (native) and prior m (log2) on the cohort panel."""
    panel = cohort_panel_index(cohort, uidx)
    if prior_kind == "k562":
        b, m = k562_prior(cohort.ntc, cohort.genes, k562_md or {})
        prov = {"prior_kind": "k562_frozen"}
        src_counts = {}
        sp = np.full(len(panel), -1, dtype=np.int8)
        ncoh = np.zeros(len(panel), dtype=np.int16)
    else:
        mu, src, prov = pool.query(cohort.lineage, cohort.modality, cohort.accession, exclude_targets)
        b, m = clip_prior(cohort.ntc, mu[panel])
        sp = src[panel]
        ncoh = prov["n_cohorts_per_gene"][panel]
        src_counts = {PriorPool.SOURCES[i]: int((sp == i).sum()) for i in range(4)}
        prov = {"prior_kind": "transfer", "contributing": prov["contributing"],
                "stratum_sizes": [len(x) for x in prov["stratum_cohorts"]]}
    assert np.isfinite(b).all() and np.isfinite(m).all(), "non-finite prompt baseline or prior"
    ptext = perturbation_text(target, cohort.modality, kg)
    prompt = build_prompt(ptext, cohort.genes, cohort.ntc, b)
    return {"prompt": prompt, "ptext": ptext, "b": b, "m": m, "b_sha256": array_sha(b), "m_sha256": array_sha(m),
            "prior_source_counts": src_counts, "prior_provenance": prov, "prior_source_per_gene": sp,
            "prior_support_per_gene": ncoh, "n_clipped": int(np.sum((b <= 0) & (cohort.ntc > 0)))}


# ----------------------------------------------------------------------------------------------
# Decision helpers (Section 3.2)
# ----------------------------------------------------------------------------------------------
def expected_check_keys() -> List[Tuple[str, str]]:
    """The 64 named (check, split) pairs of a complete production verdict (Section 3.2 + Section 6.4)."""
    keys: List[Tuple[str, str]] = []
    for split in ("A", "B_columbia"):
        keys += [(n, split) for n in ("active_heldout_residual_Z", "active_heldout_residual_sign_acc",
                                      "active_heldout_residual_spearman", "arm3_minus_ridge_spearman",
                                      "arm3_minus_ridge_sign_acc", "arm3_minus_ridge_Z")]
        for ctl in ("mean_shift", "zero_shot", "vehicle_cal"):
            keys += [(f"spearman_gt_{ctl}", split), (f"raw_sign_acc_gt_{ctl}", split)]
        keys += [("transfer_residual_spearman_positive", split), ("transfer_residual_spearman_gt_ridge", split)]
    keys += [("A_accession_heldout_spearman_positive", s) for s in A_FOLDS]
    keys += [("B_genes_positive_spearman_gain_count", "B_columbia")]
    for split in ("A", "B_columbia"):
        keys += [("target_shuffle_obs_gt_p95", split), ("active_pairs_with_ge10_valid_genes_frac", split)]
    for split in ("A", "B_columbia"):
        keys += [(n, split) for n in ("ntc_median_valid_count", "ntc_max_cohort_valid_count",
                                      "ntc_count_le_20pct_of_median_active_all_cohorts",
                                      "ntc_M_total_le_0.50_median_active", "ntc_M_correction_le_0.25_median_active",
                                      "lineage_leakage_zero_ntc_frac")]
    for f in PRIMARY_OUTER_FOLDS:
        gen = f"outer_{f}"
        keys += [("C_IFNG_Z", gen), ("C_IFNG_sign_acc", gen), ("C_integrity_smoke__k562_MYC_KD", gen),
                 ("C_integrity_smoke__tahoe_Panobinostat_0.5uM", gen)]
    assert len(keys) == len(set(keys)) == N_EXPECTED_CHECKS, len(keys)
    return keys


def passes(value: float, op: str, thr: float) -> bool:
    """Prespecified comparison on the unrounded value; non-finite values never pass."""
    if value is None or not np.isfinite(value):
        return False
    return {">=": value >= thr, ">": value > thr, "<": value < thr, "<=": value <= thr}[op]


def shuffle_macro(S_mat: Dict[Tuple[str, str], Dict[str, float]], perm: Dict[str, str]) -> float:
    """Macro active score when recipient target t receives donor perm[t]'s intact prediction.

    S_mat[(cohort, t)][s] = score of donor s's prediction against recipient (cohort, t). Conditions sharing a target
    panel are coupled (one permutation for all cohorts); conditions are averaged within target, then targets equally.
    """
    per_t: Dict[str, List[float]] = {}
    for (cid, t) in sorted(S_mat):
        per_t.setdefault(t, []).append(S_mat[(cid, t)][perm[t]])
    return float(np.mean([np.mean(v) for v in per_t.values()])) if per_t else float("nan")
