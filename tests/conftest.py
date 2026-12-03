"""Test-session setup: disposable writable caches, so collection never depends on a writable home directory.

``tests/test_zero_leakage.py`` imports ``scripts/03_score_gate1_baselines.py``, which imports Matplotlib; Matplotlib
needs a writable config/cache directory at import time. Point it (and any other cache) at a fresh temporary directory
unless the caller already chose one.
"""

from __future__ import annotations

import os
import tempfile

_CACHE = tempfile.mkdtemp(prefix="cgbrain-test-cache-")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_CACHE, "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", _CACHE)
os.environ.setdefault("MPLBACKEND", "Agg")
