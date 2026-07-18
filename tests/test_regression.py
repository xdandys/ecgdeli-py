"""The characterization ("golden-master") regression net.

This is the primary output-compatibility gate. Each frozen oracle (``tools/freeze_oracle.py``)
records the *current* pipeline output for one (record, mode); this test re-runs the pipeline and
demands it reproduce that output exactly (integer FPT columns + sentinels) / at the project
tolerance (floats). Any change that moves a number fails here.

Two tiers, discovered from disk:

* ``tests/goldens/oracle/`` -- committed, curated (one record per (db, fs)), each embedding its
  (windowed) input signal so it runs on a fresh clone / in CI with no ``data/``.
* ``tests/goldens/full/oracle/`` -- gitignored, the complete corpus + full-clinical freeze; runs
  only where a dev has generated it (``make oracle-full``) and ``data/`` is present.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.io import loadmat

from .conftest import GOLDEN_DIR, GOLDEN_FULL_DIR, REPO_ROOT, _load, assert_close, assert_fpt_equal

# freeze_oracle owns the packing logic; reuse it so the test drives the pipeline byte-identically to
# how the oracle was frozen (no second, drift-prone copy of the schema).
sys.path.insert(0, str(REPO_ROOT / "tools"))
from freeze_oracle import _IV_FIELDS, characterize

ORACLE_DIR = GOLDEN_DIR / "oracle"
ORACLE_FULL_DIR = GOLDEN_FULL_DIR / "oracle"


def _discover() -> list[tuple[str, str, Path]]:
    """Every frozen (record_id, mode, npz) across both roots; committed wins on collision."""
    found: dict[tuple[str, str], Path] = {}
    for root in (ORACLE_FULL_DIR, ORACLE_DIR):  # committed root second, so it overrides
        if not root.exists():
            continue
        for npz in sorted(root.glob("*/*.npz")):
            found[(npz.parent.name, npz.stem)] = npz
    return [(rid, mode, path) for (rid, mode), path in sorted(found.items())]


_CASES = _discover()


def _params() -> list[Any]:
    """Parametrize cases; mark the gitignored full-tier ones ``@slow`` so ``make test`` (which a dev
    who ran ``make oracle-full`` would otherwise pay ~1046 pipeline re-runs for) stays fast -- only
    the committed subset runs by default; the full net runs under ``make test-slow``.
    """
    params = []
    for rid, mode, path in _CASES:
        is_full = ORACLE_FULL_DIR in path.parents
        marks = (pytest.mark.slow,) if is_full else ()
        params.append(pytest.param(rid, mode, path, id=f"{rid}-{mode}", marks=marks))
    return params


def _signal_for(oracle: dict[str, np.ndarray]) -> np.ndarray:
    """The exact input the oracle was frozen on: embedded signal (committed) or the .mat (full)."""
    if "signal" in oracle:
        return np.asarray(oracle["signal"], dtype=np.float64)
    return np.asarray(loadmat(REPO_ROOT / str(oracle["mat_path"]))["signal"], dtype=np.float64)


@pytest.mark.skipif(not _CASES, reason="no frozen oracle; run `make oracle`")
@pytest.mark.parametrize("record_id,mode,npz_path", _params())
def test_regression(record_id: str, mode: str, npz_path: Path) -> None:
    oracle = _load(npz_path)
    signal = _signal_for(oracle)
    fs = float(oracle["fs"])

    live = characterize(signal, fs, mode)  # type: ignore[arg-type]

    # Crash-path records: ECGdeli reproduces MATLAB's boundary bugs bug-for-bug, so some (record,
    # mode) legitimately throw. The frozen behavior is the crash itself -- assert it still crashes
    # the same way (a refactor that silenced or changed it is exactly the drift we guard against).
    if bool(oracle["raised"]):
        assert bool(live["raised"]), "expected a crash-path record but the pipeline succeeded"
        assert str(live["exc_type"]) == str(oracle["exc_type"]), "crash exception type changed"
        return
    assert not bool(live["raised"]), f"pipeline now crashes: {live.get('exc_message')}"

    n_leads = int(oracle["n_leads"])
    # 1. structure -- a changed beat/lead count is the headline failure.
    assert int(live["n_beats"]) == int(oracle["n_beats"]), "beat count changed"
    assert int(live["n_leads"]) == n_leads, "lead count changed"
    # 2. sentinel-pattern fast pre-check (a changed missing/not-detected policy is a silent break).
    assert str(live["nan_signature"]) == str(oracle["nan_signature"]), (
        "FPT sentinel pattern changed"
    )
    # 3. exact FPT: integer index columns + 0/NaN sentinels, consensus + every lead.
    assert_fpt_equal(live["consensus_fpt"], oracle["consensus_fpt"])
    for i in range(1, n_leads + 1):
        assert_fpt_equal(live[f"lead{i:02d}_fpt"], oracle[f"lead{i:02d}_fpt"])
    # 4. interval features (float, ms) at the project tolerance.
    for f in _IV_FIELDS:
        assert_close(live[f"iv_{f}"], oracle[f"iv_{f}"], what=f"iv_{f}")
    # 5. P morphology: labels exact, peaks close.
    np.testing.assert_array_equal(live["pmorph_labels"], oracle["pmorph_labels"], "pmorph labels")
    np.testing.assert_array_equal(
        live["pmorph_peaks_present"], oracle["pmorph_peaks_present"], "pmorph peaks presence"
    )
    for i in range(1, n_leads + 1):
        key = f"pmorph_peaks_lead{i:02d}"
        if key in oracle:
            assert_close(live[key], oracle[key], what=f"pmorph peaks lead{i}")
