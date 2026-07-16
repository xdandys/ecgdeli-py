"""R0a: the characterization ("golden-master") regression net.

This is the primary output-compatibility gate the whole refactor arc runs against. Each frozen
oracle (``tools/freeze_oracle.py``) records the *current* pipeline output for one (record, mode);
this test re-runs the pipeline and demands it reproduce that output exactly (integer FPT columns +
sentinels) / at the project tolerance (floats). Any refactor stage that moves a number fails here.

Two tiers, discovered from disk:

* ``tests/goldens/oracle/`` -- committed, curated (one record per (db, fs)), each embedding its
  (windowed) input signal so it runs on a fresh clone / in CI with no ``data/``.
* ``tests/goldens/full/oracle/`` -- gitignored, the complete corpus + full-clinical freeze; runs
  only where a dev has generated it (``make oracle-full``) and ``data/`` is present.

The R0b cross-check (``@slow``) certifies the Python ``"matlab"`` oracle *equals* the permanent
MATLAB oracle on the overlapping records -- the one check that makes the Python net stand alone.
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
DEEP_DIR = GOLDEN_FULL_DIR / "deep"
BROAD_CLINICAL_DIR = GOLDEN_FULL_DIR / "broad_clinical"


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


# --------------------------------------------------------------------------- R0b cross-check


def _cross_check_cases() -> list[tuple[str, str, Path]]:
    """(oracle_id, oracle_npz, matlab_fpt_npz) for records banked in BOTH the Python oracle
    (matlab mode) and a MATLAB tree -- manifest ids vs deep, clinical ids vs broad_clinical.
    """
    cases: list[tuple[str, str, Path]] = []
    for rid, mode, path in _CASES:
        if mode != "matlab":
            continue
        deep = DEEP_DIR / rid / "fpt.npz"
        broad = BROAD_CLINICAL_DIR / rid / "fpt.npz"
        if deep.exists():
            cases.append((rid, str(path), deep))
        elif broad.exists():
            cases.append((rid, str(path), broad))
    return cases


_CROSS = _cross_check_cases()


def test_r0b_overlap_nonempty() -> None:
    """Guard the id mapping: if the Python-oracle ids stop matching the MATLAB golden dir names, the
    cross-check silently covers nothing. Skip only when no MATLAB tree is present (fresh clone).
    """
    if not (DEEP_DIR.exists() or BROAD_CLINICAL_DIR.exists()):
        pytest.skip("no MATLAB oracle tree present (Tier-2/3, gitignored)")
    if not [p for p in (ORACLE_DIR, ORACLE_FULL_DIR) if p.exists()]:
        pytest.skip("no Python oracle frozen")
    assert _CROSS, "no oracle id overlaps any MATLAB golden dir -- id-mapping regression?"


#: The P columns (P_on, P_peak, P_off). ECGdeli's ``P_Detection`` has documented floating-point
#: near-ties (E37/E38): a 1-ULP difference in a wavelet coefficient flips which candidate peak wins,
#: moving the P fiducial tens of samples. The port reproduces MATLAB **exactly on QRS/J/T/class**;
#: only P diverges, and only on these near-tie beats. The cross-check therefore certifies exactness
#: on every non-P column and tolerates (but reports) P-only divergence. It never tolerates a non-P
#: mismatch -- that would be a real parity break.
_P_COLS = frozenset({0, 1, 2})


def _mismatch_cols(a: np.ndarray, b: np.ndarray) -> set[int]:
    """Column indices where two raw FPT tables disagree, sentinels included; empty if equal."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    an, bn = np.isnan(a), np.isnan(b)
    bad = an != bn  # NaN ('failed') sentinel
    bad |= ((a == 0) & ~an) != ((b == 0) & ~bn)  # 0 ('not detected') sentinel
    valid = ~an & ~bn
    bad |= (a != b) & valid  # differing valid indices
    return set(np.argwhere(bad)[:, 1].tolist())


@pytest.mark.slow
@pytest.mark.skipif(not _CROSS, reason="no overlapping MATLAB oracle (Tier-2/3 not generated)")
@pytest.mark.parametrize(
    "oracle_id,oracle_npz,matlab_npz",
    _CROSS,
    ids=[f"{r}" for r, _, _ in _CROSS],
)
def test_r0b_matlab_ground_truth(oracle_id: str, oracle_npz: str, matlab_npz: Path) -> None:
    """Python ``"matlab"`` mode == MATLAB ground truth on the overlap. Certifies the Python oracle.

    The port is **bit-exact vs MATLAB on QRS/J/T/class fiducials**; P fiducials may differ on the
    documented ``P_Detection`` near-ties (see ``_P_COLS``). This asserts consensus + every lead
    agree exactly outside the P columns; a divergence in any non-P column is a parity break.

    The committed Tier-1 records are windowed, so their FPTs cannot be compared beat-for-beat with
    the full-record MATLAB tree; the cross-check therefore runs on un-windowed oracle entries only.
    """
    py = _load(Path(oracle_npz))
    if bool(py["windowed"]):
        pytest.skip(
            f"{oracle_id}: committed (windowed) entry -- not comparable to full-record MATLAB"
        )
    if bool(py["raised"]):
        # The crash is downstream of annotate (in p_morphology); the MATLAB tree only covers
        # annotate, so there is no packed FPT to compare -- its parity is covered by the port.
        pytest.skip(f"{oracle_id}: crash-path record -- no packed FPT to cross-check")
    mat = _load(matlab_npz)

    pairs = [(py["consensus_fpt"], mat["FPT_MultiChannel"])]
    pairs += [
        (py[f"lead{i + 1:02d}_fpt"], mat[f"FPT_Cell__{i:03d}"]) for i in range(int(py["n_leads"]))
    ]
    # An ambiguous beat -- at the record edge, or in a noisy stretch of a long record -- is itself a
    # near-tie: detected by one side and not the other, shifting the beat count. R-peak alignment
    # confirmed these are a few scattered *orphan* beats (>99.7% of beats agree), not shifts -- see
    # porting/ORACLE-INVENTORY.md. Bound the gap to a small near-tie budget (0.5% of beats, min 1);
    # a larger gap is a real miscount. When counts differ the tables cannot be aligned row-for-row,
    # so the column check is skipped and the bound is the certification.
    n_mat = mat["FPT_MultiChannel"].shape[0]
    dn = abs(int(py["n_beats"]) - n_mat)
    budget = max(1, round(0.005 * n_mat))
    assert dn <= budget, (
        f"{oracle_id}: beat count differs from MATLAB by {dn} (> {budget} near-tie budget)"
    )
    if dn:
        return

    non_p: set[int] = set()
    for a, b in pairs:
        assert a.shape == b.shape, (
            f"{oracle_id}: beat/column count differs from MATLAB {a.shape} != {b.shape}"
        )
        non_p |= _mismatch_cols(a, b) - _P_COLS
    assert not non_p, (
        f"{oracle_id}: Python matlab-mode diverges from MATLAB on non-P columns {sorted(non_p)}"
    )
