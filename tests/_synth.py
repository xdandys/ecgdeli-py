"""Deterministic ECG fixtures for the rehomed detection tests (refactor R3c).

These replace the MATLAB-golden signals the per-module tests used to load. Every one is
**regenerable** -- built analytically, or derived from something already committed -- so the
tests are self-contained with no MATLAB anywhere. Three kinds, in increasing realism; reach for
the simplest that can show the thing:

* :func:`synth_ecg` -- a beat train of gaussian QRS complexes on a flat baseline, built from
  first principles. Enough for anything driven by FPT geometry rather than morphology, which is
  most branches. Its flat baseline is a *feature* for geometry and a trap for anything else:
  ``y1 == y2`` across every window, so a test whose claim depends on a ramp's shape or on an
  edge transient is silently vacuous on it.
* :func:`base_ecg` -- the 20000-sample 1 kHz lead the Stage-7/8 branch fixtures were built on,
  reproduced from the committed submodule example. Real morphology; needed by the
  wavelet-crossing branches.
* :func:`real_ecg` -- a committed R0 oracle record, multi-lead, at its native rate.

The branch/crash tests that use these assert *relationships* (a delta between two modes, a
raised exception, a warning + empty table), never a frozen numeric table; bit-exact fidelity is
guarded end-to-end by ``tests/test_regression.py`` (the R0 oracle).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from ecgdeli.compat import F64

_ORACLE = Path(__file__).parent / "goldens" / "oracle"

#: The bundled upstream example, from the ``porting/original`` submodule -- pinned, not a stray
#: local artifact. ``tests/test_api.py`` already reads the same file.
_EXAMPLE_MAT = (
    Path(__file__).resolve().parent.parent
    / "porting"
    / "original"
    / "Example"
    / ("s0273lre_signal.mat")
)


@lru_cache(maxsize=1)
def base_ecg() -> tuple[F64, float]:
    """The 20000-sample 1 kHz lead the Stage-7/8 branch fixtures were built on.

    This *is* ``tests/goldens/stage{7,8}/base_signal.npz`` -- reproduced from the committed
    submodule example rather than loaded from a golden, and equal to it within **2.4e-13**
    (measured; the two goldens are byte-identical to each other). The recipe is uniquely
    pinned: no other cutoff/notch combination lands within 1e-3.

    It matters that this is regenerable, because the R3c plan recorded B13/B19 as resisting
    synthetic reproduction -- their FPT onsets being "tuned to the exact 20000-sample
    base_signal wavelet-crossing structure, searched for and not guessed". That is true and
    beside the point: **the search already happened**, and its answer is a five-row integer
    table that inlines fine. Only the signal was missing, and it was never opaque.

    The 2.4e-13 drift cannot move a fiducial point: the wavelet crossings are integer indices
    read off sign changes, and no perturbation that small flips a sign except at an exact zero.
    Verified -- every B13/B19 ``isoPosition`` comes out bit-identical to MATLAB's on this signal
    (``tests/test_t_detection.py``).

    Not a substitute for :func:`synth_ecg`: this carries real P-QRS-T morphology, respiratory
    RR modulation (583 -> 547 -> 558 ms) and real amplitude variation, which is exactly what the
    wavelet-crossing branches need and what a sum of gaussians cannot supply.
    """
    import contextlib
    import io

    from scipy.io import loadmat

    import ecgdeli

    raw = np.asarray(loadmat(_EXAMPLE_MAT)["signal"][:20000, 0], dtype=np.float64)
    with contextlib.redirect_stdout(io.StringIO()):
        filtered: F64 = np.asarray(ecgdeli.filter_ecg(raw, 1000.0), dtype=np.float64).ravel()
    return filtered, 1000.0


def real_ecg(record_id: str = "ludb__data_1") -> tuple[F64, float]:
    """A committed real multi-lead ECG and its sample rate, from the surviving R0 oracle.

    The oracle records (``tests/goldens/oracle/``) embed their input signal, so a test that
    needs genuine P/QRS/T morphology -- not just the synthetic QRS spikes of :func:`synth_ecg`
    -- can borrow one without any MATLAB golden. ``ludb__data_1`` is a clean 12-lead LUDB
    record at 500 Hz; pass another id for a different lead count or rate.
    """
    with np.load(_ORACLE / record_id / "matlab.npz", allow_pickle=False) as z:
        return np.asarray(z["signal"], dtype=np.float64), float(z["fs"])


def synth_ecg(
    *,
    n_beats: int = 8,
    fs: float = 1000.0,
    rr: float = 0.8,
    amp: float = 1.0,
    baseline: float = 0.0,
    tail: float = 0.4,
) -> F64:
    """A clean, evenly-spaced QRS beat train.

    Each complex is a narrow positive R gaussian flanked by smaller Q and S deflections. The
    first R sits at 0.2 s; beats repeat every ``rr`` seconds; ``tail`` seconds of baseline
    follow the last beat. ``amp`` may be negative to make the dominant deflection point down
    (an inverted, negative-``R_type`` lead).
    """
    n = round((n_beats - 1) * rr * fs) + int(0.2 * fs) + int(tail * fs)
    t = np.arange(n) / fs
    sig = np.full(n, baseline, dtype=np.float64)
    for k in range(n_beats):
        c = 0.2 + k * rr
        sig += amp * np.exp(-0.5 * ((t - c) / 0.010) ** 2)
        sig -= 0.25 * amp * np.exp(-0.5 * ((t - (c - 0.03)) / 0.012) ** 2)
        sig -= 0.30 * amp * np.exp(-0.5 * ((t - (c + 0.03)) / 0.012) ** 2)
    return sig


def fpt_with_r_peaks(r_peaks: F64) -> F64:
    """An ``N x 13`` FPT carrying only R peaks (column 6, 1-based), everything else zero."""
    r = np.asarray(r_peaks, dtype=np.float64).ravel()
    fpt = np.zeros((r.size, 13), dtype=np.float64)
    fpt[:, 5] = r
    return fpt
