"""Deterministic synthetic ECG fixtures for the rehomed detection tests (refactor R3c).

These replace the MATLAB-golden signals the per-module tests used to load. A beat train of
gaussian QRS complexes on a flat baseline, built analytically -- so the tests are
self-contained and regenerable, with no ``.npz`` and no MATLAB. The branch/crash tests that use
these assert *relationships* (a delta between two modes, a raised exception, a warning + empty
table), never a frozen numeric table; bit-exact fidelity is guarded end-to-end by
``tests/test_regression.py`` (the R0 oracle).
"""

from __future__ import annotations

import numpy as np

from ecgdeli.compat import F64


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
