"""Stage 10 -- ``ExtractAmplitudeFeaturesFromFPT`` / ``ExtractIntervalFeaturesFromFPT``.

Both feature functions are off the hot path (only ``Annotate_ExampleECG.m`` calls them). The
interval features feed ``ecgdeli.annotate(...).intervals()``, so ``test_regression`` exercises
that path end to end; the amplitude features and the B25 sample->ms factor are isolated here on
real pipeline output. The self-contained tests (the 0-sentinel tripwire, the 1-D signal case,
the B25/QTc constants) pin the exact arithmetic without a golden.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

import ecgdeli
from ecgdeli._fidelity import fidelity
from ecgdeli._matlab.processing import (
    Annotate_ECG_Multi,
    ExtractAmplitudeFeaturesFromFPT,
    ExtractIntervalFeaturesFromFPT,
)
from ecgdeli._matlab.processing.extract_interval_features_from_fpt import _STRICT_FACTOR
from ecgdeli.compat import maxk, mink
from tests._synth import real_ecg


def _pipeline(
    record_id: str,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], list[npt.NDArray[np.float64]]]:
    """A real filtered signal, its ``FPT_MultiChannel`` and per-lead ``FPT_Cell``."""
    sig, fs = real_ecg(record_id)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        x = ecgdeli.filter_ecg(sig, fs)
        mc, cell = Annotate_ECG_Multi(x, fs)
    return x, mc, cell


# --------------------------------------------------------------------------------------
# 1. The feature functions run on real pipeline output.
# --------------------------------------------------------------------------------------


def test_features_are_well_formed() -> None:
    """Amplitude features are ``(12 waves, beats, 5)``; interval features are ``(12, beats, 7)``
    leadwise and ``(beats, 8)`` synced -- one entry per detected fiducial point.
    """
    x, mc, cell = _pipeline("ludb__data_1")
    n_beats = mc.shape[0]
    amp = ExtractAmplitudeFeaturesFromFPT(cell, x)
    lw, sy = ExtractIntervalFeaturesFromFPT(cell, mc)
    assert amp.shape == (12, n_beats, 5)
    assert lw.shape == (12, n_beats, 7)
    assert sy.shape == (n_beats, 8)
    assert np.isfinite(amp[np.isfinite(amp)]).all()


# --------------------------------------------------------------------------------------
# 2. B25 -- the samples->ms factor, both arms.
# --------------------------------------------------------------------------------------


def test_b25_both_arms() -> None:
    """``matlab`` keeps the hard-coded ``2.*``; ``fixed`` uses the true ``1000/fs``. On the
    1000 Hz record the correct factor is 1, so every interval halves exactly, and the move count
    is pinned to the number of finite non-zero interval entries (E34: pin the count, not ``>0``).
    """
    _x, mc, cell = _pipeline("ptbdb__patient104_s0306lre")  # 1000 Hz -> correct factor is 1
    lw_m, sy_m = ExtractIntervalFeaturesFromFPT(cell, mc)  # matlab: factor 2
    with fidelity("fixed"):
        lw_f, sy_f = ExtractIntervalFeaturesFromFPT(cell, mc, samplerate=1000.0)  # fixed: factor 1

    finite = np.isfinite(lw_m) & (lw_m != 0)
    np.testing.assert_allclose(lw_f[finite], lw_m[finite] / 2.0)  # every duration halves
    # sync: the six durations and RR are linear in the factor; QTc is the Framingham non-linear.
    for col in (0, 1, 2, 3, 4, 5, 7):
        np.testing.assert_allclose(sy_f[:, col], sy_m[:, col] / 2.0, equal_nan=True)
    qtc = 1000.0 * (sy_f[:, 5] / 1000.0 + 0.154 * (1.0 - 0.001 * sy_f[:, 7]))
    np.testing.assert_allclose(sy_f[:, 6], qtc, equal_nan=True)

    finite_nonzero = int(np.count_nonzero(finite))
    moved = int(np.count_nonzero(np.isfinite(lw_m) & (lw_m != lw_f)))
    assert moved == finite_nonzero > 0, f"expected {finite_nonzero} moved, got {moved}"


def test_b25_fixed_requires_samplerate() -> None:
    """The whole point of B25 is that the function cannot know its rate: fixed mode demands it."""
    cell = [np.zeros((2, 13)), np.zeros((2, 13))]
    mc = np.zeros((2, 13))
    with fidelity("fixed"), pytest.raises(ValueError, match="samplerate"):
        ExtractIntervalFeaturesFromFPT(cell, mc)


def test_column_13_is_always_zero() -> None:
    """B37 is unexercisable: column 13 is hard-coded to 0 in ``Sync_Beats``, so permuting it is
    the identity. Pin the reason -- if a class ever lands in column 13, this bites.
    """
    _x, mc, cell = _pipeline("ludb__data_1")
    assert np.all(mc[:, 12] == 0), "col 13 of FPT_MultiChannel must be 0 (B37)"
    for lead in cell:
        assert np.all(lead[:, 12] == 0), "col 13 of every FPT_Cell lead must be 0 (B37)"


# --------------------------------------------------------------------------------------
# 3. Tripwires -- the exact arithmetic, self-contained.
# --------------------------------------------------------------------------------------


def test_b34_b35_artifacts_flow_into_features_unmasked() -> None:
    """Negative control: the port must NOT silently drop ``Sync_Beats``'s sentinels/fabrications.

    Lead 2 carries a ``0`` P peak (col 2): the amplitude clamp must read sample 1, and the
    leadwise P-wave duration must be ``2*(0-0) = 0``, not NaN or a dropped beat.
    """
    good = np.array([[100, 105, 110, 120, 122, 125, 130, 135, 140, 145, 155, 165, 0]], dtype=float)
    missed = good.copy()
    missed[0, 0:3] = 0.0  # P on/peak/off all "not detected"
    signal = np.arange(1, 401, dtype=float).reshape(-1, 2)  # sample 1 (1-based) -> signal[0]

    amp = ExtractAmplitudeFeaturesFromFPT([good, missed], signal)
    assert amp[1, 0, 0] == signal[0, 1], "B34/B35: 0 P-peak clamped to sample 1, read as a value"

    lw, _ = ExtractIntervalFeaturesFromFPT([good, missed], good)
    assert lw[1, 0, 0] == 0.0, "B34/B35: missed P gives a 0 duration, not NaN or a dropped beat"


def test_amplitude_accepts_a_1d_signal() -> None:
    """A single lead handed as a 1-D vector is one column (``.m:52`` reads ``size(signal,2)``)."""
    fpt = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0]], dtype=float)
    signal = np.arange(1.0, 21.0)  # 1-D, 20 samples
    amp = ExtractAmplitudeFeaturesFromFPT([fpt], signal)
    assert amp.shape == (12, 1, 5)
    assert amp[0, 0, 2] == signal[5]  # R peak at 1-based index 6 -> signal[5]


def test_b25_and_qtc_constants() -> None:
    """The hard-coded ``2.*`` factor, the Framingham QTc formula, and ``maxk``/``mink`` NaN-last --
    the arithmetic constants B25's parity rests on, asserted directly.
    """
    assert _STRICT_FACTOR == 2.0

    qt, rr = 400.0, 800.0
    qtc = 1000.0 * (qt / 1000.0 + 0.154 * (1.0 - 0.001 * rr))
    assert qtc == pytest.approx(400.0 + 0.154 * 1000.0 * (1.0 - 0.8))

    row = np.array([[10.0, np.nan, 30.0]])
    np.testing.assert_array_equal(maxk(row, 2, axis=1).ravel(), [30.0, 10.0])  # NaN sorts last
    np.testing.assert_array_equal(mink(row, 2, axis=1).ravel(), [10.0, 30.0])
