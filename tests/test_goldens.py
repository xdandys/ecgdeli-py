"""Tests over the MATLAB goldens themselves.

Two jobs, and the second is the interesting one.

1. **The goldens exist and are well-formed.** A cheap tripwire: if `make goldens`
   silently produced nothing, everything downstream would "pass" vacuously.

2. **The goldens actually captured the divergence.** ``test_traps`` asserts that
   MATLAB and NumPy genuinely *disagree* on every primitive PORTING-PLAN §2 and
   Stage 1 claim they disagree on. This is the load-bearing part. A golden built
   from benign inputs would agree with the naive NumPy translation, and Stage 1
   would then "pass" against a golden that proves nothing -- and the port would
   ship a silent one-sample error into clinical code.

   These tests will keep passing after Stage 1 lands: they compare MATLAB against
   *raw NumPy*, not against ``ecgdeli.compat``. They are the specification of
   why compat.py has to exist.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.signal

# ---------------------------------------------------------------- the traps


def test_trap_round_is_half_away_from_zero(golden) -> None:  # type: ignore[no-untyped-def]
    """MATLAB rounds half AWAY FROM ZERO; numpy uses banker's rounding.

    Used ~60x for sample windows, and .5 lands on the boundary constantly --
    round((Bound_A+Bound_B)/2) with bounds of opposite parity, round(median(...))
    over an even count. Getting this wrong shifts fiducial points by one sample.
    """
    g = golden("compat/mround")
    x, matlab = g["x"].ravel(), g["y"].ravel()

    assert matlab[np.isclose(x, 2.5)][0] == 3.0, "MATLAB round(2.5) must be 3"
    assert np.round(2.5) == 2.0, "numpy round(2.5) is 2 -- this is the trap"

    disagree = matlab != np.round(x)
    assert disagree.any(), "the golden failed to capture any round() divergence"

    # THE TRAP INSIDE THE TRAP. The obvious implementation of "half away from
    # zero" -- sign(x) * floor(|x| + 0.5) -- is ALSO wrong. For
    # x = 0.49999999999999994 (the float64 just below 0.5), x + 0.5 rounds *up*
    # to exactly 1.0, so floor gives 1. MATLAB gives 0, because its round is
    # correctly-rounded: nearest integer, ties away from zero.
    naive = np.sign(x) * np.floor(np.abs(x) + 0.5)
    assert not np.array_equal(matlab, naive), (
        "sign(x)*floor(|x|+0.5) must NOT reproduce MATLAB -- if it does, the "
        "golden lost its adversarial input and compat.mround is under-specified"
    )

    # The correct rule: numpy's round is already nearest-integer, and differs from
    # MATLAB only at exact .5 ties. So fix exactly those.
    ties = np.abs(x - np.trunc(x)) == 0.5
    correct = np.where(ties, np.trunc(x) + np.copysign(1.0, x), np.round(x))
    np.testing.assert_array_equal(matlab, correct, "nearest integer, ties away from zero")

    halves = g["halves"].ravel()
    ties_h = np.abs(halves - np.trunc(halves)) == 0.5
    correct_h = np.where(ties_h, np.trunc(halves) + np.copysign(1.0, halves), np.round(halves))
    np.testing.assert_array_equal(g["halves_rounded"].ravel(), correct_h)


def test_trap_quantile_is_hazen(golden) -> None:  # type: ignore[no-untyped-def]
    """MATLAB's quantile is Hazen and omits NaN; numpy's is linear and propagates."""
    g = golden("compat/mquantile")
    v4, matlab_q = g["v4"].ravel().astype(float), g["v4_q"].ravel()
    probs = g["probs"].ravel()

    q25 = matlab_q[np.isclose(probs, 0.25)][0]
    assert q25 == 1.5, "MATLAB quantile(1:4, 0.25) is 1.5"
    assert np.quantile(v4, 0.25) == 1.75, "numpy gives 1.75 -- the trap"

    np.testing.assert_allclose(matlab_q, np.quantile(v4, probs, method="hazen"), rtol=0, atol=1e-12)

    # ...and MATLAB OMITS NaN where numpy propagates it.
    vnan = g["vnan"].ravel()
    assert np.isnan(np.quantile(vnan, 0.5)), "numpy propagates NaN"
    assert not np.isnan(g["vnan_q"].ravel()).any(), "MATLAB omits NaN"


def test_trap_std_is_ddof_one(golden) -> None:  # type: ignore[no-untyped-def]
    g = golden("compat/mstd")
    v = g["v"].ravel().astype(float)
    matlab = float(g["std_v"].ravel()[0])

    assert not np.isclose(matlab, np.std(v)), "numpy's ddof=0 must differ -- the trap"
    np.testing.assert_allclose(matlab, np.std(v, ddof=1), rtol=1e-15)


def test_trap_decimate_r1_is_a_passthrough(golden) -> None:  # type: ignore[no-untyped-def]
    """THE LANDMINE (PORTING-PLAN §2).

    QRS_Detection computes r = floor(fs/400), so EVERY 500 Hz record -- the most
    common rate in the corpus -- hits r == 1. MATLAB's decimate(x,1) returns x
    untouched. scipy's decimate(x,1) runs the anti-alias filter and corrupts the
    signal before the wavelet ever sees it.
    """
    g = golden("compat/mdecimate")
    x, r1 = g["x"].ravel(), g["r1"].ravel()

    np.testing.assert_array_equal(r1, x, "MATLAB decimate(x,1) is an exact passthrough")
    assert bool(g["r1_is_identity"].ravel()[0])

    scipy_r1 = scipy.signal.decimate(x, 1)
    assert not np.allclose(scipy_r1, x, atol=1e-6), (
        "scipy.signal.decimate(x, 1) is expected to CORRUPT the signal. "
        "If this ever starts passing, scipy changed and compat.mdecimate needs a re-look."
    )


def test_trap_conv_same_offset_differs_for_even_kernels(golden) -> None:  # type: ignore[no-untyped-def]
    """MATLAB's 'same' offset is len(h)//2; numpy's is (len(h)-1)//2.

    They agree for odd kernels and differ for even ones -- and P_Detection's
    Gaussian low-pass kernel has length round(8*sigma), which IS even at fs=500.
    """
    g = golden("compat/mconv_same")
    x = g["x"].ravel().astype(float)
    h_odd, h_even = g["h_odd"].ravel().astype(float), g["h_even"].ravel().astype(float)

    np.testing.assert_allclose(g["same_odd"].ravel(), np.convolve(x, h_odd, "same"))

    numpy_even = np.convolve(x, h_even, "same")
    assert not np.allclose(g["same_even"].ravel(), numpy_even), (
        "even-length kernels must disagree -- this is the fs=500 one-sample shift"
    )
    full = np.convolve(x, h_even, "full")
    start = len(h_even) // 2
    np.testing.assert_allclose(g["same_even"].ravel(), full[start : start + len(x)])


def test_trap_findpeaks_returns_first_index_of_a_plateau(golden) -> None:  # type: ignore[no-untyped-def]
    g = golden("compat/mfindpeaks")
    locs = g["locs"].ravel()

    # x = [0 1 2 2 2 1 0 3 3 0 ...]: a 3-wide plateau of 2s at 1-based 3, 4, 5.
    scipy_1based = scipy.signal.find_peaks(g["x"].ravel())[0] + 1

    assert 3 in locs and 4 not in locs, "MATLAB reports the FIRST index of a plateau"
    assert 4 in scipy_1based and 3 not in scipy_1based, "scipy reports the MIDDLE -- the trap"


def test_trap_matlab_sort_is_stable(golden) -> None:  # type: ignore[no-untyped-def]
    g = golden("compat/msort")
    v = g["v"].ravel().astype(float)
    idx = g["idx"].ravel() - 1  # to 0-based

    np.testing.assert_array_equal(idx, np.argsort(v, kind="stable"))


# ---------------------------------------------------------------- designfilt ★


def test_designfilt_taps_are_banked(golden) -> None:  # type: ignore[no-untyped-def]
    """The single highest-leverage golden in the project.

    Get_P_Morphology hardcodes 'SampleRate', 1000 (B27) and lpfrequency only ever
    takes the values 15 and 45. So there are EXACTLY TWO FIR tap vectors in the
    entire toolbox -- identical for every record and every sample rate.

    PORTING-PLAN §9 lists reproducing MATLAB's equiripple design as the project's
    top-severity technical risk. These 925 numbers retire it: Stage 11 pins the
    coefficients rather than trying to re-derive them.
    """
    g = golden("compat/designfilt_taps")
    t15, t45 = g["taps_15"].ravel(), g["taps_45"].ravel()

    assert t15.size == 470, "15 Hz low-pass: 470 taps"
    assert t45.size == 455, "45 Hz low-pass: 455 taps"

    for taps in (t15, t45):
        assert np.isfinite(taps).all()
        # Equiripple linear-phase FIR: the impulse response is symmetric.
        np.testing.assert_allclose(taps, taps[::-1], rtol=0, atol=1e-12)
        # Low-pass, so DC gain is ~1 -- but only to within the 0.5 dB passband
        # ripple the design asks for, i.e. 10**(+-0.5/20) = [0.944, 1.059].
        # (It measures 1.029, which is exactly the ripple doing its job.)
        assert 0.944 <= taps.sum() <= 1.060, f"DC gain {taps.sum()} outside the 0.5 dB ripple band"


# ---------------------------------------------------------------- crash paths


@pytest.mark.parametrize(
    ("name", "identifier"),
    [
        ("B1_sync_channels", "MATLAB:UndefinedFunction"),
        ("B3_sync_r_peaks_empty", "MATLAB:badsubscript"),
        ("B7_short_signal", "MATLAB:UndefinedFunction"),
        ("B8_create_template_default", "MATLAB:cellRefFromNonCell"),
        ("B15_low_samplerate", "MATLAB:badsubscript"),
        ("B7b_remove_qrs_single_r_zero", "MATLAB:badsubscript"),
    ],
)
def test_crash_paths_are_pinned(golden, name: str, identifier: str) -> None:  # type: ignore[no-untyped-def]
    """MATLAB's crashes are part of the specification (PORTING-PLAN §9, D1).

    These identifiers are unguessable once the trial license expires, and Stages
    4/6/7/9 all have gates asserting them.
    """
    g = golden(f"crash/{name}")
    assert bool(g["threw"].ravel()[0]), f"{name} must throw"
    assert str(g["identifier"].ravel()[0]) == identifier


def test_flat_lead_warns_rather_than_throwing(golden) -> None:  # type: ignore[no-untyped-def]
    """all(abs(signal)<eps) is a WARNING path, not a crash. Real dead leads exist."""
    g = golden("crash/flat_lead")
    assert not bool(g["threw"].ravel()[0])
    assert bool(g["result_isempty"].ravel()[0]), "an empty FPT is returned"


def test_remove_qrs_single_does_not_throw_on_a_real_beat(golden) -> None:  # type: ignore[no-untyped-def]
    """PARITY E4: the register's B7 second site was mis-stated.

    A single-beat FPT with a plausible R takes the *guarded* branch and returns
    cleanly. Only R == 0 -- the 'not detected' sentinel -- reaches the unguarded
    line 99. A Stage-6 test written against the register as originally stated
    would have asserted a throw, seen a clean return, and been "fixed" by
    weakening itself.
    """
    g = golden("crash/B7b_remove_qrs_single_real_beat")
    assert not bool(g["threw"].ravel()[0])


# ---------------------------------------------------------------- filtering


@pytest.mark.parametrize("fs", [250, 257, 360, 500, 1000])
def test_filtering_goldens_cover_every_branch(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """Stage 0's gate: six functions, three branches, five native sample rates."""
    g = golden(f"filtering/filtering_{fs}hz")

    for branch in ("B", "G", "S"):
        for fn in ("hp", "lp", "hplp", "demo"):
            key = f"{fn}_{branch}"
            assert key in g, f"missing {key} at fs={fs}"
            assert np.isfinite(g[key]).all(), f"{key} at fs={fs} is not finite"

    for key in ("iso", "baseline", "notch50", "chain_iso", "x"):
        assert key in g and np.isfinite(g[key]).all()

    assert int(g["fs"].ravel()[0]) == fs
    # The Butterworth and Gauss branches must actually be different filters --
    # if a branch silently fell through to the default, this catches it.
    assert not np.allclose(g["hp_B"], g["hp_G"]), f"hp_B and hp_G identical at fs={fs}"
