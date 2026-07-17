"""Every primitive in ``ecgdeli.compat``, tested self-containedly (no MATLAB goldens).

Each primitive exists because the obvious NumPy/SciPy translation is silently wrong. These
tests pin the MATLAB-specific contract of each one on **self-generated** inputs, in two styles:

* **first principles / documented constants** -- small inputs whose expected output is
  hand-derivable (``mround(2.5) == 3``, Hazen ``quantile(1:4, .25) == 1.5``, right-closed
  histogram bins, the decimate phase formula, the Gaussian closed form, ...). The majority.
* **frozen reference vectors** -- for the thin wrappers over SciPy/PyWavelets whose numbers are
  not hand-derivable (``mswt``, ``mfiltfilt_sos``, ``mfindpeaks_opts`` widths, ``mpchip``). The
  input is a deterministic expression (or an inlined designed signal); the *output* is captured
  once from the current, validated ``compat`` and pasted below. These are change-detectors at
  unit granularity -- the paired "trap" assertions prove the *quirk*, and bit-exact fidelity to
  MATLAB is guarded end-to-end by ``test_regression`` (the R0 oracle, cross-checked against the
  permanent MATLAB oracle in R0b).

To regenerate a frozen vector, run the primitive on the same deterministic input under the
current ``compat`` and paste the result. If a frozen test fails after a refactor, either the
change moved a number (a real regression -- ``test_regression`` should also be red) or the
input expression drifted.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.signal

from ecgdeli import compat
from ecgdeli._matlab.filtering._shared import butter_sos

from ._compat_frozen import (
    _FF_HP_OUT,
    _FF_LP_OUT,
    _FP,
    _FP_LOC,
    _FP_X,
    _PCA_A,
    _PCA_WANT,
    _PCHIP_EXT,
    _PCHIP_WANT,
    _SWT_HAAR_A,
    _SWT_HAAR_D,
    _SWT_QSP_A,
    _SWT_QSP_D,
    _SWT_RBIO_A,
    _SWT_RBIO_D,
)
from .conftest import ATOL, RTOL

#: filtfilt's edge transients accumulate through a cascade, so the IIR-filtered references land
#: at ~1e-11 rather than ATOL's 1e-12. Measured, still three orders below anything that could
#: flip a sample index.
IIR_ATOL = 1e-10


# ------------------------------------------------------- why this module has to exist


def test_the_divergences_that_justify_this_module() -> None:
    """★ Every primitive here exists because the obvious translation is **silently wrong**.

    The rest of this file pins what each primitive *does*. This one pins what the naive
    NumPy/SciPy spelling does **instead** -- the negative control, and the specification of why
    ``compat.py`` is not gratuitous. Without it a future reader has only this module's word that
    the standard library would not have done.

    Both sides are computable in Python: MATLAB's answer is a documented constant (and is what
    ``compat`` returns), the naive answer is whatever NumPy gives. So this needs no golden. It
    used to be ``test_goldens.py::test_traps``, which made the same comparison against a banked
    MATLAB ``.npz``; the ``.npz`` added nothing the constants do not, and R3a retired the
    harness that produced it.

    If one of these ever starts *agreeing*, that is not a green test -- it means the library
    changed under us and the corresponding primitive needs a re-look.
    """
    # round: half away from zero, not banker's. ~60 call sites place sample windows with it, and
    # `.5` lands on the boundary constantly -- round((Bound_A+Bound_B)/2) with bounds of opposite
    # parity, round(median(...)) over an even count. One sample of drift per call.
    assert compat.mround(2.5) == 3.0
    assert np.round(2.5) == 2.0, "numpy's banker's rounding is the trap mround exists for"

    # quantile: Hazen (rank = n*p + 0.5), not numpy's linear interpolation.
    assert compat.mquantile([1, 2, 3, 4], 0.25) == 1.5
    assert np.quantile([1.0, 2, 3, 4], 0.25) == 1.75, "numpy's linear method is the trap"

    # ...and MATLAB OMITS NaN where numpy propagates it.
    assert not np.isnan(compat.mquantile([1.0, np.nan, 3.0], 0.5))
    assert np.isnan(np.quantile([1.0, np.nan, 3.0], 0.5)), "numpy propagates NaN"

    # std/var: normalised by N-1, not N.
    v = np.array([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    assert compat.mstd(v) == np.std(v, ddof=1)
    assert not np.isclose(compat.mstd(v), np.std(v)), "numpy's ddof=0 default is the trap"

    # decimate at r == 1: an exact passthrough. THE LANDMINE (PORTING-PLAN §2) -- QRS_Detection
    # computes r = floor(fs/400), so every 500 Hz record (the corpus's most common rate) hits
    # r == 1, and scipy filters the signal before the wavelet ever sees it.
    x = np.sin(2 * np.pi * np.arange(64) / 7)
    np.testing.assert_array_equal(compat.mdecimate(x, 1), x)
    assert not np.allclose(scipy.signal.decimate(x, 1), x, atol=1e-6), (
        "scipy.signal.decimate(x, 1) is expected to CORRUPT the signal. If this ever starts "
        "passing, scipy changed and compat.mdecimate needs a re-look."
    )

    # conv 'same': MATLAB's offset is len(h)//2, numpy's is (len(h)-1)//2. They agree on odd
    # kernels and differ on even ones -- and P_Detection's Gaussian low-pass is even at fs=500
    # and fs=257 (erratum E8).
    xs = [1.0, 2, 3, 4, 5]
    np.testing.assert_allclose(compat.mconv_same(xs, [1, 1, 1]), np.convolve(xs, [1, 1, 1], "same"))
    assert not np.allclose(
        compat.mconv_same(xs, [1, 1, 1, 1]), np.convolve(xs, [1, 1, 1, 1], "same")
    ), "an even kernel must shift by one sample -- that is the fs=500 trap"

    # findpeaks on a plateau: MATLAB takes the FIRST index, scipy the midpoint.
    plateau = [0, 1, 2, 2, 2, 1, 0]
    _pks, locs = compat.mfindpeaks(plateau)
    np.testing.assert_array_equal(locs, [3])  # 1-based first index of the [2,2,2] run
    scipy_1based = scipy.signal.find_peaks(np.asarray(plateau, dtype=float))[0] + 1
    np.testing.assert_array_equal(scipy_1based, [4], "scipy reports the plateau midpoint")

    # sort: MATLAB's is stable; numpy's default introsort is not (in general).
    np.testing.assert_array_equal(compat.argsort_stable([3, 1, 2, 1]), [1, 3, 2, 0])


# ---------------------------------------------------------------- rounding & statistics


def test_mround() -> None:
    """Nearest integer, ties away from zero -- including MATLAB's signed zero."""
    np.testing.assert_array_equal(
        compat.mround([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]), [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]
    )
    assert compat.mround(2.5) == 3.0  # the scalar overload; numpy's banker's rounding gives 2.0
    assert compat.mround(-2.5) == -3.0

    # round(-0.4) is -0 in MATLAB. assert_array_equal treats -0.0 == 0.0, so the signbit is
    # checked explicitly or the trap slips through.
    got = compat.mround(np.array([-0.4, 0.4]))
    np.testing.assert_array_equal(got, [-0.0, 0.0])
    np.testing.assert_array_equal(np.signbit(got), [True, False], "signed zero lost")

    # sign(x)*floor(|x|+0.5) would return 1.0 here (x + 0.5 rounds up to exactly 1.0); copysign
    # avoids that.
    assert compat.mround(0.49999999999999994) == 0.0
    # NaN / +-Inf fall through the tie test intact (the internal inf-inf is expected).
    with np.errstate(invalid="ignore"):
        assert np.isnan(compat.mround(np.nan))
        assert compat.mround(np.inf) == np.inf


@pytest.mark.parametrize(
    ("probs", "want"),
    [
        ([0.25, 0.5, 0.75], [1.5, 2.5, 3.5]),  # Hazen: rank = n*p + 0.5, interpolated
        ([0.05, 0.98], [1.0, 4.0]),  # clamped outside [1/(2n), 1 - 1/(2n)] = [0.125, 0.875]
    ],
)
def test_mquantile(probs: list[float], want: list[float]) -> None:
    """Hazen plotting positions, not NumPy's linear interpolation.

    For ``x = 1:4`` (n=4), the Hazen p-quantile sits at 1-based sorted rank ``n*p + 0.5``:
    p=0.25 -> rank 1.5 -> midway between 1 and 2 -> 1.5, where NumPy's default gives 1.75.
    """
    np.testing.assert_allclose(compat.mquantile([1, 2, 3, 4], probs), want, rtol=RTOL, atol=ATOL)


def test_mquantile_scalar_omits_nan_and_guards_empty() -> None:
    """Scalar probability returns a scalar; NaN is dropped; empty/all-NaN gives NaN (B23)."""
    assert compat.mquantile([1, 2, 3, 4], 0.25) == 1.5  # the canonical Hazen case
    # drop the NaN -> [1, 2, 4] (n=3); p=0.5 -> rank 2 -> the middle value, 2.
    assert compat.mquantile([1, 2, np.nan, 4], 0.5) == 2.0
    # T_Detection's medians have no empty-guard, so NaN (not an exception) is load-bearing.
    assert np.isnan(compat.mquantile(np.empty(0), 0.5))
    assert np.all(np.isnan(compat.mquantile([np.nan, np.nan], [0.25, 0.5, 0.75])))


def test_mstd_and_mvar() -> None:
    """ddof=1, column-wise on matrices, and 0 -- silently -- for a single sample."""
    v = [2, 4, 4, 4, 5, 5, 7, 9]
    np.testing.assert_allclose(compat.mvar(v), np.var(v, ddof=1), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(compat.mstd(v), np.std(v, ddof=1), rtol=RTOL, atol=ATOL)

    # n == 1: numpy returns NaN *and* emits RuntimeWarning. MATLAB returns 0, silently -- and
    # the silence is half the claim, so a leaked warning must fail the test.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert compat.mvar([5.0]) == 0.0
        assert compat.mstd([5.0]) == 0.0

    mat = np.array([[1.0, 2], [3, 5], [8, 13]])
    np.testing.assert_allclose(
        compat.mstd(mat, axis=0), np.std(mat, axis=0, ddof=1), rtol=RTOL, atol=ATOL
    )


def test_mnanmean_is_silent_on_an_all_nan_slice() -> None:
    """T_Detection.m:201,508. numpy's nanmean warns on an all-NaN slice; MATLAB does not."""
    np.testing.assert_allclose(compat.mnanmean([1, 2, np.nan, 4]), np.mean([1, 2, 4]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(compat.mnanmean([np.nan, np.nan, np.nan]))


def test_mmedian_propagates_nan_and_guards_empty() -> None:
    """MATLAB ``median``: NaN-propagating (not nanmedian), and NaN on an empty vector, silently."""
    assert compat.mmedian([3, 1, 2]) == 2.0  # odd count
    assert compat.mmedian([1, 2, 3, 4]) == 2.5  # even count -> mean of the two middles
    # a single NaN poisons the result (B23 relies on this; do NOT "fix" it to nanmedian).
    assert np.isnan(compat.mmedian([1, 2, np.nan]))
    with warnings.catch_warnings():  # np.median([]) warns; MATLAB shrugs
        warnings.simplefilter("error")
        assert np.isnan(compat.mmedian(np.empty(0)))
    np.testing.assert_allclose(
        compat.mmedian(np.array([[1.0, 5], [3, 2], [8, 9]]), axis=0), [3.0, 5.0]
    )


# ---------------------------------------------------------------------------- histogram


def test_mhist_right_closed_bins() -> None:
    """Legacy hist(v, n): right-closed (a, b] bins; a value on an edge falls into the LOWER bin.

    ``x = [0,1,2,3,4,2]`` over 4 bins gives width 1 and interior edges [1,2,3]. Both 2's sit
    exactly on edge 2 and MATLAB sends them DOWN into bin 1; np.histogram (left-closed) sends
    them up into bin 2.
    """
    counts, centers = compat.mhist([0, 1, 2, 3, 4, 2], 4)
    np.testing.assert_array_equal(counts, [2, 2, 1, 1])
    np.testing.assert_allclose(centers, [0.5, 1.5, 2.5, 3.5], rtol=RTOL, atol=ATOL)
    # the trap: np.histogram disagrees on exactly the on-edge samples.
    np_counts, _ = np.histogram([0, 1, 2, 3, 4, 2], bins=4, range=(0, 4))
    assert not np.array_equal(counts, np_counts)


def test_mhist_builds_the_edges_first() -> None:
    """hist.m derives the CENTRES from the EDGES; doing it the other way round is a 1-ULP bug.

    ``xx = miny + binwidth*(0:nbins)`` then ``x = xx(1:end-1) + binwidth/2``. Computing the
    centres first and recovering the edges as ``centers[:-1] + width/2`` is algebraically
    identical and differs by an ULP -- and on quantised input, where samples sit exactly on
    edges, that ULP decides the bin.

    Integers 0..8 over 6 bins are enough to expose it: two samples land in different bins under
    the two spellings, so this pins the edges-first order without a real-record golden.
    """
    x = np.arange(9, dtype=float)
    counts, _ = compat.mhist(x, 6)
    np.testing.assert_array_equal(counts, [2, 1, 2, 1, 1, 2])

    lo, hi, n = 0.0, 8.0, 6
    width = (hi - lo) / n
    centers = (lo + width * np.arange(n)) + width / 2.0
    edges_centres_first = centers[:-1] + width / 2.0  # the buggy spelling
    buggy = np.bincount(np.searchsorted(edges_centres_first, x, side="left"), minlength=n)
    assert not np.array_equal(counts, buggy), "edges-first and centres-first must diverge here"


def test_mhist_on_a_dead_lead() -> None:
    """A constant lead makes max == min, and the naive bin width is 0/0.

    Isoline_Correction.m:75 runs hist per lead, and real records contain dead leads. hist.m
    widens the range so the constant falls exactly on a bin CENTRE -- which is what makes the
    isoline offset come out as the constant itself, so the corrected lead is exactly zero.
    """
    counts, centers = compat.mhist([7.0, 7, 7, 7], 6)
    np.testing.assert_array_equal(counts, [0, 0, 0, 4, 0, 0])
    assert centers[int(np.argmax(counts))] == 7.0, "the offset must be the constant"


# ------------------------------------------------------------------ convolution, padding


def test_mconv_same() -> None:
    """The 'same' window starts at len(h)//2. NumPy uses (len(h)-1)//2 and shifts even h."""
    x = [1, 2, 3, 4, 5]
    np.testing.assert_allclose(compat.mconv_same(x, [1, 1, 1]), [3, 6, 9, 12, 9])
    np.testing.assert_allclose(compat.mconv_same(x, [1, 1, 1, 1]), [6, 10, 14, 12, 9])
    # the trap: for an even kernel NumPy's 'same' offset differs by one sample.
    assert not np.allclose(compat.mconv_same(x, [1, 1, 1, 1]), np.convolve(x, [1, 1, 1, 1], "same"))


def test_wextend_sp0() -> None:
    """'sp0' is order-0 smooth padding, i.e. plain edge replication."""
    x = [10, 20, 30]
    np.testing.assert_array_equal(compat.wextend_sp0(x, 2, "r"), [10, 20, 30, 30, 30])
    np.testing.assert_array_equal(compat.wextend_sp0(x, 2, "l"), [10, 10, 10, 20, 30])
    np.testing.assert_array_equal(compat.wextend_sp0(x, 2, "b"), [10, 10, 10, 20, 30, 30, 30])


def test_mpadarray() -> None:
    """Named modes both-sided, plus the one-sided scalar form Get_P_Morphology.m:86 uses."""
    x = [1, 2, 3]
    np.testing.assert_array_equal(
        compat.mpadarray(x, 2, "symmetric", "both"), [2, 1, 1, 2, 3, 3, 2]
    )
    np.testing.assert_array_equal(
        compat.mpadarray(x, 2, "replicate", "both"), [1, 1, 1, 2, 3, 3, 3]
    )
    np.testing.assert_array_equal(compat.mpadarray(x, 2, 0.0, "both"), [0, 0, 1, 2, 3, 0, 0])
    np.testing.assert_array_equal(compat.mpadarray(x, 2, 7.0, "pre"), [7, 7, 1, 2, 3])
    np.testing.assert_array_equal(compat.mpadarray(x, 3, -1.0, "post"), [1, 2, 3, -1, -1, -1])


# -------------------------------------------------------------------------------- peaks


def test_mfindpeaks() -> None:
    """1-based locs; endpoints are never peaks; a plateau reports its FIRST index.

    scipy's find_peaks reports the plateau MIDPOINT -- 3, not 2 (1-based), for the [2,2,2] run.
    """
    pks, locs = compat.mfindpeaks([0, 1, 2, 2, 2, 1, 0])
    np.testing.assert_array_equal(locs, [3])  # first index of the plateau, 1-based
    np.testing.assert_allclose(pks, [2.0])

    # endpoints (the two 5's) are never peaks; only the interior 2 is.
    _, locs = compat.mfindpeaks([5, 1, 2, 1, 5])
    np.testing.assert_array_equal(locs, [3])

    # too short to hold an interior peak -> empty.
    _, locs = compat.mfindpeaks([1, 2])
    assert locs.size == 0


@pytest.mark.parametrize(
    ("variant", "kwargs"),
    [
        ("none", {"sort_str": "none"}),  # findpeaks(x, loc, 'MinPeakProminence', 0.005)
        ("desc", {"sort_str": "descend"}),  # + 'SortStr','descend'
        ("dist", {"min_distance": 15, "sort_str": "descend"}),  # + 'MinPeakDistance',15
    ],
)
def test_mfindpeaks_opts(variant: str, kwargs: dict) -> None:  # type: ignore[type-arg]
    """Stage 11's findpeaks-with-options, pinned to the validated compat output.

    All four outputs are load-bearing in Get_P_Morphology (prom/wd feed the PromRel/WidthRel
    biphasic ratios), so all four are checked -- locs exactly, floats at the module tolerance.
    """
    want_locs, want_pks, want_w, want_prom = _FP[variant]
    pks, locs, w, prom = compat.mfindpeaks_opts(_FP_X, _FP_LOC, min_prominence=0.005, **kwargs)

    np.testing.assert_array_equal(locs, want_locs)
    np.testing.assert_allclose(pks, want_pks, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(w, want_w, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(prom, want_prom, rtol=RTOL, atol=ATOL)


def test_mfindpeaks_opts_returns_locs_in_x_coordinates() -> None:
    """The #1 correctness guard: ``locs`` live in ``loc``'s frame, not as 0-based offsets.

    Get_P_Morphology.m:122 slices ``invsignalLP(locs(index):xRange(end))`` with the returned
    location, so a port that handed back raw peak indices would corrupt every downstream window.
    Shift ``loc`` by a constant and the locations must shift with it while the peak values,
    widths and prominences stay put.
    """
    _, base_locs, base_w, base_prom = compat.mfindpeaks_opts(_FP_X, _FP_LOC, min_prominence=0.005)
    _, shifted, w, prom = compat.mfindpeaks_opts(_FP_X, _FP_LOC + 1000, min_prominence=0.005)

    np.testing.assert_array_equal(shifted, base_locs + 1000)
    np.testing.assert_allclose(w, base_w, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(prom, base_prom, rtol=RTOL, atol=ATOL)


def test_mfindpeaks_opts_ordering_and_distance() -> None:
    """SortStr sorts by HEIGHT (not location); MinPeakDistance runs on the prominence set.

    'descend' must yield strictly descending peak heights, 'none' strictly ascending locations.
    MinPeakDistance 15 drops loc 152 (12 away from the taller 140) but keeps 140 -- proving the
    greedy runs tallest-first on the already-prominence-filtered peaks.
    """
    desc_pks, _, _, _ = compat.mfindpeaks_opts(
        _FP_X, _FP_LOC, min_prominence=0.005, sort_str="descend"
    )
    np.testing.assert_array_equal(desc_pks, np.sort(desc_pks)[::-1])

    _, none_locs, _, _ = compat.mfindpeaks_opts(
        _FP_X, _FP_LOC, min_prominence=0.005, sort_str="none"
    )
    assert np.all(np.diff(none_locs) > 0), "sort_str='none' must be location-ascending"

    _, dist_locs, _, _ = compat.mfindpeaks_opts(
        _FP_X, _FP_LOC, min_prominence=0.005, min_distance=15, sort_str="descend"
    )
    dist_set = set(dist_locs.tolist())
    assert 140 in dist_set and 152 not in dist_set
    assert dist_locs.size == 4

    # the prominence cut rejects the 6th peak the bare form keeps.
    assert compat.mfindpeaks(_FP_X)[1].size == 6
    assert none_locs.size == 5


# --------------------------------------------------------------- resampling & filtering


def _cheby1_decimate_ref(x: np.ndarray, r: int) -> tuple[np.ndarray, int]:
    """decimate.m's zero-phase 8th-order Chebyshev-I stage, spelled out (see mdecimate)."""
    b, a = scipy.signal.cheby1(8, 0.05, 0.8 / r)
    filt = compat.mfiltfilt(b, a, x)  # MATLAB padlen (_nfact), the same call mdecimate makes
    nd = x.size
    nbeg = r - (r * int(np.ceil(nd / r)) - nd)
    return filt, nbeg


def test_mdecimate_r1_is_an_exact_passthrough() -> None:
    """QRS_Detection uses r = floor(fs/400), so every 500 Hz record hits r == 1.

    scipy.signal.decimate(x, 1) runs the anti-alias filter anyway and corrupts the signal.
    Bit-exact equality, not allclose: MATLAB does not touch the data at all.
    """
    x = np.sin(2 * np.pi * np.arange(64) / 7)
    np.testing.assert_array_equal(compat.mdecimate(x, 1), x)


@pytest.mark.parametrize("nd", [50, 51, 52])
@pytest.mark.parametrize("r", [2, 3, 4])
def test_mdecimate_phase_offset(nd: int, r: int) -> None:
    """E6: decimate does NOT keep y[::r]. It starts at nbeg, which depends on the LENGTH::

        nbeg = r - (r*ceil(nd/r) - nd)

    The reference is the documented algorithm (zero-phase Cheby-I, then the phase slice), so no
    frozen value is needed. The sweep over nd covers every residue of nd mod r, because the
    naive slice is *accidentally right* for half of them.
    """
    x = np.sin(2 * np.pi * np.arange(nd) / 7) + 0.5 * np.arange(nd) / nd
    filt, nbeg = _cheby1_decimate_ref(x, r)
    want = filt[nbeg - 1 :: r]

    got = compat.mdecimate(x, r)
    assert got.shape == want.shape, f"length {got.size} != documented {want.size}"
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=IIR_ATOL)

    # the tripwire: where nbeg != 1 the naive y[::r] slice is a different signal entirely.
    if nbeg != 1:
        assert not np.allclose(filt[::r][: want.size], want, rtol=1e-3, atol=1e-3), (
            "y[::r] must NOT reproduce decimate when nbeg != 1 -- else E6 is untested"
        )


@pytest.mark.parametrize(
    ("band", "fc", "frozen"), [("high", 1.0, _FF_HP_OUT), ("low", 30.0, _FF_LP_OUT)]
)
def test_mfiltfilt_per_section(band: str, fc: float, frozen: np.ndarray) -> None:
    """E7, and the shape of the cascade.

    ECGdeli loops filtfilt over the SOS rows (ECG_High_Filter.m:113, ECG_Low_Filter.m:128); it
    is not sosfiltfilt, which pads once for the whole cascade. The SOS is built in-test with the
    package's own designer (order-3 Butterworth), so the reference is self-contained.
    """
    x = np.sin(2 * np.pi * np.arange(48) / 11) + 0.2 * np.cos(2 * np.pi * np.arange(48) / 4)
    sos = butter_sos(3, fc, 500, band)

    got = compat.mfiltfilt_sos(sos, x)
    np.testing.assert_allclose(got, frozen, rtol=RTOL, atol=IIR_ATOL, err_msg=f"{band}pass")
    # the trap: per-section filtfilt is a materially different signal from whole-cascade
    # sosfiltfilt (the pad handling differs).
    assert not np.allclose(got, scipy.signal.sosfiltfilt(sos, x), rtol=1e-3, atol=1e-3)


def test_mfiltfilt_strips_trailing_zeros() -> None:
    """The tripwire for E7: the degenerate first-order section is real, and it is first.

    zp2sos renders an order-3 Butterworth's first section as a first-order one padded to biquad
    width -- b = [b0, b1, 0], a = [1, a1, 0] -- so _nfact gives 3*(2-1) = 3, not 3*(3-1) = 6.
    Every Butterworth in the toolbox is order 3, so getting this wrong is a ~1e-1 error on every
    filtered signal in the project.
    """
    sos = butter_sos(3, 1.0, 500, "high")
    assert sos.shape == (2, 6)
    assert sos[0, 2] == 0.0 and sos[0, 5] == 0.0, "row 0 must be a zero-padded 1st-order section"
    assert sos[1, 2] != 0.0, "row 1 must be a genuine biquad"


def test_mfiltfilt_uses_the_matlab_pad_length() -> None:
    """The (b, a) form: padlen comes from _nfact (trailing zeros stripped), not SciPy's default.

    A degenerate section ``b = [b0, b1, 0], a = [1, a1, 0]`` has order 2, so MATLAB pads 3 --
    where SciPy's ``3*max(len(a), len(b)) = 9`` would over-pad (and here even exceed the signal).
    """
    b = np.array([0.5, 0.5, 0.0])
    a = np.array([1.0, -0.2, 0.0])
    x = np.sin(np.arange(8) / 2.0)
    np.testing.assert_allclose(
        compat.mfiltfilt(b, a, x),
        scipy.signal.filtfilt(b, a, x, padtype="odd", padlen=3),
        rtol=RTOL,
        atol=IIR_ATOL,
    )


# ------------------------------------------------------------------------------ wavelets


def test_mswt() -> None:
    """(level, N), finest-first, as MATLAB returns it. All three of ECGdeli's flavours.

    pywt hands the levels back COARSEST-first, so mswt reverses them. The third flavour is a raw,
    unnormalized quadratic-spline filter bank -- MATLAB's 4-argument swt(X, N, Lo_D, Hi_D).
    """
    x16 = np.sin(2 * np.pi * np.arange(16) / 6) + 0.4 * np.cos(2 * np.pi * np.arange(16) / 3)
    x32 = np.sin(2 * np.pi * np.arange(32) / 8) + 0.3 * np.cos(2 * np.pi * np.arange(32) / 5)
    qbank = (np.array([1 / 8, 3 / 8, 3 / 8, 1 / 8]), np.array([0.0, -2, 2, 0]))

    for x, level, wavelet, swa_ref, swd_ref in (
        (x16, 4, "haar", _SWT_HAAR_A, _SWT_HAAR_D),  # QRS_Detection
        (x32, 5, "rbio3.3", _SWT_RBIO_A, _SWT_RBIO_D),  # T_Detection
        (x16, 4, qbank, _SWT_QSP_A, _SWT_QSP_D),  # P_Detection
    ):
        swa, swd = compat.mswt(x, level, wavelet)
        assert swa.shape == (level, x.size), "MATLAB's layout is (levels, N)"
        np.testing.assert_allclose(swa, swa_ref, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(swd, swd_ref, rtol=RTOL, atol=ATOL)


def test_mswt_rejects_a_length_it_cannot_transform() -> None:
    """ECGdeli always pads to a power of two before swt; refusing loudly beats padding silently,
    which would produce a plausible, wrong answer."""
    with pytest.raises(ValueError, match="divisible"):
        compat.mswt(np.arange(100, dtype=float), 4, "haar")


# ------------------------------------------------------------------------------- kernels


@pytest.mark.parametrize(("n", "sigma"), [(21, 2.5), (22, 2.75), (41, 5.0), (42, 5.25)])
def test_fspecial_gaussian(n: int, sigma: float) -> None:
    """Sum-normalized Gaussian; for an EVEN length the centre falls between samples.

    The reference is the closed form ``exp(-(i - c)**2 / 2*sigma**2)`` with ``c = (n-1)/2``,
    normalized to sum 1 -- first principles, no frozen value.
    """
    i = np.arange(n)
    ref = np.exp(-((i - (n - 1) / 2.0) ** 2) / (2.0 * sigma * sigma))
    ref = ref / ref.sum()

    got = compat.fspecial_gaussian((n, 1), sigma).ravel()
    np.testing.assert_allclose(got, ref, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(got.sum(), 1.0, rtol=RTOL, atol=ATOL)


# ------------------------------------------------------------------------ sorting/search


def test_sort_family() -> None:
    """Stable sort, descending-keyed sortrows, dsearchn, maxk/mink."""
    v = [3, 1, 2, 1]
    values, idx = compat.msort(v)
    np.testing.assert_array_equal(values, [1, 1, 2, 3])
    np.testing.assert_array_equal(idx, [2, 4, 3, 1])  # 1-based, and stable across the tied 1's
    np.testing.assert_array_equal(compat.argsort_stable(v), [1, 3, 2, 0])

    # P_Detection.m:203 uses sortrows(all_wt_max, [-6 -1]); sort by col2 desc, ties by col1 desc.
    a = np.array([[1.0, 5], [2, 3], [1, 2], [2, 9]])
    np.testing.assert_array_equal(compat.msortrows(a, [-2, -1]), [[2, 9], [1, 5], [2, 3], [1, 2]])

    # nearest point, 1-based; 5 is equidistant from 0 and 10 -> MATLAB takes the LOWER index.
    np.testing.assert_array_equal(compat.dsearchn([0, 10], [3, 7, 5]), [1, 2, 1])

    kv = [3, 1, 4, 1, 5, 9]
    np.testing.assert_array_equal(compat.maxk(kv, 3), [9, 5, 4])
    np.testing.assert_array_equal(compat.mink(kv, 3), [1, 1, 3])


def test_maxk_and_mink_sort_nan_last() -> None:
    """ExtractIntervalFeaturesFromFPT.m:71 calls maxk(A, 2, 2) on FPT columns -- where NaN is the
    "detection failed" sentinel (Section 4.1), so this is the real call, not a curiosity.

    MATLAB puts NaN LAST in both maxk and mink. np.sort(x)[::-1] -- the obvious descending sort --
    puts it FIRST, so maxk(row, 2) would hand back two NaNs for a beat that simply failed one
    detection.
    """
    a = np.array([[1.0, np.nan, 3, 2], [np.nan, np.nan, 5, 4], [9, 8, np.nan, 7]])
    np.testing.assert_array_equal(compat.maxk(a, 2, axis=1), [[3, 2], [5, 4], [9, 8]])
    np.testing.assert_array_equal(compat.mink(a, 2, axis=1), [[1, 2], [4, 5], [7, 8]])

    naive = np.sort(a, axis=1)[:, ::-1][:, :2]
    assert np.isnan(naive).any(), "the naive descending sort must leak NaN into the top-k"


# ----------------------------------------------------------------- smoothing/interpolation


def _smooth_ref(v: np.ndarray, span: int) -> np.ndarray:
    """Curve-Fitting ``smooth(v, span)`` spelled out: even span reduced, end windows shrink."""
    n = v.size
    width = min(span, n)
    if width % 2 == 0:
        width -= 1
    if width < 3:
        return v.copy()
    half = width // 2
    out = np.empty(n)
    for i in range(n):
        reach = min(i, n - 1 - i, half)
        out[i] = v[i - reach : i + reach + 1].mean()
    return out


def test_msmooth() -> None:
    """The end windows SHRINK symmetrically, and an even span is silently reduced by one."""
    x = np.arange(1, 11, dtype=float)
    for span in (5, 3):
        np.testing.assert_allclose(
            compat.msmooth(x, span), _smooth_ref(x, span), rtol=RTOL, atol=ATOL
        )
    assert compat.msmooth(x, 5)[0] == x[0], "the first sample smooths to itself"
    # smooth(x, 4) IS smooth(x, 3): MATLAB drops an even span to the next odd one.
    np.testing.assert_allclose(compat.msmooth(x, 4), compat.msmooth(x, 3), rtol=RTOL, atol=ATOL)


def test_mpchip_interpolates_and_extrapolates() -> None:
    """ECG_Baseline_Removal.m:92 interpolates window CENTRES onto 1:L, so both ends are genuinely
    extrapolated with the end cubic -- not clamped, and not NaN."""
    xi = np.arange(1, 11, dtype=float)
    yi = np.array([0.0, 1, 4, 9, 16, 25, 20, 10, 5, 0])
    # passes exactly through the knots (first principles).
    np.testing.assert_allclose(compat.mpchip(xi, yi, xi), yi, rtol=RTOL, atol=ATOL)
    # interior interpolation, pinned to the validated output.
    np.testing.assert_allclose(
        compat.mpchip(xi, yi, np.linspace(1.0, 10.0, 19)), _PCHIP_WANT, rtol=RTOL, atol=ATOL
    )
    # both ends extrapolate with the end cubic (finite, not NaN, not clamped).
    got = compat.mpchip(xi, yi, np.array([-2.0, -1, 0, 11, 12, 13]))
    np.testing.assert_allclose(got, _PCHIP_EXT, rtol=RTOL, atol=ATOL)
    assert not np.isnan(got).any(), "MATLAB extrapolates here; it does not return NaN"


# ------------------------------------------------------------------------ scalar helpers


def test_scalar_helpers() -> None:
    """mlinspace (empty on a non-positive count), mmin2/mmax2 (NaN omitted), mmean_rows."""
    assert compat.mlinspace(-6, 6, -25).size == 0  # 1x0 in MATLAB; np.linspace would raise
    np.testing.assert_allclose(
        compat.mlinspace(0, 10, 5), np.linspace(0, 10, 5), rtol=RTOL, atol=ATOL
    )

    assert compat.mmin2(np.nan, 5) == 5.0 and compat.mmin2(5, np.nan) == 5.0
    assert compat.mmin2(3, 7) == 3.0
    assert compat.mmax2(np.nan, 5) == 5.0 and compat.mmax2(3, 7) == 7.0

    # mean along the first non-singleton dimension: (3,2) reduces over rows to a (1,2) row.
    mat = np.array([[1.0, 2], [3, 5], [8, 13]])
    np.testing.assert_allclose(compat.mmean_rows(mat), [[4.0, 20 / 3]], rtol=RTOL, atol=ATOL)
    # a (1,n) row collapses to a (1,1) scalar (its first non-singleton dim is the second).
    assert compat.mmean_rows([[1.0, 2, 3]]).shape == (1, 1)
    # an empty (0,n) matrix gives a (1,n) NaN row, silently.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        empty = compat.mmean_rows(np.empty((0, 2)))
    assert empty.shape == (1, 2) and np.isnan(empty).all()


# -------------------------------------------------------------------------- multivariate


def test_mpca_mahal() -> None:
    """pca(A,'NumComponents',1) + mahal(score, score) collapses to a closed form, so the
    principal axis' sign -- which NumPy and MATLAB choose differently -- never matters."""
    got = compat.mpca_mahal(_PCA_A)
    np.testing.assert_allclose(got, _PCA_WANT, rtol=RTOL, atol=ATOL)
    assert np.all(got >= 0), "Mahalanobis distances are non-negative"
    # a zero-variance score is 0/0 -> all-NaN, matching MATLAB's mahal (it does not throw).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        degenerate = compat.mpca_mahal(np.ones((4, 3)))
    assert np.isnan(degenerate).all()
