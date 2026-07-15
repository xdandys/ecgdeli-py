"""Stage 1: every primitive in ``ecgdeli.compat``, against its MATLAB golden.

This file is the mirror image of ``test_goldens.py``. That one asserts that MATLAB and
**raw NumPy** *disagree* -- it is the specification of why ``compat.py`` has to exist at
all. This one asserts that MATLAB and **ecgdeli.compat** *agree*. Same ``.npz`` files,
opposite claims; both stay green forever. If a trap test ever fails, the trap has been
"fixed" upstream and the wrapper may be obsolete. If a test here fails, the port is wrong.

Golden arrays arrive as MATLAB writes them -- column-shaped ``(N, 1)``, with ``-v7``'s
minimised dtypes (``uint8``, ``int16``, ...) -- so everything is ``.ravel()``-ed and cast
to float before comparison.

Two of these tests exist because of errata found while writing the stage, and both would
have corrupted the port silently:

* **E6** -- ``decimate`` does not start at sample 0 (``test_mdecimate_phase_offset``).
* **E7** -- ``filtfilt``'s pad length strips trailing zeros (``test_mfiltfilt_per_section``).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from ecgdeli import compat

from .conftest import ATOL, RTOL

#: filtfilt's edge transients accumulate through a cascade, so the IIR-filtered goldens
#: land at ~1e-11 rather than ATOL's 1e-12. Measured, documented in PARITY.md, and still
#: three orders below anything that could flip a sample index.
IIR_ATOL = 1e-10

FS = (250, 257, 360, 500, 1000)


# ---------------------------------------------------------------- rounding & statistics


def test_mround(golden) -> None:  # type: ignore[no-untyped-def]
    """Nearest integer, ties away from zero -- including MATLAB's signed zero."""
    g = golden("compat/mround")
    x = g["x"].ravel().astype(float)
    want = g["y"].ravel().astype(float)
    got = compat.mround(x)

    np.testing.assert_array_equal(got, want)
    # round(-0.4) is -0 in MATLAB. assert_array_equal treats -0.0 == 0.0, so without an
    # explicit signbit check the trap slips straight through.
    np.testing.assert_array_equal(np.signbit(got), np.signbit(want), "signed zero lost")

    np.testing.assert_array_equal(
        compat.mround(g["halves"].ravel().astype(float)),
        g["halves_rounded"].ravel().astype(float),
    )

    assert compat.mround(2.5) == 3.0  # the scalar overload; numpy gives 2.0
    # sign(x)*floor(|x|+0.5) returns 1.0 here, because x + 0.5 rounds up to exactly 1.0.
    assert compat.mround(0.49999999999999994) == 0.0


@pytest.mark.parametrize(
    ("vec", "out", "probs"),
    [
        ("v4", "v4_q", [0.05, 0.25, 0.5, 0.75, 0.95, 0.98, 0.99]),
        ("v5", "v5_q", [0.05, 0.25, 0.5, 0.75, 0.95, 0.98, 0.99]),
        ("v1", "v1_q", [0.25, 0.5, 0.95]),
        ("vnan", "vnan_q", [0.25, 0.5, 0.75, 0.95]),
        ("vclamp", "vclamp_q", [0.001, 0.01, 0.5, 0.99, 0.999]),
    ],
)
def test_mquantile(golden, vec: str, out: str, probs: list[float]) -> None:  # type: ignore[no-untyped-def]
    """Hazen, NaN-omitting, clamped outside [1/(2n), 1 - 1/(2n)].

    The per-case probability vectors are NOT all stored in the .npz -- only ``probs`` is,
    and three of the five cases use a different one. Transcribed from
    tools/matlab/gen_compat_goldens.m (the `quantile` block).
    """
    g = golden("compat/mquantile")
    got = compat.mquantile(g[vec].ravel().astype(float), probs)
    np.testing.assert_allclose(got, g[out].ravel().astype(float), rtol=RTOL, atol=ATOL)


def test_mquantile_scalar_probability_returns_a_scalar(golden) -> None:  # type: ignore[no-untyped-def]
    """quantile(1:4, 0.25) is 1.5 in MATLAB and 1.75 in NumPy -- the canonical Hazen case."""
    g = golden("compat/mquantile")
    assert compat.mquantile(g["v4"].ravel().astype(float), 0.25) == 1.5


def test_mstd_and_mvar(golden) -> None:  # type: ignore[no-untyped-def]
    """ddof=1, column-wise on matrices, and 0 -- silently -- for a single sample."""
    g = golden("compat/mstd")
    v = g["v"].ravel().astype(float)

    np.testing.assert_allclose(compat.mstd(v), float(g["std_v"].ravel()[0]), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(compat.mvar(v), float(g["var_v"].ravel()[0]), rtol=RTOL, atol=ATOL)

    # n == 1: numpy returns NaN *and* emits RuntimeWarning. MATLAB returns 0, silently --
    # and the silence is half the claim, so a leaked warning must fail the test.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        single = compat.mstd(g["single"].ravel().astype(float))
    assert single == float(g["std_1"].ravel()[0]) == 0.0

    np.testing.assert_allclose(
        compat.mstd(g["mat"].astype(float), axis=0),
        g["std_cols"].ravel().astype(float),
        rtol=RTOL,
        atol=ATOL,
    )


def test_mnanmean_is_silent_on_an_all_nan_slice(golden) -> None:  # type: ignore[no-untyped-def]
    """T_Detection.m:201,508. numpy's nanmean warns here; MATLAB does not."""
    g = golden("compat/mnanmean")

    np.testing.assert_allclose(
        compat.mnanmean(g["v"].ravel().astype(float)), float(g["mean_v"].ravel()[0])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        allnan = compat.mnanmean(g["allnan"].ravel().astype(float))
    assert np.isnan(allnan) and np.isnan(float(g["mean_all"].ravel()[0]))

    # quantile of an empty / all-NaN vector is NaN, not an exception. B23 relies on it:
    # T_Detection has no empty-guard on its medians.
    assert np.isnan(compat.mquantile(np.empty(0), 0.5))
    np.testing.assert_array_equal(
        np.isnan(compat.mquantile(g["allnan"].ravel().astype(float), [0.25, 0.5, 0.75])),
        np.isnan(g["allnan_q"].ravel().astype(float)),
    )


# ---------------------------------------------------------------------------- histogram


def test_mhist(golden) -> None:  # type: ignore[no-untyped-def]
    """Legacy hist(v, n): right-closed (a, b] bins. np.histogram is left-closed."""
    g = golden("compat/mhist")
    x = g["x"].ravel().astype(float)

    for n, count_key, center_key in ((10, "n10", "c10"), (7, "n7", "c7")):
        counts, centers = compat.mhist(x, n)
        np.testing.assert_array_equal(counts, g[count_key].ravel())
        np.testing.assert_allclose(centers, g[center_key].ravel(), rtol=RTOL, atol=ATOL)

    # Every value sits exactly ON an edge -- the sharpest possible statement of the rule.
    # MATLAB sends them DOWN, giving [2,1,1,1,1,1]; np.histogram sends them up.
    counts, centers = compat.mhist(g["edge"].ravel().astype(float), 6)
    np.testing.assert_array_equal(counts, g["n_edge"].ravel())
    np.testing.assert_allclose(centers, g["c_edge"].ravel(), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("fs", [250, 257, 360, 500, 1000])
def test_mhist_builds_the_edges_first(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """hist.m derives the CENTRES from the EDGES. Doing it the other way round is a bug.

    ``xx = miny + binwidth*(0:nbins)`` and then ``x = xx(1:end-1) + binwidth/2``. Computing
    the centres first and recovering the edges as ``centers[:-1] + width/2`` is algebraically
    identical and differs by an ULP -- and on *quantised* input, where samples sit exactly on
    edges, that ULP decides the bin.

    Stage 1 shipped the centres-first version and this suite was green, because every case
    above is a small integer vector or a constant. It took the real 12-lead record, at 1024
    bins, to show it: 1618 misbinned samples, and on lead 10 at 512 bins a mode that moves a
    whole bin and hands Isoline_Correction a 3e-3 DC error.

    The filtering goldens are the ground truth for the counts, so this asserts against them:
    a primitive whose only tests are toys is a primitive with no tests.
    """
    g = golden(f"filtering/filtering_{fs}hz")
    x = g["x"].ravel().astype(float)
    n = min(2**10, x.size)

    counts, centers = compat.mhist(x, n)
    np.testing.assert_array_equal(counts, g["iso_freq"].ravel(), err_msg=f"hist counts @{fs}Hz")
    np.testing.assert_allclose(centers, g["iso_bins"].ravel(), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(
    ("vec", "nbins", "counts", "centers"),
    [("flat", 6, "n_flat", "c_flat"), ("flat_neg", 5, "n_flat_neg", "c_flat_neg")],
)
def test_mhist_on_a_dead_lead(golden, vec: str, nbins: int, counts: str, centers: str) -> None:  # type: ignore[no-untyped-def]
    """A constant lead makes max == min, and the naive bin width is 0/0.

    Reachable on the hot path: Isoline_Correction.m:75 runs hist per lead, and real
    records contain dead leads. hist.m widens the range so the constant falls exactly on a
    bin CENTRE -- which is what makes the isoline offset come out as the constant itself,
    and the corrected lead exactly zero rather than NaN.
    """
    g = golden("compat/mhist")
    value = float(g[vec].ravel()[0])
    got_counts, got_centers = compat.mhist(g[vec].ravel().astype(float), nbins)

    np.testing.assert_array_equal(got_counts, g[counts].ravel())
    np.testing.assert_allclose(got_centers, g[centers].ravel(), rtol=RTOL, atol=ATOL)
    assert got_centers[int(np.argmax(got_counts))] == value, "the offset must be the constant"


# ------------------------------------------------------------------ convolution, padding


def test_mconv_same(golden) -> None:  # type: ignore[no-untyped-def]
    """The 'same' window starts at len(h)//2. NumPy uses (len(h)-1)//2 and shifts even h."""
    g = golden("compat/mconv_same")
    x = g["x"].ravel().astype(float)
    for kernel, want in (("h_odd", "same_odd"), ("h_even", "same_even")):
        got = compat.mconv_same(x, g[kernel].ravel().astype(float))
        np.testing.assert_allclose(
            got, g[want].ravel().astype(float), rtol=RTOL, atol=ATOL, err_msg=kernel
        )


def test_wextend_sp0(golden) -> None:  # type: ignore[no-untyped-def]
    """'sp0' is order-0 smooth padding, i.e. plain edge replication."""
    g = golden("compat/wextend_sp0")
    x = g["x"].ravel().astype(float)
    for key, n, mode in (("r3", 3, "r"), ("l4", 4, "l"), ("b2", 2, "b")):
        np.testing.assert_array_equal(
            compat.wextend_sp0(x, n, mode),  # type: ignore[arg-type]
            g[key].ravel().astype(float),
            err_msg=mode,
        )


def test_mpadarray(golden) -> None:  # type: ignore[no-untyped-def]
    """Named modes both-sided, plus the one-sided scalar form Get_P_Morphology.m:86 uses."""
    g = golden("compat/mpadarray")
    x = g["x"].ravel().astype(float)

    for key, value in (
        ("pre_post_sym", "symmetric"),
        ("pre_post_rep", "replicate"),
        ("pre_post_zero", 0.0),
    ):
        np.testing.assert_array_equal(
            compat.mpadarray(x, 2, value, "both"),  # type: ignore[arg-type]
            g[key].ravel().astype(float),
            err_msg=str(value),
        )

    np.testing.assert_array_equal(
        compat.mpadarray(x, 2, 7.0, "pre"), g["pre_scalar"].ravel().astype(float)
    )
    np.testing.assert_array_equal(
        compat.mpadarray(x, 3, -1.0, "post"), g["post_scalar"].ravel().astype(float)
    )
    np.testing.assert_array_equal(
        compat.mpadarray(x, 2, "replicate", "pre"), g["pre_rep"].ravel().astype(float)
    )


# -------------------------------------------------------------------------------- peaks


def test_mfindpeaks(golden) -> None:  # type: ignore[no-untyped-def]
    """1-based locs; endpoints are never peaks; a plateau reports its FIRST index.

    scipy's find_peaks reports the plateau MIDPOINT -- 4, not 3, for the [2,2,2] run.
    """
    g = golden("compat/mfindpeaks")
    for signal, want_pks, want_locs in (
        ("x", "pks", "locs"),
        ("y", "pks_y", "locs_y"),
        ("z", "pks_z", "locs_z"),  # plateaus at BOTH endpoints -- neither is a peak
    ):
        pks, locs = compat.mfindpeaks(g[signal].ravel().astype(float))
        np.testing.assert_array_equal(locs, g[want_locs].ravel(), err_msg=signal)
        np.testing.assert_allclose(pks, g[want_pks].ravel().astype(float), rtol=RTOL, atol=ATOL)


def test_findpeaks_with_options_golden_is_banked(golden) -> None:  # type: ignore[no-untyped-def]
    """Stage 11 (`Get_P_Morphology`) needs findpeaks' prominence/width/SortStr/MinPeakDistance.

    compat does NOT implement that form yet -- it is Stage 11's job. But MATLAB's prominence
    and half-prominence WIDTH conventions differ from scipy's, and the trial licence expires
    2026-08-03, so the ground truth was banked during Stage 1 while it still could be. This
    test does not check a port; it checks that the irreplaceable artefact is present and
    internally coherent, so it cannot rot unnoticed before Stage 11 arrives.
    """
    g = golden("compat/mfindpeaks_prom")

    # The bare form finds a 6th peak that the 0.005 prominence cut rejects.
    assert g["bare_locs"].size == 6
    assert g["prom_locs"].size == 5
    assert float(np.min(g["prom_prom"])) >= 0.005

    # 'SortStr','descend' orders by peak HEIGHT, not by location.
    desc = g["desc_pks"].ravel().astype(float)
    np.testing.assert_array_equal(desc, np.sort(desc)[::-1])

    # MinPeakDistance 15 drops the shorter of the two peaks at 140 and 152.
    dist_locs = set(g["dist_locs"].ravel().astype(int).tolist())
    assert 140 in dist_locs and 152 not in dist_locs
    assert g["dist_locs"].size == 4

    for key in ("prom_w", "desc_w", "dist_w"):
        assert np.all(g[key] > 0), f"{key}: half-prominence widths must be positive"


@pytest.mark.parametrize(
    ("variant", "kwargs"),
    [
        ("prom", {"sort_str": "none"}),  # findpeaks(x, loc, 'MinPeakProminence', 0.005)
        ("desc", {"sort_str": "descend"}),  # + 'SortStr','descend'
        ("dist", {"min_distance": 15, "sort_str": "descend"}),  # + 'MinPeakDistance',15
    ],
)
def test_mfindpeaks_opts(golden, variant, kwargs) -> None:  # type: ignore[no-untyped-def]
    """Stage 11's findpeaks-with-options, ported against the banked MATLAB golden.

    The generation is ``gen_compat_goldens.m:144-152``: ``prom_*`` has no ``SortStr`` (so it
    is location-ascending), ``desc_*`` adds ``'SortStr','descend'``, ``dist_*`` adds
    ``'MinPeakDistance',15``. All four outputs are load-bearing in ``Get_P_Morphology``
    (``prom``/``wd`` feed the ``PromRel``/``WidthRel`` biphasic ratios), so all four are
    checked -- ``locs`` exactly, the floats at the module tolerance (measured error is 0.0).
    """
    g = golden("compat/mfindpeaks_prom")
    x = g["x"].ravel().astype(float)
    loc = g["loc"].ravel().astype(np.int64)
    pks, locs, w, prom = compat.mfindpeaks_opts(x, loc, min_prominence=0.005, **kwargs)

    np.testing.assert_array_equal(locs, g[f"{variant}_locs"].ravel().astype(int))
    np.testing.assert_allclose(pks, g[f"{variant}_pks"].ravel(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(w, g[f"{variant}_w"].ravel(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(prom, g[f"{variant}_prom"].ravel(), rtol=RTOL, atol=ATOL)


def test_mfindpeaks_opts_returns_locs_in_x_coordinates(golden) -> None:  # type: ignore[no-untyped-def]
    """The #1 correctness guard: ``locs`` live in ``loc``'s frame, not as 0-based offsets.

    ``Get_P_Morphology.m:122`` immediately slices ``invsignalLP(locs(index):xRange(end))`` with
    the returned location, so a port that handed back raw peak indices would corrupt every
    downstream window. Shift ``loc`` by a constant and the locations must shift with it while
    the peak values, widths and prominences stay put.
    """
    g = golden("compat/mfindpeaks_prom")
    x = g["x"].ravel().astype(float)
    loc = g["loc"].ravel().astype(np.int64)

    _, base_locs, base_w, base_prom = compat.mfindpeaks_opts(x, loc, min_prominence=0.005)
    _, shifted_locs, w, prom = compat.mfindpeaks_opts(x, loc + 1000, min_prominence=0.005)

    np.testing.assert_array_equal(shifted_locs, base_locs + 1000)
    np.testing.assert_allclose(w, base_w, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(prom, base_prom, rtol=RTOL, atol=ATOL)


def test_mfindpeaks_opts_ordering_and_distance(golden) -> None:  # type: ignore[no-untyped-def]
    """SortStr sorts by HEIGHT (not location); MinPeakDistance runs on the prominence set.

    ``'descend'`` must yield strictly descending peak heights, ``'none'`` strictly ascending
    locations. ``MinPeakDistance 15`` drops loc 152 (12 away from the taller 140) but keeps
    140 -- proving the greedy runs tallest-first on the already-prominence-filtered peaks.
    """
    g = golden("compat/mfindpeaks_prom")
    x = g["x"].ravel().astype(float)
    loc = g["loc"].ravel().astype(np.int64)

    desc_pks, _, _, _ = compat.mfindpeaks_opts(x, loc, min_prominence=0.005, sort_str="descend")
    np.testing.assert_array_equal(desc_pks, np.sort(desc_pks)[::-1])

    _, none_locs, _, _ = compat.mfindpeaks_opts(x, loc, min_prominence=0.005, sort_str="none")
    assert np.all(np.diff(none_locs) > 0), "sort_str='none' must be location-ascending"

    _, dist_locs, _, _ = compat.mfindpeaks_opts(
        x, loc, min_prominence=0.005, min_distance=15, sort_str="descend"
    )
    dist_set = set(dist_locs.tolist())
    assert 140 in dist_set and 152 not in dist_set
    assert dist_locs.size == 4

    # The prominence cut rejects the 6th (loc 99) peak the bare form keeps.
    assert compat.mfindpeaks(x)[1].size == 6
    assert none_locs.size == 5


# --------------------------------------------------------------- resampling & filtering


def test_mdecimate_r1_is_an_exact_passthrough(golden) -> None:  # type: ignore[no-untyped-def]
    """QRS_Detection uses r = floor(fs/400), so every 500 Hz record hits r == 1.

    scipy.signal.decimate(x, 1) runs the anti-alias filter anyway and corrupts the signal.
    Bit-exact equality, not allclose: MATLAB does not touch the data at all.
    """
    g = golden("compat/mdecimate")
    x = g["x"].ravel().astype(float)
    np.testing.assert_array_equal(compat.mdecimate(x, 1), x)
    assert bool(g["r1_is_identity"].ravel()[0])


@pytest.mark.parametrize("nd", [999, 1000, 1001])
@pytest.mark.parametrize("r", [1, 2, 3, 4])
def test_mdecimate_phase_offset(golden, nd: int, r: int) -> None:  # type: ignore[no-untyped-def]
    """E6: decimate does NOT keep y[::r]. It starts at nbeg, which depends on the LENGTH.

        nbeg = r - (r*ceil(nd/r) - nd)

    fs = 1000 gives r = 2, and nbeg = 2 there -- so the naive slice shifts every R peak by
    one sample on every 1000 Hz record, which is precisely what Stage 4's exact-equality
    gate would report as an inexplicable algorithm bug.

    The sweep over nd covers every residue of nd mod r, because the naive slice is
    *accidentally right* for half of them -- a golden that tested only nd=1000, r=3 would
    have certified the bug.
    """
    g = golden("compat/mdecimate")
    x = g[f"x_{nd}"].ravel().astype(float)
    want = g[f"dec_{nd}_{r}"].ravel().astype(float)

    got = compat.mdecimate(x, r)
    assert got.shape == want.shape, f"length {got.size} != MATLAB's {want.size}"
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=IIR_ATOL)


def test_mdecimate_naive_slice_would_be_wrong(golden) -> None:  # type: ignore[no-untyped-def]
    """The tripwire for E6: prove the obvious implementation actually fails.

    Without this, a regression that reintroduced y[::r] would still pass every (nd, r) pair
    where nbeg happens to be 1 -- and it would be easy to conclude the sweep above was
    merely redundant.
    """
    g = golden("compat/mdecimate")
    want = g["dec_1000_2"].ravel().astype(float)

    filtered = g["filt_1000_2"].ravel().astype(float)  # MATLAB's own pre-downsample signal
    np.testing.assert_allclose(filtered[1::2], want, rtol=RTOL, atol=IIR_ATOL)  # nbeg = 2
    assert not np.allclose(filtered[0::2], want, rtol=1e-3, atol=1e-3), (
        "y[::r] must NOT reproduce MATLAB at nd=1000, r=2 -- if it does, E6 is not real "
        "and mdecimate's phase logic is untested"
    )


@pytest.mark.parametrize("fs", FS)
@pytest.mark.parametrize("band", ["hp", "lp"])
def test_mfiltfilt_per_section(golden, fs: int, band: str) -> None:  # type: ignore[no-untyped-def]
    """E7, and the shape of the cascade.

    ECGdeli loops filtfilt over the SOS rows (ECG_High_Filter.m:113, ECG_Low_Filter.m:128);
    it is not sosfiltfilt, which pads once for the whole cascade.

    And MATLAB derives the pad length from the filter order with TRAILING ZEROS STRIPPED.
    zp2sos renders an order-3 Butterworth's first section as a first-order one padded to
    biquad width -- b = [b0, b1, 0], a = [1, a1, 0] -- so it gets 3*(2-1) = 3, not
    3*(3-1) = 6. Every Butterworth in the toolbox is order 3, so getting this wrong is a
    ~1e-1 error on *every filtered signal in the project*.
    """
    g = golden("compat/mfiltfilt")
    x = g["x"].ravel().astype(float)
    sos = np.ascontiguousarray(g[f"{band}_sos_{fs}"], dtype=float)

    got = compat.mfiltfilt_sos(sos, x)
    np.testing.assert_allclose(
        got, g[f"{band}_out_{fs}"].ravel(), rtol=RTOL, atol=IIR_ATOL, err_msg=f"{band}@{fs}Hz"
    )


def test_mfiltfilt_strips_trailing_zeros(golden) -> None:  # type: ignore[no-untyped-def]
    """The tripwire for E7: the degenerate first-order section is real, and it is first."""
    g = golden("compat/mfiltfilt")
    sos = np.ascontiguousarray(g["hp_sos_500"], dtype=float)
    assert sos.shape == (2, 6)
    assert sos[0, 2] == 0.0 and sos[0, 5] == 0.0, "row 0 must be a zero-padded 1st-order section"
    assert sos[1, 2] != 0.0, "row 1 must be a genuine biquad"


# ------------------------------------------------------------------------------ wavelets


def test_mswt(golden) -> None:  # type: ignore[no-untyped-def]
    """(level, N), finest-first, as MATLAB returns it. All three of ECGdeli's flavours.

    pywt hands the levels back COARSEST-first, so mswt reverses them. The third flavour is
    a raw, unnormalized quadratic-spline filter bank -- MATLAB's 4-argument
    swt(X, N, Lo_D, Hi_D) -- which is the case with no obvious pywt equivalent.
    """
    g = golden("compat/mswt")
    x = g["x"].ravel().astype(float)
    bank = (g["qspline_h"].ravel().astype(float), g["qspline_g"].ravel().astype(float))

    for level, wavelet, swa_key, swd_key in (
        (4, "haar", "haar_swa", "haar_swd"),  # QRS_Detection
        (5, "rbio3.3", "rbio_swa", "rbio_swd"),  # T_Detection
        (4, bank, "qspline_swa", "qspline_swd"),  # P_Detection
    ):
        swa, swd = compat.mswt(x, level, wavelet)
        assert swa.shape == (level, x.size), "MATLAB's layout is (levels, N)"
        np.testing.assert_allclose(swa, g[swa_key], rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(swd, g[swd_key], rtol=RTOL, atol=ATOL)


def test_mswt_rejects_a_length_it_cannot_transform() -> None:
    """ECGdeli always pads to a power of two before swt; refusing loudly beats padding
    silently, which would produce a plausible, wrong answer."""
    with pytest.raises(ValueError, match="divisible"):
        compat.mswt(np.arange(100, dtype=float), 4, "haar")


# ------------------------------------------------------------------------------- kernels


@pytest.mark.parametrize("fs", FS)
def test_fspecial_gaussian(golden, fs: int) -> None:  # type: ignore[no-untyped-def]
    """Sum-normalized; for an EVEN length the centre falls between samples.

    lp_len = round(8*sigma) is even at fs=257 (22 taps) and fs=500 (42) -- which is exactly
    where mconv_same's one-sample offset bites. The plan claimed only fs=500.
    """
    g = golden("compat/fspecial_gaussian")
    for band in ("hp", "lp"):
        n = int(g[f"{band}_len_{fs}"].ravel()[0])
        sigma = float(g[f"{band}_sigma_{fs}"].ravel()[0])
        got = compat.fspecial_gaussian((n, 1), sigma).ravel()
        np.testing.assert_allclose(
            got, g[f"{band}_h_{fs}"].ravel(), rtol=RTOL, atol=ATOL, err_msg=f"{band}@{fs}Hz"
        )
        np.testing.assert_allclose(got.sum(), 1.0, rtol=RTOL, atol=ATOL)

    is_even = int(g[f"lp_len_{fs}"].ravel()[0]) % 2 == 0
    assert bool(g[f"lp_iseven_{fs}"].ravel()[0]) is is_even


# ------------------------------------------------------------------------ sorting/search


def test_sort_family(golden) -> None:  # type: ignore[no-untyped-def]
    """Stable sort, descending-keyed sortrows, dsearchn, maxk/mink."""
    g = golden("compat/msort")
    v = g["v"].ravel().astype(float)

    values, idx = compat.msort(v)
    np.testing.assert_array_equal(values, g["sorted"].ravel().astype(float))
    np.testing.assert_array_equal(idx, g["idx"].ravel())  # 1-based, and stable across ties
    np.testing.assert_array_equal(compat.argsort_stable(v), g["idx"].ravel() - 1)

    # P_Detection.m:203 uses sortrows(all_wt_max, [-6 -1]); the golden's matrix is 5x2.
    np.testing.assert_array_equal(
        compat.msortrows(g["A"].astype(float), [-2, -1]), g["sortrows_desc"].astype(float)
    )

    np.testing.assert_array_equal(
        compat.dsearchn(g["pts"].ravel().astype(float), g["qry"].ravel().astype(float)),
        g["dsearchn"].ravel(),
    )
    # Exact tie: 5 is equidistant from 0 and 10. MATLAB takes the LOWER index -- measured,
    # not assumed, because it is undocumented.
    np.testing.assert_array_equal(
        compat.dsearchn(g["tie_pts"].ravel().astype(float), g["tie_qry"].ravel().astype(float)),
        g["dsearchn_tie"].ravel(),
    )

    kv = g["kv"].ravel().astype(float)
    np.testing.assert_array_equal(compat.maxk(kv, 3), g["maxk"].ravel().astype(float))
    np.testing.assert_array_equal(compat.mink(kv, 3), g["mink"].ravel().astype(float))


def test_maxk_and_mink_sort_nan_last(golden) -> None:  # type: ignore[no-untyped-def]
    """ExtractIntervalFeaturesFromFPT.m:71 calls maxk(A, 2, 2) on FPT columns -- where NaN
    is the "detection failed" sentinel (§4.1), so this is the real call, not a curiosity.

    MATLAB puts NaN LAST in both maxk and mink. np.sort(x)[::-1] -- the obvious descending
    sort -- puts it FIRST, so maxk(row, 2) would hand back two NaNs for a beat that simply
    failed one detection.
    """
    g = golden("compat/msort")
    a = g["knan"].astype(float)

    np.testing.assert_array_equal(compat.maxk(a, 2, axis=1), g["maxk_nan2"].astype(float))
    np.testing.assert_array_equal(compat.mink(a, 2, axis=1), g["mink_nan2"].astype(float))

    naive = np.sort(a, axis=1)[:, ::-1][:, :2]
    assert np.isnan(naive).any(), "the naive descending sort must leak NaN into the top-k"


# ----------------------------------------------------------------- smoothing/interpolation


def test_msmooth(golden) -> None:  # type: ignore[no-untyped-def]
    """The end windows SHRINK symmetrically, and an even span is silently reduced by one."""
    g = golden("compat/msmooth_pchip")
    x = g["x"].ravel().astype(float)

    for key, span in (("smooth5", 5), ("smooth3", 3)):
        np.testing.assert_allclose(
            compat.msmooth(x, span), g[key].ravel(), rtol=RTOL, atol=ATOL, err_msg=key
        )
    assert compat.msmooth(x, 5)[0] == x[0], "the first sample smooths to itself"

    # smooth(x, 4) IS smooth(x, 3): MATLAB drops an even span to the next odd one.
    np.testing.assert_allclose(compat.msmooth(x, 4), g["smooth4"].ravel(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(compat.msmooth(x, 4), g["smooth3"].ravel(), rtol=RTOL, atol=ATOL)


def test_mpchip_interpolates_and_extrapolates(golden) -> None:  # type: ignore[no-untyped-def]
    """ECG_Baseline_Removal.m:92 interpolates window CENTRES onto 1:L, so both ends are
    genuinely extrapolated with the end cubic -- not clamped, and not NaN."""
    g = golden("compat/msmooth_pchip")
    xi = g["xi"].ravel().astype(float)
    yi = g["yi"].ravel().astype(float)

    np.testing.assert_allclose(
        compat.mpchip(xi, yi, g["xq"].ravel().astype(float)),
        g["pchip"].ravel(),
        rtol=RTOL,
        atol=ATOL,
    )
    got = compat.mpchip(xi, yi, g["xq_ext"].ravel().astype(float))
    np.testing.assert_allclose(got, g["pchip_ext"].ravel(), rtol=RTOL, atol=ATOL)
    assert not np.isnan(got).any(), "MATLAB extrapolates here; it does not return NaN"


# -------------------------------------------------------------------------- multivariate


def test_mpca_mahal(golden) -> None:  # type: ignore[no-untyped-def]
    """pca(A,'NumComponents',1) + mahal(score, score) collapses to a closed form, so the
    principal axis' sign -- which NumPy and MATLAB choose differently -- never matters."""
    g = golden("compat/mpca_mahal")
    np.testing.assert_allclose(
        compat.mpca_mahal(g["A"].astype(float)), g["mahal"].ravel(), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(g["closed_form"].ravel(), g["mahal"].ravel(), rtol=RTOL, atol=ATOL)
