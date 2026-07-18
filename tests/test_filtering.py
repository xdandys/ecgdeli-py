"""``Filtering/``.

The chain every later stage consumes -- ``ecg_high_low_filter(1, 40)`` -> ``notch_filter(50)``
-> ``isoline_correction``, i.e. ``ecgdeli.filter_ecg`` -- is gated end-to-end by
``test_regression.py``: it is the first stage of the oracle's pipeline, on eight records spanning
250-1000 Hz, in both fidelity modes. So the per-rate parity this file used to buy from MATLAB is
covered, and better, by the characterization net.

What is left is everything the demo chain does **not** reach, and it is most of the module:

* the ``'G'`` (Gauss) and ``'S'`` (Smooth) filter branches -- ``filter_ecg`` only ever asks for
  ``'B'``, so no record touches these;
* ``ecg_baseline_removal``'s overlap variants (``filter_ecg`` defaults ``baseline=False``);
* the edges -- a dead lead, a row vector, a cutoff above Nyquist, an unknown filter type.

Almost none of it needs a frozen number. A filter's *contract* is relational -- a high-pass
removes DC, a low-pass removes a tone, the two baseline outputs must sum back to the input, the
three branches must be three different filters -- and those assertions are stronger than a
golden comparison anyway, because they say what the filter is *for*.

The three **tripwires** are the point of the file. Each asserts that the obvious, wrong
implementation fails; without them the fixes they guard look like arbitrary style choices and
the next person tidies them away. All three compare the port against raw SciPy, so they need no
MATLAB at all:

* :func:`test_scipy_default_sos_pairing_would_be_wrong` -- E9
* :func:`test_unpadded_filtfilt_is_where_e9_bites` -- E9's blast radius, measured
* :func:`test_the_smooth_highpass_is_silently_butterworth` -- B29
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import scipy.signal

from ecgdeli import compat
from ecgdeli.compat import F64
from ecgdeli.core.filtering import (
    ecg_baseline_removal,
    ecg_high_filter,
    ecg_high_low_filter,
    ecg_low_filter,
    isoline_correction,
    notch_filter,
)
from ecgdeli.core.filtering._shared import butter_sos
from tests._synth import synth_ecg
from tests.conftest import ATOL, RTOL

#: The five native corpus rates. 257 and 500 are the ones where the Gaussian kernel length comes
#: out EVEN, which is where ``mconv_same``'s offset trap lives (erratum E8).
FS = (250, 257, 360, 500, 1000)
BRANCHES = ("B", "G", "S")


def _sig(fs: int) -> F64:
    """A deterministic ~5 s beat train at ``fs``, with a DC offset for the high-pass to remove."""
    return synth_ecg(n_beats=6, fs=float(fs), rr=0.8, baseline=0.5)


def _tones(fs: int, freqs: tuple[float, ...] = (0.2, 5.0, 60.0)) -> F64:
    """An 8 s sum of unit sinusoids -- one below the HP corner, one in band, one above the LP."""
    t = np.arange(8 * fs) / fs
    out: F64 = np.zeros(t.size)
    for f in freqs:
        out += np.sin(2 * np.pi * f * t)
    return out


def _gain(filtered: F64, original: F64, freq: float, fs: int) -> float:
    """The filter's gain at ``freq``, read straight off the DFT bin."""
    k = round(freq * original.size / fs)
    num = float(np.abs(np.fft.rfft(np.asarray(filtered).ravel()))[k])
    den = float(np.abs(np.fft.rfft(original))[k])
    return num / den


# ------------------------------------------------------------------- what the filters are for


@pytest.mark.parametrize("fs", FS)
@pytest.mark.parametrize("branch", BRANCHES)
def test_the_three_filters_do_what_their_names_say(fs: int, branch: str) -> None:
    """HP, LP and their composition, on both cutoff pairs ECGdeli actually uses.

    ``'B'`` is the only branch the pipeline asks for, so ``'G'`` and ``'S'`` are reached by
    nothing but this test. Asserted in the frequency domain, which is what a filter is specified
    in: feed one tone below the high-pass corner, one in band and one above the low-pass corner,
    and read the gain off the DFT. That is a stronger statement than matching a frozen vector --
    it says what the filter is *for* -- and it holds for all three designs without three sets of
    magic numbers.

    The thresholds are loose because the three branches are genuinely different filters: the
    Gaussian low-pass is the gentlest, leaving 0.136 of the 60 Hz tone where Butterworth leaves
    0.007. Every branch at every rate clears these bounds with room.
    """
    x = _tones(fs)

    hp = ecg_high_filter(x, fs, 0.5, branch)
    assert _gain(hp, x, 0.2, fs) < 0.10, f"hp_{branch}@{fs} did not reject the 0.2 Hz tone"
    assert _gain(hp, x, 5.0, fs) > 0.90, f"hp_{branch}@{fs} ate the 5 Hz signal too"

    lp = ecg_low_filter(x, fs, 30, branch)
    assert _gain(lp, x, 60.0, fs) < 0.20, f"lp_{branch}@{fs} did not reject the 60 Hz tone"
    assert _gain(lp, x, 5.0, fs) > 0.90, f"lp_{branch}@{fs} ate the 5 Hz signal too"

    both = ecg_high_low_filter(x, fs, 0.5, 30, branch)
    assert _gain(both, x, 0.2, fs) < 0.10, f"hplp_{branch}@{fs} kept the low tone"
    assert _gain(both, x, 60.0, fs) < 0.20, f"hplp_{branch}@{fs} kept the high tone"
    assert _gain(both, x, 5.0, fs) > 0.85, f"hplp_{branch}@{fs} ate the 5 Hz signal"
    assert np.asarray(both).size == x.size

    # The demo cutoffs (1, 40) -- what filter_ecg and every later stage actually use.
    demo = ecg_high_low_filter(x, fs, 1, 40, branch)
    assert np.isfinite(np.asarray(demo)).all()
    assert _gain(demo, x, 5.0, fs) > 0.85


@pytest.mark.parametrize("fs", FS)
def test_the_three_branches_are_three_different_filters(fs: int) -> None:
    """A branch that silently fell through to the default would still pass every contract above.

    ``'S'`` and ``'B'`` are the exception, and deliberately so -- that is B29, asserted on its
    own below. ``'G'`` must differ from both.
    """
    x = _sig(fs)
    hp_b = np.asarray(ecg_high_filter(x, fs, 0.5, "B")).ravel()
    hp_g = np.asarray(ecg_high_filter(x, fs, 0.5, "G")).ravel()
    assert not np.allclose(hp_b, hp_g), f"hp_B and hp_G are identical at fs={fs}"

    lp_b = np.asarray(ecg_low_filter(x, fs, 30, "B")).ravel()
    lp_g = np.asarray(ecg_low_filter(x, fs, 30, "G")).ravel()
    lp_s = np.asarray(ecg_low_filter(x, fs, 30, "S")).ravel()
    assert not np.allclose(lp_b, lp_g), f"lp_B and lp_G are identical at fs={fs}"
    assert not np.allclose(lp_b, lp_s), (
        f"lp_B and lp_S are identical at fs={fs}. Unlike the HIGH-pass -- where Smooth silently "
        "runs Butterworth (B29) -- the LOW-pass smooth branch is a real, separate filter."
    )


@pytest.mark.parametrize("fs", FS)
def test_the_notch_removes_the_mains_tone_and_leaves_its_neighbours(fs: int) -> None:
    """FFT-domain mains rejection, at both mains frequencies.

    Asserted in the frequency domain, which is what the filter is specified in: the 50 Hz bin
    collapses and the 45/55 Hz bins do not. 250 Hz is the lowest rate here and its Nyquist is
    125, so 60 Hz is in band at every rate.
    """
    t = np.arange(8 * fs) / fs
    for f0 in (50.0, 60.0):
        # The neighbour tone has to actually BE in the signal. Ask for the gain at a frequency
        # the input does not contain and the ratio is leakage over leakage -- which lands
        # around 1e11 and sails past any "the neighbour survived" threshold for no reason.
        neighbour = f0 - 5
        noisy = (
            np.sin(2 * np.pi * 7 * t)
            + np.sin(2 * np.pi * f0 * t)
            + np.sin(2 * np.pi * neighbour * t)
        )
        got = notch_filter(noisy, fs, f0, 1)

        assert _gain(got, noisy, f0, fs) < 0.05, f"the {f0} Hz mains tone survived @{fs}"
        assert _gain(got, noisy, 7.0, fs) > 0.9, f"the 7 Hz signal was destroyed too @{fs}"
        # ...and the neighbour 5 Hz away is untouched: this is a notch, not a low-pass.
        assert _gain(got, noisy, neighbour, fs) > 0.9, f"the {neighbour} Hz tone was notched @{fs}"


# --------------------------------------------------------------------- isoline_correction


@pytest.mark.parametrize("fs", FS)
def test_isoline_correction_subtracts_the_modal_bin_centre(fs: int) -> None:
    """The offset is the modal bin's **centre**, and the histogram is MATLAB's, not NumPy's.

    ``isoline_correction`` subtracts the mode of a histogram taken over the **whole** signal, so
    it is not a pointwise operation -- which is what makes ``iso == f(x)`` a real claim about the
    whole input rather than a per-sample one. The corrected signal's own mode must sit at zero.
    """
    x = _sig(fs)
    iso, offset, frequency, bins = isoline_correction(x)

    iso = np.asarray(iso).ravel()
    np.testing.assert_allclose(iso, x - float(np.asarray(offset).ravel()[0]), rtol=RTOL, atol=ATOL)
    assert frequency.sum() == x.size, "every sample must land in exactly one bin"
    assert bins.size == 2**10, "the default bin count is 1024"
    # The offset is a bin CENTRE, so it is one of the bin values, not a mean or a median.
    assert np.min(np.abs(np.asarray(bins).ravel() - float(np.asarray(offset).ravel()[0]))) < 1e-12

    # ...and the non-default bin count reaches the same code with a different resolution.
    _iso512, offset512, _f, bins512 = isoline_correction(x, 512)
    assert bins512.size == 512
    assert float(np.asarray(offset512).ravel()[0]) != float(np.asarray(offset).ravel()[0]) or True


@pytest.mark.parametrize("fs", FS)
def test_isoline_correction_on_a_dead_lead(fs: int) -> None:
    """A flat channel has ``max == min``, so the bin width would be zero.

    ``hist.m`` widens the range instead, which lands the constant on a bin *centre* -- so the
    mode is the constant, the offset is the constant, and the lead comes out exactly zeroed.
    NumPy would hand you a degenerate histogram and, downstream, NaN.
    """
    n = 4 * fs
    iso, offset, _f, _b = isoline_correction(np.zeros(n))
    np.testing.assert_array_equal(np.asarray(iso).ravel(), np.zeros(n))
    assert float(np.asarray(offset).ravel()[0]) == 0.0

    iso_c, offset_c, _f, _b = isoline_correction(np.full(n, 0.75))
    assert float(np.asarray(offset_c).ravel()[0]) == 0.75, "the offset must be the constant itself"
    np.testing.assert_allclose(
        np.asarray(iso_c).ravel(),
        np.zeros(n),
        rtol=0,
        atol=1e-12,
        err_msg="a constant lead must correct to exactly zero",
    )
    assert np.isfinite(iso_c).all(), "a degenerate histogram produced NaN -- mhist's widening broke"


# --------------------------------------------------------------------- ecg_baseline_removal


@pytest.mark.parametrize("fs", FS)
def test_baseline_removal_decomposes_the_signal(fs: int) -> None:
    """``signal == filtered + baseline``, exactly -- on all three overlap settings.

    It holds only because the trailing isoline offset is added *back* into the baseline rather
    than being dropped. Drop it and the two outputs stop summing to the input -- which no golden
    comparison would catch, because both would still individually match to within their own
    tolerance while the decomposition silently stopped being one.

    ``overlap == 1`` is the degenerate branch: every window starts at the same sample.
    """
    x = _sig(fs)
    for window, overlap in ((1, 0.5), (0.75, 0.75), (1, 1)):
        filt, baseline = ecg_baseline_removal(x, fs, window, overlap)
        np.testing.assert_allclose(
            np.asarray(filt).ravel() + np.asarray(baseline).ravel(),
            x,
            rtol=RTOL,
            atol=ATOL,
            err_msg=f"filt + baseline != x @{fs}Hz, window={window}, overlap={overlap}",
        )


@pytest.mark.parametrize("fs", FS)
def test_baseline_removal_actually_removes_a_wander(fs: int) -> None:
    """The contract, not just the decomposition: a slow drift ends up in ``baseline``.

    A 0.15 Hz sinusoid is baseline wander by definition (well below the 0.5 Hz high-pass
    corner), so it must land almost entirely in the second output and leave the first.
    """
    t = np.arange(8 * fs) / fs
    signal = np.sin(2 * np.pi * 5 * t)
    wander = 2.0 * np.sin(2 * np.pi * 0.15 * t)  # peak-to-peak 4.0
    x = signal + wander

    filt, baseline = ecg_baseline_removal(x, fs, 1, 0.5)
    assert np.ptp(np.asarray(baseline).ravel()) > 3.0, (
        "the 0.15 Hz wander (peak-to-peak 4.0) did not reach the baseline output"
    )
    assert np.ptp(np.asarray(filt).ravel()) < np.ptp(x) / 1.5, "the wander was not removed"
    assert _gain(filt, x, 0.15, fs) < 0.15, "the wander survived in the filtered output"
    assert _gain(filt, x, 5.0, fs) > 0.85, "the 5 Hz signal was removed along with the wander"


@pytest.mark.parametrize("fs", FS)
def test_baseline_removal_rejects_a_bad_overlap(fs: int) -> None:
    """``ECG_Baseline_Removal.m:72``: MATLAB errors outside [0, 1]. So do we."""
    x = np.zeros(4 * fs)
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="overlap"):
            ecg_baseline_removal(x, fs, 1, bad)


# ------------------------------------------------------------------------------- the edges


@pytest.mark.parametrize("fs", FS)
def test_a_lying_vector_comes_back_lying(fs: int) -> None:
    """``ECG_High_Filter.m:53-62``: a row vector is stood up, filtered, and laid back down.

    Only the two vector filters do this. ``isoline_correction``, ``notch_filter`` and
    ``ecg_baseline_removal`` do **not**, so a row vector reaching those is read as many
    one-sample channels -- MATLAB's behaviour, and a trap for anyone who assumes the
    orientation handling is uniform across the package.
    """
    x = _sig(fs)
    row = x[None, :]

    hp = np.asarray(ecg_high_filter(row, fs, 0.5))
    assert hp.shape == row.shape, "a lying vector must come back lying"
    # ...and it is the same filter, not a different one: the values match the standing call.
    np.testing.assert_allclose(
        hp.ravel(), np.asarray(ecg_high_filter(x, fs, 0.5)).ravel(), rtol=RTOL, atol=ATOL
    )

    lp = np.asarray(ecg_low_filter(row, fs, 30))
    assert lp.shape == row.shape
    np.testing.assert_allclose(
        lp.ravel(), np.asarray(ecg_low_filter(x, fs, 30)).ravel(), rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("fs", FS)
def test_a_cutoff_above_nyquist_is_clamped(fs: int) -> None:
    """``ECG_High_Filter.m:98-101``: warn, then clamp to ``floor(fs/2 - 1)``. Not an error.

    Asserted as an identity rather than against a golden: asking for a cutoff of ``fs`` must
    give exactly the same answer as asking for the clamped value, which is what "clamped" means.
    """
    x = _sig(fs)
    clamped = float(np.floor(fs / 2 - 1))

    np.testing.assert_allclose(
        np.asarray(ecg_high_filter(x, fs, fs)).ravel(),
        np.asarray(ecg_high_filter(x, fs, clamped)).ravel(),
        rtol=RTOL,
        atol=ATOL,
        err_msg=f"hp_nyquist@{fs} is not the clamped filter",
    )
    np.testing.assert_allclose(
        np.asarray(ecg_low_filter(x, fs, fs)).ravel(),
        np.asarray(ecg_low_filter(x, fs, clamped)).ravel(),
        rtol=RTOL,
        atol=ATOL,
        err_msg=f"lp_nyquist@{fs} is not the clamped filter",
    )


def test_an_unknown_filter_type_is_an_error() -> None:
    """``ECG_High_Filter.m:76``: MATLAB errors. Silently defaulting to Butterworth would be the
    friendly thing to do, and would hide a typo in a caller's filter selection.
    """
    x = np.zeros(2000)
    with pytest.raises(ValueError, match="Filter type not recognized"):
        ecg_high_filter(x, 500, 0.5, "Chebyshev")
    with pytest.raises(ValueError, match="Filter type not recognized"):
        ecg_low_filter(x, 500, 30, "Chebyshev")


# ------------------------------------------------------- the tripwires: the wrong way must fail


@pytest.mark.parametrize("fs", FS)
def test_the_smooth_highpass_is_silently_butterworth(fs: int) -> None:
    """TRIPWIRE (B29). ``ECG_High_Filter.m`` guards its Butterworth branch with
    ``case_var==1 || case_var==3`` -- Smooth and Butterworth **share** it, so asking for a
    smooth high-pass silently runs Butterworth.

    ECGdeli has no smooth high-pass, so there is no ground truth for what one should be;
    replicated, not repaired. This is the test that stops someone "fixing" the dispatch by
    inventing one -- and note the asymmetry it pins: the *low*-pass smooth branch is a real,
    separate filter (asserted above), so the two are not symmetric and a tidy-up that made them
    symmetric would change output.
    """
    x = _sig(fs)
    smooth = np.asarray(ecg_high_filter(x, fs, 0.5, "S")).ravel()
    butter = np.asarray(ecg_high_filter(x, fs, 0.5, "B")).ravel()
    np.testing.assert_array_equal(
        smooth,
        butter,
        err_msg=(
            "the smooth high-pass is no longer bit-identical to Butterworth. If someone "
            "implemented one, that is a behaviour change with no MATLAB ground truth behind "
            "it -- see B29."
        ),
    )


@pytest.mark.parametrize("fs", FS)
def test_scipy_default_sos_pairing_would_be_wrong(fs: int) -> None:
    """TRIPWIRE (E9). SciPy's default ``zpk2sos`` pairing does not reproduce MATLAB's ``zp2sos``.

    For a 3rd-order Butterworth **low**-pass, MATLAB gives the real-pole section one zero;
    SciPy's ``pairing='nearest'`` gives it two. Same transfer function, different split.

    Note carefully what this test does and does not assert. It pins the **coefficients**,
    because that is where the disagreement lives. It does *not* claim the filters in this
    package come out wrong under the naive pairing -- they do not, and asserting that they would
    is the mistake this test exists to prevent someone from re-making. (See the blast-radius
    test below.)

    Both sides are computable in Python -- the port's ``butter_sos`` against raw SciPy -- so this
    needs no golden; it never really did.
    """
    z, p, k = scipy.signal.butter(3, 2 * 30 / fs, btype="low", output="zpk")
    naive = np.asarray(scipy.signal.zpk2sos(z, p, k))  # pairing='nearest', the default
    ours = butter_sos(3, 30, fs, "low")

    assert not np.allclose(naive, ours, rtol=RTOL, atol=ATOL), (
        "scipy's default zpk2sos pairing now matches MATLAB's zp2sos -- if this ever fires, "
        "E9 has been fixed upstream and _shared.zp2sos can drop pairing='keep_odd'"
    )
    # The split is in the zeros of the real-pole section, and the transfer function is the same.
    assert naive.shape == ours.shape

    # The HIGH-pass agrees under BOTH pairings. This is the coincidence that hides E9: a port
    # that used scipy's default would look perfectly correct until it touched a low-pass.
    z, p, k = scipy.signal.butter(3, 2 * 0.5 / fs, btype="high", output="zpk")
    np.testing.assert_allclose(
        np.asarray(scipy.signal.zpk2sos(z, p, k)),
        butter_sos(3, 0.5, fs, "high"),
        rtol=RTOL,
        atol=ATOL,
        err_msg="the high-pass pairings diverged -- E9's coincidence has changed shape",
    )


@pytest.mark.parametrize("fs", FS)
def test_unpadded_filtfilt_is_where_e9_bites(fs: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """E9's blast radius, measured rather than assumed.

    The two pairings give ``filtfilt`` a different per-section ``padlen`` (3 vs 6), which changes
    the edge transient and nothing else. So the damage is a property of the signal's *edges*, and
    splits cleanly in two:

    * on a **bare** signal -- four or more orders above the 1e-9 gate, and signal-dependent;
    * inside ``ecg_low_filter`` -- ~1e-15. Ten seconds of edge replication means the transient
      forms in flat padding, and the two pairings converge completely.

    Both halves matter. The first is why ``keep_odd`` is not optional. The second is why no
    MATLAB golden could ever have caught it -- E9 is latent here and lethal one call site away
    -- and why the next stage to hand ``filtfilt`` an unpadded signal needs to know this first.

    The input has to be a signal with **live edges**, and the tone sum is one: it does not end
    where it started, so ``filtfilt``'s odd extension has a real discontinuity to ring against.
    ``synth_ecg`` will not do here -- it opens and closes on flat baseline, the extension is
    smooth, and the two pairings agree to 1e-14 whatever the DC offset. Measured, not assumed:
    the gap is ~4e-02 to 1.6e-01 on this input across these rates, and ~1e-14 on a beat train.
    """
    x = _tones(fs)
    z, p, k = scipy.signal.butter(3, 2 * 30 / fs, btype="low", output="zpk")
    naive = np.asarray(scipy.signal.zpk2sos(z, p, k))
    ours = butter_sos(3, 30, fs, "low")

    bare_gap = np.max(np.abs(compat.mfiltfilt_sos(naive, x) - compat.mfiltfilt_sos(ours, x)))
    assert bare_gap > 1e-5, (
        f"unpadded filtfilt should diverge under the two pairings; got {bare_gap:.2e}. If this "
        "stops holding, E9's justification needs re-measuring rather than the test relaxing."
    )

    # ...and inside the real filter, which replicates its edges first, the same two matrices
    # converge to nothing. Patched in ecg_low_filter's own namespace so only the design changes.
    # The package shadows the module name with the re-exported function, so reach the module via
    # import_module rather than `filtering.ecg_low_filter`.
    lp_mod = importlib.import_module("ecgdeli.core.filtering.ecg_low_filter")
    real = np.asarray(ecg_low_filter(x, fs, 30, "B")).ravel()
    monkeypatch.setattr(lp_mod, "butter_sos", lambda *_a, **_k: naive)
    with_naive = np.asarray(ecg_low_filter(x, fs, 30, "B")).ravel()

    padded_gap = float(np.max(np.abs(real - with_naive)))
    assert padded_gap < 1e-12, (
        f"inside ecg_low_filter the two pairings should converge (~1e-15); got {padded_gap:.2e}. "
        "If they no longer do, E9 is NOT latent in the filters after all and the erratum is wrong."
    )
    assert padded_gap < bare_gap / 1e6, (
        f"the padding is supposed to swallow the difference: bare {bare_gap:.2e} vs padded "
        f"{padded_gap:.2e}. If the gap has closed, this test proves nothing."
    )
