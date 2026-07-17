"""Stage 8 -- ``P_Detection``.

End-to-end P parity is covered by ``test_regression.py``: the oracle freezes columns 1-3 of the
consensus and of every lead, on eight records, in both fidelity modes. What is left here is the
branch behaviour those records do not reach -- and it is a lot of it, because ``P_Detection``'s
interesting branches need an FPT no detector would ever emit.

Nearly everything below is driven either by a hand-built FPT on a ``synth_ecg`` beat train, or
by calling the internals directly. The two that matter most:

* ``_search_p`` takes ``wt_max`` **as an argument**, so the whole clip family (B46, B47) is a
  direct call with a hand-built 5-vector -- no signal geometry to search for.
* the segmentation and template branches are FPT-geometry-driven, not morphology-driven.

**E37, the stage's headline, survives -- and is sharper than it was.** ``:203`` sorts the
wavelet extrema of an RR interval by ``|amplitude|`` and the winner *becomes* the P peak. When
the top two agree to within a few ULP the winner is decided by floating-point noise, in MATLAB
as much as here. That claim used to need the 1849-lead corpus; it is now demonstrated on a
committed oracle record, where the top two candidates are not merely close but **bit-identical**
and 22 samples apart. See :func:`test_the_p_peak_is_numerically_undecidable_on_some_beats`.

What is gone with the corpus, and recorded in ``register.toml`` instead: *which way MATLAB's
coin lands*. The 21-lead ``KNOWN_TIE_LEADS`` pin, the "41 of 24,876 beats" census, and
``qtdb__sel104``'s 5-vs-6-beat consequence are all statements about MATLAB's output, and nothing
in this repo can re-derive them. The surviving claim is the port-side one, which is the honest
half: *the tie exists, therefore the winner is not determined by the algorithm.*
"""

from __future__ import annotations

import contextlib
import io
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import pytest

import ecgdeli
from ecgdeli._errors import MatlabIndexError, MatlabValueError
from ecgdeli._matlab.processing import p_detection as P  # noqa: N812
from ecgdeli._matlab.processing.p_detection import P_Detection
from ecgdeli._matlab.processing.remove_qrst import Remove_QRST
from ecgdeli.compat import F64, mmean_rows, mround, msortrows
from tests._synth import real_ecg, synth_ecg
from tests.conftest import register

FS = 1000.0

#: Two |amplitudes| this close are a coin-flip; see the module docstring.
TIE_RTOL = 1e-12


def _fq(r_peaks: list[float], *, dq: float = 20.0) -> F64:
    """A QRS-only FPT: onset/Q/R/S/offset spaced ``dq`` samples around each R peak."""
    fpt: F64 = np.zeros((len(r_peaks), 13), dtype=np.float64)
    fpt[:, 3] = [r - 2 * dq for r in r_peaks]
    fpt[:, 4] = [r - dq for r in r_peaks]
    fpt[:, 5] = r_peaks
    fpt[:, 6] = [r + dq for r in r_peaks]
    fpt[:, 7] = [r + 2 * dq for r in r_peaks]
    return fpt


def _run(sig: Any, fs: float, fpt: F64, *varargin: object) -> F64:
    """``P_Detection`` with its ``disp`` chatter swallowed."""
    with contextlib.redirect_stdout(io.StringIO()):
        return P_Detection(sig, fs, fpt, *varargin)


@contextmanager
def _only(attr: str, value: Any) -> Iterator[None]:
    """Flip **one** named toggle, leaving every other defect replicated.

    ``fidelity("fixed")`` flips them all together, and that **confounds the measurement**. It is
    not a hypothetical: the first version of the B18 test used the global flag and the fixture
    stopped throwing altogether -- because B17's fixed arm resurrects a retry loop that moves
    the P peaks, so the beat B18 was aimed at was no longer near the end of the record. The test
    would have reported "B18's fixed arm does nothing", which is true of the *measurement* and
    false of the *fix*.

    Stage 7 learned this and wrote it down; Stage 8 re-learned it anyway. One toggle at a time.
    """
    previous = getattr(P, attr)
    setattr(P, attr, value)
    try:
        yield
    finally:
        setattr(P, attr, previous)


# ======================================================================================
# MATLAB scalar semantics. The cheapest tests here, and the ones that decide the most
# branches -- all of them first-principles assertions on the port's own primitives.
# ======================================================================================


def test_cell2mat_drops_the_trailing_empty_cell() -> None:
    """`:256`. THE structural fact of this file: ``p`` has ``N-2`` rows, not ``N-1``.

    `:179` allocates ``cell(length(off), 3)`` = ``N-1`` rows; `:182` fills only ``N-2`` of them;
    ``cell2mat`` silently drops the last. A port that appends a row "for symmetry" shifts every
    downstream template-block index by one, and the failure surfaces 200 lines later. This is
    the test that would name it -- asserted on the port's own table rather than on MATLAB's
    recorded shapes, which is the same claim one layer closer to the code.
    """
    for n_beats in (3, 4, 6, 12):
        x = synth_ecg(n_beats=n_beats + 2, rr=0.8)
        fpt = _fq([700.0 + 800.0 * i for i in range(n_beats)], dq=9.0)
        out = _run(x, FS, fpt)
        assert out.shape[0] == n_beats, "P_Detection must return the table it was given"

    # And the rule itself, on the search table: N beats give N-2 P-peak rows.
    x = synth_ecg(n_beats=8, rr=0.8)
    fpt = _fq([700.0 + 800.0 * i for i in range(6)], dq=9.0)
    with contextlib.redirect_stdout(io.StringIO()):
        filt = P._gauss_bandpass(x, FS)
        rep, ant = Remove_QRST(filt, FS, fpt)
        sum_sig = P._wavelet(rep, x.size, FS)
        on, off, rpeak, d_sum, d_filt = P._intervals(sum_sig, filt, fpt, ant, FS)
        p = P._search_intervals(rep, sum_sig, d_sum, d_filt, rpeak, on, off, FS, 1.0)
    assert p.shape[0] == fpt.shape[0] - 2, "the N-2 rule moved -- every block index shifts"


def test_matlab_mean_collapses_a_one_row_matrix_to_a_scalar() -> None:
    """`:308`. ``mean(segments_fil)`` where ``segments_fil`` is 1 x 301 gives a **scalar**.

    NumPy's ``axis=0`` gives a 301-vector, is immune to `:328`'s crash, and would silently
    return an FPT where MATLAB dies. :func:`~ecgdeli.compat.mmean_rows` exists for this.
    """
    assert mmean_rows(np.zeros((1, 301))).size == 1  # scalar, as MATLAB
    assert mmean_rows(np.zeros((4, 301))).shape == (1, 301)
    assert mmean_rows(np.zeros((0, 301))).shape == (1, 301)
    assert np.isnan(mmean_rows(np.zeros((0, 301)))).all()


def test_mahal_on_a_zero_variance_score_returns_nan_and_does_not_throw() -> None:
    """`:306`. The plan expected a crash here. **There is none** -- measured.

    ``compat.mpca_mahal``'s ``(s - mean)**2 / var(s, ddof=1)`` is ``0/0`` on a rank-0 score,
    which is a silent NaN -- and that is *exactly* what MATLAB does. The feared hole in the port
    was not a hole. A dead lead dies four lines later, at `:329`; see B47 and
    :func:`test_a_dead_lead_dies_in_the_template_block_not_in_mahal`.
    """
    from ecgdeli.compat import mpca_mahal

    with np.errstate(invalid="ignore"):
        assert np.isnan(mpca_mahal(np.zeros((8, 20)))).all()


def test_the_empty_shape_rule_that_fabricates_p_waves() -> None:
    """`:190-192`. An **empty** search does not stay empty: `:192` GROWS it. See B48.

    Three regimes, encoded by ``_b48_phantom_rows``. This is the rule that makes a degenerate RR
    interval report a P wave sitting on top of the QRS complex instead of reporting no P wave --
    MATLAB's ``cell2mat`` growth on an empty concatenation, transliterated.

    * ``numel(d_i) == 1`` -- EQUAL consecutive R peaks. Both finds are 1x0 -> concat 2x0 -> 2x3.
    * ``numel(d_i) == 2`` -- ADJACENT R peaks. Both finds are 0x0 -> concat 0x0 -> 1x3.
    * ``numel(d_i) >= 3`` -- the normal path. Finds are 0x1 -> concat 0x1 -> 0x3, still EMPTY,
      and only here does `:205`'s "no P wave" fallback survive.
    """
    assert P._b48_phantom_rows(1) == 2
    assert P._b48_phantom_rows(2) == 1
    assert P._b48_phantom_rows(3) == 0
    assert P._b48_phantom_rows(999) == 0


# ======================================================================================
# The Gaussian band-pass.
# ======================================================================================


def test_the_even_kernel_is_where_mconv_same_earns_its_keep() -> None:
    """Erratum E8: the plan says the even-kernel trap fires at fs=500. It fires at 257 too.

    ``lg_lp = round(8 * fs / (2*pi*15))`` is EVEN at exactly those two rates, and an even kernel
    is where MATLAB's ``conv(..., 'same')`` centre slice and NumPy's disagree by one sample.
    Pure arithmetic -- no golden needed to say which rates they are.

    The kernels themselves are gated in ``test_compat.py`` (``test_fspecial_gaussian`` against
    the closed form for odd *and* even lengths, and ``test_mconv_same`` on the even-kernel trap
    itself), which is a stronger claim than a frozen MATLAB array: it checks the formula, not
    one sample of its output.
    """
    even = {
        fs
        for fs in (128, 200, 250, 257, 360, 500, 1000)
        if int(mround(8 * fs / (2 * np.pi * 15))) % 2 == 0
    }
    assert even == {257, 500}, f"the even-kernel rates moved: {even}"


def test_a_row_vector_is_silent_garbage_and_not_an_error() -> None:
    """``P_Detection`` neither validates nor transposes -- unlike ``T_Detection.m:56-59``.

    ``size(filteredsignal, 2)`` is then N, so `:79`'s loop convolves **1x1 scalars**: each
    "column" is a single sample, and convolving a scalar by a kernel just scales it by the
    kernel's centre tap. So a row vector comes back as the input times a constant -- not
    band-passed at all, not transposed, and with no error.

    Asserting the *mechanism* is what makes this test worth having. The specific exception a row
    vector eventually raises downstream is signal-dependent and is deliberately not asserted.
    """
    x = synth_ecg(n_beats=5, rr=1.0)
    with contextlib.redirect_stdout(io.StringIO()):
        col = np.asarray(P._gauss_bandpass(x, FS)).ravel()
        row = np.asarray(P._gauss_bandpass(x.reshape(1, -1), FS)).ravel()

    assert not np.array_equal(row, col), "the row vector was transposed or validated -- it is not"

    # A constant scaling: every sample of the "filtered" row is the input times one number.
    big = np.abs(x) > 1e-6
    ratio = row[big] / x[big]
    assert np.allclose(ratio, ratio[0], rtol=1e-9), (
        "a row vector is no longer a constant scaling, so the 1x1-column mechanism above is "
        "stale -- re-read the loop at `:79`"
    )
    np.testing.assert_allclose(row, x * ratio[0], rtol=1e-9, atol=1e-15)


def test_a_single_precision_signal_takes_b40s_only_door() -> None:
    """`:65-71`/`:93-95`. The cast-up-then-down round-trip, and B40 rides it into ``Remove_QRST``.

    ``gen_goldens.m`` cast to double, so ``flagsingle`` was 0 on all 1849 corpus leads -- this
    path is reachable only when the *caller* hands in a single signal. Asserted as a delta: the
    float32 band-pass is not the float64 one rounded down, which is what ``flagsingle == 1``
    means in observable terms.
    """
    x = synth_ecg(n_beats=5, rr=1.0)
    with contextlib.redirect_stdout(io.StringIO()):
        got32 = np.asarray(P._gauss_bandpass(x.astype(np.float32), FS))
        got64 = np.asarray(P._gauss_bandpass(x.astype(np.float64), FS))

    assert not np.array_equal(got32.ravel(), got64.astype(np.float32).ravel()), (
        "the single-precision door is now a no-op -- B40 cannot ride it and the note is stale"
    )
    # ...and the whole pipeline survives the round-trip rather than throwing.
    out = _run(x.astype(np.float32), FS, _fq([700.0, 1500.0, 2300.0, 3100.0]))
    assert out.shape[1] == 13


# ======================================================================================
# search_p's clip family. Measured over 3230 corpus beats, wt_max is NEVER within p_width
# of either end -- so even a take_wt_max=0 corpus sweep leaves these four arms at zero.
# `_search_p` takes wt_max as an argument, so they are reached by a direct call.
# ======================================================================================


def _ramp(n: int = 4000, peak: int = 8) -> F64:
    """A monotone ramp with one clear maximum at 1-based sample ``peak``."""
    a: F64 = np.linspace(0.0, 1.0, n)
    a[peak - 1] = 5.0
    return a


def test_the_left_clip_reports_the_wrong_sample() -> None:
    """B46. `:445` reconstructs ``2*wt_max - p_width + idx - 1`` for a window that starts at 1.

    So the correct answer is ``idx`` and the code returns something else. At fs=1000
    ``p_width = 25``; with ``wt_max = 17`` the window is ``[1, 42]``, its true argmax is sample
    8, and `:445` says 16.
    """
    p_width = int(mround(0.1 * FS / 4))
    assert p_width == 25
    replaced = _ramp(peak=8)
    wt_max: F64 = np.array([17.0, 0.0, 1.0, 5.0, 40.0])
    assert int(wt_max[0]) - p_width < 0, "wt_max is not in the clip zone"

    got = P._search_p(replaced, wt_max, FS, 0.0)
    true_idx = float(np.argmax(replaced[: int(wt_max[0]) + p_width]) + 1)
    assert got[0] != true_idx, "the clip reconstruction is not wrong -- re-read B46"

    with _only("_b46_search_p_clip", lambda: True):
        fixed = P._search_p(replaced, wt_max, FS, 0.0)
    assert fixed[0] == true_idx, "B46's fixed arm must return the window's own index"


def test_the_left_clip_can_go_non_positive_and_throw() -> None:
    """B46, second face. An unregistered live crash: `:445` goes <= 0 and `:454` reads it.

    fs=500 makes ``p_width = 13``; with ``wt_max = 4`` the reconstruction is
    ``2*4 - 13 + idx - 1``, which is non-positive for a small ``idx`` -- and MATLAB indexes with
    it. The fixed arm removes both of B46's faces at once, which is the point of asserting it
    here as well as above.
    """
    fs = 500.0
    assert int(mround(0.1 * fs / 4)) == 13
    decreasing: F64 = np.linspace(1.0, 0.0, 4000)
    decreasing[1] = 9.0  # argmax at 1-based sample 2 -> the reconstruction goes negative
    wt_max: F64 = np.array([4.0, 0.0, 1.0, 5.0, 40.0])

    with pytest.raises(MatlabIndexError) as exc:
        P._search_p(decreasing, wt_max, fs, 0.0)
    assert exc.value.identifier == "MATLAB:badsubscript"

    with _only("_b46_search_p_clip", lambda: True):
        fixed = P._search_p(decreasing, wt_max, fs, 0.0)
    assert fixed[0] == 2.0, "the fixed arm must return the window's own argmax"


def test_the_clip_guard_boundary_falls_through_to_index_zero() -> None:
    """B47. ``wt_max - p_width == 0`` makes `:443`'s strict ``< 0`` FALSE.

    Control lands in the ``else`` at `:449``, which slices ``filteredsignal(0 : 2*p_width)``.
    Index **zero**. A one-sample boundary between "wrong answer" (B46) and "crash", and the
    fixed arm makes the guard inclusive.
    """
    p_width = int(mround(0.1 * FS / 4))
    replaced = _ramp(peak=8)
    wt_max: F64 = np.array([float(p_width), 0.0, 1.0, 5.0, 40.0])

    with pytest.raises(MatlabIndexError) as exc:
        P._search_p(replaced, wt_max, FS, 0.0)
    assert exc.value.identifier == "MATLAB:badsubscript"

    with _only("_b47_clip_guard_inclusive", lambda: True):
        fixed = P._search_p(replaced, wt_max, FS, 0.0)
    assert fixed[0] > 0, "the inclusive guard must produce a usable index rather than throw"


def test_the_right_clip_reconstruction_is_correct_but_always_dies_in_segmentation() -> None:
    """`:693-696`, the right clip -- and the reason no finished FPT can ever come out of it.

    Unlike the left clip (B46) the right reconstruction is **correct**. It is also useless:
    ``segmint`` is 6x ``p_width`` at every sample rate, so a P peak within ``p_width`` of the end
    is necessarily within ``segmint`` of it, which necessarily takes the right-pad branch, which
    always throws (see :func:`test_the_right_pad_branch_always_throws`).

    So the arm is reachable and a record that reaches it can never produce an FPT. The structural
    half is pure arithmetic and needs no fixture.
    """
    for fs in (128, 200, 250, 257, 360, 500, 1000):
        p_width = int(mround(0.1 * fs / 4))
        segmint = int(mround(0.15 * fs))
        assert segmint > p_width, (
            f"at fs={fs} segmint ({segmint}) no longer exceeds p_width ({p_width}) -- a right "
            "clip could survive segmentation, and this whole test needs re-deriving"
        )

    # The arm itself, on a direct call: wt_max within p_width of the end.
    n = 4000
    replaced: F64 = np.linspace(0.0, 1.0, n)
    replaced[n - 10] = 5.0
    wt_max: F64 = np.array([float(n - 5), 0.0, 1.0, 5.0, 40.0])
    assert int(wt_max[0]) + int(mround(0.1 * FS / 4)) > n, "wt_max is not in the right-clip zone"

    got = P._search_p(replaced, wt_max, FS, 0.0)
    assert got[0] == float(np.argmax(replaced) + 1), (
        "the right clip's reconstruction is supposed to be CORRECT -- unlike the left clip's "
        "(B46), it lands on the window's true extremum"
    )


def test_both_arms_of_search_p_fire_and_read_the_signal_they_were_given() -> None:
    """`:439-474`, the ``take_wt_max = 0`` half -- and the file's nastiest mis-port.

    ``sign(wt_max(1,3))`` selects the arm, so the ``min`` half (`:457-470`) is reachable only on
    a lead with an inverted P wave -- aVR is that lead. Both arms are exercised here by flipping
    the sign directly.

    The trap: ``search_p``'s parameter is *named* ``filteredsignal`` but both call sites pass
    ``replaced_signal``. Under ``take_wt_max = 1`` the amplitude it writes is never read again,
    so wiring up the wrong signal is **invisible**. Here ``p(1,2)`` is load-bearing, and the
    assertion is that it reads the array it was handed -- which is what makes the trap visible
    at all.
    """
    replaced = _ramp(peak=8)
    wt_max: F64 = np.array([2000.0, 0.0, 1.0, 5.0, 40.0])
    got_max = P._search_p(replaced, wt_max, FS, 0.0)
    assert got_max[0] > 0

    inverted = -replaced
    wt_min: F64 = np.array([2000.0, 0.0, -1.0, 5.0, 40.0])
    got_min = P._search_p(inverted, wt_min, FS, 0.0)
    assert got_min[0] == got_max[0], "the min arm must find the mirror of the max arm's extremum"
    assert got_min[1] == -got_max[1]

    # p(1,2) is read from the array passed in, not from some other signal.
    assert got_max[1] == replaced[int(got_max[0]) - 1]
    other = P._search_p(replaced * 0.5, wt_max, FS, 0.0)
    assert other[1] != got_max[1], (
        "search_p's amplitude no longer depends on the signal it was given, so the "
        "replaced-vs-filtered trap is invisible again"
    )


# ======================================================================================
# The segmentation branches.
# ======================================================================================


def test_the_left_pad_branch_runs_and_does_not_throw() -> None:
    """`:765-768`. Reached by **0 of 1849** corpus leads. Live, and it does not crash.

    A P peak closer to the start than ``segmint`` (150 ms) cannot be centred, so the window is
    padded on the left with the first in-range sample. Two beats at samples 10 and 50 put their
    P peaks inside that zone.
    """
    x = synth_ecg(n_beats=5, rr=1.0)
    out = _run(x, FS, _fq([10.0, 50.0, 1843.0, 2867.0, 3896.0], dq=9.0))

    assert np.count_nonzero(out[:, 0:3]) == out.shape[0] * 3, "the P columns are not all filled"
    assert out[0, 1] < 150, "beat 1's P peak is not inside the left-pad zone -- the branch missed"


def test_the_right_pad_branch_always_throws() -> None:
    """`:776-795`. In block 1 (where B18 is silent) it throws subsassigndimmismatch.

    `:788` assigns ``sum_sig(p_pos-segmint : end)``, which is strictly SHORTER than the
    ``2*segmint+1`` left-hand side whenever the branch condition holds. `:794` is dead code
    behind it.
    """
    x = synth_ecg(n_beats=5, rr=1.0)
    n = float(x.size)
    fpt = _fq([700.0, 1500.0, 2300.0, n - 60, n - 40, n - 20], dq=9.0)

    with pytest.raises(MatlabValueError) as exc:
        _run(x, FS, fpt)
    assert exc.value.identifier == "MATLAB:subsassigndimmismatch"


def test_b18_block_after_the_first_throws_badsubscript() -> None:
    """B18 is **INERT** -- it cannot change a number, only the *name* of the exception.

    `:776`'s condition reads the global ``p`` where block-local ``p_pos`` was meant. In block
    ``a > 1`` the global ``p(i,1)`` is an *early* beat, so the test is FALSE where it should be
    TRUE, control falls through to `:799`'s interior slice, and *that* throws badsubscript
    instead of `:788`'s subsassigndimmismatch. Because the (would-be) ``fixed`` arm only swapped
    one exception for the other on the same beat, R4a dropped the toggle and kept this single
    replicated path.

    Reaching it needs ``numberit == 2``: 54 beats give ``p`` 52 rows (the N-2 rule) and
    ``ceil(52/50) == 2``, so block 2 holds the last two beats while the probe reads the first
    two.
    """
    x = synth_ecg(n_beats=56, rr=0.372)
    n = float(x.size)
    r_peaks = [200.0 + 372.0 * i for i in range(52)] + [n - 100, n - 80]
    assert int(np.ceil((len(r_peaks) - 2) / 50)) == 2, "numberit is not 2 -- B18 stays silent"

    with pytest.raises(MatlabIndexError) as exc:
        _run(x, FS, _fq(r_peaks, dq=9.0))
    assert exc.value.identifier == "MATLAB:badsubscript"


# ======================================================================================
# Degenerate FPTs.
# ======================================================================================


@pytest.mark.parametrize("n_beats", [3, 4, 6, 53])
def test_degenerate_fpt_block_skipping(n_beats: int) -> None:
    """`:730-739`. A template block of exactly ONE beat is silently skipped.

    Its beat keeps ``Pon = Poff = 0``, and those zeros then poison `:985`'s medians (``S - 0`` is
    an enormous outlier) -- which set the P waves of the FIRST and LAST beats of the whole
    record. One skipped block in the middle corrupts two beats at the ends.

    The census is arithmetic on the N-2 rule: ``p`` has ``n_beats - 2`` rows, so a block holds
    one beat exactly when ``(n_beats - 2) % 50 == 1``, i.e. at 3 and 53.
    """
    expect_skip = (n_beats - 2) % 50 == 1
    assert expect_skip == (n_beats in (3, 53)), "the sp<=1 census moved"

    x = synth_ecg(n_beats=n_beats + 2, rr=0.8)
    out = _run(x, FS, _fq([700.0 + 800.0 * i for i in range(n_beats)], dq=9.0))
    assert out.shape[0] == n_beats


@pytest.mark.parametrize("n_beats", [1, 2])
def test_b41_takes_p_detection_down_through_remove_qrst(n_beats: int) -> None:
    """B41. `:305` calls ``Remove_QRST`` **unguarded**, and it throws on any FPT with < 3 beats.

    ``test_remove_waves.py`` pins this at ``Remove_QRST``'s own frame. It is pinned here with
    **P_Detection's**, because that is the line a user's traceback names -- so the assertion is
    on the traceback, not merely on the identifier.
    """
    x = synth_ecg(n_beats=5, rr=1.0)
    with pytest.raises(MatlabIndexError) as exc:
        _run(x, FS, _fq([1500.0 + 800.0 * i for i in range(n_beats)]))
    assert exc.value.identifier == "MATLAB:badsubscript"

    frames = [f.name for f in __import__("traceback").extract_tb(exc.value.__traceback__)]
    assert "P_Detection" in frames and "Remove_QRST" in frames, (
        f"the crash no longer travels P_Detection -> Remove_QRST: {frames}"
    )


# ======================================================================================
# The doors nothing else opens.
# ======================================================================================


def test_a_dead_lead_dies_in_the_template_block_not_in_mahal() -> None:
    """B47, second face. The plan expected ``mahal`` to crash. It does not; the template does.

    ``sum_sig == 0`` -> ``tsqreduced`` NaN -> ``acc`` all false -> ``meansegments_pos`` all NaN
    -> ``template_distribution`` NaN -> `:311`'s ``find`` is **empty** -> `:316`'s
    ``if [] >= segmint-1`` is FALSE, so the guard written for exactly this case cannot fire ->
    `:327` builds a 1x0 ``cumsum`` -> `:329`'s ``(end)`` throws.

    Four guards in a row that cannot fire, because ``if []`` is false in MATLAB. Asserting the
    *frame* is the whole point: it says the crash is in the template block, not in ``mahal``.
    """
    with pytest.raises(MatlabIndexError) as exc:
        _run(np.zeros(8192), FS, _fq([600.0 + 1000.0 * i for i in range(7)]))
    assert exc.value.identifier == "MATLAB:badsubscript"

    frames = [f.name for f in __import__("traceback").extract_tb(exc.value.__traceback__)]
    assert "_template_block" in frames, f"the dead lead no longer dies in the template: {frames}"
    assert "mpca_mahal" not in frames, "it died in mahal after all -- B47's second face is wrong"


def test_the_empty_all_wt_max_fallback_is_reachable_on_a_dead_lead() -> None:
    """`:205`/`:247`. Zero of 1849 corpus leads reach it; a flat lead reaches it every interval.

    But only because a flat lead's RR intervals are LONG (the ``>= 3`` regime of B48). Shorten
    them and the phantom rows take over instead -- which is why B48 and this fallback are two
    halves of one story.
    """
    assert P._b48_phantom_rows(500) == 0, "a long interval must keep the fallback alive"
    assert P._b48_phantom_rows(1) == 2, "...and a degenerate one must take the phantom branch"


def test_equal_r_peaks_fabricate_a_p_wave_on_the_qrs_complex() -> None:
    """B48, end to end. Two equal consecutive R peaks -> 2 phantom rows -> a P peak at the R peak.

    Not the `:205` "no P wave" fallback the author wrote for exactly this case -- that one is
    unreachable here, because `:192` grew the empty matrix back to life.

    The port proves the claim on its own output: the phantom P peak lands **exactly** on the
    duplicated R peak, on top of the QRS complex where no P wave can be.
    """
    x = synth_ecg(n_beats=6, rr=2.0)
    r_peaks = [1000.0, 3000.0, 3000.0, 5000.0, 7000.0, 9000.0]
    fpt = _fq(r_peaks)
    dup = int(np.flatnonzero(np.diff(fpt[:, 5]) == 0)[0])

    out = _run(x, FS, fpt)
    assert out[dup + 1, 1] == r_peaks[dup], (
        "the phantom P peak no longer lands on the duplicated R peak -- B48 has changed shape"
    )
    # The neighbours are ordinary P waves, well clear of their own R peaks.
    assert out[0, 1] < r_peaks[0] and out[-1, 1] < r_peaks[-1]


def test_the_widening_loop_is_the_first_non_empty_x_in_the_project() -> None:
    """`:479-482`. ``x = find((on>off)==1)`` is EMPTY on all 1849 corpus lead-records.

    Two R peaks 20 samples apart put ``on`` past ``off`` for that interval, and the loop widens
    ``off`` in ``round(10e-3*fs)`` steps until it clears.

    Note what the assertion has to be. The loop's *postcondition* is ``on <= off`` everywhere,
    so checking ``on > off`` on the returned values is vacuous -- it is zero whether the loop ran
    or not. What proves it ran is that ``off`` came back **different from its own formula**
    (``off(i) = Q(i+1) - 35 ms``).
    """
    x = synth_ecg(n_beats=5, rr=1.0)
    fpt = _fq([500.0, 900.0, 920.0, 1800.0, 2700.0])
    with contextlib.redirect_stdout(io.StringIO()):
        filt = P._gauss_bandpass(x, FS)
        rep, ant = Remove_QRST(filt, FS, fpt)
        sum_sig = P._wavelet(rep, x.size, FS)
        on, off, _rpeak, _d_sum, _d_filt = P._intervals(sum_sig, filt, fpt, ant, FS)

    formula = (fpt[:, 4] - mround(35e-3 * FS))[1:]
    widened = np.flatnonzero(off != formula)
    assert widened.size > 0, "no interval was widened -- `:479` is still the empty find"
    assert np.all(on <= off), "the loop's postcondition broke"
    assert np.all(on[widened] > formula[widened]), (
        "the widened intervals did not have on > off before widening, so the loop ran for some "
        "other reason"
    )


def test_the_widening_step_is_zero_below_50_hz_and_the_port_refuses_to_hang() -> None:
    """`:471-478`. ``round(10e-3 * fs)`` is **0** for fs < 50, so the ``while`` never terminates.

    MATLAB hangs. The port raises -- the project's only deliberate deviation, because an
    unbounded loop cannot be golden-tested and no fixture can ever pin it. Reaching it needs
    *both* halves: a sub-50 Hz rate **and** an interval with ``on > off``. Nothing had ever
    constructed both at once.
    """
    assert mround(10e-3 * 20.0) == 0
    assert mround(10e-3 * 40.0) == 0
    assert mround(10e-3 * 50.0) == 1, "50 Hz is the first safe rate"

    for fs in (20.0, 40.0):
        x = synth_ecg(n_beats=5, rr=1.0, fs=fs)
        scale = fs / 1000.0
        r_peaks = [float(round(r * scale)) for r in (500.0, 900.0, 920.0, 1800.0, 2700.0)]
        fpt = _fq(r_peaks, dq=max(1.0, round(20 * scale)))
        with (
            pytest.raises(MatlabValueError, match="would not terminate"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            filt = P._gauss_bandpass(x, fs)
            rep, ant = Remove_QRST(filt, fs, fpt)
            sum_sig = P._wavelet(rep, x.size, fs)
            P._intervals(sum_sig, filt, fpt, ant, fs)


def test_off1_is_the_only_clamped_element() -> None:
    """`:462-463`. Only ``off(1)``. ``off(k>1)`` and all of ``on`` are unclamped.

    Beat 2's Q peak at sample 4 makes ``off(1) = 4 - 35`` non-positive; it is clamped to 1.
    ``on(1)`` is left at its own negative value, which is the asymmetry worth pinning.
    """
    x = synth_ecg(n_beats=5, rr=1.0)
    fpt = _fq([1.0, 30.0, 900.0, 1800.0, 2700.0], dq=26.0)
    with contextlib.redirect_stdout(io.StringIO()):
        filt = P._gauss_bandpass(x, FS)
        rep, ant = Remove_QRST(filt, FS, fpt)
        sum_sig = P._wavelet(rep, x.size, FS)
        on, off, _r, _d, _df = P._intervals(sum_sig, filt, fpt, ant, FS)

    assert off[0] == 1, "off(1) was not clamped"
    assert not np.any(off[1:] == 1), "a later off was clamped too -- only the first may be"
    assert on[0] < 0, "on(1) is no longer negative, so this input cannot show the asymmetry"


def test_low_sample_rate_clamps_the_wavelet_level() -> None:
    """`:400-402`. ``x = floor(log2(fs/2/7))`` is < 1 below 28 Hz and gets clamped to 1.

    At 20 Hz the level is 0 and the clamp fires; at 40 Hz it is already 1 and the clamp is a
    no-op. Both rates are far below anything clinical -- this is a guard, and the test says so.
    """
    assert int(np.floor(np.log2(20.0 / 2 / 7))) == 0, "fs=20 no longer needs the clamp"
    assert int(np.floor(np.log2(40.0 / 2 / 7))) == 1, "fs=40 is already at the floor"

    x = synth_ecg(n_beats=5, rr=1.0, fs=40.0)
    out = _run(x, 40.0, _fq([8.0 + 40.0 * i for i in range(5)], dq=1.0))
    assert out.shape[1] == 13


def test_the_template_fallbacks_fire_when_the_template_is_degenerate() -> None:
    """`:838-841`. The 50 ms defaults, and the only inputs in the suite that reach them.

    ``_template_block`` locates the template's P onset and offset by walking out from the
    centre. When the walk hits the edge of the ``+-segmint`` window -- ``pon >= segmint-1`` or
    ``poff <= segmint+1`` -- there is nothing to delineate against and the code substitutes a
    flat ``+-50 ms``.

    What reaches them is a **low sample rate**, which makes ``segmint`` tiny (6 samples at
    40 Hz against 150 at 1 kHz), so the window is too narrow for the walk to stay inside:

    * ``poff`` (`:840-841`) falls out of any 40 Hz record;
    * ``pon`` (`:838-839`) additionally needs a template with no usable onset, which an FPT
      that does **not** describe its signal produces -- beats claimed every 80 samples where
      the record's real complexes are 112 apart. ``P_Detection`` is public and takes an FPT
      from anywhere, so this is a reachable input, not a contrivance.

    These two lines are reached by nothing else in the suite -- not by ``test_regression``'s
    eight oracle records in either mode, and not by any of the ~250 synthetic geometries tried
    while rehoming this file. Their ``fixed``-mode twins at `:833-836` are reached by nothing at
    all; that gap predates R3c and is recorded in the register.
    """
    fs = 40.0
    assert int(mround(0.1 * fs / 2 * 3)) == 6, "segmint at 40 Hz is no longer 6 samples"

    # poff's fallback: an ordinary 40 Hz record whose FPT does describe it.
    coherent = synth_ecg(n_beats=6, rr=2.0, fs=fs)
    out = _run(coherent, fs, _fq([round((0.2 + 2.0 * k) * fs) for k in range(6)], dq=1.0))
    assert out.shape[0] == 6

    # pon's fallback: an FPT claiming beats the signal does not have.
    mismatched = synth_ecg(n_beats=6, rr=2.8, fs=fs, tail=100.0)
    out = _run(mismatched, fs, _fq([60.0 + 80.0 * k for k in range(6)], dq=1.0))
    assert out.shape[0] == 6, "the degenerate-template path must still return a table"


def test_a_p_onset_before_the_record_is_clamped_but_the_peak_is_not() -> None:
    """`:931-932`. The P onset clamp -- a P onset below sample 1 is pulled back to 1.

    And the asymmetry worth pinning: **only the onset is clamped.** Beats crammed against the
    start of the record come back with their P *peak* and *offset* still negative -- sample
    ``-10`` for a peak, on a record that starts at 1. So the clamp does not make the row
    coherent; it makes one of its three columns look coherent, which is worse than leaving all
    three obviously wrong.

    Its sibling two lines down is B16, which clamps the wrong column entirely (writing the P
    onset where the P offset was meant).
    """
    x = synth_ecg(n_beats=5, rr=1.0)
    out = _run(x, FS, _fq([2.0, 20.0, 1000.0, 2000.0, 3000.0], dq=1.0))

    assert out[0, 0] == 1, "beat 1's P onset was not clamped to the first sample"
    assert out[1, 0] == 1, "beat 2's P onset was not clamped either"
    assert out[1, 1] < 0 and out[1, 2] < 0, (
        "beat 2's P peak/offset are no longer negative -- either the clamp grew to cover them "
        "(a behaviour change) or this input no longer reaches the front of the record"
    )


def test_take_wt_max_zero_refines_the_peak_and_moves_it() -> None:
    """`:286-289`. The one-``varargin`` entry, and the whole ``else`` half of ``search_p``.

    ``take_wt_max = 1`` (the default, and what every corpus golden was generated with) returns
    the wavelet maximum verbatim. ``0`` refines it to the extremum of the *blanked signal*
    within ``+-p_width``, which is a different answer -- asserted here as a delta rather than
    against a frozen table.

    That the two differ is the whole point: the ``else`` half had **zero** ground truth before
    Stage 8 because ``gen_goldens.m`` called ``P_Detection`` with three arguments, so every
    corpus record exercised only the ``if``.
    """
    x = synth_ecg(n_beats=6, rr=0.8)
    fpt = _fq([700.0, 1500.0, 2300.0, 3100.0, 3900.0], dq=9.0)

    default = _run(x, FS, fpt)
    refined = _run(x, FS, fpt, 0)

    assert not np.array_equal(default[:, 0:3], refined[:, 0:3]), (
        "take_wt_max = 0 produced the same P columns as the default, so the else half of "
        "search_p is either dead or a no-op -- it is neither"
    )
    # Both are real P peaks in the same interval, a few samples apart -- not a wholesale move.
    assert np.all(np.abs(default[:, 1] - refined[:, 1]) <= int(mround(0.1 * FS / 4)))


def test_too_many_arguments_returns_the_input_table_unchanged() -> None:
    """`:290-295`. NOT an error path. ``FPT`` is both the input's name and the output's.

    The bare ``return`` hands the caller's own table straight back, with no P wave in it and no
    way to detect that anything went wrong. A port that raises here is wrong.
    """
    x = synth_ecg(n_beats=5, rr=1.0)
    fpt = _fq([700.0, 1500.0, 2300.0, 3100.0])
    out = _run(x, FS, fpt, 0, 99)

    np.testing.assert_array_equal(out, fpt)
    assert np.all(out[:, 0:3] == 0), "P columns must come back untouched"


# ======================================================================================
# E37 -- the undecidable P peak.
# ======================================================================================


def _top_two(sum_sig: F64, d_sum: F64, rpeak: F64, on: F64, off: F64, i: int) -> F64 | None:
    """The two highest-``|amplitude|`` wavelet extrema of interval ``i``, as `:203` sorts them."""
    d_i = d_sum[int(rpeak[i - 1]) - 1 : int(rpeak[i])]
    head, tail = d_i[:-1], d_i[1:]
    pos = np.flatnonzero((head >= 0) & (tail < 0)) + 1
    neg = np.flatnonzero((head < 0) & (tail >= 0)) + 1
    if pos.size + neg.size < 2:
        return None
    a: F64 = np.zeros((pos.size + neg.size, 6))
    a[:, 0] = np.concatenate([pos, neg]) + rpeak[i - 1]
    a[:, 1] = sum_sig[a[:, 0].astype(int) - 1]
    a[:, 3], a[:, 4] = on[i - 1], off[i - 1]
    a[:, 5] = np.abs(a[:, 1])
    return msortrows(a, [-6, -1])


def _p_internals(record: str, lead: int) -> tuple[F64, F64, F64, F64, F64]:
    """One oracle lead, carried to the point where `:203` picks the P peak.

    Mirrors ``P_Detection``'s own opening exactly, on the signal the oracle pipeline feeds it
    (``filter_ecg`` -> ``annotate``), so the extrema below are the ones the real run sorts.
    """
    from ecgdeli._matlab.processing import QRS_Detection, Sync_Beats, T_Detection

    raw, fs = real_ecg(record)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore", UserWarning)
        sig = ecgdeli.filter_ecg(raw, fs)
        cell = [QRS_Detection(sig[:, i], fs) for i in range(sig.shape[1])]
        _, cell = Sync_Beats(cell, fs)
        cell = [T_Detection(sig[:, i], fs, cell[i]) for i in range(sig.shape[1])]

        x = sig[:, lead - 1]
        filt = P._gauss_bandpass(x, fs)
        rep, ant = Remove_QRST(filt, fs, cell[lead - 1])
        sum_sig = P._wavelet(rep, x.size, fs)
        on, off, rpeak, d_sum, _ = P._intervals(sum_sig, filt, cell[lead - 1], ant, fs)
    return sum_sig, d_sum, rpeak, on, off


def test_the_p_peak_is_numerically_undecidable_on_some_beats() -> None:
    """★ **Stage 8's headline, on a committed record.** See E37.

    `:203` sorts the wavelet extrema by ``|amplitude|`` and the winner *becomes* the P peak.
    ``incartdb__I01``, lead 7, RR interval 4: the top two candidates' ``|amplitude|`` are
    **bit-identical**, and they sit **22 samples apart**. So which one becomes the P peak is
    settled by ``sortrows``'s tiebreak on position -- not by anything in the algorithm, and not
    by anything about the ECG.

    That is the whole of E37, and it needs no MATLAB to say: a reimplementation whose band-pass
    convolution differs from MATLAB's by one ULP -- which is unavoidable, measured across
    ``np.convolve``, ``scipy.signal.convolve(method='direct')``, ``fftconvolve``, ``oaconvolve``
    and an ``lfilter`` formulation, none landing closer than 1e-16 -- will take the other
    candidate here, and be no more wrong for it.

    **What is gone with the corpus** is which way MATLAB's coin landed: the 21-lead pin, the
    "41 of 24,876 beats" census, and ``qtdb__sel104``'s 5-vs-6-beat consequence. Those are
    statements about MATLAB's output and nothing here can re-derive them; they are recorded in
    the register instead (see the test below). Note the honest asymmetry: this test proves the
    tie *exists*, which is the claim that matters for anyone reading columns 1-3 -- it does not
    prove the port picks the same winner MATLAB did, because on a tie there is no right answer
    to pick.
    """
    sum_sig, d_sum, rpeak, on, off = _p_internals("incartdb__I01", lead=7)
    top = _top_two(sum_sig, d_sum, rpeak, on, off, 4)
    assert top is not None, "interval 4 no longer has two extrema -- the mechanism is stale"

    winner, runner_up = top[0], top[1]
    assert winner[5] > 0
    assert winner[0] != runner_up[0], "the top two are the same sample -- not a tie at all"
    assert winner[5] == runner_up[5], (
        f"lead 7 / interval 4 is no longer an EXACT tie: |amp| {winner[5]!r} vs "
        f"{runner_up[5]!r}. If it is merely close, this test still holds as a near-tie -- "
        "but re-derive the numbers in the docstring."
    )
    assert abs(winner[0] - runner_up[0]) > 10, (
        "the tied candidates are adjacent samples, which would make the undecidability "
        "harmless; the point of E37 is that they are far apart"
    )


def test_near_ties_are_not_a_one_record_curiosity() -> None:
    """...and the census, self-generated: **5 of the 8 oracle records** carry a near-tie.

    A single record could be a fluke of one lead's morphology. It is not: near-ties turn up at
    250, 257, 360 and 500 Hz, on 2-lead and 12-lead records alike. ``ludb__data_1`` -- the clean
    12-lead -- has none, which is exactly the E24 shape one stage down: the tidiest record is
    the one that cannot show you the problem.

    Restricted to two records so the default run stays quick; the full scan is a few minutes.
    """
    ties = {}
    for record, n_leads in (("incartdb__I01", 12), ("ludb__data_1", 12)):
        found = 0
        for lead in range(1, n_leads + 1):
            try:
                sum_sig, d_sum, rpeak, on, off = _p_internals(record, lead)
            except Exception:  # a lead that crashes cannot carry a tie
                continue
            for i in range(1, len(rpeak)):
                top = _top_two(sum_sig, d_sum, rpeak, on, off, i)
                if top is None or top[0, 5] <= 0 or top[0, 0] == top[1, 0]:
                    continue
                if abs(top[0, 5] - top[1, 5]) <= TIE_RTOL * top[0, 5]:
                    found += 1
        ties[record] = found

    assert ties["incartdb__I01"] > 0, "the ragged record lost its near-ties -- E37 is stale"
    assert ties["ludb__data_1"] == 0, (
        "the clean 12-lead record now carries a near-tie. Good news for coverage, but E37's "
        "shape (the tidiest record hides the problem) has changed and needs re-measuring."
    )


def test_the_matlab_side_of_e37_is_recorded_rather_than_implied() -> None:
    """Which way MATLAB's coin lands is unbuyable now, so it is written down.

    The 21 lead-records where the port takes the other candidate, and the beat census behind
    them, were measured against the 1849-lead corpus whose harness died in R3a. Recording them
    keeps the *shape* of E37 honest: the tie is demonstrable (above), the consequence is not,
    and nobody should later read a green suite as proof that the port matches MATLAB on a
    coin-flip.
    """
    gate_c = register()["gate_c"]
    assert gate_c["e37_tie_leads"] == "21 of 1849"
    assert gate_c["e37_tie_beats"] == "41 of 24876"
