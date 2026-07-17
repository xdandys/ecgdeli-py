"""Stage 4: ``QRS_Detection`` + ``Check_R_Peaks_Multi``.

End-to-end parity on real records lives in ``tests/test_regression.py`` (the R0 oracle, both
fidelity modes). What is left here is what the oracle's handful of records does *not* exercise:
the crash paths, the degenerate-FPT doors, and the ``fixed``-mode arms -- each driven by a
deterministic synthetic beat train (``tests/_synth.py``) or an analytic edge signal, and each
asserting a *relationship* (a raised exception, a warning + empty table, a delta between two
modes) rather than a frozen numeric table. The named bug IDs (B4/B7/B26/B32/B33) index
``porting/PARITY.md``.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from ecgdeli._errors import MatlabIndexError, MatlabUndefinedError
from ecgdeli._fidelity import fidelity
from ecgdeli._matlab.filtering.ecg_high_low_filter import ECG_High_Low_Filter
from ecgdeli._matlab.processing import QRS_Detection
from ecgdeli._matlab.processing._shared import (
    _ratio,
    qrs_template,
    select_qrs_peaks,
    zero_crossings,
)
from ecgdeli._matlab.processing.check_r_peaks_multi import Check_R_Peaks_Multi
from ecgdeli.compat import mround
from tests._synth import fpt_with_r_peaks, synth_ecg
from tests.conftest import register

FS = 1000.0


def _r_peaks(x: npt.NDArray[np.float64], fs: float = FS) -> npt.NDArray[np.float64]:
    return QRS_Detection(x, fs)[:, 5]


# =====================================================================================
# B7 -- a signal shorter than one 4 s block.
# =====================================================================================


def test_b7_short_signal_throws_in_matlab_mode_and_detects_in_fixed() -> None:
    """B7: ``rms_Dx_base`` is never preallocated, so a signal under 4 s reads an undefined
    variable at its first USE (``QRS_Detection.m:186``) -- not at the missing preallocation.

    ``fixed`` must not merely stop throwing: it must DETECT. A preallocate-to-zeros "fix" would
    silence the crash and return garbage, which is how the two are told apart.
    """
    x = synth_ecg(n_beats=3, rr=0.9)  # ~2.6 s -- under one block
    assert x.size / FS < 4.0

    with fidelity("matlab"), pytest.raises(MatlabUndefinedError) as exc:
        QRS_Detection(x, FS)
    assert exc.value.identifier == "MATLAB:UndefinedFunction"
    assert isinstance(exc.value, NameError), "callers who only want NameError must get it"

    with fidelity("fixed"):
        fpt = QRS_Detection(x, FS)
    assert fpt.shape[0] >= 3, "fixed mode silenced B7 without actually detecting anything"
    r = fpt[:, 5]
    assert np.all((r >= 1) & (r <= x.size))
    assert np.all(np.diff(r) / FS > 0.25), "fixed mode's beats are not physiological"


def test_b7_fixed_routes_into_the_existing_single_block_branch() -> None:
    """B7's fix is not an invention: ``if ~n2`` is the author's own "shorter than one block"
    handling. ``fixed`` sets ``n2 = 0`` so a short signal reaches it -- landing on the SAME
    Q/R/S the whole-signal branch already produces, with only B26's on/off columns riding along.
    """
    x = synth_ecg(n_beats=5, rr=0.9)  # ~4.0 s: `matlab` takes the whole-signal branch legally
    with fidelity("matlab"):
        want = QRS_Detection(x, FS)
    with fidelity("fixed"):
        got = QRS_Detection(x, FS)

    assert got.shape == want.shape
    delta = int(mround(25e-3 * FS)) - int(mround(20e-3 * FS))
    np.testing.assert_array_equal(got[:, 4], want[:, 4], err_msg="Q must not move")
    np.testing.assert_array_equal(got[:, 5], want[:, 5], err_msg="R must not move")
    np.testing.assert_array_equal(got[:, 6], want[:, 6], err_msg="S must not move")
    np.testing.assert_array_equal(got[1:, 3], want[1:, 3] + delta)  # B26 rides along
    np.testing.assert_array_equal(got[:-1, 7], want[:-1, 7] - delta)


def test_rms_dx_base_is_not_cleared_between_repetitions() -> None:
    """``rms_Dx_base`` must survive the three ``j`` repetitions.

    ``NR_vec`` beside it *is* reset, which makes the asymmetry look like an oversight worth
    tidying. It is not: ``Tl`` is reassigned from the data, so if it grows past the record
    length ``n2`` goes negative, the block loop never executes, and the PREVIOUS repetition's
    ``rms_Dx_base`` is silently reused. Hoisting the loop body into a helper re-initialises it
    and quietly changes the algorithm -- the source is the specification here.
    """
    import ecgdeli._matlab.processing.qrs_detection as qd

    src = Path(qd.__file__).read_text()
    body = src[src.index("for _j in range(_N_REP):") :]
    assert "rms_Dx_base: F64 | None = None" in src, "rms_Dx_base must be declared before the loop"
    assert "rms_Dx_base: F64 | None = None" not in body, (
        "rms_Dx_base is re-initialised INSIDE the repetition loop. MATLAB never clears it, and "
        "Tl can grow past the record length -- at which point the previous repetition's values "
        "are reused. Resetting it here silently changes the algorithm."
    )


def test_the_stale_rms_path_is_recorded_in_the_register() -> None:
    """No corpus record reaches the stale-``rms_Dx_base`` path, so nothing validates it. That
    is a legitimate outcome -- but it must be WRITTEN DOWN, not left as a green test that
    proves nothing (``tests/register.toml`` ``[coverage].stale_rms_base``).
    """
    assert register()["coverage"].get("stale_rms_base") == "uncovered-but-documented"


# =====================================================================================
# B32 -- an all-NaN template forces the negative arm.
# =====================================================================================


def test_b32_an_empty_normal_set_makes_r_type_nan() -> None:
    """B32: when ``Ind_QRS_normal`` comes back empty the template is a column of NaN, so
    ``R_type = sign(NaN) = NaN``, and ``if R_type >= 0`` is FALSE -- every biphasic beat
    silently takes the NEGATIVE arm whatever the lead's real polarity.

    On the corpus this happens on irregular rhythms with a full complement of beats (203
    leads); the mechanism is the same one a small beat count exposes here, where the
    ``(2:end-1)`` trim of a two-row selection empties it.
    """
    x = synth_ecg(n_beats=4, rr=1.3)  # 4.5 s -- past B7, but few enough to empty the selection
    fpt = QRS_Detection(x, FS)

    sig = ECG_High_Low_Filter(x, FS, 0.5, 30, "B").ravel()
    _, R_type = qrs_template(sig, fpt[:, 5], int(mround(0.05 * FS)))
    assert np.isnan(R_type), "B32: R_type must be NaN, not a polarity"
    assert not (np.nan >= 0), "NaN >= 0 must be False, or the biphasic test takes the wrong arm"


def test_g5_the_amplitude_ratio_is_ieee_not_an_exception() -> None:
    """``:351`` divides amplitudes unguarded, and 0.0 is a possible extremum.

    MATLAB yields Inf/NaN and the comparison is simply false. Python's ``/`` raises.
    """
    assert _ratio(1.0, 0.0) == float("inf")
    assert np.isnan(_ratio(0.0, 0.0))
    assert _ratio(0.0, 1.0) == 0.0
    assert not (np.nan > 2 / 5), "NaN must compare false, or the biphasic test misfires"

    with pytest.raises(ZeroDivisionError):
        _ = 1.0 / 0.0


def test_g6_a_single_region_does_not_enter_the_merge_loop() -> None:
    """MATLAB's ``min([])`` is ``[]`` and ``while []`` is false. NumPy raises on an empty
    reduction, so the guard has to be explicit -- a port that forgets it dies on any lead with
    one detected region.
    """
    Bound_A = np.array([100.0])  # one region: two boundaries, so Bound_A[1:] is empty
    Bound_B = np.array([120.0])
    assert not (Bound_A.size >= 2)
    with pytest.raises(ValueError, match="zero-size array"):
        _ = ((Bound_A[1:] - Bound_B[:-1]) / FS).min()


# =====================================================================================
# The crash / degenerate-lead doors.
# =====================================================================================


def test_a_flat_lead_warns_and_returns_empty() -> None:
    """A dead lead is not an error: it warns and hands back ``(0, 13)``."""
    with pytest.warns(UserWarning, match="too small to process"):
        fpt = QRS_Detection(np.zeros(5000), FS)
    assert fpt.shape == (0, 13)


def test_b3_throws_up_through_qrs_detection_and_fixed_guards_it() -> None:
    """A lead on which no region survives the 5-250 ms length filter leaves every repetition's
    ``R_Cell`` empty, so nothing clears the 2-of-3 vote and B3 throws from inside
    ``Sync_R_Peaks`` -- through its only real caller. A linear ramp does it.

    ``fixed`` gives ``Sync_R_Peaks`` the guard its siblings already have, and it reaches all
    the way up through ``QRS_Detection``.
    """
    ramp = np.linspace(-1.0, 1.0, 10000)
    with fidelity("matlab"), pytest.raises(MatlabIndexError) as exc:
        QRS_Detection(ramp, FS)
    assert exc.value.identifier == "MATLAB:badsubscript"

    with fidelity("fixed"), pytest.warns(UserWarning, match="No QRS complexes"):
        fpt = QRS_Detection(ramp, FS)
    assert fpt.shape == (0, 13)


def test_the_too_few_beats_exit() -> None:
    """Regions were found, but fewer than 3 beats survived -> ``(0, 13)``. This exit sits
    after ``QRS_region`` and the FPT are already allocated, unlike the flat-lead guard.
    """
    x = synth_ecg(n_beats=2, rr=4.5)  # 5.1 s, only two beats
    with pytest.warns(UserWarning, match="Too little QRS"):
        fpt = QRS_Detection(x, FS)
    assert fpt.shape == (0, 13)


def test_g8_a_power_of_two_length_doubles_the_extension() -> None:
    """``nextpow2`` returns the EXPONENT, so ``log2(n) == nextpow2(n)`` is true exactly when
    ``n`` is a power of two -- and then the wavelet extension ``l`` doubles. Read as "the next
    power of two", the branch looks like a tautology and dead. It is neither: the detector must
    still run on an exact-power-of-two length.
    """
    x = synth_ecg(n_beats=9, rr=0.9)
    x = np.resize(x, 8192)
    assert x.size == 8192, "the fixture must be an exact power of two"
    assert QRS_Detection(x, FS).shape[0] >= 3

    n = 8192
    exponent = int(np.ceil(np.log2(n)))
    correct = 2 ** (exponent + 1) if float(np.log2(n)) == exponent else 2**exponent
    naive = 2 ** int(np.ceil(np.log2(n)))
    assert correct == 16384
    assert naive == 8192
    assert correct != naive, "the branch is a no-op and this test proves nothing"


# =====================================================================================
# B26 -- the one line that differs inside the 150-line shared block.
# =====================================================================================


def test_b26_donoff_is_25ms_here_and_20ms_there() -> None:
    """B26: ``donoff`` is 25 ms in ``QRS_Detection`` and 20 ms in ``Check_R_Peaks_Multi``; both
    comments say 20 ms. Isolated at the *shared-block* level, because comparing the two whole
    functions would not (their pre-filters differ, so Q and S move too).
    """
    x = synth_ecg(n_beats=8, rr=0.8)
    fs = FS
    fpt = QRS_Detection(x, fs)
    sig = ECG_High_Low_Filter(x, fs, 0.5, 30, "B").ravel()
    R = fpt[:, 5]
    WB = int(mround(0.05 * fs))
    region = np.column_stack([R - WB, R + WB])

    on25, q25, r25, s25, off25 = select_qrs_peaks(sig, R, region, WB, int(mround(25e-3 * fs)))
    on20, q20, r20, s20, off20 = select_qrs_peaks(sig, R, region, WB, int(mround(20e-3 * fs)))

    delta = int(mround(25e-3 * fs)) - int(mround(20e-3 * fs))
    assert delta > 0
    # Only the on/off boundaries move -- by exactly delta, except at the two clamped ends.
    np.testing.assert_array_equal(q25, q20)
    np.testing.assert_array_equal(r25, r20)
    np.testing.assert_array_equal(s25, s20)
    np.testing.assert_array_equal(on25[1:], on20[1:] - delta)
    np.testing.assert_array_equal(off25[:-1], off20[:-1] + delta)


def test_b26_fixed_moves_only_the_on_off_columns() -> None:
    """B26's ``fixed`` branch is 20 ms, agreeing with both comments and the sibling file.
    Columns 4 and 8 must move; 5, 6 and 7 must not.
    """
    x = synth_ecg(n_beats=8, rr=0.8)
    with fidelity("matlab"):
        strict = QRS_Detection(x, FS)
    with fidelity("fixed"):
        fixed = QRS_Detection(x, FS)

    assert fixed.shape == strict.shape
    delta = int(mround(25e-3 * FS)) - int(mround(20e-3 * FS))
    np.testing.assert_array_equal(fixed[:, 4], strict[:, 4], err_msg="Q must not move")
    np.testing.assert_array_equal(fixed[:, 5], strict[:, 5], err_msg="R must not move")
    np.testing.assert_array_equal(fixed[:, 6], strict[:, 6], err_msg="S must not move")
    np.testing.assert_array_equal(fixed[1:, 3], strict[1:, 3] + delta)
    np.testing.assert_array_equal(fixed[:-1, 7], strict[:-1, 7] - delta)


def test_b4_qrs_region_is_built_before_the_trim() -> None:
    """B4: ``QRS_region`` is built from the UNTRIMMED ``R_Synced`` and then indexed with
    TRIMMED row numbers, so a dropped head beat delineates beat *i* inside beat *(i+k)*'s
    window. The shared block takes the two as INDEPENDENT arguments for exactly this reason;
    fuse them and the bug is silently fixed.
    """
    from ecgdeli._matlab.processing._shared import select_qrs_peaks

    sig = inspect.signature(select_qrs_peaks)
    assert "R_Synced" in sig.parameters and "QRS_region" in sig.parameters, (
        "B4 is only expressible while these are two arguments."
    )


# =====================================================================================
# Check_R_Peaks_Multi -- driven with caller-supplied FPTs.
# =====================================================================================


def test_crpm_preserves_the_columns_it_does_not_own() -> None:
    """It rewrites columns 4-8 and leaves 1-3 and 9-13 alone -- ``QRS_Detection`` builds a
    fresh zeros table instead. The fixture must carry non-zero P/T columns, or "they survived"
    is vacuously true.
    """
    x = synth_ecg(n_beats=8, rr=0.8)
    R = _r_peaks(x)
    fpt_in = fpt_with_r_peaks(R)
    other = [0, 1, 2, 8, 9, 10, 11, 12]
    fpt_in[:, other] = np.arange(1, fpt_in.shape[0] * len(other) + 1).reshape(fpt_in.shape[0], -1)
    assert np.any(fpt_in[:, other] != 0)

    got = Check_R_Peaks_Multi(x, FS, fpt_in)
    np.testing.assert_array_equal(
        got[:, other],
        fpt_in[:, other],
        err_msg="Check_R_Peaks_Multi must leave the P and T columns exactly as it found them",
    )


def test_crpm_does_not_prune_short_rr() -> None:
    """``QRS_Detection`` prunes RR < 250 ms; this function has no prune at all, so the row
    count is invariant. Needs an FPT that HAS a short RR, or "nothing was removed" is vacuous.
    """
    x = synth_ecg(n_beats=8, rr=0.8)
    R = _r_peaks(x)
    R = np.sort(np.append(R, R[3] + 40.0))  # inject a sub-250 ms interval (40 samples @1 kHz)
    fpt_in = fpt_with_r_peaks(R)
    assert (np.diff(fpt_in[:, 5]) / FS).min() < 0.25

    got = Check_R_Peaks_Multi(x, FS, fpt_in)
    assert got.shape[0] == fpt_in.shape[0], "Check_R_Peaks_Multi must never remove a beat"


def test_crpm_low_samplerate_high_passes_and_accepts_a_vicinity() -> None:
    """Below 500 Hz the pre-filter is a bare 0.5 Hz high-pass (no low-pass); above it, a
    band-pass. And the optional ``varargin`` is a FULL vicinity width in seconds, halved into
    ``WB = ceil(width*fs/2)`` -- nothing in ECGdeli passes it, so it is only tested here.
    """
    x = synth_ecg(n_beats=6, rr=0.8, fs=360.0)
    R = QRS_Detection(x, 360.0)[:, 5]
    got = Check_R_Peaks_Multi(x, 360.0, fpt_with_r_peaks(R), 0.1)  # 100 ms vicinity
    assert got.shape[0] == R.size


def test_crpm_accepts_a_one_dimensional_fpt() -> None:
    """A 1-D FPT row is promoted to ``(1, 13)`` before the <3-beat guard fires."""
    with pytest.warns(UserWarning, match="Too little QRS"):
        got = Check_R_Peaks_Multi(np.zeros(5000), FS, np.zeros(13))
    assert got.shape == (0, 13)


def test_crpm_too_few_beats() -> None:
    """The <3-beat guard fires BEFORE anything is built."""
    x = synth_ecg(n_beats=8, rr=0.8)
    fpt_in = fpt_with_r_peaks(_r_peaks(x)[:2])
    assert fpt_in.shape[0] == 2
    with pytest.warns(UserWarning, match="Too little QRS"):
        got = Check_R_Peaks_Multi(x, FS, fpt_in)
    assert got.shape == (0, 13)


@pytest.mark.parametrize(
    ("case", "r_peaks", "message_head"),
    [
        # An interior beat within WB of the start: the template window runs off the FRONT.
        ("head", np.arange(1, 21).astype(float), "Array indices must be positive"),
        # Beats packed against the end: the window runs off the BACK.
        ("tail", (10000 - np.arange(20, 0, -1)).astype(float), "Index exceeds"),
        # The realistic one: an FPT reused after cropping the signal, beats now past the end.
        ("crop", np.linspace(50.0, 12000.0, 17), "Index exceeds"),
    ],
)
def test_b33_the_template_window_runs_off_the_edge(
    case: str, r_peaks: npt.NDArray[np.float64], message_head: str
) -> None:
    """B33: ``Check_R_Peaks_Multi`` clamps neither end of the +-WB template window and takes a
    caller-supplied FPT, so a beat within WB of an edge indexes off the signal and MATLAB
    throws ``MATLAB:badsubscript``. The two directions carry different messages, and so must we.
    """
    sig = np.zeros(10000)
    sig[::800] = 1.0
    fpt_in = fpt_with_r_peaks(r_peaks)
    with pytest.raises(MatlabIndexError) as exc:
        Check_R_Peaks_Multi(sig, FS, fpt_in)
    assert exc.value.identifier == "MATLAB:badsubscript"
    assert isinstance(exc.value, IndexError), "callers who only want IndexError must get it"
    assert exc.value.matlab_message.startswith(message_head)


def test_b33_has_no_fixed_branch_and_the_register_says_why() -> None:
    """B33 is replicated, not fixed -- and that decision is written down. ``fixed`` mode's B5
    repair removes ``QRS_Detection``'s instance for free, but the ``Check_R_Peaks_Multi``
    instance stays: clamping there would be an invention, since nothing in the source says what
    the template should do with a beat that has no window.
    """
    assert register()["bugs"].get("B33") == "replicated"


# =====================================================================================
# The 'peaksQRS' branch and the mute option.
# =====================================================================================


def test_peaks_qrs_is_a_distinct_branch() -> None:
    """Nothing in ECGdeli calls ``QRS_Detection(..., 'peaksQRS')``, so it has no end-to-end
    coverage. On a dominantly-positive lead it agrees with the default (the plain maximum IS
    the extremum the positive template picks); on an inverted lead the default follows
    ``R_type < 0`` to the minimum while ``'peaksQRS'`` still takes the maximum, so the whole
    QRS block moves.
    """
    up = synth_ecg(n_beats=8, rr=0.8, amp=1.0)
    default_up = QRS_Detection(up, FS)
    peaks_up = QRS_Detection(up, FS, "peaksQRS")
    np.testing.assert_array_equal(peaks_up[:, 5], default_up[:, 5], err_msg="R agrees when up")

    down = synth_ecg(n_beats=8, rr=0.8, amp=-1.0)
    default_dn = QRS_Detection(down, FS)
    peaks_dn = QRS_Detection(down, FS, "peaksQRS")
    assert not np.array_equal(default_dn[:, 5], peaks_dn[:, 5]), (
        "'peaksQRS' must diverge from the default on an inverted lead, or it is not a branch"
    )


def test_b24_the_mute_option_cannot_be_spelled() -> None:
    """B24: ``size(varargin,1) == 2`` is never true for a 1xN cell, so the documented ``'mute'``
    spelling is dead. ``'m'`` works, and (reading ``varargin{1}``) rules out combining muting
    with ``'peaksQRS'``. Muting only gates ``disp``, so the table is identical either way.
    """
    x = synth_ecg(n_beats=8, rr=0.8)
    default = QRS_Detection(x, FS)
    np.testing.assert_array_equal(QRS_Detection(x, FS, "m"), default)
    np.testing.assert_array_equal(QRS_Detection(x, FS, "mute"), default)


# =====================================================================================
# Unit checks on the shared block.
# =====================================================================================


def test_zero_crossings_is_one_based_and_asymmetric() -> None:
    """``find(...)+1``, and note the ``>=0``/``<0`` asymmetry MATLAB writes."""
    x = np.array([0.0, 1.0, 2.0, 1.0, 0.0])  # a peak at index 3 (1-based)
    assert zero_crossings(x).tolist() == [3]
    assert zero_crossings(-x).tolist() == [3]  # a valley at 3
    assert zero_crossings(np.array([1.0, 2.0])).size == 0  # too short for an interior extremum
