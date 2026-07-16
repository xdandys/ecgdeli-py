"""Port of ``ECG_Processing/P_Detection.m``: find the P wave and its boundaries.

Reads FPT columns 5 (Q), 6 (R) and 7 (S); writes columns 1 (P onset), 2 (P peak),
3 (P offset). No other column is touched and the row count never changes. Split into private
stages that mirror the MATLAB checkpoints (``_gauss_bandpass`` / ``_wavelet`` / ``_intervals``
/ ``_search_intervals`` / ``_search_p`` / ``_templates`` / ``_extrapolate_ends``).

Six things a reader will want to tidy, and must not:

* Do not build ``p`` with a symmetry-completing append: the search loop skips the last
  interval and ``cell2mat`` drops the unassigned trailing cell, so ``p`` has exactly N-2 rows
  (== ``size(FPT(2:end-1,:), 1)``). An extra row shifts every downstream block index by one.
* Do not pass ``filteredsignal`` to ``_search_p``: both call sites pass the QRST-blanked
  ``replaced_signal`` despite the parameter's name -- invisible under default ``take_wt_max=1``
  because the amplitude is never read again.
* Do not use ``axis=0`` for the ``mean`` in ``_template_block``: MATLAB reduces along the first
  non-singleton dim, so a one-row ``segments_fil`` collapses to a scalar and crashes; ``axis=0``
  would silently return an FPT where MATLAB dies. See ``mmean_rows``.
* Do not "repair" the empty-template guards: ``pon_template``/``poff_template`` come back empty,
  ``if [] >= scalar`` is false in MATLAB, so the guards cannot fire on the degenerate inputs
  they were written for.
* Do not fuse the two arms of ``_search_p``: the max and min arms are mirror images but B46
  must be re-introduced in both, and only the max arm is reachable.
* Do not vectorise the template blocks: ``FPTp`` is filled by matching the P-peak value, not
  the beat index, so two beats sharing a P-peak sample cross-clobber each other.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabIndexError, MatlabValueError
from ecgdeli._fidelity import strict_matlab
from ecgdeli._matlab.processing.remove_qrst import Remove_QRST
from ecgdeli.compat import (
    F64,
    Idx,
    dsearchn,
    fspecial_gaussian,
    mconv_same,
    mmean_rows,
    mmedian,
    mpca_mahal,
    mround,
    msortrows,
    mstd,
    mswt,
    wextend_sp0,
)

#: The Gaussian band-pass corners, in Hz. Hardcoded, not parameters.
_HIGHPASS_HZ = 1.0
_LOWPASS_HZ = 15.0

#: Beats per delineation template block.
_NUMBEROFWAVES = 50

#: The cumulative-energy fractions that fix the template's P onset and offset.
_PON_FRACTION = 0.05
_POFF_FRACTION = 0.85

#: The quadratic-spline wavelet, unnormalized. ``mswt`` takes the raw bank verbatim;
#: normalising them (PyWavelets' default) changes ``Dx`` by 2**(lvl/2) and moves every peak.
_SPLINE_LOWPASS = [1 / 8, 3 / 8, 3 / 8, 1 / 8]
_SPLINE_HIGHPASS = [0.0, -2.0, 2.0, 0.0]

# --------------------------------------------------------------------------------------
# Structural switches. No ``fixed`` arm and never flipped in production.
# --------------------------------------------------------------------------------------

#: The call sites pass ``replaced_signal`` to a parameter named ``filteredsignal``. Flip this
#: to hand ``search_p`` the band-passed signal instead -- invisible under default
#: ``take_wt_max = 1`` because the amplitude is never read again.
_SEARCH_P_USES_REPLACED = True

#: ``swd(x, :)`` -- the SWT computes ``x+1`` levels and uses level ``x``. Off-by-one here is
#: the obvious slip.
_WAVELET_LEVEL_OFFSET = 0

#: ``h((length_Gauss+1)/2) = 1 + h(...)`` turns the Gaussian into its own complement -- an
#: identity-minus-Gaussian high-pass. Drop the spike and you get a low-pass where a
#: high-pass belongs.
_HP_IDENTITY_SPIKE = True


# --------------------------------------------------------------------------------------
# One named toggle per replicated defect. Each reads the global fidelity flag, so
# ``fidelity("fixed")`` flips them all together.
# --------------------------------------------------------------------------------------


def _b16_clamp_column() -> int:
    """B16: the overrun clamp writes P onset (col 6) where P offset (col 7) was meant.

    The guard tests offset > length(signal), so the target must be 7. As written, an
    overrunning offset clamps onset instead and leaves the offset unclamped, giving Pon >> Poff
    (an inverted P wave). Returns the 1-based column to clamp.
    """
    return 6 if strict_matlab() else 7


def _b17_continue_matches_entry() -> bool:
    """B17: the retry loop's entry test (``and``) and continue test (``xor``) contradict.

    At most one of the two underlying predicates can be false at a time, so the loop is entered
    only when the candidate is not an extremum and continues only while it is one -- the retry
    mechanism is dead on the main path (fires on 0 of 3230 corpus beats). Its real consequence:
    P peaks landing outside the declared ``[on, off]`` window are never rejected.

    Returns ``False`` in both production modes; the ``xor`` branch is the live behaviour.
    """
    return False


def _b18_block_local() -> bool:
    """B18: the segmentation guard reads the global ``p`` where block-local ``p_pos`` was meant.

    NUMERICALLY INERT -- it cannot change an FPT, only the exception's name: the wrong beat is
    always an early one, which never satisfies ``p + segmint > length(sum_sig)``, so control
    falls to the else (badsubscript) instead of the ``2*segmint+1`` assignment
    (subsassigndimmismatch). Reachable only with ``numberit > 1`` (17 of the 1849 corpus
    lead-records).
    """
    return not strict_matlab()


def _b45_align_index_spaces() -> bool:
    """B45: the delineation snapping conflates two index spaces.

    ``area_*`` is a cumsum (column) index, ``inflpoint_*`` is a find-over-diff index; they
    differ by one and the code applies one formula to both, so exactly one of each pair lands
    right and they cross diagonally: Pon-via-inflection and Poff-via-area are correct,
    Pon-via-area is one late, Poff-via-inflection is one early. Net effect (measured on 708
    banked beats): P offset one sample EARLY on 696/708, the late Pon on 1. One defect across
    six sites with one atomic toggle -- a partial fix produces behaviour no golden can validate.
    """
    return not strict_matlab()


def _b46_search_p_clip() -> bool:
    """B46: ``search_p``'s left-clip reconstruction is wrong, and crashes.

    The left-clip window starts at sample 1, so the extremum's absolute position is simply
    ``idx``; the code instead invents ``2*wt_max - p_width + idx - 1``. Two banked consequences:
    a wrong position, and -- for a small enough ``wt_max`` -- a non-positive index that makes
    the later ``filteredsignal(p(1,1))`` throw MATLAB:badsubscript.

    The ``fixed`` arm reconstructs ``p(1,1) = idx``, removing both faces at once (they are the
    same bug and must not be split). Reachable only with ``take_wt_max = 0``; see B47 for the
    boundary.
    """
    return not strict_matlab()


def _b47_clip_guard_inclusive() -> bool:
    """B47: the clip guards use ``< 0``, and the empty-template guards are dead.

    Two faces of a guard written for a 0-based world in a 1-based language:

    * Clip guard: ``wt_max - p_width == 0`` makes the strict ``< 0`` false, so control slices
      ``filteredsignal(0 : 2*p_width)`` -- index zero, MATLAB:badsubscript. A one-sample
      boundary between B46's wrong answer and a crash.
    * Empty-template guards: on a degenerate template the finds return empty and
      ``if [] >= segmint-1`` is false, so the guards cannot fire; ``area_pwavetemp_minus(end)``
      then throws on an empty cumsum -- this, not ``mahal`` (which returns all-NaN without
      complaint), is what actually kills a dead lead.

    The ``fixed`` arm tests ``< 1`` (so the boundary clips instead of crashing) and gives the
    template guards an ``isempty`` fallback -- the 50 ms fallbacks are already written and
    simply unreachable.
    """
    return not strict_matlab()


def _b48_phantom_rows(n_d: int) -> int:
    """B48: an empty search fabricates phantom P waves.

    A shape rule, not an empty-vector rule. Concatenating two empty ``find`` results and then
    assigning ``all_wt_max(:,3) = -1`` GROWS an Nx0 matrix to Nx3 in MATLAB, so an empty search
    does not stay empty. How many rows depends on the empties' orientation, i.e. on
    ``numel(d_sum_sig_i)`` (measured against MATLAB):

    * 1 (equal R peaks)     -> 2 phantom rows
    * 2 (adjacent R peaks)  -> 1 phantom row
    * >= 3 (normal)         -> 0, the correct empty fallback

    Phantom rows carry position 0, so ``+ rpeak(i)`` puts them on the R peak: on a degenerate
    RR interval ECGdeli reports a P wave on top of the QRS instead of "no P wave", and the
    author's "not found" fallback is unreachable. Reachable from the public API (nothing
    polices column 6 for duplicate/adjacent R peaks); 0 of 1849 corpus leads. No ``fixed`` arm.
    """
    if n_d == 1:
        return 2
    if n_d == 2:
        return 1
    return 0


# --------------------------------------------------------------------------------------
# Bounds-checked reads. A bare NumPy slice would silently return a SHORT array and the
# failure would surface later, somewhere else, blaming the wrong line. MATLAB throws at the
# read; so do we, at the same line.
# --------------------------------------------------------------------------------------


def _at(v: F64, i: int) -> float:
    """``v(i)`` -- 1-based scalar read, with MATLAB's bounds check."""
    if i < 1:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            "Array indices must be positive integers or logical values.",
        )
    if i > v.size:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            f"Index exceeds the number of array elements. Index must not exceed {v.size}.",
        )
    return float(v[i - 1])


def _window(v: F64, lo: int, hi: int) -> F64:
    """``v(lo:hi)`` -- 1-based, inclusive, with MATLAB's bounds check.

    ``lo < 1`` is where B47's boundary door throws and ``hi > numel`` is where the B18
    segmentation else throws; a NumPy slice would silently swallow each (``v[-1:5]`` and
    ``v[3:9999]`` are both legal and both wrong).
    """
    if lo < 1:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            "Array indices must be positive integers or logical values.",
        )
    if hi > v.size:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            f"Index exceeds the number of array elements. Index must not exceed {v.size}.",
        )
    out: F64 = v[lo - 1 : hi]
    return out


def _find_first(mask: ArrayLike) -> int | None:
    """``find(mask, 1, 'first')`` -- the 1-based index, or ``None`` for MATLAB's ``[]``.

    ``None`` is load-bearing: the empty-template guard is ``if []`` (false in MATLAB); modelling
    the empty as ``0`` or ``-1`` would make it fire, which is exactly the B47 bug to reproduce.
    """
    hit: Idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    return int(hit[0]) + 1 if hit.size else None


def _mrange(lo: int, hi: int | None) -> slice:
    """MATLAB's ``lo:hi`` as a 0-based slice, where ``hi = []`` yields the empty range.

    On a degenerate template the template bounds are ``[]``; MATLAB's ``a:[]`` is ``1x0`` and
    the cumsum of an empty is empty, so the later ``(end)`` throws. The empty range is
    load-bearing.
    """
    if hi is None or hi < lo:
        return slice(0, 0)
    return slice(lo - 1, hi)


# --------------------------------------------------------------------------------------
# Argument handling.
# --------------------------------------------------------------------------------------


def P_Detection(signal: ArrayLike, samplerate: float, FPT: ArrayLike, *varargin: object) -> F64:
    """``P_Detection.m``: find the P wave and its boundaries.

    Args:
        signal: One lead, as a column vector. Unlike ``T_Detection`` this neither validates nor
            transposes -- a row vector makes the convolution loop run once per sample over
            scalars and degenerate to silent garbage (no throw); a hard, unchecked precondition.
        samplerate: In Hz.
        FPT: The N x 13 fiducial point table with QRS filled. Reads columns 5 (Q), 6 (R), 7 (S).
        *varargin: ``take_wt_max``. ``1`` (default) takes the P peak straight from the
            wavelet-transform maximum; ``0`` refines it to the extremum of the blanked signal.

    Returns:
        The FPT with columns 1-3 (P onset, peak, offset) written. With more than four
        arguments, it prints and returns the input table unchanged -- ``FPT`` is both the
        input's name and the output's, so the bare ``return`` is a silent no-op a caller
        cannot trap.

    Raises:
        MatlabIndexError: Through the unguarded ``Remove_QRST`` call on an FPT with fewer than
            3 beats (B41); through ``search_p`` on the clip doors (B46, B47); and through the
            segmentation branches (B18).
        MatlabValueError: On the non-terminating widen loop -- the project's only deliberate
            deviation. See :func:`_intervals`.
    """
    # The source prints; so do we, so either implementation gives the same log trace.
    print("Detecting P Waves...")

    if len(varargin) == 0:
        take_wt_max = 1.0
    elif len(varargin) == 1:
        take_wt_max = float(varargin[0])  # type: ignore[arg-type]
    else:
        # Not an error: ``FPT`` is the input's name AND the output's, so the bare return hands
        # the caller's own table back, untouched, with no P wave in it.
        print("Too many input arguments.")
        out: F64 = np.array(FPT, dtype=np.float64, copy=True)
        return out

    fpt: F64 = np.array(FPT, dtype=np.float64, copy=True)
    sig = np.asarray(signal)
    n_signal = int(np.asarray(sig).size)

    filteredsignal = _gauss_bandpass(sig, samplerate)

    # UNGUARDED -- B41 propagates, and B40 rides along: ``Remove_QRST`` has no double cast, so
    # a single-precision ``filteredsignal`` is blanked in single.
    replaced_signal, ant = Remove_QRST(filteredsignal, samplerate, fpt)
    replaced = np.asarray(replaced_signal, dtype=np.float64).ravel(order="F")

    sum_sig = _wavelet(replaced_signal, n_signal, samplerate)

    on, off, rpeak, d_sum_sig, d_filteredsignal = _intervals(
        sum_sig, filteredsignal, fpt, ant, samplerate
    )

    p = _search_intervals(
        replaced,
        sum_sig,
        d_sum_sig,
        d_filteredsignal,
        rpeak,
        on,
        off,
        samplerate,
        take_wt_max,
    )
    fptp = np.zeros((p.shape[0], 3), dtype=np.float64)
    fptp[:, 1] = p[:, 0]

    fptp = _templates(p, fptp, fpt, sum_sig, samplerate, n_signal)

    return _extrapolate_ends(fpt, fptp)


# --------------------------------------------------------------------------------------
# The Gaussian band-pass.
# --------------------------------------------------------------------------------------


def _gauss_bandpass(signal: ArrayLike, samplerate: float) -> F64:
    """An identity-minus-Gaussian high-pass, then a Gaussian low-pass.

    The high-pass kernel is ``-fspecial('gaussian')`` with ``1`` added to its centre tap -- a
    spectral inversion, not a filter design. The low-pass length ``round(8*sigma)`` is even at
    fs=257 (22) and fs=500 (42), exactly where MATLAB's ``conv(...,'same')`` centre slice and
    NumPy's disagree by a sample (see :func:`~ecgdeli.compat.mconv_same`). The single-precision
    round-trip is B40's only door, closed by ``gen_goldens.m``'s cast to double.
    """
    arr = np.asarray(signal)
    flagsingle = not np.issubdtype(arr.dtype, np.floating) or arr.dtype != np.float64
    filtered: F64 = np.array(arr, dtype=np.float64, copy=True)

    # The convolution loops iterate over ``size(filteredsignal, 2)``: 1 for a column vector, N
    # for a row vector (each "column" a scalar) -- which is how a transposed input becomes
    # silent garbage. Keep the 2-D shape so both behaviours fall out of the transcription.
    was_1d = filtered.ndim == 1
    if was_1d:
        filtered = filtered.reshape(-1, 1)

    # The high-pass: negate the Gaussian, then add 1 to its centre tap.
    sigma = samplerate / (2 * np.pi * _HIGHPASS_HZ)
    length_gauss = int(2 * mround(4 * sigma) + 1)  # ODD by construction
    h: F64 = -fspecial_gaussian((length_gauss, 1), sigma).ravel()
    if _HP_IDENTITY_SPIKE:
        h[(length_gauss + 1) // 2 - 1] += 1.0
    for i in range(filtered.shape[1]):
        filtered[:, i] = mconv_same(filtered[:, i], h)

    # The low-pass. EVEN kernel at fs=257 and fs=500 -- see mconv_same.
    sigma = samplerate / (2 * np.pi * _LOWPASS_HZ)
    length_gauss = int(mround(8 * sigma))
    h = fspecial_gaussian((length_gauss, 1), sigma).ravel()
    for i in range(filtered.shape[1]):
        filtered[:, i] = mconv_same(filtered[:, i], h)

    if flagsingle:
        filtered = filtered.astype(np.float32).astype(np.float64)

    if was_1d:
        out: F64 = filtered.reshape(-1, 1)
        return out
    return filtered


# --------------------------------------------------------------------------------------
# The bidirectional quadratic-spline SWT.
# --------------------------------------------------------------------------------------


def _wavelet(replaced_signal: ArrayLike, n_signal: int, samplerate: float) -> F64:
    """Forward + reversed SWT at level ``x``, summed.

    ``sum_sig = Dx + Dx2`` -- the detail coefficients of the QRST-blanked signal, transformed
    forwards and again on the time-reversed signal. The bank is the unnormalized quadratic
    spline, taken raw. ``x + 1`` levels are computed and only level ``x`` is used -- transcribed,
    not tidied: the extra level changes the padding, and PyWavelets rejects a length not
    divisible by ``2**level``.
    """
    replaced: F64 = np.asarray(replaced_signal, dtype=np.float64).ravel(order="F")

    x = int(np.floor(np.log2(samplerate / 2 / 7)))
    if x < 1:
        print("Very low sampling frequency")
        x = 1

    n = replaced.size
    nextpow2 = int(np.ceil(np.log2(n)))
    # When n is an exact power of two, log2(n) == nextpow2(n) and the padded length DOUBLES to
    # 2^(k+1) rather than staying put. Transcribed; load-bearing for the padding arithmetic
    # below (l1 == l2 == 0 would otherwise strip nothing).
    l_pad = 2 ** (nextpow2 + 1) if np.log2(n) == nextpow2 else 2**nextpow2

    l1 = int(np.floor((l_pad - n) / 2))  # padding on the RIGHT
    # ``l - length(SIGNAL) - l1``, where every neighbouring line uses ``length(replaced_signal)``.
    # Equal by construction (Remove_QRST preserves length), so inert -- but the same
    # wrong-variable slip as B18, transcribed rather than corrected.
    l2 = l_pad - n_signal - l1

    ecg_w = wextend_sp0(replaced, l1, "r")
    ecg_w = wextend_sp0(ecg_w, l2, "l")

    bank = (_SPLINE_LOWPASS, _SPLINE_HIGHPASS)
    lvl = x + _WAVELET_LEVEL_OFFSET  # reads level x, NOT the x+1 it computed
    _, swd = mswt(ecg_w, x + 1, bank)
    dx: F64 = swd[lvl - 1, :]  # mswt is finest-first, so level x is row x-1
    dx = dx[l2 : dx.size - l1]

    _, swd2 = mswt(ecg_w[::-1], x + 1, bank)
    dx2: F64 = swd2[lvl - 1, :][::-1]  # transform reversed, then un-reverse
    dx2 = dx2[l2 : dx2.size - l1]

    sum_sig: F64 = dx + dx2
    return sum_sig


# --------------------------------------------------------------------------------------
# The per-beat search windows.
# --------------------------------------------------------------------------------------


def _intervals(
    sum_sig: F64, filteredsignal: F64, fpt: F64, ant: float, samplerate: float
) -> tuple[F64, F64, F64, F64, F64]:
    """The ``[on, off]`` window per RR interval, and the derivative signals.

    ``on(i) = R(i) + round(RR(i) * ant) - 35 ms`` and ``off(i) = Q(i+1) - 35 ms`` (``ant`` is
    ``Remove_QRST``'s blanking fraction), so the P search starts where QRST blanking ends. Only
    ``off(1)`` is clamped positive; ``off(k>1)`` and all of ``on`` are not.
    """
    d_sum_sig: F64 = np.diff(sum_sig)
    # ``diff`` of the (N,1) column gives (N-1,1). Ravel in column-major order so the scalar
    # reads in _b17_predicates are linear-indexed exactly as MATLAB linear-indexes them.
    d_filteredsignal: F64 = np.diff(np.asarray(filteredsignal, dtype=np.float64), axis=0).ravel(
        order="F"
    )

    rpeak: F64 = fpt[:, 5].copy()
    r_before: F64 = np.roll(rpeak, 1)
    rrint: F64 = (rpeak - r_before)[1:]

    off35 = mround(35e-3 * samplerate)
    on: F64 = rpeak[:-1] + mround(rrint * ant) - off35
    off: F64 = (fpt[:, 4] - off35)[1:].copy()
    if off[0] <= 0:  # The FIRST element only.
        off[0] = 1

    # Widen ``off`` until it clears ``on``, for any interval where a corrupt FPT put them the
    # wrong way round.
    #
    # DEVIATION (the project's only one). ``round(10e-3 * fs)`` is 0 for fs < 50, so the
    # ``while`` adds nothing and MATLAB hangs forever. An unbounded loop cannot be replicated
    # in a test suite, so the port raises here instead of hanging.
    step = mround(10e-3 * samplerate)
    bad: Idx = np.flatnonzero(on > off)
    if bad.size and step == 0:
        raise MatlabValueError(
            "",
            f"P_Detection.m:173 would not terminate: round(10e-3 * {samplerate}) is 0 and "
            f"{bad.size} interval(s) have on >= off. MATLAB hangs here; see PARITY (deviation).",
        )
    for i in bad:
        while on[i] >= off[i]:  # note >= here, but > in the find above
            off[i] = off[i] + step

    return on, off, rpeak, d_sum_sig, d_filteredsignal


# --------------------------------------------------------------------------------------
# The per-interval P-peak search.
# --------------------------------------------------------------------------------------


def _search_intervals(
    replaced: F64,
    sum_sig: F64,
    d_sum_sig: F64,
    d_filteredsignal: F64,
    rpeak: F64,
    on: F64,
    off: F64,
    samplerate: float,
    take_wt_max: float,
) -> F64:
    """The winning wavelet extremum per RR interval, refined by ``search_p``.

    The loop runs ``N-2`` of the ``N-1`` intervals: the last RR interval is never searched (so
    the final beat's P wave is later extrapolated from a median), and ``cell2mat`` drops the
    unassigned trailing cell, so ``p`` has exactly ``N-2`` rows (matching ``FPT(2:end-1,:)``).

    ``all_wt_max`` columns: 1 = absolute sample, 2 = ``sum_sig`` value, 3 = +-1 (max/min),
    4 = ``on(i)``, 5 = ``off(i)``, 6 = ``|value|``.
    """
    rows: list[F64] = []
    n_int = int(off.size) - 1

    for i in range(1, n_int + 1):
        r_lo = int(rpeak[i - 1])
        r_hi = int(rpeak[i])
        # The FULL RR interval, not the [on, off] window -- which is what lets a P peak land
        # outside its own declared search window (B17's real consequence).
        d_i = _window(d_sum_sig, r_lo, r_hi)

        # Sign changes of the derivative: a maximum where it crosses down, a minimum where it
        # crosses up. Both 1-based.
        head, tail = d_i[:-1], d_i[1:]
        pos_wt_max: Idx = np.flatnonzero((head >= 0) & (tail < 0)) + 1
        neg_wt_max: Idx = np.flatnonzero((head < 0) & (tail >= 0)) + 1

        n_pos = int(pos_wt_max.size)
        n_all = n_pos + int(neg_wt_max.size)
        n_rows = n_all if n_all else _b48_phantom_rows(int(d_i.size))

        if n_rows:
            all_wt_max: F64 = np.zeros((n_rows, 6), dtype=np.float64)
            if n_all:
                all_wt_max[:, 0] = np.concatenate([pos_wt_max, neg_wt_max])
            all_wt_max[:, 2] = -1.0
            all_wt_max[:n_pos, 2] = 1.0  # (1:0, 3) is a no-op on a phantom row
            all_wt_max[:, 0] += rpeak[i - 1]  # -> absolute sample
            idx = all_wt_max[:, 0].astype(np.intp) - 1
            all_wt_max[:, 1] = sum_sig[idx]
            all_wt_max[:, 3] = on[i - 1]
            all_wt_max[:, 4] = off[i - 1]
            all_wt_max[:, 5] = np.abs(all_wt_max[:, 1])
            all_wt_max = msortrows(all_wt_max, [-6, -1])  # desc |amp|, desc position
        else:
            # No extremum in the whole interval, AND the empty carried the shape that keeps it
            # empty. Reached by 0 of 1849 corpus leads; a dead lead reaches it on every interval.
            all_wt_max = np.zeros((1, 6), dtype=np.float64)
            all_wt_max[0, 3] = on[i - 1]
            all_wt_max[0, 4] = off[i - 1]

        # ``~isempty(all_wt_max)`` is tested AFTER the ``(:,3) = -1`` grew it, so a phantom row
        # (B48) makes this TRUE even though the search found nothing. Testing ``n_all`` here
        # instead of ``n_rows`` would send a degenerate interval to the midpoint fallback -- but
        # MATLAB's grown matrix does not, so we test ``n_rows``.
        if n_rows and all_wt_max[0, 0] != 0:
            # NOTE: ``replaced``, not the band-passed signal -- the subfunction's parameter is
            # named ``filteredsignal`` but both call sites pass ``replaced_signal``.
            row = _search_p(replaced, all_wt_max[0, :], samplerate, take_wt_max)
            n = 1
            j = int(all_wt_max.shape[0])

            # ruff SIM102 wants these two ``if``s fused with ``and``. They are separate MATLAB
            # lines: the outer one is the GUARD that keeps the inner bounds-unchecked
            # ``d_filteredsignal(p-1)`` read from firing on a zero p. Keep the source's shape.
            if row[0] != 0:  # noqa: SIM102
                if _b17_entry(row, d_filteredsignal, on[i - 1]):
                    while _b17_continue(row, d_filteredsignal, on[i - 1]):
                        n += 1
                        if j < n:  # the anti-infinite-loop fallback
                            row = np.zeros(5, dtype=np.float64)
                            row[0] = mround((off[i - 1] - on[i - 1]) / 2) + on[i - 1]
                            row[3] = all_wt_max[0, 3]
                            row[4] = all_wt_max[0, 4]
                            break
                        row = _search_p(replaced, all_wt_max[n - 1, :], samplerate, take_wt_max)
        else:
            # No wavelet maximum => no P wave: take the middle of the window.
            row = np.zeros(5, dtype=np.float64)
            row[0] = mround((off[i - 1] - on[i - 1]) / 2) + on[i - 1]
            row[3] = all_wt_max[0, 3]
            row[4] = all_wt_max[0, 4]

        rows.append(row)

    # cell2mat over p(:,1). The (N-1)-th cell was never assigned and MATLAB drops it; here it
    # was simply never appended. Same result; the row count is asserted by the gate.
    if not rows:
        return np.zeros((0, 5), dtype=np.float64)
    p: F64 = np.vstack(rows)
    return p


def _b17_predicates(row: F64, d_filteredsignal: F64) -> tuple[bool, bool]:
    """The two negations the B17 entry and continue tests are built from.

    ``a = not(p is a valid local minimum)``, ``b = not(p is a valid local maximum)``. At most
    one underlying test can hold, so ``a`` and ``b`` are never both false -- which makes ``and``
    and ``xor`` complementary. ``d_filteredsignal(p-1)``/``(p+1)`` are not bounds-checked in
    MATLAB (a P peak at sample 1 or near the end indexes off the edge); transcribed through
    :func:`_at`.
    """
    p = int(row[0])
    before = _at(d_filteredsignal, p - 1)
    after = _at(d_filteredsignal, p + 1)
    a = not (before < 0 and after >= 0)
    b = not (before > 0 and after <= 0)
    return a, b


def _b17_entry(row: F64, d_filteredsignal: F64, on_i: float) -> bool:
    """``and(A, B) || p <= on(i)`` -- true when the candidate is **not** an extremum."""
    a, b = _b17_predicates(row, d_filteredsignal)
    return (a and b) or bool(row[0] <= on_i)


def _b17_continue(row: F64, d_filteredsignal: F64, on_i: float) -> bool:
    """``xor(A, B) && p >= on(i)`` -- true only while the candidate is an extremum.

    The exact opposite of the entry test, which is why the loop body runs on 0 of 3230 corpus
    beats. The ``xor`` branch is the behaviour in both production modes; see
    :func:`_b17_continue_matches_entry`.
    """
    a, b = _b17_predicates(row, d_filteredsignal)
    if _b17_continue_matches_entry():
        return (a and b) or bool(row[0] <= on_i)
    return (a != b) and bool(row[0] >= on_i)  # `xor(a, b) && p >= on`


# --------------------------------------------------------------------------------------
# search_p.
# --------------------------------------------------------------------------------------


def _search_p(filteredsignal: F64, wt_max: F64, samplerate: float, take_wt_max: float) -> F64:
    """Place the P peak, given the winning wavelet extremum.

    The parameter keeps its MATLAB name, which is a lie: both call sites pass ``replaced_signal``.
    ``take_wt_max = 1`` (default) returns the wavelet maximum verbatim; ``0`` refines it to the
    extremum of the blanked signal within +-``p_width``.

    Returns a 5-vector: 1 = P-peak sample, 2 = signal value, 3 = +-1 identifier, 4 = on, 5 = off.
    """
    p_width = int(mround(0.1 * samplerate / 4))
    p: F64 = np.zeros(5, dtype=np.float64)
    p[2] = wt_max[2]
    p[3] = wt_max[3]
    p[4] = wt_max[4]

    if take_wt_max == 1:
        p[0] = wt_max[0]
        p[1] = _at(filteredsignal, int(p[0]))
        return p

    w = int(wt_max[0])
    n = int(filteredsignal.size)
    sgn = np.sign(wt_max[2])

    if w != 0 and sgn == 1:  # maximum
        p[0] = _clip_extremum(filteredsignal, w, p_width, n, take_max=True)
        p[1] = _at(filteredsignal, int(p[0]))  # throws when B46 went non-positive
    elif w != 0 and sgn == -1:  # minimum
        p[0] = _clip_extremum(filteredsignal, w, p_width, n, take_max=False)
        p[1] = _at(filteredsignal, int(p[0]))
    elif w == 0:
        # Provably dead: the ``all_wt_max(1,1) ~= 0`` guard precedes the only reachable call
        # site, and the other site sits inside B17's dead retry loop. Two independent reasons.
        p[0] = mround((p[4] - p[3]) / 2) + p[3]

    return p


def _clip_extremum(filteredsignal: F64, w: int, p_width: int, n: int, *, take_max: bool) -> float:
    """The +-``p_width`` search, and its three-way clip.

    The two arms are mirror images (``max`` vs ``min``) and deliberately not fused: B46 and B47
    must be re-introduced in both, and the ``min`` crash door is unreachable, so only the
    ``max`` one is ever proved. A fused implementation would hide that asymmetry.
    """
    pick = np.argmax if take_max else np.argmin

    left_clips = (w - p_width < 1) if _b47_clip_guard_inclusive() else (w - p_width < 0)

    if left_clips:
        # The window starts at sample 1, so the extremum's absolute position IS ``idx``.
        seg = _window(filteredsignal, 1, w + p_width)
        idx = int(pick(seg)) + 1
        if _b46_search_p_clip():
            return float(idx)  # fixed: the window began at 1
        # Verbatim: 2*w - p_width + idx - 1. Wrong, and for a small enough ``w`` it goes
        # non-positive, which makes the later read throw.
        return float(w - abs(w - p_width) + idx - 1)

    if w + p_width > n:  # the RIGHT clip. Reconstruction is CORRECT here.
        seg = _window(filteredsignal, w - p_width, n)
        idx = int(pick(seg)) + 1
        return float(w - p_width + idx - 1)

    # The interior case -- and the door B47 opens: when ``w - p_width == 0`` the strict ``< 0``
    # above is FALSE, so control lands HERE and ``_window(.., 0, ..)`` throws, exactly as
    # MATLAB's ``filteredsignal(0 : 2*p_width)`` does.
    seg = _window(filteredsignal, w - p_width, w + p_width)
    idx = int(pick(seg)) + 1
    return float(w - p_width + idx - 1)


# --------------------------------------------------------------------------------------
# The rolling 50-beat template.
# --------------------------------------------------------------------------------------


def _templates(p: F64, fptp: F64, fpt: F64, sum_sig: F64, samplerate: float, n_signal: int) -> F64:
    """Delineate P onset/offset against a rolling 50-beat template.

    ``numberit = ceil(length(p)/50)``, and ``length`` on a matrix is ``max(size)``, not the row
    count -- so for fewer than 7 beats it is 5. Benign (``ceil(k/50) == 1`` for ``k <= 50``) but
    not a 1:1 transliteration; ``p.shape[0]`` would be right for the wrong reason. Transcribed.
    """
    segmint = int(mround(0.1 * samplerate / 2 * 3))  # 150 ms
    length_p = max(p.shape) if p.size else 0  # MATLAB length, i.e. max(size)
    numberit = int(np.ceil(length_p / _NUMBEROFWAVES)) if length_p else 0

    for a in range(1, numberit + 1):
        local_fpt = fpt[1:-1, :]
        lo = (numberit - 1) * _NUMBEROFWAVES if a == numberit else (a - 1) * _NUMBEROFWAVES
        hi = p.shape[0] if a == numberit else a * _NUMBEROFWAVES
        p_pos: F64 = p[lo:hi, :].copy()
        local_fpt = local_fpt[lo:hi, :]

        sp = int(p_pos.shape[0])
        if sp <= 1:
            # A block holding exactly ONE beat is SILENTLY SKIPPED -- no template, no
            # delineation, and that beat keeps Pon = Poff = 0. Those zeros then poison the
            # extrapolation medians (S - 0 is an enormous outlier), corrupting the FIRST and
            # LAST beats' P waves for the whole record.
            #
            # NO ``fixed`` ARM. The block body needs sp > 1 (``mahal`` on a one-row score has no
            # covariance), so "correcting" the guard would invent an algorithm rather than
            # repair one. Replicate, document, do not guess. Reached by 0 of 1849 corpus leads.
            continue

        segments_pos = _segment_block(p, p_pos, sum_sig, sp, segmint)
        thresh_minus, thresh_plus, _ = _template_block(segments_pos, segmint, samplerate)
        p_pos = _delineate_block(
            p_pos,
            local_fpt,
            segments_pos,
            segmint,
            thresh_minus,
            thresh_plus,
            samplerate,
            n_signal,
        )
        fptp = _fill_fptp(fptp, p_pos)

    return fptp


def _segment_block(p: F64, p_pos: F64, sum_sig: F64, sp: int, segmint: int) -> F64:
    """Cut a +-``segmint`` window of ``sum_sig`` around each P peak."""
    n = int(sum_sig.size)
    segments_pos: F64 = np.zeros((sp, 2 * segmint + 1), dtype=np.float64)

    for i in range(1, sp + 1):
        centre = int(p_pos[i - 1, 0])
        if centre - segmint <= 0:  # the LEFT pad. Live; 0 of 1849 leads reach it.
            d = int(abs(centre - segmint))
            segments_pos[i - 1, : d + 1] = _at(sum_sig, d + 1)
            segments_pos[i - 1, d + 1 :] = _window(sum_sig, 1, centre + segmint)
            continue

        # B18: the CONDITION reads the global ``p``, the BODY reads block-local ``p_pos``. In
        # block a>1 the global p(i,1) is an EARLY beat, so this is false where it should be true
        # and control falls to the else below (badsubscript) instead of subsassigndimmismatch.
        # It cannot change a number; see _b18_block_local.
        probe = p_pos if _b18_block_local() else p
        if int(probe[i - 1, 0]) + segmint > n:
            d = int(probe[i - 1, 0]) + segmint - n
            # The RHS ``sum_sig(centre-segmint : end)`` is STRICTLY SHORTER than the 2*segmint+1
            # LHS whenever this branch is genuinely taken, so it ALWAYS throws
            # MATLAB:subsassigndimmismatch and the next line is dead code behind it.
            #
            # NO ``fixed`` ARM. ``segments_pos(i, d+1:end) = sum_sig(d)`` is incoherent on both
            # sides (it should be sum_sig's LAST value, and the ranges are wrong either way).
            # Replicate the throw.
            rhs = _window(sum_sig, centre - segmint, n)
            width = segments_pos.shape[1]
            if rhs.size != width:
                raise MatlabValueError(
                    "MATLAB:subsassigndimmismatch",
                    f"Unable to perform assignment because the size of the left side is "
                    f"1-by-{width} and the size of the right side is 1-by-{rhs.size}.",
                )
            segments_pos[i - 1, :] = rhs
            segments_pos[i - 1, d:] = _at(sum_sig, d)  # unreachable; d==0 also throws
            continue

        # The interior case -- and where B18 sends the beat that should have gone above.
        # ``_window`` throws MATLAB:badsubscript, which is the whole of B18's effect.
        segments_pos[i - 1, :] = _window(sum_sig, centre - segmint, centre + segmint)

    return segments_pos


def _template_block(segments_pos: F64, segmint: int, samplerate: float) -> tuple[float, float, F64]:
    """Build the template, drop outliers by PCA + Mahalanobis, set the thresholds.

    ``mahal`` on a zero-variance score does not throw -- it returns all-NaN, which
    :func:`~ecgdeli.compat.mpca_mahal`'s ``0/0`` reproduces. The dead lead dies four lines
    later, on an empty ``cumsum`` -- see B47.
    """
    tsqreduced = mpca_mahal(np.abs(segments_pos))
    with np.errstate(invalid="ignore"):
        acc = tsqreduced <= (np.mean(tsqreduced) + mstd(tsqreduced))
    segments_fil: F64 = np.abs(segments_pos[acc, :])
    # MATLAB's ``mean`` reduces along the first NON-SINGLETON dimension, so a one-row
    # ``segments_fil`` collapses to a SCALAR and later throws. ``axis=0`` is immune to that
    # crash and would silently return an FPT where MATLAB dies. See compat.mmean_rows.
    mean_seg: F64 = mmean_rows(segments_fil)

    with np.errstate(invalid="ignore", divide="ignore"):
        total = np.sum(np.abs(mean_seg))
        template_distribution: F64 = np.cumsum(np.abs(mean_seg).ravel()) / total

    pon_template = _find_first(template_distribution >= _PON_FRACTION)
    poff_template = _find_first(template_distribution >= _POFF_FRACTION)

    # THE GUARDS THAT CANNOT FIRE (B47). When the template is degenerate the two finds above
    # return EMPTY, and ``if [] >= segmint-1`` is ``if []``, which MATLAB evaluates as FALSE --
    # so the guards written to catch a degenerate template are unreachable on one, and the
    # 50 ms fallbacks below them are dead code.
    fifty = int(mround(50e-3 * samplerate))
    if _b47_clip_guard_inclusive():
        if pon_template is None or pon_template >= segmint - 1:
            pon_template = segmint - fifty
        if poff_template is None or poff_template <= segmint + 1:
            poff_template = segmint + fifty
    else:
        if pon_template is not None and pon_template >= segmint - 1:
            pon_template = segmint - fifty
        if poff_template is not None and poff_template <= segmint + 1:
            poff_template = segmint + fifty

    flat: F64 = np.abs(mean_seg).ravel()
    # When pon/poff are still empty these are 1x0, and the ``(end)`` below throws -- which is
    # what actually kills a dead lead. ``_mrange`` models MATLAB's ``a:[]`` -> ``1x0``.
    area_pwavetemp_plus = np.cumsum(flat[_mrange(segmint + 2, poff_template)])
    area_plus = np.cumsum(flat[segmint + 1 :])
    area_pwavetemp_minus = np.cumsum(flat[_mrange(pon_template or 1, segmint - 1)])
    if pon_template is None:
        area_pwavetemp_minus = np.zeros(0, dtype=np.float64)  # MATLAB's []:segmint-1 is 1x0
    area_minus = np.cumsum(flat[: segmint - 1])

    thresh_minus = _at(area_pwavetemp_minus, area_pwavetemp_minus.size) / _at(
        area_minus, area_minus.size
    )  # (end) on an empty cumsum throws MATLAB:badsubscript
    thresh_plus = _at(area_pwavetemp_plus, area_pwavetemp_plus.size) / _at(
        area_plus, area_plus.size
    )
    return thresh_minus, thresh_plus, mean_seg


def _delineate_block(
    p_pos: F64,
    local_fpt: F64,
    segments_pos: F64,
    segmint: int,
    thresh_minus: float,
    thresh_plus: float,
    samplerate: float,
    n_signal: int,
) -> F64:
    """Place P onset and offset for every beat in the block.

    Onset comes from the "minus" half of the window (before the peak), offset from the "plus"
    half; each is estimated by a cumulative-energy fraction then snapped to the nearest
    inflection point. The snapping is where B45 lives: the energy index and the inflection index
    are in different coordinate systems and one formula is applied to both. See
    :func:`_b45_align_index_spaces`.
    """
    out: F64 = np.zeros((p_pos.shape[0], 7), dtype=np.float64)
    out[:, :5] = p_pos
    fix45 = _b45_align_index_spaces()

    for i in range(1, out.shape[0] + 1):
        seg = segments_pos[i - 1, :]
        centre = int(out[i - 1, 0])

        minus = np.abs(seg[:segmint])  # columns 1 .. segmint
        plus = np.abs(seg[segmint + 1 :])  # columns segmint+2 .. end
        area_wave_minus = np.cumsum(minus)
        area_wave_plus = np.cumsum(plus)
        d_minus = np.diff(minus)
        d_plus = np.diff(plus)

        # ---- P onset.
        target = area_wave_minus[-1] - thresh_minus * area_wave_minus[-1]
        area_pon = _find_first(area_wave_minus >= target)
        infl_minus: Idx = np.flatnonzero((d_minus[:-1] >= 0) & (d_minus[1:] < 0)) + 1

        base = centre - segmint
        if infl_minus.size:
            if fix45:
                # fixed: compare like with like. An inflection index k is the absolute sample
                # base + k; an area index m is base + m - 1.
                k = int(dsearchn(infl_minus, np.array([float((area_pon or 1) - 1)]))[0])
                out[i - 1, 5] = base + infl_minus[k - 1]
            else:
                k = int(dsearchn(infl_minus, np.array([float(area_pon or 0)]))[0])
                out[i - 1, 5] = base + infl_minus[k - 1]  # CORRECT, by accident
        else:
            m = area_pon or 0
            out[i - 1, 5] = base + m - 1 if fix45 else base + m  # ONE LATE

        # ---- P offset.
        area_poff = _find_first(area_wave_plus >= thresh_plus * area_wave_plus[-1])
        infl_plus: Idx = np.flatnonzero((d_plus[:-1] >= 0) & (d_plus[1:] < 0)) + 1

        if infl_plus.size:
            if fix45:
                # An inflection index k is the absolute sample centre + k + 1; an area index m
                # is centre + m. Compare in the shared space, then convert back.
                k = int(dsearchn(infl_plus + 1, np.array([float(area_poff or 1)]))[0])
                out[i - 1, 6] = centre + infl_plus[k - 1] + 1
            else:
                k = int(dsearchn(infl_plus, np.array([float(area_poff or 0)]))[0])
                out[i - 1, 6] = centre + infl_plus[k - 1]  # B45: ONE EARLY (696/708 beats)
        else:
            out[i - 1, 6] = centre + (area_poff or 0)  # correct

        # ---- clamps.
        if out[i - 1, 5] < 1:
            out[i - 1, 5] = 1
        if out[i - 1, 6] > n_signal:
            # B16: clamp writes column 6 (P onset) where column 7 (P offset) was meant.
            out[i - 1, _b16_clamp_column() - 1] = n_signal
        if out[i - 1, 6] > local_fpt[i - 1, 4]:  # P offset must precede Q
            out[i - 1, 6] = local_fpt[i - 1, 4] - mround(30e-3 * samplerate)

    return out


def _fill_fptp(fptp: F64, p_pos: F64) -> F64:
    """Write this block's onsets and offsets back into ``FPTp``.

    Matches by P-peak VALUE (``find(FPTp(:,2) == p_pos(i,1))``) against the global ``FPTp``
    column, not by row index -- so two beats anywhere in the record that share a P-peak sample
    cross-clobber each other's onset and offset. Transcribed literally; on real data the peaks
    are distinct, so the corpus cannot see it. The 4th column grown here is dead (sliced away
    later), but reproducing the growth keeps the intermediate array shape faithful.
    """
    if fptp.shape[1] == 3:  # grows it on first assignment
        fptp = np.hstack([fptp, np.zeros((fptp.shape[0], 1), dtype=np.float64)])
    for i in range(1, p_pos.shape[0] + 1):
        indpos: Idx = np.flatnonzero(fptp[:, 1] == p_pos[i - 1, 0])  # BY VALUE
        fptp[indpos, 0] = p_pos[i - 1, 5]
        fptp[indpos, 2] = p_pos[i - 1, 6]
        fptp[indpos, 3] = 3.0  # chkvar, written and never read
    return fptp


# --------------------------------------------------------------------------------------
# The first and last beats.
# --------------------------------------------------------------------------------------


def _extrapolate_ends(fpt: F64, fptp: F64) -> F64:
    """Infer the first and last beats' P waves from the median of all the others.

    The search loop never touches the first or last beat, so both are inferred from the median
    P-to-S offsets of the middle beats; the anchor is column 7 (S), not the R peak.

    A skipped template block (``sp <= 1``) leaves its beats at ``Pon = Poff = 0``, and those
    zeros enter these medians as enormous outliers -- so one skipped block corrupts the P waves
    at both ends of the record. When every block is skipped the medians are NaN, ``round(NaN)``
    is NaN, and ``NaN < 0`` is FALSE, so the else arm writes NaN into ``FPT(1, 1:3)``. Not a
    throw.
    """
    fpt[1:-1, 0:3] = fptp[:, 0:3]

    s_mid = fpt[1:-1, 6]
    medpr = mround(mmedian(s_mid - fpt[1:-1, 1]))  # S - Ppeak
    medpron = mround(mmedian(s_mid - fpt[1:-1, 0]))  # S - Pon
    medproff = mround(mmedian(s_mid - fpt[1:-1, 2]))  # S - Poff

    if fpt[0, 6] - medpron < 0:  # NaN < 0 is FALSE -> the else arm.
        fpt[0, 0] = 1
        fpt[0, 1] = 2
        fpt[0, 2] = 3
    else:
        fpt[0, 0] = fpt[0, 6] - medpron
        fpt[0, 1] = fpt[0, 6] - medpr
        fpt[0, 2] = fpt[0, 6] - medproff

    # The last beat gets NO ``< 0`` guard -- the asymmetry is in the source.
    fpt[-1, 0] = fpt[-1, 6] - medpron
    fpt[-1, 1] = fpt[-1, 6] - medpr
    fpt[-1, 2] = fpt[-1, 6] - medproff

    print("Done")
    return fpt
