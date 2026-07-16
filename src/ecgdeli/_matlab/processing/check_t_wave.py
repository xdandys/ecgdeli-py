"""Port of ``ECG_Processing/Check_T_Wave.m``.

Re-check the T-wave positions of an already-delineated FPT. Structurally a stripped-down
``T_Detection``: the same Remove_PQRS -> band-pass -> double-baseline prefilter, bidirectional
``rbio3.3`` SWT, Poincare polarity vote, a T-peak refinement loop and a cumulative-energy
delineation. Nothing in ECGdeli calls it -- an off-the-hot-path leaf.

Reads FPT columns 6 (R peak), 7 (S peak), 8 (QRS offset) and 11 (the existing T peak, used as
the coarse ``TPOS_vector``). Writes columns 9 (L point), 10 (T onset), 11 (T peak), 12
(T offset). Row count never changes -- except the ``< 3`` beats early return, which yields an
empty FPT (a documented non-crash).

Registered defects, with fidelity toggles:

- **B9 twin:** the polarity-vote loop indexes ``TPOS_vector(i)`` with the bare loop counter
  instead of ``TPOS_vector(Ind_QRS_normal(i))``; the rhythmically-normal selection survives only
  as a count. ``fixed`` repairs the leaf read (mirroring ``t_detection._t_type``); here the
  repair is unambiguous.
- **B14:** two ~10-line blocks are unreachable -- ``isempty(I_ext2) && ~all(Dy_wave(I_ext2)<0)``
  is a contradiction, since ``all([])`` is ``true`` in MATLAB. Transliterated faithfully so the
  branch tally sees them; never fires. Do not "fix" them.
- **B20:** a misplaced parenthesis, ``round(k*(FPT(:,10)+(1-k)*FPT(:,7)))``, in the S-wave
  L-point arm; the T-onset+QRS-offset and T-onset+R arms group it correctly. ``fixed`` restores
  the intended grouping.
- **E27:** the Poincare score's ``*1/sqrt(2)*`` is a division; inherited from
  :func:`~ecgdeli._matlab.processing._shared.poincare_score`.

A reader must not:

- **Fuse the two ``_tpeak`` polarity arms.** They mirror each other, but ``max``/``min`` and
  ``<``/``>`` swap with the polarity, and the dead B14 block must stay per arm so the branch
  tally counts both.
- **Make ``Dx`` a matrix.** Unlike ``T_Detection``, this file retains only wavelet level ``x``, a
  single vector; every ``Dx(k)`` here is a 1-D index.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabIndexError, MatlabValueError
from ecgdeli._fidelity import strict_matlab
from ecgdeli._matlab.filtering.ecg_baseline_removal import ECG_Baseline_Removal
from ecgdeli._matlab.filtering.ecg_high_low_filter import ECG_High_Low_Filter
from ecgdeli._matlab.processing._shared import poincare_score
from ecgdeli._matlab.processing.remove_pqrs import Remove_PQRS
from ecgdeli.compat import (
    F64,
    Idx,
    mfindpeaks,
    mmedian,
    mquantile,
    mround,
    msort,
    mstd,
    mswt,
    wextend_sp0,
)

#: The cumulative-energy fraction that fixes T onset and (mirrored) T offset.
_THRESHOLD_DISTRIBUTION_ON = 0.3
_THRESHOLD_DISTRIBUTION_OFF = 0.3


def _b9_use_selection() -> bool:
    """B9 twin: index ``TPOS_vector`` by ``Ind_QRS_normal(i)``, not the loop counter."""
    return not strict_matlab()


def _b20_fixed_paren() -> bool:
    """B20: ``matlab`` keeps the misplaced parenthesis; ``fixed`` restores the correct grouping."""
    return not strict_matlab()


def Check_T_Wave(signal: ArrayLike, samplerate: float, FPT: ArrayLike, *varargin: object) -> F64:
    """Re-delineate the T wave, rewriting FPT columns 9-12.

    Args:
        signal: One ECG lead. A row vector is accepted; a matrix is rejected.
        samplerate: Hz.
        FPT: The N x 13 fiducial point table, **1-based**, with columns 6-8 and the coarse
            T peak (column 11) already filled.
        *varargin: accepted and **ignored** -- the header documents a 0.1 s vicinity, but the
            body never reads it (the windows are hard-coded at 140 ms / 75 ms).

    Returns:
        The table with columns 9-12 rewritten -- **or an empty array** when fewer than three
        beats are present.

    Raises:
        MatlabValueError: the signal is not a vector.
        MatlabIndexError: a window index running past the signal (MATLAB's ``badsubscript``).
    """
    del varargin  # documented, never read

    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim > 1 and min(sig.shape) != 1:
        raise MatlabValueError("", "The input ECG signal must be a vector!")
    sig = sig.ravel()
    fpt = np.array(FPT, dtype=np.float64, copy=True)
    if fpt.ndim == 1:
        fpt = fpt[np.newaxis, :]

    if fpt.shape[0] < 3:  # a non-crash: warn and hand back an EMPTY table.
        print("Warning: Too little QRS complexes were detected. Returning an empty FPT table")
        return np.zeros((0, 0))

    n_beats = fpt.shape[0]

    signal_f = _prefilter(sig, samplerate, fpt)

    Dx = _wavelet(signal_f, samplerate)
    _, locs = mfindpeaks(np.abs(Dx))  # 1-based positions of |Dx| peaks.
    TPOS_vector = fpt[:, 10].copy()  # the existing T peak (column 11).

    T_type = _t_type(Dx, signal_f, fpt, TPOS_vector, samplerate, n_beats)

    TPEAK_vector, TON_vector, TOFF_vector = _tpeak(
        Dx, fpt, TPOS_vector, T_type, samplerate, signal_f.size, n_beats
    )

    TON_vector, TOFF_vector = _delineate(
        Dx, locs, fpt, TPEAK_vector, TON_vector, TOFF_vector, samplerate, signal_f.size, n_beats
    )

    return _place_l_point(fpt, TON_vector, TPEAK_vector, TOFF_vector, signal_f.size)


# --------------------------------------------------------------------------------------
# Band-pass, two baseline passes (the second over the baseline), then blank PQRS.
# --------------------------------------------------------------------------------------


def _prefilter(sig: F64, samplerate: float, fpt: F64) -> F64:
    """Returns the filtered, PQRS-blanked signal.

    The second baseline pass runs over the 750 ms baseline, not the signal -- the same self-feed
    replicated in ``t_detection._prefilter``. Note the order differs from ``T_Detection``: this
    function filters *first* and blanks the PQRS complexes *last*.
    """
    signal = ECG_High_Low_Filter(sig, samplerate, 0.3, 20, "B")
    _, baseline = ECG_Baseline_Removal(signal, samplerate, 750e-3, 0.75)
    _, baseline = ECG_Baseline_Removal(baseline, samplerate, 2, 0.75)  # NOT `signal`.
    signal = np.asarray(signal, dtype=np.float64).ravel() - np.asarray(baseline).ravel()
    replaced, _ = Remove_PQRS(signal, samplerate, fpt)
    return np.asarray(replaced, dtype=np.float64).ravel()


# --------------------------------------------------------------------------------------
# Bidirectional rbio3.3 SWT, level x only (a 1-D Dx).
# --------------------------------------------------------------------------------------


def _wavelet(signal: F64, samplerate: float) -> F64:
    """Returns the 1-D detail ``Dx`` at level ``x = max(round(log2(fs/2/7)), 1)``.

    Two differences from ``t_detection._wavelet``, both faithful to the source:

    * The extension length is a bare ``2^ceil(log2(n))`` -- there is **no** "an exact power of
      two is bumped to the next" step, so a power-of-two-length signal is not extended at all.
    * Only level ``x`` is kept, so ``Dx`` is a vector, not an ``(n, x)`` matrix.
    """
    x = int(mround(np.log2(samplerate / 2 / 7)))
    if x < 1:
        x = 1

    n = signal.size
    length_ext = int(2 ** np.ceil(np.log2(n)))  # bare next power of two.
    l1 = (length_ext - n) // 2
    l2 = length_ext - n - l1

    ecg_w = wextend_sp0(signal, l1, "r")  # right first...
    ecg_w = wextend_sp0(ecg_w, l2, "l")  # ...then left -> [l2 | n | l1].

    _, swd1 = mswt(ecg_w, x, "rbio3.3")
    Dx1 = swd1[x - 1][l2 : length_ext - l1]  # level x, cropped back to n.

    _, swd2 = mswt(ecg_w[::-1], x, "rbio3.3")  # time-reversed pass.
    Dx2 = swd2[x - 1][::-1][l2 : length_ext - l1]  # un-reverse, then crop.

    Dx: F64 = -(Dx1 + Dx2)
    return np.asarray(Dx, dtype=np.float64)


# --------------------------------------------------------------------------------------
# The dominant T polarity, +1 / -1 / (or NaN).
# --------------------------------------------------------------------------------------


def _t_type(
    Dx: F64, signal: F64, fpt: F64, TPOS_vector: F64, samplerate: float, n_beats: int
) -> float:
    """The dominant T polarity.

    PARITY(B9 twin): the loop runs ``for i = 1:length(Ind_QRS_normal)`` and then reads
    ``TPOS_vector(i)`` with the loop counter, discarding the ``Ind_QRS_normal`` selection.
    ``fixed`` reads ``TPOS_vector(Ind_QRS_normal(i))``.

    The ``isempty(MP_plus)||isempty(MP_minus)`` guard rescues nothing when ``MP`` is empty (B23:
    the fallback ``median(MP(:,1))`` is NaN again), so ``T_type`` can still come out NaN, and
    ``NaN > 0`` is false downstream. Replicated as written.
    """
    # GLOBAL window widths -- scalars, not recomputed per beat inside this loop.
    L_width = int(
        mround(float(np.mean(np.abs(TPOS_vector[:-1] - fpt[:-1, 5]))) + 25e-3 * samplerate)
    )
    R_width = int(mround(0.5 * float(np.mean(np.abs(fpt[1:-1, 5] - TPOS_vector[:-2])))))

    RR = np.diff(fpt[:, 5])
    X = np.column_stack([RR[:-1], RR[1:]]) if RR.size >= 2 else np.zeros((0, 2))
    SCORE = poincare_score(X) if X.size else X  # E27: division by sqrt(2).
    D1 = np.abs(SCORE[:, 0])
    Thl1 = 2.5 * float(mstd(D1))
    index = (SCORE[:, 0] >= -Thl1) & (SCORE[:, 1] <= 0)
    Ind_QRS_normal: Idx = (np.flatnonzero(index) + 2).astype(np.intp)  # find(index)+1.
    Ind_QRS_normal = Ind_QRS_normal[1:-1]  # the (2:end-1) trim -> may EMPTY it.

    n_sel = Ind_QRS_normal.size
    MP: F64 = np.zeros((n_sel, 2))
    for i in range(1, n_sel + 1):
        # PARITY(B9 twin): reads TPOS_vector(i) by the loop counter; `fixed` selects it.
        b = int(Ind_QRS_normal[i - 1]) if _b9_use_selection() else i
        tpos = int(TPOS_vector[b - 1])
        if tpos - L_width < 1 or tpos + R_width > signal.size:
            continue  # the skipped row stays [0, 0] and still enters the quantiles.
        w = Dx[tpos - L_width - 1 : tpos + R_width]
        MP[i - 1, :] = [w.max(), w.min()]

    Th11 = mquantile(MP[:, 0], 0.25)
    Th12 = mquantile(MP[:, 0], 0.75)
    Th21 = mquantile(MP[:, 1], 0.25)
    Th22 = mquantile(MP[:, 1], 0.75)
    MP_plus = MP[(MP[:, 0] >= Th11) & (MP[:, 0] <= Th12), 0]
    MP_minus = MP[(MP[:, 1] >= Th21) & (MP[:, 1] <= Th22), 1]
    if MP_plus.size == 0 or MP_minus.size == 0:
        T_type = float(np.sign(mmedian(MP[:, 0]) + mmedian(MP[:, 1])))
    else:
        T_type = float(np.sign(mmedian(MP_plus) + mmedian(MP_minus)))
    return T_type


# --------------------------------------------------------------------------------------
# Refine each coarse T position to a real peak, per polarity.
# --------------------------------------------------------------------------------------


def _tpeak(
    Dx: F64,
    fpt: F64,
    TPOS_vector: F64,
    T_type: float,
    samplerate: float,
    n_signal: int,
    n_beats: int,
) -> tuple[F64, F64, F64]:
    """Returns ``(TPEAK_vector, TON_vector, TOFF_vector)``.

    ``TON``/``TOFF`` are only *seeded* here (the out-of-range fallback); the real onset/offset are
    written by :func:`_delineate`. Both arms carry the dead B14 block.
    """
    TPEAK_vector: F64 = np.zeros(n_beats)
    TON_vector: F64 = np.zeros(n_beats)
    TOFF_vector: F64 = np.zeros(n_beats)
    w140 = int(mround(140e-3 * samplerate))

    for i in range(1, n_beats):  # `for i = 1:size(FPT,1)-1`.
        tpos = int(TPOS_vector[i - 1])
        L_width = int(mround(TPOS_vector[i - 1] - fpt[i - 1, 5] - 25e-3 * samplerate))
        R_width = int(mround(0.5 * (fpt[i, 5] - TPOS_vector[i - 1])))

        if tpos - L_width < 1 or tpos + R_width > n_signal:
            TPEAK_vector[i - 1] = TPOS_vector[i - 1]
            TON_vector[i - 1] = fpt[i - 1, 5] + 2
            TOFF_vector[i - 1] = TPOS_vector[i - 1] + 1
            continue

        Dy_wave = Dx[tpos - L_width - 1 : tpos + R_width]
        _, I_ext = mfindpeaks(np.abs(Dy_wave))  # 1-based into Dy_wave.
        if I_ext.size == 0:
            TPEAK_vector[i - 1] = TPOS_vector[i - 1]
            continue

        amplitude, order = msort(Dy_wave[I_ext - 1])  # ascending; order 1-based into I_ext.
        I_ext_sorted = I_ext[order - 1]  # MATLAB `I_ext(index)`.
        pos2 = (I_ext_sorted >= L_width - w140) & (I_ext_sorted <= L_width + w140)
        I_ext2 = I_ext_sorted[pos2]  # == I_ext(index(pos2)).

        positive = T_type > 0  # NaN > 0 is False.
        tpeak_rel = _tpeak_pick(
            Dy_wave, I_ext, I_ext_sorted, amplitude, order, pos2, I_ext2, L_width, positive
        )
        TPEAK_vector[i - 1] = tpeak_rel + TPOS_vector[i - 1]

    return TPEAK_vector, TON_vector, TOFF_vector


def _tpeak_pick(
    Dy_wave: F64,
    I_ext: Idx,
    I_ext_sorted: Idx,
    amplitude: F64,
    order: Idx,
    pos2: np.ndarray,
    I_ext2: Idx,
    L_width: int,
    positive: bool,
) -> float:
    """The window-relative offset (``... - L_width``) of the refined T peak.

    The two arms (positive, negative) are mirror images: the first B14 block is dead in both, the
    ``elseif`` fires when ``I_ext2`` is empty, and the ``else`` takes the strongest same-signed
    peak. Kept separate on purpose (see the module docstring).
    """
    center_val = float(Dy_wave[L_width - 1])  # `Dy_wave(L_width)`

    if positive:
        if I_ext2.size == 0 and not np.all(Dy_wave[I_ext2 - 1] < 0):  # B14 -- DEAD.
            pos_correction = I_ext[order[amplitude >= center_val] - 1] - L_width
            return _closest_to_zero(pos_correction)
        if I_ext2.size == 0 and np.all(Dy_wave[I_ext2 - 1] < 0):  # fires when empty.
            return _closest_to_zero(I_ext_sorted - L_width)
        a = int(np.argmax(Dy_wave[I_ext2 - 1]))
        return float(I_ext2[a] - L_width)
    else:
        if I_ext2.size == 0 and not np.all(Dy_wave[I_ext2 - 1] > 0):  # B14 -- DEAD.
            pos_correction = I_ext[order[amplitude <= center_val] - 1] - L_width
            return _closest_to_zero(pos_correction)
        if I_ext2.size == 0 and np.all(Dy_wave[I_ext2 - 1] > 0):  # fires when empty.
            return _closest_to_zero(I_ext_sorted - L_width)
        a = int(np.argmin(Dy_wave[I_ext2 - 1]))
        return float(I_ext2[a] - L_width)


def _closest_to_zero(pos_correction: Idx) -> float:
    """`min(abs(pos_correction))` then take that entry -- the offset nearest the coarse T peak."""
    a = int(np.argmin(np.abs(pos_correction)))
    return float(pos_correction[a])


# --------------------------------------------------------------------------------------
# Cumulative-energy onset/offset, snapped to the nearest |Dx| peak.
# --------------------------------------------------------------------------------------


def _delineate(
    Dx: F64,
    locs: Idx,
    fpt: F64,
    TPEAK_vector: F64,
    TON_vector: F64,
    TOFF_vector: F64,
    samplerate: float,
    n_signal: int,
    n_beats: int,
) -> tuple[F64, F64]:
    """Write the T onset and offset from the wavelet-energy cumulative distribution.

    Note the ``- 1`` at ``TPEAK - L_width - 1 + find(...)`` **is present**: this file converts
    window-relative to absolute correctly, unlike ``T_Detection`` (B11).
    """
    lo_pad = int(mround(75e-3 * samplerate))
    locs_f = locs.astype(np.float64)

    for i in range(1, n_beats):  # `for i = 1:size(FPT,1)-1`.
        tp = int(TPEAK_vector[i - 1])
        L_width = max(1, int(mround(TPEAK_vector[i - 1] - fpt[i - 1, 5] - 25e-3 * samplerate)))
        R_width = max(1, int(mround(0.5 * (fpt[i, 5] - TPEAK_vector[i - 1]))))

        Dy_density = np.abs(Dx[tp - L_width - 1 : tp + R_width])
        left = Dy_density[:L_width]
        right = Dy_density[L_width:]
        dist_L = np.cumsum(left / np.sum(left))
        dist_R = np.cumsum(right / np.sum(right))

        # ---- T onset ----
        ton = tp - L_width - 1 + _find_first(dist_L >= _THRESHOLD_DISTRIBUTION_ON)
        TON_vector[i - 1] = _snap(ton, locs, locs_f)
        if TON_vector[i - 1] <= fpt[i - 1, 5] + lo_pad:
            if tp + R_width > n_signal or tp - L_width < 1:
                TON_vector[i - 1] = fpt[i - 1, 5] + lo_pad + 1
            else:
                TON_vector[i - 1] = (
                    tp - L_width - 1 + _find_first(dist_L >= _THRESHOLD_DISTRIBUTION_ON)
                )

        # ---- T offset ----
        toff = tp + _find_first(dist_R >= 1 - _THRESHOLD_DISTRIBUTION_OFF)
        TOFF_vector[i - 1] = _snap(toff, locs, locs_f)
        if TOFF_vector[i - 1] >= fpt[i, 5] - lo_pad:
            if tp + R_width > n_signal or tp - L_width < 1:
                TOFF_vector[i - 1] = fpt[i, 5] - lo_pad - 1
            else:
                TOFF_vector[i - 1] = tp + _find_first(dist_R >= _THRESHOLD_DISTRIBUTION_OFF)

    return TON_vector, TOFF_vector


def _snap(value: float, locs: Idx, locs_f: F64) -> float:
    """Move ``value`` to the nearest ``|Dx|`` peak position in ``locs``."""
    pos = int(np.argmin(np.abs(value - locs_f)))  # MATLAB `[~,pos] = min(abs(value - locs))`
    return float(locs[pos])


def _find_first(mask: np.ndarray) -> int:
    """MATLAB ``find(mask, 1, 'first')`` -- the 1-based index of the first ``True``.

    An empty result means a dead (all-zero) window, where MATLAB's ``TON(i) = ... + []`` would
    itself error. Raise the same shape of failure rather than fabricate an index.
    """
    hit = np.flatnonzero(mask)
    if hit.size == 0:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            "In an assignment A(I) = B, the number of elements in B and I must be the same.",
        )
    return int(hit[0]) + 1


# --------------------------------------------------------------------------------------
# Write columns 10/11/12, the last-beat markers, and the L point (column 9).
# --------------------------------------------------------------------------------------


def _place_l_point(
    fpt: F64, TON_vector: F64, TPEAK_vector: F64, TOFF_vector: F64, n_signal: int
) -> F64:
    """Columns 10/11/12, then the L point in column 9.

    PARITY(B20): the S-wave arm is ``round(k*(FPT(:,10)+(1-k)*FPT(:,7)))`` -- the closing
    parenthesis one term too far right, so it computes ``round(k*Ton + k*(1-k)*S)`` instead of
    ``round(k*Ton + (1-k)*S)``. The other two arms get it right; ``fixed`` matches them.
    """
    fpt[:-1, 9] = TON_vector[:-1]
    fpt[:-1, 10] = TPEAK_vector[:-1]
    fpt[:-1, 11] = TOFF_vector[:-1]
    fpt[-1, 9] = n_signal - 2
    fpt[-1, 10] = n_signal - 1
    fpt[-1, 11] = n_signal

    ton, s, qrsoff, r = fpt[:, 9], fpt[:, 6], fpt[:, 7], fpt[:, 5]
    if np.all(fpt[:, 9] != 0) and np.all(fpt[:, 7] != 0):  # T onset + QRS offset.
        k = 0.5
        fpt[:, 8] = mround(k * ton + (1 - k) * qrsoff)
    elif np.all(fpt[:, 9] != 0) and np.all(fpt[:, 6] != 0):  # T onset + S wave.
        k = 0.55
        if _b20_fixed_paren():
            fpt[:, 8] = mround(k * ton + (1 - k) * s)  # fixed grouping
        else:
            fpt[:, 8] = mround(k * (ton + (1 - k) * s))  # PARITY(B20): misplaced paren
    else:  # T onset + R peak.
        k = 0.6
        fpt[:, 8] = mround(k * ton + (1 - k) * r)

    return fpt
