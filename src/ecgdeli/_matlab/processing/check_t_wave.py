"""Port of ``ECG_Processing/Check_T_Wave.m``.

Re-check the T-wave positions of an already-delineated FPT -- "especially useful after a
synchronization of channels" (the header). It is structurally a **stripped-down
``T_Detection``**: the same Remove_PQRS -> band-pass -> double-baseline prefilter, the same
bidirectional ``rbio3.3`` SWT, the same Poincare polarity vote, a T-peak refinement loop and a
cumulative-energy delineation. **Nothing in ECGdeli calls it** -- it is a public, off-the-hot-
path leaf, ported under D2.

Reads FPT columns **6** (R peak), **7** (S peak), **8** (QRS offset) and **11** (the *existing*
T peak, used as the coarse position ``TPOS_vector``). Writes columns **9** (L point), **10**
(T onset), **11** (T peak), **12** (T offset). Row count never changes -- except the ``< 3``
beats early return, which yields an **empty** FPT (`:60-64`), a documented non-crash.

Two registered defects live here, plus the B9 twin and the E27 line:

**B9 twin (`:131`)** -- the polarity-vote loop indexes ``TPOS_vector(i)`` with the bare loop
counter instead of ``TPOS_vector(Ind_QRS_normal(i))``, exactly as ``T_Detection.m:225`` does.
The rhythmically-normal selection survives only as a *count*. ``fixed`` repairs the leaf read,
mirroring ``t_detection._t_type``; here the loop body has only that one beat-indexed read, so
(unlike T_Detection's four-way residue) the repair is unambiguous.

**B14 (`:173`, `:191`)** -- two ~10-line blocks are **unreachable**: ``isempty(I_ext2) &&
~all(Dy_wave(I_ext2)<0)`` is a contradiction, because ``all([])`` is ``true`` in MATLAB, so
``~all(...)`` is ``false`` whenever ``I_ext2`` is empty -- which is exactly the case
``isempty(I_ext2)`` requires. Transliterated faithfully so the branch tally sees them; never
fires.

**B20 (`:268`)** -- a misplaced parenthesis: ``round(k*(FPT(:,10)+(1-k)*FPT(:,7)))`` in the
S-wave L-point arm, where ``:265``/``:271`` and ``T_Detection.m:529`` all write
``round(k*FPT(:,10)+(1-k)*FPT(:,7))``. ``fixed`` restores the intended grouping.

**E27** -- ``:124``'s ``*1/sqrt(2)*`` is a division; inherit
:func:`~ecgdeli._matlab.processing._shared.poincare_score`.

Things a reader will want to tidy, and must not
-----------------------------------------------

**Do not fuse the two ``_tpeak`` polarity arms.** The ``T_type > 0`` and ``else`` arms mirror
each other, but the ``max``/``min`` and the ``<``/``>`` swap with the polarity, and the dead
B14 block must stay *per arm* so the branch tally counts both -- a bug you have to re-introduce
deliberately is one that quietly stops being re-introduced.

**Keep ``Dx`` 1-D.** Unlike ``T_Detection``, this file retains **only wavelet level ``x``**
(`:97`), a single vector. Every ``Dx(k)`` here is a 1-D index; making it a matrix (as
``T_Detection`` does) would change the shape of every window.

**Do not "fix" the `:173/:191` dead blocks.** They are B14 -- replicate the contradiction.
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

#: `:212-213`. The cumulative-energy fraction that fixes T onset and (mirrored) T offset.
_THRESHOLD_DISTRIBUTION_ON = 0.3
_THRESHOLD_DISTRIBUTION_OFF = 0.3


def _b9_use_selection() -> bool:
    """B9 twin (`:131`): index ``TPOS_vector`` by ``Ind_QRS_normal(i)``, not the loop counter."""
    return not strict_matlab()


def _b20_fixed_paren() -> bool:
    """B20 (`:268`): ``matlab`` keeps the misplaced parenthesis; ``fixed`` restores ``:265``."""
    return not strict_matlab()


def Check_T_Wave(signal: ArrayLike, samplerate: float, FPT: ArrayLike, *varargin: object) -> F64:
    """``Check_T_Wave.m:47``: re-delineate the T wave, rewriting FPT columns 9-12.

    Args:
        signal: One ECG lead. A row vector is accepted; a matrix is rejected (`:55`).
        samplerate: Hz.
        FPT: The N x 13 fiducial point table, **1-based**, with columns 6-8 and the coarse
            T peak (column 11) already filled.
        *varargin: accepted and **ignored** -- the header documents a 0.1 s vicinity, but the
            body never reads it (the windows are hard-coded at 140 ms / 75 ms).

    Returns:
        The table with columns 9-12 rewritten -- **or an empty array** when fewer than three
        beats are present (`:60-64`).

    Raises:
        MatlabValueError: `:56`, the signal is not a vector.
        MatlabIndexError: a window index running past the signal (MATLAB's ``badsubscript``).
    """
    del varargin  # documented, never read (`:32-34` describe it; nothing uses it)

    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim > 1 and min(sig.shape) != 1:
        raise MatlabValueError("", "The input ECG signal must be a vector!")  # `:55-57`
    sig = sig.ravel()
    fpt = np.array(FPT, dtype=np.float64, copy=True)
    if fpt.ndim == 1:
        fpt = fpt[np.newaxis, :]

    if fpt.shape[0] < 3:  # `:60-64`. A non-crash: warn and hand back an EMPTY table.
        print("Warning: Too little QRS complexes were detected. Returning an empty FPT table")
        return np.zeros((0, 0))

    n_beats = fpt.shape[0]

    # `:66-77`.
    signal_f = _prefilter(sig, samplerate, fpt)

    # `:79-107`.
    Dx = _wavelet(signal_f, samplerate)
    _, locs = mfindpeaks(np.abs(Dx))  # `:107`. 1-based positions of |Dx| peaks.
    TPOS_vector = fpt[:, 10].copy()  # `:108`. The existing T peak (column 11).

    # `:111-148`.
    T_type = _t_type(Dx, signal_f, fpt, TPOS_vector, samplerate, n_beats)

    # `:150-208`.
    TPEAK_vector, TON_vector, TOFF_vector = _tpeak(
        Dx, fpt, TPOS_vector, T_type, samplerate, signal_f.size, n_beats
    )

    # `:210-251`.
    TON_vector, TOFF_vector = _delineate(
        Dx, locs, fpt, TPEAK_vector, TON_vector, TOFF_vector, samplerate, signal_f.size, n_beats
    )

    # `:253-272`.
    return _place_l_point(fpt, TON_vector, TPEAK_vector, TOFF_vector, signal_f.size)


# --------------------------------------------------------------------------------------
# `:66-77` -- band-pass, two baseline passes (the second over the baseline), then blank PQRS.
# --------------------------------------------------------------------------------------


def _prefilter(sig: F64, samplerate: float, fpt: F64) -> F64:
    """`:68-77`. Returns the filtered, PQRS-blanked signal.

    ``:72`` feeds ``baseline`` back into ``ECG_Baseline_Removal`` -- the second pass runs over
    the 750 ms baseline, not the signal -- exactly the self-feed replicated in
    ``t_detection._prefilter``. Note the order here differs from ``T_Detection``: this function
    filters *first* and blanks the PQRS complexes *last* (`:77`).
    """
    signal = ECG_High_Low_Filter(sig, samplerate, 0.3, 20, "B")  # `:68`
    _, baseline = ECG_Baseline_Removal(signal, samplerate, 750e-3, 0.75)  # `:69-70`
    _, baseline = ECG_Baseline_Removal(baseline, samplerate, 2, 0.75)  # `:71-72`. NOT `signal`.
    signal = np.asarray(signal, dtype=np.float64).ravel() - np.asarray(baseline).ravel()  # `:73`
    replaced, _ = Remove_PQRS(signal, samplerate, fpt)  # `:77`
    return np.asarray(replaced, dtype=np.float64).ravel()


# --------------------------------------------------------------------------------------
# `:79-105` -- bidirectional rbio3.3 SWT, level x only (a 1-D Dx).
# --------------------------------------------------------------------------------------


def _wavelet(signal: F64, samplerate: float) -> F64:
    """`:82-105`. Returns the 1-D detail ``Dx`` at level ``x = max(round(log2(fs/2/7)), 1)``.

    Two differences from ``t_detection._wavelet``, both faithful to the source:

    * The extension length is a bare ``2^ceil(log2(n))`` (`:88`) -- there is **no** "an exact
      power of two is bumped to the next" step, so a power-of-two-length signal is not
      extended at all.
    * Only level ``x`` is kept (`:97`), so ``Dx`` is a vector, not an ``(n, x)`` matrix.
    """
    x = int(mround(np.log2(samplerate / 2 / 7)))  # `:82`
    if x < 1:  # `:83-85`
        x = 1

    n = signal.size
    length_ext = int(2 ** np.ceil(np.log2(n)))  # `:88`. Bare next power of two.
    l1 = (length_ext - n) // 2  # `:89`
    l2 = length_ext - n - l1  # `:90`

    ecg_w = wextend_sp0(signal, l1, "r")  # `:91`. Right first...
    ecg_w = wextend_sp0(ecg_w, l2, "l")  # `:92`. ...then left -> [l2 | n | l1].

    _, swd1 = mswt(ecg_w, x, "rbio3.3")  # `:96`
    Dx1 = swd1[x - 1][l2 : length_ext - l1]  # `:97-98`. Level x, cropped back to n.

    _, swd2 = mswt(ecg_w[::-1], x, "rbio3.3")  # `:101`. Time-reversed pass.
    Dx2 = swd2[x - 1][::-1][l2 : length_ext - l1]  # `:102-104`. Un-reverse, then crop.

    Dx: F64 = -(Dx1 + Dx2)  # `:105`
    return np.asarray(Dx, dtype=np.float64)


# --------------------------------------------------------------------------------------
# `:111-148` -- the dominant T polarity, +1 / -1 / (or NaN).
# --------------------------------------------------------------------------------------


def _t_type(
    Dx: F64, signal: F64, fpt: F64, TPOS_vector: F64, samplerate: float, n_beats: int
) -> float:
    """`:113-148`. The dominant T polarity.

    PARITY(B9 twin): the `:131` loop runs ``for i = 1:length(Ind_QRS_normal)`` and then reads
    ``TPOS_vector(i)`` with the loop counter, discarding the ``Ind_QRS_normal`` selection --
    the same defect as ``T_Detection.m:225``. ``fixed`` reads
    ``TPOS_vector(Ind_QRS_normal(i))``.

    Unlike ``T_Detection``, this function *has* the ``isempty(MP_plus)||isempty(MP_minus)``
    guard (`:144`) -- but it rescues nothing when ``MP`` is empty (PARITY.md B23: the fallback
    ``median(MP(:,1))`` is NaN again), so ``T_type`` can still come out NaN, and ``NaN > 0`` is
    false downstream. Replicated as written; there is no B23 fix in this file to mirror.
    """
    # `:113-114`. GLOBAL window widths -- scalars, not recomputed per beat inside this loop.
    L_width = int(
        mround(float(np.mean(np.abs(TPOS_vector[:-1] - fpt[:-1, 5]))) + 25e-3 * samplerate)
    )
    R_width = int(mround(0.5 * float(np.mean(np.abs(fpt[1:-1, 5] - TPOS_vector[:-2])))))

    RR = np.diff(fpt[:, 5])  # `:121`
    X = np.column_stack([RR[:-1], RR[1:]]) if RR.size >= 2 else np.zeros((0, 2))  # `:122`
    SCORE = poincare_score(X) if X.size else X  # `:124`. E27: division by sqrt(2).
    D1 = np.abs(SCORE[:, 0])  # `:125`
    Thl1 = 2.5 * float(mstd(D1))  # `:126`
    index = (SCORE[:, 0] >= -Thl1) & (SCORE[:, 1] <= 0)  # `:127`
    Ind_QRS_normal: Idx = (np.flatnonzero(index) + 2).astype(np.intp)  # `:128`. find(index)+1.
    Ind_QRS_normal = Ind_QRS_normal[1:-1]  # `:129`. The (2:end-1) trim -> may EMPTY it.

    n_sel = Ind_QRS_normal.size
    MP: F64 = np.zeros((n_sel, 2))  # `:130`
    for i in range(1, n_sel + 1):
        # PARITY(B9 twin): `:131` reads TPOS_vector(i) by the loop counter; `fixed` selects it.
        b = int(Ind_QRS_normal[i - 1]) if _b9_use_selection() else i
        tpos = int(TPOS_vector[b - 1])
        if tpos - L_width < 1 or tpos + R_width > signal.size:  # `:132`
            continue  # `:133`. The skipped row stays [0, 0] and still enters `:138`.
        w = Dx[tpos - L_width - 1 : tpos + R_width]  # `:135`
        MP[i - 1, :] = [w.max(), w.min()]

    Th11 = mquantile(MP[:, 0], 0.25)  # `:138`
    Th12 = mquantile(MP[:, 0], 0.75)  # `:139`
    Th21 = mquantile(MP[:, 1], 0.25)  # `:140`
    Th22 = mquantile(MP[:, 1], 0.75)  # `:141`
    MP_plus = MP[(MP[:, 0] >= Th11) & (MP[:, 0] <= Th12), 0]  # `:142`
    MP_minus = MP[(MP[:, 1] >= Th21) & (MP[:, 1] <= Th22), 1]  # `:143`
    if MP_plus.size == 0 or MP_minus.size == 0:  # `:144`
        T_type = float(np.sign(mmedian(MP[:, 0]) + mmedian(MP[:, 1])))  # `:145`
    else:
        T_type = float(np.sign(mmedian(MP_plus) + mmedian(MP_minus)))  # `:147`
    return T_type


# --------------------------------------------------------------------------------------
# `:150-208` -- refine each coarse T position to a real peak, per polarity.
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
    """`:150-208`. Returns ``(TPEAK_vector, TON_vector, TOFF_vector)``.

    ``TON``/``TOFF`` are only *seeded* here (`:157-159`, the out-of-range fallback); the real
    onset/offset are written by :func:`_delineate`. Both arms carry the dead B14 block.
    """
    TPEAK_vector: F64 = np.zeros(n_beats)  # `:116`
    TON_vector: F64 = np.zeros(n_beats)  # `:117`
    TOFF_vector: F64 = np.zeros(n_beats)  # `:118`
    w140 = int(mround(140e-3 * samplerate))

    for i in range(1, n_beats):  # `:151`. `for i = 1:size(FPT,1)-1`.
        tpos = int(TPOS_vector[i - 1])
        L_width = int(mround(TPOS_vector[i - 1] - fpt[i - 1, 5] - 25e-3 * samplerate))  # `:153`
        R_width = int(mround(0.5 * (fpt[i, 5] - TPOS_vector[i - 1])))  # `:154`

        if tpos - L_width < 1 or tpos + R_width > n_signal:  # `:156`
            TPEAK_vector[i - 1] = TPOS_vector[i - 1]  # `:157`
            TON_vector[i - 1] = fpt[i - 1, 5] + 2  # `:158`
            TOFF_vector[i - 1] = TPOS_vector[i - 1] + 1  # `:159`
            continue

        Dy_wave = Dx[tpos - L_width - 1 : tpos + R_width]  # `:161`
        _, I_ext = mfindpeaks(np.abs(Dy_wave))  # `:162`. 1-based into Dy_wave.
        if I_ext.size == 0:  # `:164`
            TPEAK_vector[i - 1] = TPOS_vector[i - 1]  # `:165`
            continue

        amplitude, order = msort(Dy_wave[I_ext - 1])  # `:167`. Ascending; order 1-based into I_ext.
        I_ext_sorted = I_ext[order - 1]  # MATLAB `I_ext(index)`.
        pos2 = (I_ext_sorted >= L_width - w140) & (I_ext_sorted <= L_width + w140)  # `:171`/`:189`
        I_ext2 = I_ext_sorted[pos2]  # `:172`/`:190`. == I_ext(index(pos2)).

        positive = T_type > 0  # `:169`. NaN > 0 is False.
        tpeak_rel = _tpeak_pick(
            Dy_wave, I_ext, I_ext_sorted, amplitude, order, pos2, I_ext2, L_width, positive
        )
        TPEAK_vector[i - 1] = tpeak_rel + TPOS_vector[i - 1]  # `:177`/`:185`/`:203` etc.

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
    """`:169-205`. The window-relative offset (``... - L_width``) of the refined T peak.

    The two arms (`:169-186` positive, `:187-205` negative) are mirror images: the first B14
    block is dead in both, the ``elseif`` fires when ``I_ext2`` is empty, and the ``else``
    takes the strongest same-signed peak. Kept separate on purpose (see the module docstring).
    """
    center_val = float(Dy_wave[L_width - 1])  # `Dy_wave(L_width)`

    if positive:  # `:169`
        if I_ext2.size == 0 and not np.all(Dy_wave[I_ext2 - 1] < 0):  # `:173`. B14 -- DEAD.
            pos_correction = I_ext[order[amplitude >= center_val] - 1] - L_width  # `:174`
            return _closest_to_zero(pos_correction)  # `:175-177`
        if I_ext2.size == 0 and np.all(Dy_wave[I_ext2 - 1] < 0):  # `:178`. Fires when empty.
            return _closest_to_zero(I_ext_sorted - L_width)  # `:179-182`
        a = int(np.argmax(Dy_wave[I_ext2 - 1]))  # `:184`
        return float(I_ext2[a] - L_width)  # `:185`
    else:  # `:187`
        if I_ext2.size == 0 and not np.all(Dy_wave[I_ext2 - 1] > 0):  # `:191`. B14 -- DEAD.
            pos_correction = I_ext[order[amplitude <= center_val] - 1] - L_width  # `:192`
            return _closest_to_zero(pos_correction)  # `:193-195`
        if I_ext2.size == 0 and np.all(Dy_wave[I_ext2 - 1] > 0):  # `:196`. Fires when empty.
            return _closest_to_zero(I_ext_sorted - L_width)  # `:197-200`
        a = int(np.argmin(Dy_wave[I_ext2 - 1]))  # `:202`
        return float(I_ext2[a] - L_width)  # `:203`


def _closest_to_zero(pos_correction: Idx) -> float:
    """`min(abs(pos_correction))` then take that entry -- the offset nearest the coarse T peak."""
    a = int(np.argmin(np.abs(pos_correction)))
    return float(pos_correction[a])


# --------------------------------------------------------------------------------------
# `:210-251` -- cumulative-energy onset/offset, snapped to the nearest |Dx| peak.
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
    """`:219-251`. Write the T onset and offset from the wavelet-energy cumulative distribution.

    Note the ``- 1`` at `:228`/`:236` (``TPEAK - L_width - 1 + find(...)``) **is present**:
    this file converts window-relative to absolute correctly, unlike ``T_Detection`` (B11).
    """
    lo_pad = int(mround(75e-3 * samplerate))
    locs_f = locs.astype(np.float64)

    for i in range(1, n_beats):  # `:219`. `for i = 1:size(FPT,1)-1`.
        tp = int(TPEAK_vector[i - 1])
        L_width = max(
            1, int(mround(TPEAK_vector[i - 1] - fpt[i - 1, 5] - 25e-3 * samplerate))
        )  # `:220`
        R_width = max(1, int(mround(0.5 * (fpt[i, 5] - TPEAK_vector[i - 1]))))  # `:221`

        Dy_density = np.abs(Dx[tp - L_width - 1 : tp + R_width])  # `:223`
        left = Dy_density[:L_width]  # `:225`
        right = Dy_density[L_width:]  # `:226`
        dist_L = np.cumsum(left / np.sum(left))  # `:225`
        dist_R = np.cumsum(right / np.sum(right))  # `:226`

        # ---- T onset ----
        ton = tp - L_width - 1 + _find_first(dist_L >= _THRESHOLD_DISTRIBUTION_ON)  # `:228`
        TON_vector[i - 1] = _snap(ton, locs, locs_f)  # `:229-230`
        if TON_vector[i - 1] <= fpt[i - 1, 5] + lo_pad:  # `:232`
            if tp + R_width > n_signal or tp - L_width < 1:  # `:233`
                TON_vector[i - 1] = fpt[i - 1, 5] + lo_pad + 1  # `:234`
            else:
                TON_vector[i - 1] = (
                    tp - L_width - 1 + _find_first(dist_L >= _THRESHOLD_DISTRIBUTION_ON)
                )  # `:236`

        # ---- T offset ----
        toff = tp + _find_first(dist_R >= 1 - _THRESHOLD_DISTRIBUTION_OFF)  # `:240`
        TOFF_vector[i - 1] = _snap(toff, locs, locs_f)  # `:241-242`
        if TOFF_vector[i - 1] >= fpt[i, 5] - lo_pad:  # `:244`
            if tp + R_width > n_signal or tp - L_width < 1:  # `:245`
                TOFF_vector[i - 1] = fpt[i, 5] - lo_pad - 1  # `:246`
            else:
                TOFF_vector[i - 1] = tp + _find_first(
                    dist_R >= _THRESHOLD_DISTRIBUTION_OFF
                )  # `:248`

    return TON_vector, TOFF_vector


def _snap(value: float, locs: Idx, locs_f: F64) -> float:
    """`:229-230` / `:241-242`. Move ``value`` to the nearest ``|Dx|`` peak position in ``locs``."""
    pos = int(np.argmin(np.abs(value - locs_f)))  # MATLAB `[~,pos] = min(abs(value - locs))`
    return float(locs[pos])


def _find_first(mask: np.ndarray) -> int:
    """MATLAB ``find(mask, 1, 'first')`` -- the 1-based index of the first ``True``.

    The cumulative distributions are monotone and end at 1.0, so on any signal with energy in
    the window there is always a hit; an empty result means a dead (all-zero) window, where
    MATLAB's ``TON(i) = ... + []`` would itself error. Raise the same shape of failure rather
    than fabricate an index.
    """
    hit = np.flatnonzero(mask)
    if hit.size == 0:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            "In an assignment A(I) = B, the number of elements in B and I must be the same.",
        )
    return int(hit[0]) + 1


# --------------------------------------------------------------------------------------
# `:253-272` -- write columns 10/11/12, the last-beat markers, and the L point (column 9).
# --------------------------------------------------------------------------------------


def _place_l_point(
    fpt: F64, TON_vector: F64, TPEAK_vector: F64, TOFF_vector: F64, n_signal: int
) -> F64:
    """`:254-272`. Columns 10/11/12 (`:254-259`), then the L point in column 9 (`:263-272`).

    PARITY(B20): `:268`'s S-wave arm is ``round(k*(FPT(:,10)+(1-k)*FPT(:,7)))`` -- the closing
    parenthesis one term too far right, so it computes ``round(k*Ton + k*(1-k)*S)`` instead of
    ``round(k*Ton + (1-k)*S)``. ``:265`` and ``:271`` (and ``T_Detection.m:529``) get it
    right; ``fixed`` matches them.
    """
    fpt[:-1, 9] = TON_vector[:-1]  # `:254`
    fpt[:-1, 10] = TPEAK_vector[:-1]  # `:255`
    fpt[:-1, 11] = TOFF_vector[:-1]  # `:256`
    fpt[-1, 9] = n_signal - 2  # `:257`
    fpt[-1, 10] = n_signal - 1  # `:258`
    fpt[-1, 11] = n_signal  # `:259`

    ton, s, qrsoff, r = fpt[:, 9], fpt[:, 6], fpt[:, 7], fpt[:, 5]
    if np.all(fpt[:, 9] != 0) and np.all(fpt[:, 7] != 0):  # `:263`. T onset + QRS offset.
        k = 0.5
        fpt[:, 8] = mround(k * ton + (1 - k) * qrsoff)  # `:265`
    elif np.all(fpt[:, 9] != 0) and np.all(fpt[:, 6] != 0):  # `:266`. T onset + S wave.
        k = 0.55
        if _b20_fixed_paren():
            fpt[:, 8] = mround(k * ton + (1 - k) * s)  # fixed: `:265`'s grouping
        else:
            fpt[:, 8] = mround(k * (ton + (1 - k) * s))  # PARITY(B20): `:268`, misplaced paren
    else:  # `:269`. T onset + R peak.
        k = 0.6
        fpt[:, 8] = mround(k * ton + (1 - k) * r)  # `:271`

    return fpt
