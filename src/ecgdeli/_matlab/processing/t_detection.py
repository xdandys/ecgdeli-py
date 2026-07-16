"""Port of ``ECG_Processing/T_Detection.m``.

Reads FPT columns 4 (QRS onset), 6 (R peak), 7 (S peak) and 8 (QRS offset); writes 9 (L
point), 10 (T onset), 11 (T peak), 12 (T offset). No other column is touched and the row
count never changes. Split into private stages (``_wavelet`` / ``_tpos`` / ``_isoline`` /
``_repair_isoline`` / ``_t_type`` / ``_tpeak`` / ``_delineate`` / ``_place_l_point``).

Three things a reader will want to tidy, and must not:

Do NOT fuse the two 7-branch cascades in ``_tpeak``. ``normal``'s meaning INVERTS between
them (positive-T arm: ``normal=1`` means positive peak; negative-T arm: negative peak), and
the max/min in the +-40 ms refinement swaps with it. Fusing also makes B11's site set
uniform -- but B11's character is that it is inconsistent.

Do NOT vectorise the prefix-mean loops. ``_cascade_*`` read ``mean(TPEAK(1:i-1) - ...)`` over
the vector currently being filled, and ``_toff_precedence`` reads
``nanmean(TOFF_vector - TPEAK_vector)`` where ``TOFF_vector`` is NaN-initialised, so nanmean
makes it a prefix mean too. ``_tpos`` and ``_isoline`` are loop-carried as well.

Do NOT parenthesise the boolean in ``_toff_precedence``. It parses as
``(A and B and C and D) or E or F``; A/B are bounds guards protecting only the ``and`` chain,
so the branch is still reachable through E or F unchecked. Python ``and``/``or`` already match
MATLAB precedence and short-circuit, so literal transcription is correct and parentheses
change the semantics.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabIndexError, MatlabUndefinedError, MatlabValueError
from ecgdeli._fidelity import strict_matlab
from ecgdeli._matlab.filtering.ecg_baseline_removal import ECG_Baseline_Removal
from ecgdeli._matlab.filtering.ecg_high_low_filter import ECG_High_Low_Filter
from ecgdeli._matlab.processing._shared import poincare_score
from ecgdeli._matlab.processing.remove_pqrs import Remove_PQRS
from ecgdeli.compat import (
    F64,
    Idx,
    argsort_stable,
    mfindpeaks,
    mmedian,
    mnanmean,
    mquantile,
    mround,
    mstd,
    mswt,
    wextend_sp0,
)

#: The cumulative-energy fraction that fixes T onset (and, mirrored, T offset).
_THRESHOLD_DISTRIBUTION = 0.3


# --------------------------------------------------------------------------------------
# One named toggle per replicated defect. Each reads the global fidelity flag, so
# ``fidelity("fixed")`` flips them all together, but they stay separate functions so each can
# be patched one at a time and each fix stays greppable (B11 in particular is 30 sites).
# --------------------------------------------------------------------------------------


#: ``TOFF_vector`` NaN-init is what makes ``_toff_precedence``'s ``nanmean`` a prefix mean;
#: zero-init would make it a whole-array mean and diverge on the first half of every record.
_TOFF_INIT = np.nan

#: The second baseline pass runs over the 750 ms baseline, not the signal. ``False`` = MATLAB.
_BASELINE2_FROM_SIGNAL = False

#: B12 has no ``fixed`` arm: the search interval is provably empty, so there is no MATLAB
#: behaviour to repair. This substitutes the fixed 0.4 s window, the only defined alternative.
_B12_USE_FIXED_WINDOW = False


def _b9_use_selection() -> bool:
    """B9: index MP/SP by ``Ind_QRS_normal(i)`` instead of the bare loop counter."""
    return not strict_matlab()


def _b11_off() -> int:
    """B11: the ``- 1`` that 30 window-relative-to-absolute conversions are missing.

    ``0`` replicates ECGdeli (every T fiducial lands one sample late); ``1`` applies the
    correction that the two correct sites already use.
    """
    return 0 if strict_matlab() else 1


def _b13_clear_zerocrossings() -> bool:
    """B13: re-preallocate ``zerocrossings`` per beat, as ``diffiso`` already is."""
    return not strict_matlab()


def _b15_column(lvl: int) -> int:
    """B15: the hardcoded ``Dx(..., 5)`` where every neighbouring line uses ``lvl``."""
    return lvl if not strict_matlab() else 5


def _b19_keep_length() -> bool:
    """B19: repair ``isoPosition``'s head instead of ``isoPosition(1) = []``."""
    return not strict_matlab()


def _b23_test_after_trim() -> bool:
    """B23: test ``length(Ind_QRS_normal)`` AFTER the trim that empties it, not before.

    As written the guard tests the pre-trim length and never fires.
    """
    return not strict_matlab()


def T_Detection(signal: ArrayLike, samplerate: float, FPT: ArrayLike) -> F64:
    """Delineate the T wave and fill FPT columns 9-12.

    Args:
        signal: One ECG lead. A row vector is transposed; anything not a vector is rejected.
        samplerate: Hz.
        FPT: The N x 13 fiducial point table, 1-based, with columns 4-8 already filled by
            ``QRS_Detection`` (or ``Sync_Beats`` in the real pipeline).

    Returns:
        The same table with columns 9-12 written.

    Raises:
        MatlabValueError: the input is not a vector.
        MatlabIndexError: several -- a single-beat FPT, a QRS onset inside the first
            half-second after a pause, B19's array shift, and B15 below ~224 Hz.
        MatlabUndefinedError: two consecutive equal QRS onsets. See B13.
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim > 1 and min(sig.shape) != 1:
        raise MatlabValueError("", "The input ECG signal must be a vector!")
    sig = sig.ravel()  # A row vector becomes a column; the port is 1-D throughout.
    fpt = np.array(FPT, dtype=np.float64, copy=True)
    if fpt.ndim == 1:
        fpt = fpt[np.newaxis, :]
    n_beats = fpt.shape[0]

    sig_filt, signal_prefiltered, intervalSigmoid = _prefilter(sig, samplerate, fpt)

    Dx, lvl = _wavelet(sig_filt, samplerate)

    TPOS_vector, RR, nxt = _tpos(Dx, lvl, fpt, samplerate, sig_filt.size, n_beats)

    isoPosition = _isoline(Dx, fpt, samplerate, nxt, n_beats)
    isoPosition = _repair_isoline(isoPosition)

    T_type = _t_type(Dx, sig_filt, fpt, TPOS_vector, lvl, samplerate, nxt, n_beats)

    TPEAK_vector = _tpeak(
        Dx,
        sig_filt,
        signal_prefiltered,
        fpt,
        TPOS_vector,
        isoPosition,
        intervalSigmoid,
        T_type,
        lvl,
        samplerate,
        RR,
        nxt,
        n_beats,
    )

    TON_vector, TOFF_vector = _delineate(
        Dx,
        sig_filt,
        signal_prefiltered,
        fpt,
        TPEAK_vector,
        isoPosition,
        intervalSigmoid,
        lvl,
        samplerate,
        nxt,
        n_beats,
    )

    return _place_l_point(fpt, TON_vector, TPEAK_vector, TOFF_vector)


# --------------------------------------------------------------------------------------
# Blank the PQRS complexes, then band-pass, then subtract the baseline.
# --------------------------------------------------------------------------------------


def _prefilter(sig: F64, samplerate: float, fpt: F64) -> tuple[F64, F64, F64]:
    """Returns ``(signal, signal_prefiltered, intervalSigmoid)``.

    ``signal_prefiltered`` is the raw input, kept for the isoline amplitude lookups;
    everything else reads the filtered copy. The second baseline pass feeds ``baseline`` back
    into itself -- it runs over the 750 ms baseline, NOT over the signal.
    """
    signal_prefiltered = sig.copy()
    signal, intervalSigmoid = Remove_PQRS(sig, samplerate, fpt)
    signal = ECG_High_Low_Filter(signal, samplerate, 0.3, 20, "B")
    _, baseline = ECG_Baseline_Removal(signal, samplerate, 750e-3, 0.75)
    src2 = signal if _BASELINE2_FROM_SIGNAL else baseline  # NOT signal.
    _, baseline = ECG_Baseline_Removal(src2, samplerate, 2, 0.75)

    # `ravel` is not cosmetic: the filters return an (N, 1) column, and NumPy's `diff`
    # defaults to axis=-1 -- the length-1 axis -- yielding an EMPTY result, which silently
    # turns _toff_precedence's clause D into a permanently-false `0 < 0` and the `and` chain
    # with it. The clause is only load-bearing when it is the deciding one, so it hides well.
    out: F64 = np.asarray(signal - baseline, dtype=np.float64).ravel()
    return out, signal_prefiltered, intervalSigmoid


# --------------------------------------------------------------------------------------
# Bidirectional rbio3.3 SWT, negated sum, all levels retained.
# --------------------------------------------------------------------------------------


def _wavelet(signal: F64, samplerate: float) -> tuple[F64, int]:
    """Returns ``(Dx, lvl)``, with ``Dx`` shaped ``(len(signal), x)``.

    ``lvl`` is the leaked terminal loop-counter value, which equals ``x``. The isoline stage
    recomputes a different ``x`` (two lower, unclamped); every other stage reads this one.
    """
    x = max(int(np.floor(np.log2(samplerate / 2 / 7))) + 1, 1)

    n = signal.size
    nextpow2 = int(np.ceil(np.log2(n)))
    # An exact power of two is extended to the NEXT one -- otherwise there is no room for the
    # edge extension at all.
    length_ext = 2 ** (nextpow2 + 1) if np.log2(n) == nextpow2 else 2**nextpow2
    l1 = (length_ext - n) // 2
    l2 = length_ext - n - l1

    ecg_w = wextend_sp0(signal, l1, "r")  # Right first...
    ecg_w = wextend_sp0(ecg_w, l2, "l")  # ...then left, so the layout is [l2 | n | l1].

    _, swd1_all = mswt(ecg_w, x, "rbio3.3")
    _, swd2_all = mswt(ecg_w[::-1], x, "rbio3.3")  # The time-reversed pass.

    Dx1 = np.full((n, x), np.nan)
    Dx2 = np.full((n, x), np.nan)
    for lvl_i in range(1, x + 1):
        Dx1[:, lvl_i - 1] = swd1_all[lvl_i - 1][l2 : length_ext - l1]
        # Un-reverse before cropping -- the detail of the reversed signal is itself reversed,
        # and summing the two is what cancels the wavelet's group delay.
        Dx2tmp = swd2_all[lvl_i - 1][::-1]
        Dx2[:, lvl_i - 1] = Dx2tmp[l2 : length_ext - l1]

    Dx: F64 = -(Dx1 + Dx2)

    # The interleaving argument that makes ``_cascade_*``'s unguarded ``pos_neg[-1]`` safe
    # requires a NaN-free Dx; the SWT fills every column, but by construction not contract, so
    # a NaN would turn a dead branch into a live IndexError. One O(N) check is cheap insurance.
    if not np.isfinite(Dx).all():
        raise MatlabValueError("", "Dx carries a non-finite value; the SWT did not fill it")

    return Dx, x  # lvl == x after the loop


# --------------------------------------------------------------------------------------
# The coarse T position.
# --------------------------------------------------------------------------------------


def _tpos(
    Dx: F64, lvl: int, fpt: F64, samplerate: float, n_signal: int, n_beats: int
) -> tuple[F64, F64, float]:
    """Returns ``(TPOS_vector, RR, next)``.

    PARITY(B12): the right search bound is the midpoint to the PREVIOUS R peak, which lies
    before the left bound, so the interval is always empty -- dead computation, control always
    falls to the fallback cascade. Replicated with no ``fixed`` arm: there is no MATLAB
    behaviour here to be faithful to.
    """
    _pks_all, locs_all = mfindpeaks(np.abs(Dx[:, lvl - 1]))  # locs are 1-based.
    pks = np.abs(Dx[:, lvl - 1])[locs_all - 1]
    locs = locs_all.astype(np.float64)

    TPOS_vector = np.zeros(n_beats)
    RR = np.diff(fpt[:, 5])
    nxt = float(np.min(RR) * 1.9) if RR.size else np.nan

    lo_pad = mround(75e-3 * samplerate)

    for i in range(1, n_beats + 1):  # MATLAB's 1-based i, kept for the FPT arithmetic.
        left = fpt[i - 1, 7] + lo_pad  # FPT(i,8) + round(75 ms)

        if i == n_beats or fpt[i, 5] - fpt[i - 1, 5] >= nxt:
            if i == 1 or fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:
                right = fpt[i - 1, 7] + mround(0.4 * samplerate)
            else:
                # PARITY(B12): the midpoint to the PREVIOUS R -- before `left`. Always empty.
                right = (
                    fpt[i - 1, 7] + mround(0.4 * samplerate)
                    if _B12_USE_FIXED_WINDOW
                    else mround(0.5 * (fpt[i - 2, 5] + fpt[i - 1, 5]))
                )
        else:
            right = mround(0.5 * (fpt[i - 1, 5] + fpt[i, 5]))

        I_ext = np.flatnonzero((locs > left) & (locs < right))  # 0-based into `locs`

        if I_ext.size == 0:
            if i == n_beats or fpt[i, 5] - fpt[i - 1, 5] >= nxt:
                if i == 1 or fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:
                    TPOS_vector[i - 1] = fpt[i - 1, 7] + lo_pad
                elif (
                    i == n_beats
                    and fpt[i - 1, 5] + abs(fpt[i - 2, 5] - TPOS_vector[i - 2]) > n_signal
                ):
                    TPOS_vector[i - 1] = n_signal - 3
                else:
                    # Loop-carried: reads the PREVIOUS beat's TPOS. Do not vectorise.
                    TPOS_vector[i - 1] = fpt[i - 1, 5] + abs(fpt[i - 2, 5] - TPOS_vector[i - 2])
            else:
                TPOS_vector[i - 1] = mround(2 / 3 * fpt[i - 1, 5] + 1 / 3 * fpt[i, 5])
        else:
            indmax = int(np.argmax(pks[I_ext]))  # MATLAB max -> first of any tie.
            TPOS_vector[i - 1] = locs[I_ext[indmax]]  # `locs` is already absolute.

    return TPOS_vector, RR, nxt


# --------------------------------------------------------------------------------------
# The isoline, and the repair loop that is not one.
# --------------------------------------------------------------------------------------


def _isoline(Dx: F64, fpt: F64, samplerate: float, nxt: float, n_beats: int) -> F64:
    """The raw isoPosition, before B19's "repair".

    PARITY(B13): ``zerocrossings`` is never cleared between beats. Beat ``i``'s inner loop
    overwrites only elements ``1..K``, so a longer vector left by beat ``i-1`` keeps its tail
    -- which by then holds absolute sample positions that ``find`` then mis-reports as
    crossings. Changes ``isoPosition`` on 0 of 1849 corpus leads; reachable only from a
    hand-built FPT (via FPT column 4, which nothing upstream polices).

    PARITY(B13, second face): when two consecutive QRS onsets are equal the inner loop never
    runs, so ``zerocrossings`` is unassigned and ``find`` throws ``MATLAB:UndefinedFunction``.
    """
    x = int(np.floor(np.log2(samplerate / 2 / 7))) - 1  # NOT the _wavelet x, and unclamped.
    isoPosition = np.full(n_beats - 1, np.nan)

    #: ``zerocrossings`` in MATLAB: loop-carried across beats, never cleared. This IS B13.
    #: ``None`` models "never assigned", which is what ``find`` throws on.
    zerocrossings: list[float] | None = None

    for i in range(2, n_beats + 1):
        zc: list[float] | None = [] if _b13_clear_zerocrossings() else zerocrossings

        if fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:  # The post-pause branch.
            if fpt[i - 1, 3] - 1 * samplerate < 1:
                # PARITY(new): the guard asks "is there a full SECOND before this beat?" but
                # the fallback then takes HALF a second without re-asking, so a QRS onset
                # <= round(0.5*fs) indexes Dx from a non-positive row.
                lo = int(fpt[i - 1, 3] - mround(0.5 * samplerate))
                sig_flag = 1
            else:
                lo = int(fpt[i - 1, 3] - mround(1 * samplerate))
                sig_flag = 2
            hi = int(fpt[i - 1, 3])
            signum = np.sign(_dx_window(Dx, lo, hi, x))
            offset = lo  # add back exactly the window start.
            n_inner = signum.size - 1
        else:
            lo = int(fpt[i - 2, 3])
            hi = int(fpt[i - 1, 3])
            signum = np.sign(_dx_window(Dx, lo, hi, x))
            offset = lo
            n_inner = int(abs(fpt[i - 2, 3] - fpt[i - 1, 3]))  # NOT len(signum)-1.
            sig_flag = 0

        del sig_flag  # sig only chooses which offset to add; both arms add the window start.

        # Element-wise assignment -- MATLAB overwrites indices 1..n_inner and LEAVES EVERYTHING
        # PAST THAT ALONE. That is the whole of B13.
        for k in range(1, n_inner + 1):
            if zc is None:
                zc = []
            hit = 1.0 if abs(signum[k - 1] + signum[k]) == 0 else 0.0
            if k <= len(zc):
                zc[k - 1] = hit
            else:
                zc.append(hit)

        if zc is None:
            # find() on a variable that was never assigned.
            raise MatlabUndefinedError(
                "MATLAB:UndefinedFunction",
                "Unrecognized function or variable 'zerocrossings'.",
            )

        # The vector stops being a 0/1 mask and becomes ABSOLUTE POSITIONS.
        # PARITY(B11): ``find(...) + window_start`` -- the ``- 1`` is missing here too, so a
        # crossing between mask elements k and k+1 is recorded one sample right of the window.
        hits = np.flatnonzero(np.asarray(zc)) + 1  # 1-based, as MATLAB's find
        zerocrossings = [float(h + offset - _b11_off()) for h in hits]

        if zerocrossings:
            zc_arr = np.asarray(zerocrossings, dtype=np.float64)
            diffiso = np.abs(zc_arr - fpt[i - 1, 3])
            j = int(np.argmin(diffiso))
            # The NaN-assigning branch here is DEAD: argmin over a non-empty diffiso always
            # returns a valid index. isoPosition is NaN only when the crossing list is EMPTY
            # -- which is the sole door to B19.
            isoPosition[i - 2] = zc_arr[j]

    return isoPosition


def _dx_window(Dx: F64, lo: int, hi: int, col: int) -> F64:
    """``Dx(lo:hi, col)`` -- 1-based, inclusive, with MATLAB's bounds check.

    A bare NumPy slice would silently return a short array and fail later, blaming the wrong
    line; the callers index from an FPT column nothing validates, so this raises where MATLAB
    raises.
    """
    if lo < 1 or col < 1:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            "Array indices must be positive integers or logical values.",
        )
    if hi > Dx.shape[0] or col > Dx.shape[1]:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            f"Index exceeds the number of array elements. Index must not exceed {Dx.shape[0]}.",
        )
    out: F64 = Dx[lo - 1 : hi, col - 1]
    return out


def _repair_isoline(isoPosition: F64) -> F64:
    """The NaN "repair" that shifts the array instead of repairing it.

    PARITY(B19): the repair does ``isoPosition(1) = []`` -- it DELETES the head rather than
    estimating it. The array then holds ``N-2`` entries where consumers expect ``N-1``, so
    ``signal_prefiltered(isoPosition(i-1))`` runs off the end on the last beat and MATLAB
    throws ``MATLAB:badsubscript``. Runs on 0 of 1849 corpus leads; synthetic-only.

    The ``for`` range is evaluated ONCE at loop entry (MATLAB semantics), so the iteration
    count is the pre-deletion NaN count, and ``correctionIsoPos`` is likewise stale by one
    after deletion. Both are reproduced. The ``fixed`` arm keeps the array's length and
    back-fills the head from the next valid entry (a judgment call).
    """
    correctionIsoPos = np.flatnonzero(np.isnan(isoPosition))  # 0-based here.
    n_nan = int(np.count_nonzero(np.isnan(isoPosition)))  # Evaluated ONCE.

    for isoP in range(1, n_nan + 1):
        if isoPosition.size and np.isnan(isoPosition[0]) and isoP == 1:
            if not _b19_keep_length():
                isoPosition = isoPosition[1:]  # PARITY(B19): the array SHRINKS.
            else:
                # fixed: keep the length; back-fill the head from the next valid entry.
                valid = np.flatnonzero(~np.isnan(isoPosition))
                if valid.size:
                    isoPosition = isoPosition.copy()
                    isoPosition[0] = isoPosition[valid[0]]
        else:
            # correctionIsoPos is the PRE-deletion index set: stale on purpose.
            c = int(correctionIsoPos[isoP - 1])
            lo = max(c + 1 - 6, 1)  # 1-based max(correctionIsoPos(isoP)-6, 1)
            hi = min(c, isoPosition.size)  # 1-based min(correctionIsoPos(isoP)-1, len)
            window = isoPosition[lo - 1 : hi]
            dIso = mnanmean(np.diff(window)) if window.size > 1 else np.nan
            isoPosition = isoPosition.copy()
            isoPosition[c] = isoPosition[c - 1] + mround(dIso)

    return isoPosition


# --------------------------------------------------------------------------------------
# The global T polarity vote.
# --------------------------------------------------------------------------------------


def _t_type(
    Dx: F64,
    signal: F64,
    fpt: F64,
    TPOS_vector: F64,
    lvl: int,
    samplerate: float,
    nxt: float,
    n_beats: int,
) -> float:
    """The dominant T polarity: +1, -1 -- or NaN.

    PARITY(B9): the selection loop indexes ``TPOS_vector(i)`` and ``FPT(i,.)`` with the loop
    counter instead of ``Ind_QRS_normal(i)``, so the "rhythmically normal beats" selection is
    silently discarded and ``Ind_QRS_normal`` survives only as a count. The ``fixed`` arm
    repairs the three leaf reads but leaves the neighbour reads (``FPT(i+1,6)``,
    ``TPOS_vector(i-1)``) alone -- there is no evidence for how those should be indexed.

    PARITY(B23): none of the four medians has an empty-guard. When ``Ind_QRS_normal`` comes
    out empty, ``median([])`` is NaN and ``T_type = sign(NaN) = NaN``; then ``if T_type > 0``
    is false and every beat silently takes the negative-T arm. NaN on 178 of 1849 corpus
    leads. The ``fixed`` arm tests the length AFTER the trim (an in-file borrow), which fires
    the author's own fallback on exactly those 178 leads; the obvious empty-guard borrow is a
    no-op because ``MP`` is 0x2 there too.
    """
    RR = np.diff(fpt[:, 5])  # Recomputed, identical to _tpos's RR.
    if RR.size < 2:
        # Fewer than three beats and MATLAB throws -- a shape rule, not an empty-vector rule,
        # which is why the guard is `< 2` and not `< 1`. `RR` is a vector, so an empty index
        # keeps the INDEX's orientation: with one RR interval `RR(1:0)` is a 1x0 ROW, `X` is
        # 1x0 (one row, ZERO columns), and `X(1,1)` asks for a column that does not exist ->
        # "Index in position 2 exceeds array bounds". With two intervals `X` is 1x2 and
        # survives, so the boundary is exactly three beats.
        raise MatlabIndexError("MATLAB:badsubscript", "Index in position 2 exceeds array bounds.")
    X = np.column_stack([RR[:-1], RR[1:]])

    with warnings.catch_warnings():
        # MATLAB produces the NaN quietly on an empty X; NumPy warns on the empty mean.
        # Suppressed LOCALLY -- a global filter would hide a real empty-slice bug elsewhere.
        warnings.simplefilter("ignore", RuntimeWarning)
        SCORE = poincare_score(X)  # E27: `*1/sqrt(2)*` is a DIVISION.
        D1 = np.abs(SCORE[:, 0])
        Thl1 = 2.5 * mstd(D1)  # An ABSOLUTE threshold -- so `mstd` is LIVE here.

    index = (SCORE[:, 0] >= -Thl1) & (SCORE[:, 1] <= 0)  # `index` reused as a mask.
    Ind_QRS_normal = np.flatnonzero(index) + 2  # `find(index)+1`, 1-based.

    if not _b23_test_after_trim():
        if len(Ind_QRS_normal) < 2:  # Tests the PRE-trim length. That is B23.
            Ind_QRS_normal = np.arange(2, X.shape[0] + 1)
        else:
            Ind_QRS_normal = Ind_QRS_normal[1:-1]  # Length 2 -> EMPTY.
    else:
        # fixed: trim first, THEN test -- so the author's own fallback is reached on exactly
        # the leads where the trim empties the selection. The `else np.empty(0)` is
        # load-bearing: `else Ind_QRS_normal` would keep a one-element pre-trim selection alive
        # and change 2 leads on which B23 never fires.
        empty: Idx = np.empty(0, dtype=np.intp)
        trimmed = Ind_QRS_normal[1:-1] if len(Ind_QRS_normal) >= 2 else empty
        Ind_QRS_normal = trimmed if len(trimmed) >= 1 else np.arange(2, X.shape[0] + 1)

    n_sel = len(Ind_QRS_normal)
    MP = np.zeros((n_sel, 2))
    SP = np.zeros((n_sel, 2))

    for i in range(1, n_sel + 1):
        # PARITY(B9): i, not Ind_QRS_normal(i).
        b = int(Ind_QRS_normal[i - 1]) if _b9_use_selection() else i

        L_width = max(1, int(mround(TPOS_vector[b - 1] - fpt[b - 1, 5] - 25e-3 * samplerate)))
        # Keep the raw loop counter in BOTH modes: the neighbour reads are the ambiguous
        # residue, and guessing them is not a fix.
        if i == n_sel or fpt[i, 5] - fpt[i - 1, 5] >= nxt:
            if i == 1 or fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:
                R_width = int(mround(0.2 * samplerate))
            else:
                R_width = max(1, int(mround(0.5 * (fpt[i - 1, 5] - TPOS_vector[i - 2]))))
        else:
            R_width = max(1, int(mround(0.5 * (fpt[i, 5] - TPOS_vector[i - 1]))))

        lo = int(TPOS_vector[b - 1]) - L_width
        hi = int(TPOS_vector[b - 1]) + R_width
        if lo < 1 or hi > signal.size:
            continue  # PARITY(B9): the skipped row stays [0,0] -- and still enters the medians.

        w_dx = Dx[lo - 1 : hi, lvl - 1]
        w_sig = signal[lo - 1 : hi]
        MP[i - 1, :] = [w_dx.max(), w_dx.min()]
        SP[i - 1, :] = [w_sig.max(), w_sig.min()]

    Th11 = mquantile(MP[:, 0], 0.25)
    Th12 = mquantile(MP[:, 0], 0.75)
    Th21 = mquantile(MP[:, 1], 0.25)
    Th22 = mquantile(MP[:, 1], 0.75)
    ThS11 = mquantile(SP[:, 0], 0.25)
    ThS12 = mquantile(SP[:, 0], 0.75)
    ThS21 = mquantile(SP[:, 1], 0.25)
    ThS22 = mquantile(SP[:, 1], 0.75)

    # Four unguarded medians. Empty selection -> NaN -> sign(NaN) -> NaN. B23.
    mp_plus = mmedian(MP[(MP[:, 0] >= Th11) & (MP[:, 0] <= Th12), 0])
    mp_minus = mmedian(MP[(MP[:, 1] >= Th21) & (MP[:, 1] <= Th22), 1])
    sp_plus = mmedian(SP[(SP[:, 0] >= ThS11) & (SP[:, 0] <= ThS12), 0])
    sp_minus = mmedian(SP[(SP[:, 1] >= ThS21) & (SP[:, 1] <= ThS22), 1])

    total = mp_plus + mp_minus + sp_plus + sp_minus
    T_type = float(np.sign(total))  # sign(NaN) is NaN.

    # The correction cascade -- `T_type == -1` is false when it is NaN, so a NaN sails straight
    # through to `if T_type > 0` in _tpeak, which is also false.
    if T_type == -1 and abs(total) < 0.3 * Th11:
        # Three distinct thresholds -- kept as separate arms (not folded into one `or`) so the
        # branch tally shows which one fired.
        if mp_plus >= abs(mp_minus):
            T_type = 1.0  # threshold 1.0
        elif mp_plus >= 0.9 * abs(mp_minus) and sp_plus >= 0.6 * abs(sp_minus):
            T_type = 1.0  # threshold 0.9 + 0.6
        elif mp_plus >= 0.8 * abs(mp_minus) and sp_plus >= 0.7 * abs(sp_minus):
            T_type = 1.0  # threshold 0.8 + 0.7

    return T_type


# --------------------------------------------------------------------------------------
# The per-beat 7-branch cascade, twice, and the +-40 ms refinement.
# --------------------------------------------------------------------------------------


def _tpeak(
    Dx: F64,
    signal: F64,
    signal_prefiltered: F64,
    fpt: F64,
    TPOS_vector: F64,
    isoPosition: F64,
    intervalSigmoid: F64,
    T_type: float,
    lvl: int,
    samplerate: float,
    RR: F64,
    nxt: float,
    n_beats: int,
) -> F64:
    """Refine each coarse T position to a real peak.

    PARITY(B11): every ``+ TPOS_vector(i) - L_width`` in this block is missing a ``- 1``, so
    every T peak lands one sample late. 30 sites in the file get it wrong; exactly two get it
    right (see :func:`_delineate`). At the +-40 ms refinement sites the same defect can push
    the refined value to ``len(signal) + 1`` -- one past the end. It does not throw here, but
    it lands in ``FPT(:,11)``, so the public facade must range-check rather than launder it.

    The two cascades' unguarded ``pos_neg[-1]`` / ``pos_pos[-1]`` are safe: reaching them with
    the other list empty needs ``>= 2`` peaks of the first sign, and ``findpeaks`` always
    reports a minimum between two maxima, while the prune deletes from both lists with the SAME
    bound. Dead conditional on (a) both prunes sharing a bound, (b) ``Dx`` NaN-free, and (c)
    ``mfindpeaks`` keeping MATLAB's plateau rule -- all pinned by tests.
    """
    TPEAK_vector = np.zeros(n_beats)
    w40 = int(mround(0.04 * samplerate))
    min_rr = float(np.min(RR)) if RR.size else np.nan

    for i in range(1, n_beats + 1):
        L_width = max(1, int(mround(TPOS_vector[i - 1] - fpt[i - 1, 7] - 75e-3 * samplerate)))
        if i == n_beats or fpt[i, 5] - fpt[i - 1, 5] >= nxt:
            if i == 1 or fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:
                R_width = int(mround(0.2 * samplerate))
            else:
                R_width = max(1, int(mround(0.5 * (fpt[i - 1, 5] - TPOS_vector[i - 2]))))
        else:
            R_width = max(1, int(mround(0.5 * (fpt[i, 5] - TPOS_vector[i - 1]))))

        tpos = int(TPOS_vector[i - 1])
        if tpos - L_width < 1 or tpos + R_width > signal.size:
            TPEAK_vector[i - 1] = TPOS_vector[i - 1]
            continue

        wt_lvl = Dx[tpos - L_width - 1 : tpos + R_width, lvl - 1]
        _, I_ext_pos = mfindpeaks(wt_lvl)  # 1-based, window-relative.
        _, I_ext_neg = mfindpeaks(-1.0 * wt_lvl)
        wt_lvl1 = Dx[tpos - L_width - 1 : tpos + R_width, lvl - 2]

        # THE TWO PRUNES SHARE A BOUND. That is what keeps the unguarded cascade branch dead;
        # see the docstring.
        if i < n_beats:
            if fpt[i, 5] - fpt[i - 1, 5] > nxt:
                bound = fpt[i - 1, 5] + mround(0.8 * min_rr)
            else:
                bound = intervalSigmoid[i, 0]
            # PARITY(B11): `+ tpos - L_width`, missing the `- 1`. Both lists, same bound.
            b11 = _b11_off()
            I_ext_pos = I_ext_pos[~(I_ext_pos + tpos - L_width - b11 > bound)]
            I_ext_neg = I_ext_neg[~(I_ext_neg + tpos - L_width - b11 > bound)]

        if I_ext_pos.size == 0 and I_ext_neg.size == 0:
            TPEAK_vector[i - 1] = TPOS_vector[i - 1]
            continue

        pos_pos = argsort_stable(wt_lvl[I_ext_pos - 1])  # 0-based order, ascending.
        pos_neg = argsort_stable(np.abs(wt_lvl[I_ext_neg - 1]))

        iso = signal_prefiltered[_iso_at(isoPosition, i) - 1]

        if T_type > 0:  # NaN > 0 is FALSE -- that is how B23 reaches the else.
            tpeak_rel, normal = _cascade_positive(
                wt_lvl,
                wt_lvl1,
                I_ext_pos,
                I_ext_neg,
                pos_pos,
                pos_neg,
                iso,
                i,
                tpos,
                L_width,
                TPEAK_vector,
                fpt,
            )
            TPEAK_vector[i - 1] = tpeak_rel + tpos - L_width - _b11_off()  # PARITY(B11)

            # Bounds guard -- and it lets the refinement reach len(signal)+1. See docstring.
            if TPEAK_vector[i - 1] - w40 < 1 or TPEAK_vector[i - 1] + w40 > signal.size:
                continue
            tp = int(TPEAK_vector[i - 1])
            win = signal[tp - w40 - 1 : tp + w40]
            # normal==1 -> MAX (a positive T under a positive T_type).
            k = int(np.argmax(win)) if normal == 1 else int(np.argmin(win))
            TPEAK_vector[i - 1] = tp + (k + 1) - w40 - _b11_off()  # PARITY(B11)
        else:
            tpeak_rel, normal = _cascade_negative(
                wt_lvl,
                wt_lvl1,
                I_ext_pos,
                I_ext_neg,
                pos_pos,
                pos_neg,
                iso,
                i,
                tpos,
                L_width,
                TPEAK_vector,
                fpt,
            )
            TPEAK_vector[i - 1] = tpeak_rel + tpos - L_width - _b11_off()  # PARITY(B11)

            if TPEAK_vector[i - 1] - w40 < 1 or TPEAK_vector[i - 1] + w40 > signal.size:
                continue
            tp = int(TPEAK_vector[i - 1])
            win = signal[tp - w40 - 1 : tp + w40]
            # THE POLARITY INVERTS: here normal==1 means a NEGATIVE T -> MIN. This is why the
            # two cascades are not one function with a sign flag.
            k = int(np.argmin(win)) if normal == 1 else int(np.argmax(win))
            TPEAK_vector[i - 1] = tp + (k + 1) - w40 - _b11_off()  # PARITY(B11)

    return TPEAK_vector


def _iso_at(isoPosition: F64, i: int) -> int:
    """Beat 1 reads ``isoPosition(1)``; beat i reads ``isoPosition(i-1)``.

    Raises MATLAB's ``badsubscript`` when the index runs off the end -- which is what B19's
    deletion causes on the last beat, and what a single-beat FPT causes immediately.
    """
    j = 1 if i == 1 else i - 1
    if j < 1 or j > isoPosition.size:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            f"Index exceeds the number of array elements. Index must not exceed "
            f"{isoPosition.size}.",
        )
    v = isoPosition[j - 1]
    if np.isnan(v):
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            "Array indices must be positive integers or logical values.",
        )
    return int(v)


def _cascade_positive(
    wt_lvl: F64,
    wt_lvl1: F64,
    I_ext_pos: Idx,
    I_ext_neg: Idx,
    pos_pos: Idx,
    pos_neg: Idx,
    iso: float,
    i: int,
    tpos: int,
    L_width: int,
    TPEAK_vector: F64,
    fpt: F64,
) -> tuple[float, int]:
    """The T_type > 0 cascade. Returns ``(window_relative_index, normal)``.

    Seven branches, in MATLAB's order. ``normal == 1`` means "a positive peak was chosen".
    """

    def at(idx: Idx, order: Idx, k: int) -> float:
        """The k-th-from-top peak's window-relative (1-based) index."""
        return float(idx[order[k]])

    if len(pos_pos) == 1 and len(pos_neg) == 0:  # 1.
        return at(I_ext_pos, pos_pos, 0), 1
    if len(pos_pos) == 0 and len(pos_neg) > 0:  # 2.
        return at(I_ext_neg, pos_neg, -1), 0
    if (
        len(pos_pos) > 1
        and wt_lvl[I_ext_pos[pos_pos[-1]] - 1] > 5 * wt_lvl[I_ext_pos[pos_pos[-2]] - 1]
    ):  # 3.
        return at(I_ext_pos, pos_pos, -1), 1
    # 4. The prefix mean -- over beats already processed in THIS loop. Not vectorisable.
    if i > 1 and len(pos_pos) > 1:
        prefix = float(np.mean(TPEAK_vector[: i - 1] - fpt[: i - 1, 5]))
        top = I_ext_pos[pos_pos[-1]] + tpos - L_width - fpt[i - 1, 5]
        second = I_ext_pos[pos_pos[-2]] + tpos - L_width - fpt[i - 1, 5]
        if top > 1.4 * prefix and second < 1.4 * prefix:
            return at(I_ext_pos, pos_pos, -2), 1
    # 5. Unguarded pos_neg[-1] -- dead, see _tpeak's docstring.
    if abs(wt_lvl[I_ext_neg[pos_neg[-1]] - 1]) > 5 * wt_lvl[I_ext_pos[pos_pos[-1]] - 1]:
        return at(I_ext_neg, pos_neg, -1), 0
    if abs(wt_lvl[I_ext_neg[pos_neg[-1]] - 1] - iso) > 1.5 * abs(
        wt_lvl[I_ext_pos[pos_pos[-1]] - 1] - iso
    ) and abs(wt_lvl1[I_ext_neg[pos_neg[-1]] - 1] - iso) > 5 * abs(
        wt_lvl1[I_ext_pos[pos_pos[-1]] - 1] - iso
    ):  # 6.
        return at(I_ext_neg, pos_neg, -1), 0
    return at(I_ext_pos, pos_pos, -1), 1  # 7. The normal positive T.


def _cascade_negative(
    wt_lvl: F64,
    wt_lvl1: F64,
    I_ext_pos: Idx,
    I_ext_neg: Idx,
    pos_pos: Idx,
    pos_neg: Idx,
    iso: float,
    i: int,
    tpos: int,
    L_width: int,
    TPEAK_vector: F64,
    fpt: F64,
) -> tuple[float, int]:
    """The T_type <= 0 cascade -- NOT a mirror of the positive one.

    ``normal == 1`` here means "a NEGATIVE peak was chosen", the opposite of
    :func:`_cascade_positive`, and the caller's max/min swaps to match. Keeping the two apart
    is the only thing that keeps that inversion visible.
    """

    def at(idx: Idx, order: Idx, k: int) -> float:
        return float(idx[order[k]])

    if len(pos_neg) == 1 and len(pos_pos) == 0:  # 1.
        return at(I_ext_neg, pos_neg, 0), 1
    if len(pos_neg) == 0 and len(pos_pos) > 0:  # 2.
        return at(I_ext_pos, pos_pos, -1), 0
    if len(pos_neg) > 1 and abs(wt_lvl[I_ext_neg[pos_neg[-1]] - 1]) > 5 * abs(
        wt_lvl[I_ext_neg[pos_neg[-2]] - 1]
    ):  # 3.
        return at(I_ext_neg, pos_neg, -1), 1
    if i > 1 and len(pos_neg) > 1:  # 4.
        prefix = float(np.mean(TPEAK_vector[: i - 1] - fpt[: i - 1, 5]))
        top = I_ext_neg[pos_neg[-1]] + tpos - L_width - fpt[i - 1, 5]
        second = I_ext_neg[pos_neg[-2]] + tpos - L_width - fpt[i - 1, 5]
        if top > 1.4 * prefix and second < 1.4 * prefix:
            return at(I_ext_neg, pos_neg, -2), 1
    # 5. Unguarded pos_pos[-1] -- dead, symmetrically.
    if wt_lvl[I_ext_pos[pos_pos[-1]] - 1] > 5 * abs(wt_lvl[I_ext_neg[pos_neg[-1]] - 1]):
        return at(I_ext_pos, pos_pos, -1), 0
    if abs(wt_lvl[I_ext_pos[pos_pos[-1]] - 1] - iso) > 1.5 * abs(
        wt_lvl[I_ext_neg[pos_neg[-1]] - 1] - iso
    ) and abs(wt_lvl1[I_ext_pos[pos_pos[-1]] - 1] - iso) > 5 * abs(
        wt_lvl1[I_ext_neg[pos_neg[-1]] - 1] - iso
    ):  # 6.
        return at(I_ext_pos, pos_pos, -1), 0
    return at(I_ext_neg, pos_neg, -1), 1  # 7. The normal negative T.


# --------------------------------------------------------------------------------------
# T onset and T offset, by cumulative wavelet energy.
# --------------------------------------------------------------------------------------


def _delineate(
    Dx: F64,
    signal: F64,
    signal_prefiltered: F64,
    fpt: F64,
    TPEAK_vector: F64,
    isoPosition: F64,
    intervalSigmoid: F64,
    lvl: int,
    samplerate: float,
    nxt: float,
    n_beats: int,
) -> tuple[F64, F64]:
    """Returns ``(TON_vector, TOFF_vector)``.

    PARITY(B15): the T-onset lookup hardcodes column 5 where every neighbouring line uses
    ``lvl``. ``lvl`` is 5 only at 250 Hz, so column 5 is the wrong scale on 1503 of 1849
    corpus leads (flipping ``TON_vector`` on 81) and crashes where the SWT has fewer than five
    levels -- but only when short-circuited past, so it does NOT crash unconditionally below
    224 Hz. The ``fixed`` arm reads ``lvl``.

    PARITY(B11): the T-onset lookup omits the ``- 1`` while the adjacent T-offset lookup keeps
    it -- the strongest evidence in the file that the ``+1`` is an error, not a convention. The
    ``fixed`` arm corrects all 30 sites atomically; the correction is a cascade, not a shift,
    because moving the peaks by one flips membership in the inclusive ``<=`` prunes.
    """
    TON_vector = np.full(n_beats, np.nan)
    TOFF_vector = np.full(n_beats, _TOFF_INIT)  # NaN-init: see _TOFF_INIT.
    # MATLAB grows TON/TOFF implicitly; a beat that takes the fallback branch never assigns,
    # and MATLAB back-fills with 0. Zeros-init reproduces that exactly.
    TON = np.zeros(n_beats)
    TOFF = np.zeros(n_beats)

    off = _b11_off()  # PARITY(B11): the - 1 that 30 sites are missing.
    b15_col = _b15_column(lvl)  # PARITY(B15): the literal column 5.

    for i in range(1, n_beats + 1):
        L_width = max(1, int(mround(TPEAK_vector[i - 1] - fpt[i - 1, 5] - 25e-3 * samplerate)))
        if i == n_beats or fpt[i, 5] - fpt[i - 1, 5] >= nxt:
            if i == 1 or fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:
                R_width = int(mround(0.2 * samplerate))
            else:
                R_width = max(1, int(mround(0.5 * (fpt[i - 1, 5] - TPEAK_vector[i - 2]))))
        else:
            R_width = max(1, int(mround(0.5 * (fpt[i, 5] - TPEAK_vector[i - 1]))))

        tp = int(TPEAK_vector[i - 1])
        if tp - L_width < fpt[i - 1, 7]:
            L_width = int(tp - fpt[i - 1, 7])
        if i < n_beats and tp + R_width > intervalSigmoid[i, 0]:
            R_width = int(intervalSigmoid[i, 0] - tp)

        iso = signal_prefiltered[_iso_at(isoPosition, i) - 1]

        # `length(Dx)` on a MATRIX is max(size) -- the row count, since rows >> cols.
        if L_width < 2 or R_width < 2 or tp + R_width > Dx.shape[0]:
            TON_vector[i - 1] = fpt[i - 1, 7] + mround(75e-3 * samplerate)
            TOFF_vector[i - 1] = tp + mround(75e-3 * samplerate)
            continue

        # Candidate T-onset WT peaks at lvl and lvl-1.
        loco_on_lvl = _peaks_both_signs(Dx[tp - L_width - 1 : tp, lvl - 1])
        loco_on_lvl1 = _peaks_both_signs(Dx[tp - L_width - 1 : tp, lvl - 2])
        loco_on_lvl = loco_on_lvl + tp - L_width - off  # PARITY(B11).
        loco_on_lvl1 = loco_on_lvl1 + tp - L_width - off
        # INCLUSIVE `<=` -- which is why B11's fix is a cascade, not a shift.
        loco_on_lvl = loco_on_lvl[~(tp - loco_on_lvl <= mround(0.06 * samplerate))]
        loco_on_lvl1 = loco_on_lvl1[~(tp - loco_on_lvl1 <= mround(0.04 * samplerate))]
        loco_on_lvl = np.sort(loco_on_lvl)
        loco_on_lvl1 = np.sort(loco_on_lvl1)

        # Candidate T-offset WT peaks.
        loco_off_lvl = _peaks_both_signs(Dx[tp - 1 : tp + R_width, lvl - 1])
        loco_off_lvl1 = _peaks_both_signs(Dx[tp - 1 : tp + R_width, lvl - 2])
        loco_off_lvl = loco_off_lvl + tp - off  # PARITY(B11).
        loco_off_lvl1 = loco_off_lvl1 + tp - off
        loco_off_lvl = loco_off_lvl[~(loco_off_lvl - tp <= mround(0.08 * samplerate))]
        loco_off_lvl1 = loco_off_lvl1[~(loco_off_lvl1 - tp <= mround(0.04 * samplerate))]
        loco_off_lvl = np.sort(loco_off_lvl)
        loco_off_lvl1 = np.sort(loco_off_lvl1)

        # The cumulative |WT| energy at lvl-1, split at the peak.
        Dy_density = np.abs(Dx[tp - L_width - 1 : tp + R_width, lvl - 2])
        Dy_distribution_L = np.cumsum(Dy_density[:L_width] / np.sum(Dy_density[:L_width]))
        Dy_distribution_R = np.cumsum(Dy_density[L_width:] / np.sum(Dy_density[L_width:]))

        # ---- T onset ----
        hit_l = np.flatnonzero(Dy_distribution_L >= _THRESHOLD_DISTRIBUTION)
        if hit_l.size:
            # PARITY(B11): NO `- 1` here -- while the T-offset lookup below HAS one.
            TON[i - 1] = tp - L_width + (hit_l[0] + 1) - off
        else:
            TON[i - 1] = tp - 80 * (samplerate / 1000)  # Not rounded; a float.

        if loco_on_lvl.size == 0:
            if loco_on_lvl1.size > 0:
                if len(loco_on_lvl1) > 1 and (
                    abs(loco_on_lvl1[-2] - TON[i - 1]) < abs(loco_on_lvl1[-1] - TON[i - 1])
                    or abs(signal[int(loco_on_lvl1[-1]) - 1]) > 0.5 * abs(signal[tp - 1])
                ):
                    TON_vector[i - 1] = loco_on_lvl1[-2]
                else:
                    TON_vector[i - 1] = loco_on_lvl1[-1]
            elif fpt[i - 1, 7] + mround(75e-3 * samplerate) - tp < 50e-3 * samplerate:
                TON_vector[i - 1] = tp - L_width
            else:
                TON_vector[i - 1] = fpt[i - 1, 7] + mround(75e-3 * samplerate)
        elif (
            len(loco_on_lvl) > 1
            and signal[tp - 1] < iso
            and (
                # PARITY(B15): the literal column 5. Short-circuited, so it is only READ when
                # the two conditions above hold -- which is why it does not throw on aVL.
                _dx_at(Dx, int(loco_on_lvl[-2]), b15_col) > iso
                or abs(_dx_at(Dx, int(loco_on_lvl[-2]), b15_col)) < abs(10 * iso)
            )
        ):
            TON_vector[i - 1] = loco_on_lvl[-2]
        elif (
            len(loco_on_lvl1) > 1
            and len(loco_on_lvl1) < 4
            and abs(loco_on_lvl1[-1] - TON[i - 1]) < abs(loco_on_lvl[-1] - TON[i - 1])
            and len(loco_on_lvl) == 1
            and loco_on_lvl[-1] - fpt[i - 1, 7] < mround(0.06 * samplerate)
        ):
            TON_vector[i - 1] = loco_on_lvl1[-1]
        else:
            TON_vector[i - 1] = loco_on_lvl[-1]

        # ---- T offset ----
        hit_r = np.flatnonzero(Dy_distribution_R >= 1 - _THRESHOLD_DISTRIBUTION)
        if hit_r.size:
            TOFF[i - 1] = tp - 1 + (hit_r[0] + 1)  # THE `- 1` IS HERE. See B11.
        else:
            TOFF[i - 1] = tp - 1 + 80 * (samplerate / 1000)  # And here.

        if loco_off_lvl.size == 0:
            if loco_off_lvl1.size > 0:
                if len(loco_off_lvl1) > 1 and (
                    abs(loco_off_lvl1[1] - TOFF[i - 1]) < abs(loco_off_lvl1[0] - TOFF[i - 1])
                    or abs(signal[int(loco_off_lvl1[0]) - 1]) > 0.5 * abs(signal[tp - 1])
                ):
                    TOFF_vector[i - 1] = loco_off_lvl1[1]
                else:
                    TOFF_vector[i - 1] = loco_off_lvl1[0]
            else:
                TOFF_vector[i - 1] = tp + mround(75e-3 * samplerate)
        elif loco_off_lvl1.size == 0:
            TOFF_vector[i - 1] = loco_off_lvl[0]  # only the level-0 candidate exists
        elif _toff_precedence(
            loco_off_lvl,
            loco_off_lvl1,
            TOFF[i - 1],
            TOFF_vector,
            TPEAK_vector,
            signal,
            tp,
            i,
            samplerate,
        ):
            TOFF_vector[i - 1] = loco_off_lvl[0]  # precedence test picks level 0; kept separate
        else:
            TOFF_vector[i - 1] = loco_off_lvl1[0]

    return TON_vector, TOFF_vector


def _peaks_both_signs(w: F64) -> F64:
    """``[findpeaks(w); findpeaks(-w)]`` -- concatenated, NOT sorted.

    The concatenation order is irrelevant (both callers sort immediately) but the duplication
    is not: the two lists are later pruned with an inclusive ``<=``.
    """
    _, up = mfindpeaks(w)
    _, down = mfindpeaks(-1.0 * w)
    return np.concatenate([up, down]).astype(np.float64)


def _dx_at(Dx: F64, row: int, col: int) -> float:
    """``Dx(row, col)`` with MATLAB's bounds check -- this is where B15 throws."""
    if row < 1 or col < 1 or row > Dx.shape[0] or col > Dx.shape[1]:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            f"Index in position 2 exceeds array bounds. Index must not exceed {Dx.shape[1]}.",
        )
    return float(Dx[row - 1, col - 1])


def _toff_precedence(
    loco_off_lvl: F64,
    loco_off_lvl1: F64,
    toff_i: float,
    TOFF_vector: F64,
    TPEAK_vector: F64,
    signal: F64,
    tp: int,
    i: int,
    samplerate: float,
) -> bool:
    """Transcribed literally: ``(A and B and C and D) or E or F``.

    The grouping is load-bearing: A/B are bounds guards for D's slicing and guard ONLY the
    ``and`` chain -- the branch is still reachable through E or F unchecked. Rewriting it as
    ``(A and B) and (C and D or E or F)`` changes the semantics. Short-circuiting matters too
    (D slices ``signal`` from ``loco_off_lvl(1)``), which is why this is one inline expression
    and not four locals. E/F read ``nanmean(TOFF_vector - TPEAK_vector)`` over a
    NaN-initialised vector -- a prefix mean, NaN and false at beat 1; zero-init would diverge
    on the first half of every record.
    """
    w4 = int(mround(0.04 * samplerate))
    w2 = int(mround(0.02 * samplerate))
    a0 = int(loco_off_lvl[0])
    b0 = int(loco_off_lvl1[0])
    mean_span = mnanmean(TOFF_vector - TPEAK_vector)

    # The parentheses below are EXACTLY MATLAB's parse -- the four guards form one conjunction
    # and E/F are independent escapes. What must never appear is a DIFFERENT grouping, e.g.
    # `(A and B) and (C and D or E or F)`, which would make the bounds guards protect E/F too.
    return bool(
        (
            a0 + w4 < signal.size  # A
            and b0 + w4 < signal.size  # B
            and abs(a0 - toff_i) < w2  # C
            and abs(np.sum(np.diff(signal[a0 - 1 : a0 + w4])))  # D -- lazily evaluated
            < 3 * abs(np.sum(np.diff(signal[b0 - 1 : b0 + w4])))
        )
        or abs(TPEAK_vector[i - 1] - b0) < 0.6 * mean_span  # E -- no bounds check
        or abs(TPEAK_vector[i - 1] - b0) > 1.4 * mean_span  # F -- no bounds check
    )


# --------------------------------------------------------------------------------------
# Write the columns and place the L point.
# --------------------------------------------------------------------------------------


def _place_l_point(fpt: F64, TON_vector: F64, TPEAK_vector: F64, TOFF_vector: F64) -> F64:
    """Columns 10/11/12, then the L point in column 9.

    The three-way cascade picks its second anchor by what is available -- QRS offset (k=0.5),
    else the S peak (k=0.55), else the R peak (k=0.6).

    E16 lives here: the guard is ``all(FPT(:,10) ~= 0)`` and NaN ~= 0 is true, so a NaN T onset
    passes the guard and ``round(NaN)`` propagates into column 9.
    """
    fpt[:, 9] = TON_vector
    fpt[:, 10] = TPEAK_vector
    fpt[:, 11] = TOFF_vector

    if np.all(fpt[:, 9] != 0) and np.all(fpt[:, 7] != 0):
        k = 0.5
        fpt[:, 8] = mround(k * fpt[:, 9] + (1 - k) * fpt[:, 7])
    elif np.all(fpt[:, 9] != 0) and np.all(fpt[:, 6] != 0):
        k = 0.55
        fpt[:, 8] = mround(k * fpt[:, 9] + (1 - k) * fpt[:, 6])
    else:
        k = 0.6
        fpt[:, 8] = mround(k * fpt[:, 9] + (1 - k) * fpt[:, 5])

    return fpt
