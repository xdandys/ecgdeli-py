"""The Q/R/S selection block that ``QRS_Detection`` and ``Check_R_Peaks_Multi`` share.

The block is a verbatim copy in both source files, differing only in the ``donoff`` constant
(25 ms vs 20 ms -- B26), so it lives here once, parameterized by ``(WB, donoff)``.

``R_Synced`` and ``QRS_region`` are two independent arguments on purpose: ``QRS_Detection``
builds ``QRS_region`` from the untrimmed ``R_Synced`` and then trims ``R_Synced``, so the two
can have different lengths and the beat loop indexes ``QRS_region`` with trimmed row numbers.
That is B4; fusing them into one argument would silently fix it and lose the parity gate.

Variable names are MATLAB's throughout so the two can be diffed side by side; ``ruff``'s N806
is waived for ``_matlab/**``.
"""

from __future__ import annotations

import warnings

import numpy as np

from ecgdeli._errors import MatlabIndexError
from ecgdeli.compat import F64, Idx, mquantile, mround, msort, mstd

#: The two QRS extremes are within a factor 2.5 of each other -> the complex is biphasic.
_BIPH_CRIT = 2.0 / 5.0

#: The top two extrema are within 10% of each other -> an "M" (or "W") shaped complex, and the
#: R peak is the *earlier* of the two, not the larger.
_W_CRIT = 9.0 / 10.0

#: The 45-degree rotation of the Poincare plot. Entries are exactly +-1, so the matmul is
#: pure addition and subtraction -- all of the rounding lives in the `/ sqrt(2)` above it.
_POINCARE_ROT = np.array([[1.0, -1.0], [1.0, 1.0]])


def poincare_score(X: F64, index: Idx | slice = slice(None)) -> F64:
    """The 45-degree Poincare rotation (E27), spelled the way MATLAB *parses* it.

    E27: MATLAB's `*1/sqrt(2)*` is a DIVISION -- `*` and `/` share precedence and associate
    left to right, so it parses as `((X-MU) * 1) / sqrt(2) * M`. It does *not* multiply by
    the reciprocal; the two differ by one ULP, which flips inclusive-comparison masks
    downstream and silently breaks 19 of 1849 banked records. Do NOT "simplify" the divide
    into a multiply; `test_remove_waves.py` has the tripwire.

    Args:
        X: The Poincare plot, ``(n, 2)`` -- consecutive RR pairs ``(RR_k, RR_k+1)``.
        index: Which rows the *mean* is taken over. The default selects every row.
    """
    mu = X[index].mean(axis=0)
    out: F64 = ((X - mu) / np.sqrt(2.0)) @ _POINCARE_ROT
    return out


def _ratio(a: float, b: float) -> float:
    """MATLAB's ``a/b``: IEEE semantics (``Inf``/``NaN`` on divide-by-zero), not an exception.

    An extremum amplitude of exactly 0.0 is possible on a filtered signal; MATLAB yields
    ``Inf``/``NaN`` and the comparison is simply false, whereas Python's division would raise.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float64(a) / np.float64(b))


def _abs_ratio(a: float, b: float) -> float:
    return abs(_ratio(a, b))


def _window(signal: F64, lo: int, hi: int) -> F64:
    """``signal(lo:hi)`` with 1-based, inclusive bounds -- and MATLAB's bounds check.

    PARITY(B33): neither caller clamps the +-WB template window, and the crash is reachable
    in ``Check_R_Peaks_Multi`` (caller-supplied FPT). The bound is checked here and raised as
    MATLAB raises it, rather than surfacing later as a broadcast error into ``QRS_Matrix``.
    """
    n = signal.size
    if lo < 1:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            "Array indices must be positive integers or logical values.",
        )
    if hi > n:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            f"Index exceeds the number of array elements. Index must not exceed {n}.",
        )
    return signal[lo - 1 : hi]


def zero_crossings(signal: F64) -> Idx:
    """The **1-based** sample index of every local extremum.

    A sign change in ``diff(signal)``, in either direction. Note the asymmetry MATLAB writes:
    ``>= 0`` on one side of each test and ``< 0`` on the other, so a flat run followed by a
    fall counts and a fall followed by a flat run does not. Transliterated, not tidied.
    """
    dsignal = np.diff(signal)
    if dsignal.size < 2:
        return np.zeros(0, dtype=np.intp)

    a, b = dsignal[:-1], dsignal[1:]
    crossing = ((a >= 0) & (b < 0)) | ((a < 0) & (b >= 0))

    # `find(...)+1` on a 0-based array is `flatnonzero(...)+2`: one +1 to make the `find`
    # 1-based, one because the extremum is the sample after the derivative flips.
    return (np.flatnonzero(crossing) + 2).astype(np.intp)


def qrs_template(signal: F64, R_Synced: F64, WB: int) -> tuple[F64, float]:
    """The dominant-polarity template and ``R_type``.

    Selects the *rhythmically normal* beats by rotating the Poincare plot of consecutive RR
    intervals 45 degrees, keeps those whose window extremes fall inside the IQR of all
    window extremes, averages them, and reads off the dominant polarity.

    Returns ``(Template, R_type)``. ``R_type`` is +1, 0, -1 -- **or NaN**; see B32.
    """
    # X is the Poincare plot (RR_k, RR_k+1), mean-centred and rotated 45 degrees: SCORE[:,0]
    # is the projection onto the identity line, SCORE[:,1] perpendicular to it. The mean is
    # taken over every row (not a subset -- do not "restore" a selection that was never
    # there). See E27 for what is at stake in the shared rotation line.
    RR = np.diff(R_Synced)
    X = np.column_stack([RR[:-1], RR[1:]]) if RR.size >= 2 else np.zeros((0, 2))
    SCORE: F64 = poincare_score(X) if X.size else X

    # The selection is ASYMMETRIC: a lower bound on SCORE[:,0] and no upper one, plus
    # SCORE[:,1] <= 0 (RR_k+1 no longer than RR_k -- on or below the diagonal).
    D1 = np.abs(SCORE[:, 0])
    Thl1 = 2.5 * float(mstd(D1))
    index = (SCORE[:, 0] >= -Thl1) & (SCORE[:, 1] <= 0)

    # X-row k is the beat BETWEEN the two RR intervals, i.e. beat k+1 -- hence `find(index)+1`,
    # which on a 0-based array is `flatnonzero(index)+2`. Then the first and last survivors are
    # dropped so the +-WB window is (usually) in range.
    Ind_QRS_normal: Idx = (np.flatnonzero(index) + 2).astype(np.intp)
    Ind_QRS_normal = Ind_QRS_normal[1:-1]

    # Indexed by `Ind_QRS_normal(k)` -- the CORRECT indexing (T_Detection uses the bare loop
    # counter and drops the selection; that is B9).
    QRS_Matrix: F64 = np.zeros((2 * WB + 1, Ind_QRS_normal.size))
    MP: F64 = np.zeros((Ind_QRS_normal.size, 2))
    for k, beat in enumerate(Ind_QRS_normal):
        centre = int(R_Synced[beat - 1])
        QRS_Matrix[:, k] = _window(signal, centre - WB, centre + WB)
        MP[k, :] = [QRS_Matrix[:, k].max(), QRS_Matrix[:, k].min()]

    # Keep the beats whose window maximum lies in the IQR of maxima AND whose window minimum
    # lies in the IQR of minima.
    Th11 = mquantile(MP[:, 0], 0.25)
    Th12 = mquantile(MP[:, 0], 0.75)
    Th21 = mquantile(MP[:, 1], 0.25)
    Th22 = mquantile(MP[:, 1], 0.75)
    keep = (MP[:, 0] >= Th11) & (MP[:, 0] <= Th12) & (MP[:, 1] >= Th21) & (MP[:, 1] <= Th22)
    QRS_Matrix_selected = QRS_Matrix[:, keep]

    # PARITY(B32): for a record with fewer than 5 beats `Ind_QRS_normal` is empty, so `keep`
    # is all-false and the `mean(QRS_Matrix)` fallback averages a (2*WB+1, 0) matrix into a
    # NaN column; `R_type` is then NaN and every biphasic beat takes the NEGATIVE arm.
    # Replicated with no fix -- any template choice for "no normal beat" would be an invention.
    with warnings.catch_warnings():
        # MATLAB produces the NaN column silently; NumPy warns. Suppressed LOCALLY so a global
        # filter cannot hide a real empty-slice bug elsewhere.
        warnings.simplefilter("ignore", RuntimeWarning)
        source = QRS_Matrix if QRS_Matrix_selected.size == 0 else QRS_Matrix_selected
        Template: F64 = np.asarray(source.mean(axis=1), dtype=np.float64)
        R_type = float(np.sign(Template.max() + Template.min()))

    return Template, R_type


def _pick_from_maximum(
    I_ext: Idx, tmp_ZC: Idx, amplitude: F64, index: Idx, R_type_positive: bool
) -> tuple[int, int, int]:
    """The ``R_type >= 0`` arm and the positive arm.

    Returns ``(RPOS, Qpeak, Speak)``. ``Qpeak``/``Speak`` are **1-based positions within
    tmp_ZC** -- the extrema immediately adjacent *in time*, which is why they are
    ``index +- 1`` and not an amplitude rank.
    """
    del R_type_positive  # documentation of the caller's intent; the body is identical

    if _abs_ratio(amplitude[-2], amplitude[-1]) < _W_CRIT:
        RPOS = int(I_ext[tmp_ZC[index[-1] - 1]])
        Qpeak = int(index[-1]) - 1
        Speak = int(index[-1]) + 1
    else:
        # "M"-like: the top two maxima are within 10% of each other, so the R peak is the
        # EARLIER of them (`min` over positions, not over amplitudes) and Q/S bracket both.
        RPOS = min(int(I_ext[tmp_ZC[index[-1] - 1]]), int(I_ext[tmp_ZC[index[-2] - 1]]))
        Qpeak = min(int(index[-2]), int(index[-1])) - 1
        Speak = max(int(index[-2]), int(index[-1])) + 1
    return RPOS, Qpeak, Speak


def _pick_from_minimum(I_ext: Idx, tmp_ZC: Idx, amplitude: F64, index: Idx) -> tuple[int, int, int]:
    """The ``R_type < 0`` arm and the negative arm.

    The mirror of :func:`_pick_from_maximum`, reading from the bottom of the sorted amplitudes
    instead of the top. (MATLAB's comments say "position of the maximum"; the code takes
    `index(1)`, the minimum -- the comments are wrong, the code is the negative-QRS branch.)
    """
    if _abs_ratio(amplitude[1], amplitude[0]) < _W_CRIT:
        RPOS = int(I_ext[tmp_ZC[index[0] - 1]])
        Qpeak = int(index[0]) - 1
        Speak = int(index[0]) + 1
    else:
        # "W"-like.
        RPOS = min(int(I_ext[tmp_ZC[index[0] - 1]]), int(I_ext[tmp_ZC[index[1] - 1]]))
        Qpeak = min(int(index[1]), int(index[0])) - 1
        Speak = max(int(index[1]), int(index[0])) + 1
    return RPOS, Qpeak, Speak


def select_qrs_peaks(
    signal: F64,
    R_Synced: F64,
    QRS_region: F64,
    WB: int,
    donoff: int,
) -> tuple[F64, F64, F64, F64, F64]:
    """The shared Q/R/S selection: delineate each beat against the dominant-polarity template.

    Args:
        signal: the **filtered** single-lead signal, 1-D. The two callers filter differently,
            so ``I_ext`` is computed on a less smoothed signal in ``Check_R_Peaks_Multi``.
        R_Synced: the R peaks to delineate, 1-based. Drives the template *and* the loop length.
        QRS_region: ``(K, 2)`` search bounds, 1-based. **K may differ from
            ``len(R_Synced)``** -- see the module docstring. This is B4.
        WB: half-window, samples.
        donoff: QRS on/off offset, samples. 25 ms vs 20 ms -- B26.

    Returns:
        ``(QRSonPOS, QPOS, RPOS, SPOS, QRSoffPOS)``, each of length ``len(R_Synced)``.
    """
    I_ext = zero_crossings(signal)
    Template, R_type = qrs_template(signal, R_Synced, WB)
    del Template  # used only to derive R_type

    n_beats = R_Synced.size
    RPOS_vector: F64 = np.zeros(n_beats)
    QPOS_vector: F64 = np.zeros(n_beats)
    SPOS_vector: F64 = np.zeros(n_beats)

    for i in range(n_beats):
        # The search window is QRS_region +- WB, i.e. R +- 2*WB (twice as wide as the region).
        #
        # PARITY(B4): in QRS_Detection `QRS_region` was built from the UNTRIMMED R_Synced, so
        # if the trim dropped k beats, window i belongs to beat i while the template used i+k.
        lo = QRS_region[i, 0] - WB
        hi = QRS_region[i, 1] + WB
        tmp_ZC: Idx = np.flatnonzero((I_ext >= lo) & (I_ext <= hi)).astype(np.intp)

        if tmp_ZC.size == 0:
            # No extremum at all: fall back to the region's midpoint and edges.
            RPOS_vector[i] = mround((QRS_region[i, 0] + QRS_region[i, 1]) / 2)
            QPOS_vector[i] = QRS_region[i, 0]
            SPOS_vector[i] = QRS_region[i, 1]
            continue

        if tmp_ZC.size == 1:
            RPOS_vector[i] = I_ext[tmp_ZC[0]]
            QPOS_vector[i] = QRS_region[i, 0]
            SPOS_vector[i] = QRS_region[i, 1]
            continue

        # MATLAB's sort is STABLE and `index` is 1-based into the time-ordered tmp_ZC, so
        # `index +- 1` is the neighbouring extremum IN TIME, not the next-largest amplitude.
        # That is the whole trick of the Q/S selection.
        amplitude, index = msort(signal[I_ext[tmp_ZC] - 1])

        biphasic = (
            min(_abs_ratio(amplitude[0], amplitude[-1]), _abs_ratio(amplitude[-1], amplitude[0]))
            > _BIPH_CRIT
        )

        if biphasic:
            # The two extremes are within a factor 2.5, so this complex's polarity is
            # ambiguous and the lead's dominant type decides.
            #
            # PARITY(B32): `R_type >= 0` is FALSE when R_type is NaN, so a lead with fewer
            # than 5 beats takes the minimum arm here regardless of its actual polarity.
            if R_type >= 0:
                RPOS, Qpeak, Speak = _pick_from_maximum(
                    I_ext, tmp_ZC, amplitude, index, R_type_positive=True
                )
            else:
                RPOS, Qpeak, Speak = _pick_from_minimum(I_ext, tmp_ZC, amplitude, index)
        elif abs(amplitude[-1]) > abs(amplitude[0]):
            # Unambiguously positive.
            RPOS, Qpeak, Speak = _pick_from_maximum(
                I_ext, tmp_ZC, amplitude, index, R_type_positive=True
            )
        else:
            # Unambiguously negative.
            RPOS, Qpeak, Speak = _pick_from_minimum(I_ext, tmp_ZC, amplitude, index)

        RPOS_vector[i] = RPOS

        # Q and S are the extrema adjacent to R in time; when R is the first or last extremum
        # in the window there is none, and the window edge stands in.
        if Qpeak > 0:
            QPOS_vector[i] = I_ext[tmp_ZC[Qpeak - 1]]
        else:
            QPOS_vector[i] = RPOS - WB
        if Speak <= tmp_ZC.size:
            SPOS_vector[i] = I_ext[tmp_ZC[Speak - 1]]
        else:
            SPOS_vector[i] = RPOS + WB

    # PARITY(B26): donoff is 25 ms in QRS_Detection and 20 ms in Check_R_Peaks_Multi (both
    # comments say "20ms"); it is the one line that differs, hence the argument.
    QRSonPOS_vector: F64 = QPOS_vector - donoff
    QRSoffPOS_vector: F64 = SPOS_vector + donoff

    # Only the FIRST on/Q and the LAST off/S are clamped. Interior beats are never
    # bounds-checked -- which is exactly how B33 stays reachable.
    if n_beats:
        n = signal.size
        QRSonPOS_vector[0] = max(QRSonPOS_vector[0], 1.0)
        QRSoffPOS_vector[-1] = min(QRSoffPOS_vector[-1], float(n))
        QPOS_vector[0] = max(QPOS_vector[0], 2.0)
        SPOS_vector[-1] = min(SPOS_vector[-1], float(n - 1))

    return QRSonPOS_vector, QPOS_vector, RPOS_vector, SPOS_vector, QRSoffPOS_vector
