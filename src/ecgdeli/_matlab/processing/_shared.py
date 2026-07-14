"""The Q/R/S selection block that ``QRS_Detection`` and ``Check_R_Peaks_Multi`` share.

``QRS_Detection.m:297-448`` and ``Check_R_Peaks_Multi.m:106-257`` are a **verbatim copy** of
one another -- line for line, comment for comment. Diffed token by token, exactly one line
inside the shared region differs::

    QRS_Detection.m:428        donoff = round(25e-3*samplerate);
    Check_R_Peaks_Multi.m:237  donoff = round(20e-3*samplerate);   % B26

Both comments say 20 ms. That is the whole of it; everything else in the block is identical,
down to the indentation (QRS_Detection's copy is indented four extra spaces because it sits
inside ``if flag_posR == false``).

So the block lives here once, parameterized by ``(WB, donoff)``.

**Why ``R_Synced`` and ``QRS_region`` are two independent arguments.** They are not a
convenience, and they are not redundant. ``QRS_Detection`` builds ``QRS_region`` from the
**untrimmed** ``R_Synced`` at ``:271`` and then trims ``R_Synced`` on the following lines --
so the two can have different lengths, and the beat loop indexes ``QRS_region`` with
**trimmed** row numbers. That is B4. Fuse the two into one argument, derive the region from
the beats, and the bug is silently fixed -- which would be the single easiest way to lose
this stage's parity gate. ``Check_R_Peaks_Multi`` passes the two consistently and has no B4.

Variable names are MATLAB's throughout (``I_ext``, ``tmp_ZC``, ``Ind_QRS_normal``,
``Qpeak``/``Speak``) so the two can be diffed side by side. ``ruff``'s N806 is waived for
``_matlab/**`` for exactly this reason.
"""

from __future__ import annotations

import warnings

import numpy as np

from ecgdeli._errors import MatlabIndexError
from ecgdeli.compat import F64, Idx, mquantile, mround, msort, mstd

#: `QRS_Detection.m:333` / `Check_R_Peaks_Multi.m:142`. The two QRS extremes are within a
#: factor 2.5 of each other -> the complex is biphasic.
_BIPH_CRIT = 2.0 / 5.0

#: `:334` / `:143`. The top two extrema are within 10% of each other -> an "M" (or "W")
#: shaped complex, and the R peak is the *earlier* of the two, not the larger.
_W_CRIT = 9.0 / 10.0

#: The 45-degree rotation of the Poincare plot. Entries are exactly +-1, so the matmul is
#: pure addition and subtraction -- all of the rounding lives in the `/ sqrt(2)` above it.
_POINCARE_ROT = np.array([[1.0, -1.0], [1.0, 1.0]])


def poincare_score(X: F64, index: Idx | slice = slice(None)) -> F64:
    """The 45-degree Poincare rotation, spelled exactly the way MATLAB *parses* it.

    Six files carry this line byte-for-byte -- `QRS_Detection.m:306`,
    `Check_R_Peaks_Multi.m:115`, `Remove_QRST.m:60`, `T_Detection.m:212`,
    `Check_T_Wave.m:124` and `Create_Template.m:102`::

        SCORE=(X-[mean(X(index,1))*ones(...),mean(X(index,2))*ones(...)])*1/sqrt(2)*[1,-1;1,1];

    **`*1/sqrt(2)*` is a DIVISION.** `*` and `/` share precedence in MATLAB and associate
    left to right, so this parses as `((X-MU) * 1) / sqrt(2) * M` -- it divides by
    `sqrt(2)`. It does *not* multiply by the reciprocal, and the two differ by one ULP.

    One ULP is decisive here, which is why this function exists instead of a comment.
    `Remove_QRST.m:78`'s fallback mask is an **inclusive** comparison --
    `SCORE(:,1) >= min(SCORE(index,1)) & SCORE(:,2) <= max(SCORE(index,2))` -- and two
    different rows of `X` can be *mathematically identical* in `SCORE` (any two beats whose
    `RR_k - RR_k+1` agree). Under the divide they compare equal and the row is kept; under
    the multiply they differ in the last bit and the row is dropped. That changes
    `median(X(index,2))`, hence `L2`, hence the template length, hence `perc` -- and `perc`
    sets every blanking window the function cuts.

    Measured against the 1849 banked corpus lead-records (`P_Detection__exit::ant`)::

        ((X - mu) / sqrt(2))     @ M   ->  exact on 1849/1849,  worst 0.0
        ((X - mu) * (1/sqrt(2))) @ M   ->  WRONG on   19/1849,  worst 2.674e-03

    So do **not** "simplify" the division into a multiplication. It reads as a free
    micro-optimisation and it silently breaks 19 records. `test_remove_waves.py::
    test_the_poincare_rotation_divides_by_sqrt2_and_does_not_multiply` is the tripwire.

    Args:
        X: The Poincare plot, ``(n, 2)`` -- consecutive RR pairs ``(RR_k, RR_k+1)``.
        index: Which rows the *mean* is taken over. MATLAB re-centres on a shrinking
            subset while rotating **all** rows; the default selects every row, which is
            what `QRS_Detection.m:305`'s `index = 1:size(X,1)` amounts to.
    """
    mu = X[index].mean(axis=0)
    out: F64 = ((X - mu) / np.sqrt(2.0)) @ _POINCARE_ROT
    return out


def _ratio(a: float, b: float) -> float:
    """MATLAB's ``a/b``: IEEE semantics, **not** an exception.

    `:351` evaluates ``amplitude(1)/amplitude(end)`` unguarded, and an extremum amplitude of
    exactly 0.0 is perfectly possible on a filtered, isoline-corrected signal. MATLAB yields
    ``Inf`` (or ``NaN`` for 0/0) and the comparison against ``biph_crit`` is then simply
    false. Python's float division *raises*, which would turn a routine beat into a crash
    the original never had.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float64(a) / np.float64(b))


def _abs_ratio(a: float, b: float) -> float:
    return abs(_ratio(a, b))


def _window(signal: F64, lo: int, hi: int) -> F64:
    """``signal(lo:hi)`` with 1-based, inclusive bounds -- and MATLAB's bounds check.

    PARITY(B33): **neither** function clamps the +-WB template window at `:315` / `:124`.
    In ``QRS_Detection`` the *head* is protected by the `:274-277` trim, but the *tail* is
    protected only by B5 -- which tests ``R_Synced(1)+WB`` where ``R_Synced(end)+WB`` was
    meant and therefore never fires. ``Check_R_Peaks_Multi`` clamps neither end, and it
    takes a **caller-supplied** FPT, so the crash is genuinely reachable there.

    A bare NumPy slice would silently truncate and then fail later as a *broadcast* error
    into ``QRS_Matrix[:, k]`` -- a different exception, at a different place, blaming the
    wrong thing. So the bound is checked here and raised as MATLAB raises it.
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
    """`:297-299` / `:106-108`. The **1-based** sample index of every local extremum.

    A sign change in ``diff(signal)``, in either direction. Note the asymmetry MATLAB
    writes: ``>= 0`` on one side of each test and ``< 0`` on the other, so a flat run
    followed by a fall counts and a fall followed by a flat run does not. Transliterated,
    not tidied.
    """
    dsignal = np.diff(signal)
    if dsignal.size < 2:
        return np.zeros(0, dtype=np.intp)

    a, b = dsignal[:-1], dsignal[1:]
    crossing = ((a >= 0) & (b < 0)) | ((a < 0) & (b >= 0))

    # `find(...)+1` on a 0-based array is `flatnonzero(...)+2`: one +1 to make the `find`
    # 1-based, one because the extremum is the sample *after* the derivative flips.
    return (np.flatnonzero(crossing) + 2).astype(np.intp)


def qrs_template(signal: F64, R_Synced: F64, WB: int) -> tuple[F64, float]:
    """`:303-328` / `:112-137`. The dominant-polarity template and ``R_type``.

    Selects the *rhythmically normal* beats by rotating the Poincare plot of consecutive RR
    intervals 45 degrees, keeps those whose window extremes fall inside the IQR of all
    window extremes, averages them, and reads off the dominant polarity.

    Returns ``(Template, R_type)``. ``R_type`` is +1, 0, -1 -- **or NaN**; see B32.
    """
    # `:303-306`. X is the Poincare plot (RR_k, RR_k+1), mean-centred and rotated 45
    # degrees: SCORE[:,0] is the projection ONTO the identity line, SCORE[:,1] the
    # projection perpendicular to it.
    #
    # `:305` sets `index = 1:size(X,1)` and `:306` then writes `mean(X(index,1))`. That is
    # the identity -- it selects every row. It *looks* like a subset selection and it is
    # not; do not "restore" a selection that was never there. Unlike `Remove_QRST.m:56-69`,
    # which runs the same rotation twice over a *shrinking* subset, this one is a single
    # pass -- same prelude, different algorithm, and `poincare_score` is the only line the
    # two are allowed to share. See E27 for what is at stake in that line.
    RR = np.diff(R_Synced)
    X = np.column_stack([RR[:-1], RR[1:]]) if RR.size >= 2 else np.zeros((0, 2))
    SCORE: F64 = poincare_score(X) if X.size else X

    # `:308-310`. Note the selection is ASYMMETRIC: a lower bound on SCORE[:,0] and no upper
    # one, plus SCORE[:,1] <= 0 (RR_k+1 no longer than RR_k -- on or below the diagonal).
    D1 = np.abs(SCORE[:, 0])
    Thl1 = 2.5 * float(mstd(D1))
    index = (SCORE[:, 0] >= -Thl1) & (SCORE[:, 1] <= 0)

    # `:311-312`. X-row k is the beat BETWEEN the two RR intervals, i.e. beat k+1 -- hence
    # `find(index)+1`, which on a 0-based array is `flatnonzero(index)+2`. Then the first
    # and last survivors are dropped so the +-WB window is (usually) in range.
    Ind_QRS_normal: Idx = (np.flatnonzero(index) + 2).astype(np.intp)
    Ind_QRS_normal = Ind_QRS_normal[1:-1]

    # `:312-317`. `Ind_QRS_normal(k)` -- the CORRECT indexing. T_Detection.m:226 writes the
    # same loop with the bare loop counter and silently discards the selection (B9); that
    # this one is right is what proves B9 is a bug rather than a design.
    QRS_Matrix: F64 = np.zeros((2 * WB + 1, Ind_QRS_normal.size))
    MP: F64 = np.zeros((Ind_QRS_normal.size, 2))
    for k, beat in enumerate(Ind_QRS_normal):
        centre = int(R_Synced[beat - 1])
        QRS_Matrix[:, k] = _window(signal, centre - WB, centre + WB)
        MP[k, :] = [QRS_Matrix[:, k].max(), QRS_Matrix[:, k].min()]

    # `:318-322`. Keep the beats whose window maximum lies in the IQR of maxima AND whose
    # window minimum lies in the IQR of minima.
    Th11 = mquantile(MP[:, 0], 0.25)
    Th12 = mquantile(MP[:, 0], 0.75)
    Th21 = mquantile(MP[:, 1], 0.25)
    Th22 = mquantile(MP[:, 1], 0.75)
    keep = (MP[:, 0] >= Th11) & (MP[:, 0] <= Th12) & (MP[:, 1] >= Th21) & (MP[:, 1] <= Th22)
    QRS_Matrix_selected = QRS_Matrix[:, keep]

    # PARITY(B32): `:323-328`. `Ind_QRS_normal` is EMPTY for any record with fewer than 5
    # beats -- `find(index)` yields at most N-2 entries, `+1`, and then `(2:end-1)` needs
    # three of them to survive. This is not exotic: the committed snippet
    # `snippets_fpt/mitdb__106.npz` carries a 4-beat FPT.
    #
    # MATLAB then walks off a cliff, quietly. `quantile([])` is NaN, so `keep` is all-false,
    # so `QRS_Matrix_selected` is empty, so `:324` takes the `mean(QRS_Matrix, 2)` fallback
    # -- of a (2*WB+1, 0) matrix, which is a column of NaN. `sign(NaN + NaN)` is NaN, and
    # `if R_type >= 0` at `:352` is then FALSE, so every biphasic beat silently takes the
    # NEGATIVE arm.
    #
    # Replicated, with no fix behind the flag. `:323` ALREADY has an `isempty` guard and the
    # author did not extend it to an empty QRS_Matrix -- there is no sibling, comment or
    # adjacent guard that says what the template should be when no beat is rhythmically
    # normal, so any fix here would be an invention on the hot path. Stage 10's clinical
    # metrics can decide. See PARITY.md.
    with warnings.catch_warnings():
        # MATLAB produces the NaN column silently; NumPy warns. Suppressed LOCALLY -- a
        # global filter would hide a real empty-slice bug somewhere else, and a future
        # `-W error` would turn replicated MATLAB behaviour into a crash it never had.
        warnings.simplefilter("ignore", RuntimeWarning)
        source = QRS_Matrix if QRS_Matrix_selected.size == 0 else QRS_Matrix_selected
        Template: F64 = np.asarray(source.mean(axis=1), dtype=np.float64)
        R_type = float(np.sign(Template.max() + Template.min()))

    return Template, R_type


def _pick_from_maximum(
    I_ext: Idx, tmp_ZC: Idx, amplitude: F64, index: Idx, R_type_positive: bool
) -> tuple[int, int, int]:
    """The ``R_type >= 0`` arm (`:352-361`) and the positive arm (`:384-392`).

    MATLAB writes this block **three times** across the two files, byte-identical bar the
    argument order of one `min` (`:359` vs `:390`), which is semantically irrelevant.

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
    """The ``R_type < 0`` arm (`:363-371`) and the negative arm (`:404-412`).

    The mirror of :func:`_pick_from_maximum`, reading from the bottom of the sorted
    amplitudes instead of the top. (MATLAB's comments at `:405`/`:409` say "position of the
    maximum"; the code takes `index(1)`, which is the **minimum**. The comments are wrong,
    the code is deliberate -- this is the negative-QRS branch.)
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
    """`QRS_Detection.m:296-448` = `Check_R_Peaks_Multi.m:105-257`.

    Args:
        signal: the **filtered** single-lead signal, 1-D. Note the two callers filter
            differently (0.5-30 Hz band-pass vs a bare 0.5 Hz high-pass below 500 Hz), which
            is the largest behavioural difference between them -- ``I_ext`` is computed on a
            far less smoothed signal in ``Check_R_Peaks_Multi``.
        R_Synced: the R peaks to delineate, 1-based. Drives the template *and* the loop
            length.
        QRS_region: ``(K, 2)`` search bounds, 1-based. **K may differ from
            ``len(R_Synced)``** -- see the module docstring. This is B4.
        WB: half-window, samples. ``mround(0.05*fs)`` / ``ceil(50e-3*fs)``.
        donoff: QRS on/off offset, samples. 25 ms vs 20 ms -- B26.

    Returns:
        ``(QRSonPOS, QPOS, RPOS, SPOS, QRSoffPOS)``, each of length ``len(R_Synced)``.
    """
    I_ext = zero_crossings(signal)
    Template, R_type = qrs_template(signal, R_Synced, WB)
    del Template  # `:328` uses it only to derive R_type

    n_beats = R_Synced.size
    RPOS_vector: F64 = np.zeros(n_beats)
    QPOS_vector: F64 = np.zeros(n_beats)
    SPOS_vector: F64 = np.zeros(n_beats)

    for i in range(n_beats):
        # `:338`. The search window is QRS_region +- WB, i.e. R +- 2*WB -- effectively
        # +-100 ms, twice as wide as the region itself.
        #
        # PARITY(B4): `QRS_region[i]` is row i of a table that, in QRS_Detection, was built
        # from the UNTRIMMED R_Synced. If the `:274-277` trim dropped k beats, every window
        # here belongs to beat i while the template was built from beat i+k.
        lo = QRS_region[i, 0] - WB
        hi = QRS_region[i, 1] + WB
        tmp_ZC: Idx = np.flatnonzero((I_ext >= lo) & (I_ext <= hi)).astype(np.intp)

        if tmp_ZC.size == 0:
            # `:340-343`. No extremum at all: fall back to the region's midpoint and edges.
            RPOS_vector[i] = mround((QRS_region[i, 0] + QRS_region[i, 1]) / 2)
            QPOS_vector[i] = QRS_region[i, 0]
            SPOS_vector[i] = QRS_region[i, 1]
            continue

        if tmp_ZC.size == 1:
            # `:344-347`.
            RPOS_vector[i] = I_ext[tmp_ZC[0]]
            QPOS_vector[i] = QRS_region[i, 0]
            SPOS_vector[i] = QRS_region[i, 1]
            continue

        # `:349`. MATLAB's sort is STABLE and `index` is 1-based into tmp_ZC, which is
        # itself time-ordered -- so `index +- 1` is the neighbouring extremum IN TIME, not
        # the next-largest amplitude. That is the whole trick of the Q/S selection.
        amplitude, index = msort(signal[I_ext[tmp_ZC] - 1])

        biphasic = (
            min(_abs_ratio(amplitude[0], amplitude[-1]), _abs_ratio(amplitude[-1], amplitude[0]))
            > _BIPH_CRIT
        )

        if biphasic:
            # `:351`. The two extremes are within a factor 2.5, so the polarity of THIS
            # complex is ambiguous and the lead's dominant type decides.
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
            # `:383`. Unambiguously positive.
            RPOS, Qpeak, Speak = _pick_from_maximum(
                I_ext, tmp_ZC, amplitude, index, R_type_positive=True
            )
        else:
            # `:403`. Unambiguously negative.
            RPOS, Qpeak, Speak = _pick_from_minimum(I_ext, tmp_ZC, amplitude, index)

        RPOS_vector[i] = RPOS

        # `:373-382`. Identical in all three arms. Q and S are the extrema adjacent to R in
        # time; when R is the first or last extremum in the window there is none, and the
        # window edge stands in.
        if Qpeak > 0:
            QPOS_vector[i] = I_ext[tmp_ZC[Qpeak - 1]]
        else:
            QPOS_vector[i] = RPOS - WB
        if Speak <= tmp_ZC.size:
            SPOS_vector[i] = I_ext[tmp_ZC[Speak - 1]]
        else:
            SPOS_vector[i] = RPOS + WB

    # `:427-430` / `:236-239`. PARITY(B26): donoff is 25 ms in QRS_Detection and 20 ms in
    # Check_R_Peaks_Multi, and BOTH comments say "20ms". It is the one line that differs
    # inside this block, which is why it is an argument.
    QRSonPOS_vector: F64 = QPOS_vector - donoff
    QRSoffPOS_vector: F64 = SPOS_vector + donoff

    # `:433-448` / `:242-257`. Only the FIRST on/Q and the LAST off/S are clamped. Interior
    # beats are never bounds-checked -- which is exactly how B33 stays reachable.
    if n_beats:
        n = signal.size
        QRSonPOS_vector[0] = max(QRSonPOS_vector[0], 1.0)
        QRSoffPOS_vector[-1] = min(QRSoffPOS_vector[-1], float(n))
        QPOS_vector[0] = max(QPOS_vector[0], 2.0)
        SPOS_vector[-1] = min(SPOS_vector[-1], float(n - 1))

    return QRSonPOS_vector, QPOS_vector, RPOS_vector, SPOS_vector, QRSoffPOS_vector
