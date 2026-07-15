"""Port of ``ECG_Processing/Create_Template.m``.

Build a template of a whole beat (``'ECG'``) or just the QRS complex (``'QRS'``) by
averaging the rhythmically- and morphologically-normal beats. **Nothing in ECGdeli calls
this** -- grep the whole ``porting/original/`` tree and the only mention is the file's own
header example. It is a public, off-the-hot-path leaf, ported under D2 ("everything
runnable").

Reads FPT column **6** (R peak) only; returns ``(Template, posRpeak, ampRpeak,
Template_matrix)``.

Three registered defects live here, plus the E27 line:

**B8 -- the documented default call cannot run.** ``:55`` writes ``varargin='ECG'`` when no
type is given, turning ``varargin`` into a *char array*; ``:70``'s ``varargin{1}`` then brace-
indexes a char and MATLAB throws ``MATLAB:cellRefFromNonCell``. So ``Create_Template(sig, fs,
FPT)`` -- the signature in the header's own docstring -- is unrunnable. The three runnable
forms (``'ECG'``, ``'QRS'``, and the ``[L1 L2]`` length override) work. Banked at
``tests/goldens/crash/B8_create_template_default.npz`` since Stage 0.

**B21 (`:187`) and the `randn` path (`:136`) are both dead / untestable-by-golden.** ``:187``
indexes ``Matrix_ecg``'s columns with FPT *beat numbers*, which run past the column count --
but it is the ``else`` of ``if any(T2>=Th)`` and ``Th=quantile(T2,0.15) <= max(T2)``, so
``any(T2>=Th)`` is **always** true and ``:187`` is unreachable. ``:136``'s ``randn`` (the
repo's only stochastic call) fires only when *no* beat is rhythmically normal; its Template
*values* are random and cannot be goldened, though its scalar outputs (``posRpeak``,
``ampRpeak``, length) are deterministic and are.

**B22 (`:222/:224`) -- the QRS template is never de-meaned.** ``:222`` correctly de-means
``Template``; ``:224`` then subtracts ``mean(Template)`` -- now ~0 -- from ``Template_matrix``
instead of de-meaning the matrix by its own mean. Live on the ``'QRS'`` path.

**E27** -- ``:102``'s ``*1/sqrt(2)*`` is a **division**. Inherit
:func:`~ecgdeli._matlab.processing._shared.poincare_score`; do not re-spell it.

Things a reader will want to tidy, and must not
-----------------------------------------------

**Do not "fix" B21 or the ``randn`` return.** Both are documented dead/warning paths; a helpful
guard would invent behaviour on a branch MATLAB never reaches.

**Do not simplify ``:224`` to de-mean the matrix.** That *is* the B22 repair, and it lives
behind the fidelity flag -- applying it unconditionally erases the defect the golden pins.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabError, MatlabIndexError, MatlabValueError
from ecgdeli._fidelity import strict_matlab
from ecgdeli._matlab.filtering.isoline_correction import Isoline_Correction
from ecgdeli._matlab.processing._shared import poincare_score
from ecgdeli._matlab.processing.l_operator import l_operator
from ecgdeli.compat import (
    F64,
    Idx,
    mmax2,
    mmean_rows,
    mmedian,
    mmin2,
    mquantile,
    mround,
    mstd,
)


def _b22_demean_matrix() -> bool:
    """B22: de-mean ``Template_matrix`` by its **own** per-column mean.

    ``matlab`` (``False``) replicates ``:224`` -- subtract ``mean(Template)``, which ``:222``
    has just driven to ~0, so the matrix is never de-meaned. ``fixed`` (``True``) subtracts
    ``mean(Template_matrix)`` (MATLAB reduces a matrix along its first dimension, so this is a
    per-column de-mean). Live only on the ``'QRS'`` path.
    """
    return not strict_matlab()


def _b21_columns_by_beat_number() -> bool:
    """B21: `:187` indexes ``Matrix_ecg`` columns with FPT **beat numbers**, out of bounds.

    Dead code -- ``Th = quantile(T2, 0.15) <= max(T2)`` makes ``any(T2>=Th)`` always true, so
    the ``else`` never runs. ``matlab`` replicates the buggy indexing (and raises MATLAB's
    ``badsubscript`` if ever reached); the flag exists **only for the sabotage matrix**, to
    answer whether the branch is merely dead or genuinely unobservable -- like
    ``t_detection._B12_USE_FIXED_WINDOW``. There is no well-defined repair (the intended
    fallback is unrecorded), so ``fixed`` substitutes the only sane alternative,
    ``mean(Matrix_ecg, 2)`` over every column.
    """
    return strict_matlab()


def Create_Template(
    signal: ArrayLike, samplerate: float, FPT: ArrayLike, *varargin: object
) -> tuple[F64, int, float, F64]:
    """``Create_Template.m:47``: a beat/QRS template from the normal beats.

    Args:
        signal: One ECG lead. Must be a vector (`:50`).
        samplerate: Hz.
        FPT: The N x 13 fiducial point table, **1-based**; only column 6 (R peak) is read.
        *varargin: ``()`` -> **B8, raises** (the documented default is unrunnable); a type
            string ``'ECG'``/``'ecg'``/``'QRS'``/``'qrs'``; optionally a second ``[L1, L2]``
            length override.

    Returns:
        ``(Template, posRpeak, ampRpeak, Template_matrix)`` -- the template column, the R-peak
        offset (1-based) and amplitude within it, and the matrix of beats it was built from.

    Raises:
        MatlabValueError: `:51`, the signal is not a vector; `:76`, the type string is
            unrecognised.
        MatlabError: `:70`, **B8** -- the empty-``varargin`` default call
            (``MATLAB:cellRefFromNonCell``).
        MatlabIndexError: `:187`, **B21** -- if the dead branch is ever reached
            (``MATLAB:badsubscript``).
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim > 1 and min(sig.shape) != 1:
        raise MatlabValueError("", "The input ECG signal must be a vector.")  # `:50-52`
    fpt = np.array(FPT, dtype=np.float64, copy=True)
    if fpt.ndim == 1:
        fpt = fpt[np.newaxis, :]

    # `:54-67`. varargin handling. The empty branch (`:55-56`) writes a CHAR array; `:70`'s
    # brace index then throws -- that is B8, and it is why the documented default call cannot
    # run. Nothing between the assignment and the throw executes, so raising here (after the
    # `:50` vector check, as MATLAB does) is faithful.
    if len(varargin) == 0:
        # PARITY(B8): `:55-56` -> `:70`. `varargin='ECG'` is a char; `varargin{1}` brace-
        # indexes it. Message + identifier pinned by `crash/B8_create_template_default`.
        raise MatlabError(
            "MATLAB:cellRefFromNonCell",
            "Brace indexing is not supported for variables of type char.",
        )

    diff6 = np.diff(fpt[:, 5])
    if len(varargin) > 1:
        length_override = np.asarray(varargin[1], dtype=np.float64).ravel()  # `:59-60`
        L1 = float(length_override[0])
        L2 = float(length_override[1])
        flag_length = True  # `:61`
    else:
        # `:63-64`. min(...) omits NaN (MATLAB); median of an empty diff is NaN.
        L1 = mround(mmin2(1 / 3 * mmedian(diff6), 500 / 1000 * samplerate))
        L2 = mround(mmin2(0.6 * mmedian(diff6), 1000 / 1000 * samplerate))
        flag_length = False  # `:65`

    # `:70-77`. Type dispatch. `varargin{1}` on the runnable forms is a plain string.
    type_str = str(varargin[0])
    if type_str in ("ECG", "ecg", "QRS", "qrs"):
        case_var = type_str in ("QRS", "qrs")
    else:
        raise MatlabValueError("", "Template type not recognized")  # `:76`

    # `:80-88` force a column; the port is 1-D throughout. `:91` removes the isoline.
    sig = sig.ravel()
    sig = np.asarray(Isoline_Correction(sig)[0], dtype=np.float64).ravel()
    L = int(L1 + L2 + 1)  # `:93`

    # `:95-112`. Preselect rhythmically-regular beats by rotating the Poincare plot 45 deg and
    # keeping those inside a shrinking IQR-like box, re-centring the mean each iteration.
    RR = np.diff(fpt[:, 5])  # `:98`
    if RR.size < 2:
        # PARITY: fewer than three beats. MATLAB's `X=[RR(1:end-1),RR(2:end)]` (`:99`) is then
        # a `1x0` (or `0x0`) empty, so `:102`'s `mean(X(index,1))` indexes column 1 of a
        # zero-column array and throws `badsubscript` -- the SAME shape rule as `T_Detection`'s
        # `< 3`-beat throw. Unlike `Check_T_Wave`, this function has no `size(FPT,1)<3` guard.
        raise MatlabIndexError("MATLAB:badsubscript", "Index in position 2 exceeds array bounds.")
    X = np.column_stack([RR[:-1], RR[1:]])  # `:99`
    sel: Any = slice(None)  # `:100`. `index = 1:size(X,1)` selects every row (then a bool mask).
    SCORE = np.zeros((0, 2))
    Thl1 = Thl2 = 0.0
    mask = np.zeros(X.shape[0], dtype=bool)
    for _ in range(2):  # `:101`
        SCORE = poincare_score(X, sel) if X.size else X  # `:102`. E27: division by sqrt(2).
        D1 = np.abs(SCORE[:, 0])  # `:103`
        D2 = np.abs(SCORE[:, 1])  # `:104`
        Thl1 = 2.5 * float(mstd(D1))  # `:105`
        Thl2 = 0.7 * float(mstd(D2))  # `:106`
        mask = (D1 < Thl1) & (D2 < Thl2)  # `:107`
        sel = mask
        if not mask.any():  # `:108`. `all(~index)`.
            break

    Preselected_Beats_Index: Idx = (np.flatnonzero(mask) + 2).astype(np.intp)  # `:112`

    # `:114-129`. Too few survivors -> a looser rule, and (unless overridden) a shorter L2.
    if len(Preselected_Beats_Index) < 1 / 3 * fpt.shape[0]:  # `:116`
        if not mask.any():  # `:117`. `all(~index)`.
            mask = (SCORE[:, 0] >= -Thl1) & (SCORE[:, 1] <= Thl2)  # `:118`
        else:
            mask = (SCORE[:, 0] >= float(SCORE[mask, 0].min())) & (SCORE[:, 1] <= 0)  # `:120`
        Preselected_Beats_Index = (np.flatnonzero(mask) + 2).astype(np.intp)  # `:122`
        if not flag_length:  # `:123`
            L1 = mround(mmin2(1 / 3 * mmedian(np.diff(fpt[:, 5])), 500 / 1000 * samplerate))
            with warnings.catch_warnings():  # median of an empty selection warns; MATLAB is silent
                warnings.simplefilter("ignore", RuntimeWarning)
                L2 = mround(mmin2(2 / 3 * mmedian(X[mask, 1]), 1000 / 1000 * samplerate))  # `:125`
            L = int(L1 + L2 + 1)  # `:126`

    # `:131-141`. No normal beat at all -> a RANDOM template, returned early with a warning.
    # The values are stochastic (the repo's only `randn`) and untestable-by-golden; the scalar
    # outputs are deterministic. MATLAB never assigns Template_matrix here, so a 4-output call
    # would error; we hand back an empty matrix rather than crash the Python caller.
    if Preselected_Beats_Index.size == 0:
        # `:136`. The repo's only `randn`. Legacy API on purpose -- it mirrors MATLAB's
        # `randn(...)` on an untestable-by-golden warning path; the values are discarded.
        Template = np.random.randn(int(L1 + L2 + 1))  # noqa: NPY002
        print("Warning: Not Enough QRS complexes to build a Template")  # `:139`
        return Template, int(L1 + 1), 1.0, np.zeros((0, 0))  # `:137-140`

    # `:144-153`. Drop beats whose +-L window overruns either signal border.
    r_of = fpt[Preselected_Beats_Index - 1, 5]
    if r_of[0] - L1 < 1:  # `:146`
        keep = np.flatnonzero(r_of - L1 >= 1)  # `:147`, find(...,1,'first')
        Preselected_Beats_Index = (
            Preselected_Beats_Index[keep[0] :] if keep.size else Preselected_Beats_Index[:0]
        )
        r_of = fpt[Preselected_Beats_Index - 1, 5]
    if r_of.size and r_of[-1] + L2 > sig.size:  # `:150`
        keep = np.flatnonzero(r_of + L2 <= sig.size)  # `:151`, find(...,1,'last')
        Preselected_Beats_Index = (
            Preselected_Beats_Index[: keep[-1] + 1] if keep.size else Preselected_Beats_Index[:0]
        )

    # `:155-171`. Stack each beat's +-L window into a column, then keep those whose window
    # extremes fall inside the IQR of all extremes.
    n_pre = Preselected_Beats_Index.size
    Matrix_ecg: F64 = np.zeros((L, n_pre))
    MP: F64 = np.zeros((n_pre, 2))
    for i, beat in enumerate(Preselected_Beats_Index):
        centre = int(fpt[beat - 1, 5])
        Matrix_ecg[:, i] = sig[centre - int(L1) - 1 : centre + int(L2)]  # `:160`
        MP[i, :] = [Matrix_ecg[:, i].max(), Matrix_ecg[:, i].min()]  # `:161`
    Th11 = mquantile(MP[:, 0], 0.25)  # `:163`
    Th12 = mquantile(MP[:, 0], 0.75)  # `:164`
    Th21 = mquantile(MP[:, 1], 0.25)  # `:165`
    Th22 = mquantile(MP[:, 1], 0.75)  # `:166`
    Selected_Beats_Index = (
        (MP[:, 0] >= Th11) & (MP[:, 0] <= Th12) & (MP[:, 1] >= Th21) & (MP[:, 1] <= Th22)
    )  # `:167`
    if not Selected_Beats_Index.sum():  # `:168`
        Selected_Beats_Index = np.ones(n_pre, dtype=bool)  # `:169`
    Template = np.asarray(Matrix_ecg[:, Selected_Beats_Index].mean(axis=1))  # `:171`

    # `:173-196`. Refine by cross-similarity (l_operator): drop the worst-correlating beats,
    # twice, tightening the threshold on the last pass.
    nit = 2
    T2: F64 = np.zeros(Matrix_ecg.shape[1])
    Th = 0.0
    for j in range(1, nit + 1):  # `:177`
        T2 = np.zeros(Matrix_ecg.shape[1])
        for i in range(T2.size):
            T2[i] = l_operator(Matrix_ecg[:, i], Template)  # `:180`
        Th = mquantile(T2, 0.15)  # `:182`
        if np.any(T2 >= Th):  # `:184`
            Template = np.asarray(Matrix_ecg[:, T2 >= Th].mean(axis=1))  # `:185`
        else:
            # PARITY(B21): `:187`. Dead -- `Th=quantile(T2,0.15) <= max(T2)`, so `:184` is
            # always true. The `matlab` arm replicates the out-of-bounds column index.
            Template = _mean_columns_by_beat_number(Matrix_ecg, Preselected_Beats_Index)
        if j == nit:  # `:190`
            Th = mmax2(mquantile(T2, 0.2), 0.75)  # `:191`
            if np.any(T2 >= Th):  # `:192`
                Template = np.asarray(Matrix_ecg[:, T2 >= Th].mean(axis=1))  # `:193`

    Template_matrix: F64 = Matrix_ecg[:, T2 >= Th]  # `:199`

    if Template_matrix.size:  # `:201`
        # `:203-205`. Remove the isoline of the *stacked* beats (column-major flatten), then
        # subtract it from both the template and the matrix.
        _, offset, _, _ = Isoline_Correction(Template_matrix.flatten(order="F"))
        off = float(np.asarray(offset).ravel()[0])
        Template = Template - off  # `:204`
        Template_matrix = Template_matrix - off  # `:205`
        ampRpeak = float(Template[int(L1)])  # `:208`. Template(L1+1).
        posRpeak = int(L1 + 1)  # `:209`

        if case_var:  # `:212`. Crop to just the QRS complex.
            n1 = int(mround(samplerate * 0.08))  # `:213`
            n2 = int(mround(samplerate * 0.11))  # `:214`
            if int(L1) - n1 < 1:  # `:215`
                n1 = int(L1)
            if n2 > int(L2):  # `:218`
                n2 = int(L2) - 1
            lo = int(L1) + 1 - n1
            Template = Template[lo - 1 : int(L1) + 1 + n2]  # `:221`
            Template = Template - float(np.mean(Template))  # `:222`. De-means Template.
            Template_matrix = Template_matrix[lo - 1 : int(L1) + 1 + n2, :]  # `:223`
            # PARITY(B22): `:224`. MATLAB subtracts mean(Template) -- now ~0 -- so the matrix
            # is NOT de-meaned. `fixed` de-means it by its own (per-column) mean instead.
            demean = (
                mmean_rows(Template_matrix) if _b22_demean_matrix() else float(np.mean(Template))
            )
            Template_matrix = Template_matrix - demean
            ampRpeak = float(Template[n1])  # `:225`. Template(n1+1).
            posRpeak = int(n1 + 1)  # `:226`

        if ampRpeak == 0:  # `:229`. (The normalisation at `:230/:234` is commented out upstream.)
            posRpeak = int(np.argmax(np.abs(Template))) + 1  # `:232`
            ampRpeak = float(Template[posRpeak - 1])  # `:233`
    else:
        # `:236-242`. Beat selection emptied the matrix -> a plain average template.
        print("Average template is used...")  # `:238`
        Template = np.asarray(Matrix_ecg[:, Selected_Beats_Index].mean(axis=1))  # `:239`
        ampRpeak = float(Template[int(L1)])  # `:241`
        posRpeak = int(L1 + 1)  # `:242`

    return Template, posRpeak, ampRpeak, np.asarray(Template_matrix, dtype=np.float64)


def _mean_columns_by_beat_number(Matrix_ecg: F64, Preselected_Beats_Index: Idx) -> F64:
    """`:187`, transcribed with MATLAB's bounds check. See :func:`_b21_columns_by_beat_number`.

    ``Matrix_ecg`` has ``len(Preselected_Beats_Index)`` columns, but ``:187`` indexes them
    with the *beat numbers* themselves -- which reach up to ``size(FPT,1)`` -- so any beat
    number past the column count runs off the end and MATLAB raises ``badsubscript``. A bare
    NumPy fancy-index would wrap negative or raise a different, less informative error.
    """
    if not _b21_columns_by_beat_number():
        return np.asarray(Matrix_ecg.mean(axis=1))  # sabotage-only "fix": average every column
    ncols = Matrix_ecg.shape[1]
    if Preselected_Beats_Index.max(initial=0) > ncols:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            f"Index exceeds the number of array elements. Index must not exceed {ncols}.",
        )
    return np.asarray(Matrix_ecg[:, Preselected_Beats_Index - 1].mean(axis=1))
