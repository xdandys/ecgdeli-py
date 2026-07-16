"""Port of ``ECG_Processing/Create_Template.m``.

Build a template of a whole beat (``'ECG'``) or just the QRS complex (``'QRS'``) by
averaging the rhythmically- and morphologically-normal beats. Nothing in ECGdeli calls it.
Reads FPT column 6 (R peak) only; returns ``(Template, posRpeak, ampRpeak, Template_matrix)``.

Registered defects: B8 -- the documented default call ``Create_Template(sig, fs, FPT)`` is
unrunnable (empty varargin becomes a char array and brace-indexing throws). B21 -- a dead,
out-of-bounds column index, unreachable because ``any(T2>=Th)`` is always true. The ``randn``
path -- a random template when no beat is rhythmically normal (untestable-by-golden; its
scalar outputs are still deterministic). B22 -- the QRS ``Template_matrix`` is never de-meaned.
E27 -- the ``1/sqrt(2)`` rotation is a division, inherited from ``poincare_score``; do not
re-spell it. Do not "fix" B21/randn/B22: all are behind the fidelity flag or dead branches.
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
    """B22: de-mean ``Template_matrix`` by its own per-column mean.

    ``matlab`` (``False``) subtracts ``mean(Template)``, already driven to ~0, so the matrix is
    never de-meaned; ``fixed`` (``True``) subtracts the per-column mean. QRS path only.
    """
    return not strict_matlab()


def _b21_columns_by_beat_number() -> bool:
    """B21: indexes ``Matrix_ecg`` columns with FPT beat numbers, out of bounds.

    Dead code -- ``any(T2>=Th)`` is always true, so the ``else`` never runs. ``matlab``
    replicates the buggy indexing (raising ``badsubscript`` if reached); ``fixed`` averages
    every column. The flag exists only for the sabotage matrix.
    """
    return strict_matlab()


def Create_Template(
    signal: ArrayLike, samplerate: float, FPT: ArrayLike, *varargin: object
) -> tuple[F64, int, float, F64]:
    """A beat/QRS template from the normal beats.

    Args:
        signal: One ECG lead. Must be a vector.
        samplerate: Hz.
        FPT: The N x 13 fiducial point table, **1-based**; only column 6 (R peak) is read.
        *varargin: ``()`` -> **B8, raises** (the documented default is unrunnable); a type
            string ``'ECG'``/``'ecg'``/``'QRS'``/``'qrs'``; optionally a second ``[L1, L2]``
            length override.

    Returns:
        ``(Template, posRpeak, ampRpeak, Template_matrix)`` -- the template column, the R-peak
        offset (1-based) and amplitude within it, and the matrix of beats it was built from.

    Raises:
        MatlabValueError: the signal is not a vector, or the type string is unrecognised.
        MatlabError: **B8** -- the empty-``varargin`` default call.
        MatlabIndexError: **B21** -- if the dead branch is ever reached.
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim > 1 and min(sig.shape) != 1:
        raise MatlabValueError("", "The input ECG signal must be a vector.")
    fpt = np.array(FPT, dtype=np.float64, copy=True)
    if fpt.ndim == 1:
        fpt = fpt[np.newaxis, :]

    # varargin handling. The empty branch writes a CHAR array; the later brace index then
    # throws -- that is B8, why the documented default call cannot run. Raising here (after the
    # vector check, as MATLAB does) is faithful.
    if len(varargin) == 0:
        # PARITY(B8): empty varargin becomes the char 'ECG'; brace-indexing it throws.
        raise MatlabError(
            "MATLAB:cellRefFromNonCell",
            "Brace indexing is not supported for variables of type char.",
        )

    diff6 = np.diff(fpt[:, 5])
    if len(varargin) > 1:
        length_override = np.asarray(varargin[1], dtype=np.float64).ravel()
        L1 = float(length_override[0])
        L2 = float(length_override[1])
        flag_length = True
    else:
        # min(...) omits NaN (MATLAB); median of an empty diff is NaN.
        L1 = mround(mmin2(1 / 3 * mmedian(diff6), 500 / 1000 * samplerate))
        L2 = mround(mmin2(0.6 * mmedian(diff6), 1000 / 1000 * samplerate))
        flag_length = False

    # Type dispatch. `varargin{1}` on the runnable forms is a plain string.
    type_str = str(varargin[0])
    if type_str in ("ECG", "ecg", "QRS", "qrs"):
        case_var = type_str in ("QRS", "qrs")
    else:
        raise MatlabValueError("", "Template type not recognized")

    # Force a column (the port is 1-D throughout), then remove the isoline.
    sig = sig.ravel()
    sig = np.asarray(Isoline_Correction(sig)[0], dtype=np.float64).ravel()
    L = int(L1 + L2 + 1)

    # Preselect rhythmically-regular beats by rotating the Poincare plot 45 deg and keeping
    # those inside a shrinking IQR-like box, re-centring the mean each iteration.
    RR = np.diff(fpt[:, 5])
    if RR.size < 2:
        # PARITY: fewer than three beats. MATLAB's `X=[RR(1:end-1),RR(2:end)]` is then empty,
        # so `mean(X(index,1))` indexes column 1 of a zero-column array and throws
        # `badsubscript`. This function has no `size(FPT,1)<3` guard.
        raise MatlabIndexError("MATLAB:badsubscript", "Index in position 2 exceeds array bounds.")
    X = np.column_stack([RR[:-1], RR[1:]])
    sel: Any = slice(None)  # index = 1:size(X,1) selects every row (then a bool mask).
    SCORE = np.zeros((0, 2))
    Thl1 = Thl2 = 0.0
    mask = np.zeros(X.shape[0], dtype=bool)
    for _ in range(2):
        SCORE = poincare_score(X, sel) if X.size else X  # E27: division by sqrt(2).
        D1 = np.abs(SCORE[:, 0])
        D2 = np.abs(SCORE[:, 1])
        Thl1 = 2.5 * float(mstd(D1))
        Thl2 = 0.7 * float(mstd(D2))
        mask = (D1 < Thl1) & (D2 < Thl2)
        sel = mask
        if not mask.any():
            break

    Preselected_Beats_Index: Idx = (np.flatnonzero(mask) + 2).astype(np.intp)

    # Too few survivors -> a looser rule, and (unless overridden) a shorter L2.
    if len(Preselected_Beats_Index) < 1 / 3 * fpt.shape[0]:
        if not mask.any():
            mask = (SCORE[:, 0] >= -Thl1) & (SCORE[:, 1] <= Thl2)
        else:
            mask = (SCORE[:, 0] >= float(SCORE[mask, 0].min())) & (SCORE[:, 1] <= 0)
        Preselected_Beats_Index = (np.flatnonzero(mask) + 2).astype(np.intp)
        if not flag_length:
            L1 = mround(mmin2(1 / 3 * mmedian(np.diff(fpt[:, 5])), 500 / 1000 * samplerate))
            with warnings.catch_warnings():  # median of an empty selection warns; MATLAB is silent
                warnings.simplefilter("ignore", RuntimeWarning)
                L2 = mround(mmin2(2 / 3 * mmedian(X[mask, 1]), 1000 / 1000 * samplerate))
            L = int(L1 + L2 + 1)

    # No normal beat at all -> a RANDOM template, returned early with a warning. The values are
    # stochastic (the repo's only `randn`) and untestable-by-golden; the scalar outputs are
    # deterministic. MATLAB never assigns Template_matrix here; we hand back an empty matrix.
    if Preselected_Beats_Index.size == 0:
        # The repo's only `randn`, on an untestable-by-golden warning path; values discarded.
        Template = np.random.randn(int(L1 + L2 + 1))  # noqa: NPY002
        print("Warning: Not Enough QRS complexes to build a Template")
        return Template, int(L1 + 1), 1.0, np.zeros((0, 0))

    # Drop beats whose +-L window overruns either signal border.
    r_of = fpt[Preselected_Beats_Index - 1, 5]
    if r_of[0] - L1 < 1:
        keep = np.flatnonzero(r_of - L1 >= 1)  # find(...,1,'first')
        Preselected_Beats_Index = (
            Preselected_Beats_Index[keep[0] :] if keep.size else Preselected_Beats_Index[:0]
        )
        r_of = fpt[Preselected_Beats_Index - 1, 5]
    if r_of.size and r_of[-1] + L2 > sig.size:
        keep = np.flatnonzero(r_of + L2 <= sig.size)  # find(...,1,'last')
        Preselected_Beats_Index = (
            Preselected_Beats_Index[: keep[-1] + 1] if keep.size else Preselected_Beats_Index[:0]
        )

    # Stack each beat's +-L window into a column, then keep those whose window extremes fall
    # inside the IQR of all extremes.
    n_pre = Preselected_Beats_Index.size
    Matrix_ecg: F64 = np.zeros((L, n_pre))
    MP: F64 = np.zeros((n_pre, 2))
    for i, beat in enumerate(Preselected_Beats_Index):
        centre = int(fpt[beat - 1, 5])
        Matrix_ecg[:, i] = sig[centre - int(L1) - 1 : centre + int(L2)]
        MP[i, :] = [Matrix_ecg[:, i].max(), Matrix_ecg[:, i].min()]
    Th11 = mquantile(MP[:, 0], 0.25)
    Th12 = mquantile(MP[:, 0], 0.75)
    Th21 = mquantile(MP[:, 1], 0.25)
    Th22 = mquantile(MP[:, 1], 0.75)
    Selected_Beats_Index = (
        (MP[:, 0] >= Th11) & (MP[:, 0] <= Th12) & (MP[:, 1] >= Th21) & (MP[:, 1] <= Th22)
    )
    if not Selected_Beats_Index.sum():
        Selected_Beats_Index = np.ones(n_pre, dtype=bool)
    Template = np.asarray(Matrix_ecg[:, Selected_Beats_Index].mean(axis=1))

    # Refine by cross-similarity (l_operator): drop the worst-correlating beats, twice,
    # tightening the threshold on the last pass.
    nit = 2
    T2: F64 = np.zeros(Matrix_ecg.shape[1])
    Th = 0.0
    for j in range(1, nit + 1):
        T2 = np.zeros(Matrix_ecg.shape[1])
        for i in range(T2.size):
            T2[i] = l_operator(Matrix_ecg[:, i], Template)
        Th = mquantile(T2, 0.15)
        if np.any(T2 >= Th):
            Template = np.asarray(Matrix_ecg[:, T2 >= Th].mean(axis=1))
        else:
            # PARITY(B21): dead -- `any(T2>=Th)` is always true. The `matlab` arm replicates
            # the out-of-bounds column index.
            Template = _mean_columns_by_beat_number(Matrix_ecg, Preselected_Beats_Index)
        if j == nit:
            Th = mmax2(mquantile(T2, 0.2), 0.75)
            if np.any(T2 >= Th):
                Template = np.asarray(Matrix_ecg[:, T2 >= Th].mean(axis=1))

    Template_matrix: F64 = Matrix_ecg[:, T2 >= Th]

    if Template_matrix.size:
        # Remove the isoline of the stacked beats (column-major flatten), then subtract it from
        # both the template and the matrix.
        _, offset, _, _ = Isoline_Correction(Template_matrix.flatten(order="F"))
        off = float(np.asarray(offset).ravel()[0])
        Template = Template - off
        Template_matrix = Template_matrix - off
        ampRpeak = float(Template[int(L1)])  # Template(L1+1).
        posRpeak = int(L1 + 1)

        if case_var:  # Crop to just the QRS complex.
            n1 = int(mround(samplerate * 0.08))
            n2 = int(mround(samplerate * 0.11))
            if int(L1) - n1 < 1:
                n1 = int(L1)
            if n2 > int(L2):
                n2 = int(L2) - 1
            lo = int(L1) + 1 - n1
            Template = Template[lo - 1 : int(L1) + 1 + n2]
            Template = Template - float(np.mean(Template))  # De-means Template.
            Template_matrix = Template_matrix[lo - 1 : int(L1) + 1 + n2, :]
            # PARITY(B22): MATLAB subtracts mean(Template) -- now ~0 -- so the matrix is NOT
            # de-meaned. `fixed` de-means it by its own (per-column) mean instead.
            demean = (
                mmean_rows(Template_matrix) if _b22_demean_matrix() else float(np.mean(Template))
            )
            Template_matrix = Template_matrix - demean
            ampRpeak = float(Template[n1])  # Template(n1+1).
            posRpeak = int(n1 + 1)

        if ampRpeak == 0:  # (The normalisation here is commented out upstream.)
            posRpeak = int(np.argmax(np.abs(Template))) + 1
            ampRpeak = float(Template[posRpeak - 1])
    else:
        # Beat selection emptied the matrix -> a plain average template.
        print("Average template is used...")
        Template = np.asarray(Matrix_ecg[:, Selected_Beats_Index].mean(axis=1))
        ampRpeak = float(Template[int(L1)])
        posRpeak = int(L1 + 1)

    return Template, posRpeak, ampRpeak, np.asarray(Template_matrix, dtype=np.float64)


def _mean_columns_by_beat_number(Matrix_ecg: F64, Preselected_Beats_Index: Idx) -> F64:
    """The B21 branch, with MATLAB's bounds check. See :func:`_b21_columns_by_beat_number`.

    ``Matrix_ecg`` has ``len(Preselected_Beats_Index)`` columns, but the beat numbers used to
    index them reach up to ``size(FPT,1)``, so any past the column count runs off the end and
    MATLAB raises ``badsubscript``. A bare NumPy fancy-index would wrap or raise less usefully.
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
