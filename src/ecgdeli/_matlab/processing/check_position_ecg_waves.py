"""Port of ``ECG_Processing/Check_Position_ECG_Waves.m``."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli.compat import F64, Idx

#: `Check_Position_ECG_Waves.m:51`. The literal
#: `[false,true,false(1,3),true,false(1,4),true,false(1,2)]` expands to exactly 13 entries
#: and selects columns 2, 6 and 11 -- P peak, R peak, T peak. Only the *peaks* are ordered;
#: onsets and offsets are not checked at all.
_PEAK_COLUMNS = np.array(
    [False, True, False, False, False, True, False, False, False, False, True, False, False]
)


def Check_Position_ECG_Waves(FPT: ArrayLike) -> tuple[F64, Idx]:
    """``Check_Position_ECG_Waves.m:47``: drop beats whose waves are out of order.

    The expected order is ``...-P-QRS-T-P-QRS-T-P-...``, tested two ways:

    * **within a beat** (``:56-57``) -- P < R < T, strictly. ``diff`` across the selected
      columns must be positive everywhere.
    * **between beats** (``:62``) -- the last selected wave of beat *i* must come before
      the first selected wave of beat *i+1*.

    Returns MATLAB's two outputs: the surviving table, and the **1-based** row numbers of
    the beats that were removed. Callers use the latter to delete the same rows from their
    per-channel tables (``Sync_Beats.m:189-190``), so its indexing convention is
    load-bearing.

    Two behaviours that look like bugs and are not -- both are replicated:

    * A wave counts as *present* only if its whole column sums to more than zero
      (``:51``). So a table where the P column is all-zero (an ``annotate(..., 'QRS')``
      result) selects fewer than two waves, ``sum(ind_waves) > 1`` is false, and the entire
      body is skipped: **nothing is checked and nothing is removed.**
    * ``sum`` propagates NaN, and ``NaN > 0`` is false. So a *single* NaN cell anywhere in
      a column makes that whole wave read as absent, silently weakening the check for every
      beat in the record. Using ``nansum`` here would "fix" it and break parity.
    """
    fpt = np.asarray(FPT, dtype=np.float64)
    if fpt.ndim == 1:
        fpt = fpt[None, :]

    fpt_checked: F64 = fpt.copy()
    removed_index: Idx = np.zeros(0, dtype=np.intp)

    if fpt.size == 0:
        return fpt_checked, removed_index

    # `:51`. Deliberately a plain sum: NaN must propagate (see the docstring).
    ind_waves = (fpt.sum(axis=0) > 0) & _PEAK_COLUMNS
    if int(ind_waves.sum()) <= 1:
        return fpt_checked, removed_index

    M = fpt[:, ind_waves]

    # `:56-57`. Strictly increasing across the selected peaks, within each beat.
    remove1 = ~np.all(np.diff(M, axis=1) > 0, axis=1)

    # `:61-63`. Beat i's last wave must precede beat i+1's first. The final beat has no
    # successor and is appended as False.
    remove2 = np.zeros(M.shape[0], dtype=bool)
    if M.shape[0] > 1:
        remove2[:-1] = ~(M[:-1, -1] < M[1:, 0])

    remove = remove1 | remove2
    fpt_checked = fpt[~remove, :]
    # `:67`. `find` is 1-based, and the callers index other tables with it.
    removed_index = np.flatnonzero(remove).astype(np.intp) + 1

    return fpt_checked, removed_index
