"""Port of ``ECG_Processing/Check_Position_ECG_Waves.m``."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli.compat import F64, Idx

#: The MATLAB literal expands to 13 entries and selects columns 2, 6 and 11 -- P peak, R
#: peak, T peak. Only the peaks are ordered; onsets and offsets are not checked.
_PEAK_COLUMNS = np.array(
    [False, True, False, False, False, True, False, False, False, False, True, False, False]
)


def Check_Position_ECG_Waves(FPT: ArrayLike) -> tuple[F64, Idx]:
    """Drop beats whose waves are out of order.

    The expected order is ``...-P-QRS-T-P-QRS-T-P-...``, tested two ways: within a beat P < R
    < T strictly, and between beats the last selected wave of beat i must come before the
    first selected wave of beat i+1.

    Returns the surviving table and the 1-based row numbers of the removed beats. Callers use
    the latter to delete the same rows from their per-channel tables (Sync_Beats), so the
    indexing convention is load-bearing.

    Two replicated non-bugs: a wave counts as present only if its whole column sums to more
    than zero, so an all-zero P column (a ``annotate(..., 'QRS')`` result) skips the entire
    body; and ``sum`` propagates NaN, so a single NaN cell makes that wave read as absent.
    ``nansum`` would "fix" both and break parity.
    """
    fpt = np.asarray(FPT, dtype=np.float64)
    if fpt.ndim == 1:
        fpt = fpt[None, :]

    fpt_checked: F64 = fpt.copy()
    removed_index: Idx = np.zeros(0, dtype=np.intp)

    if fpt.size == 0:
        return fpt_checked, removed_index

    # Deliberately a plain sum: NaN must propagate (see the docstring).
    ind_waves = (fpt.sum(axis=0) > 0) & _PEAK_COLUMNS
    if int(ind_waves.sum()) <= 1:
        return fpt_checked, removed_index

    M = fpt[:, ind_waves]

    # Strictly increasing across the selected peaks, within each beat.
    remove1 = ~np.all(np.diff(M, axis=1) > 0, axis=1)

    # Beat i's last wave must precede beat i+1's first. The final beat has no successor and
    # is appended as False.
    remove2 = np.zeros(M.shape[0], dtype=bool)
    if M.shape[0] > 1:
        remove2[:-1] = ~(M[:-1, -1] < M[1:, 0])

    remove = remove1 | remove2
    fpt_checked = fpt[~remove, :]
    # `find` is 1-based, and the callers index other tables with it.
    removed_index = np.flatnonzero(remove).astype(np.intp) + 1

    return fpt_checked, removed_index
