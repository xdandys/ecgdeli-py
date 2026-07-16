"""Port of ``ECG_Processing/Sync_Channels.m`` -- a function that cannot complete.

``Sync_Channels`` is a stale copy of :func:`~ecgdeli._matlab.processing.sync_beats.Sync_Beats`
with class handling bolted on. Nothing calls it. **It calls ``Sync_Class``, which does not
exist** -- not as a file, subfunction, or anywhere in its git history (B1). So it throws the
moment a beat clears the vote.

Three exits, two of which return normally: ``N_Channels == 1`` (the early return, reached
before ``Sync_Class`` would be called); no beat clears the vote (``isempty(M)`` returns
``[]``, since the throw sits inside the accept block); and at least one beat accepted (throws
``MATLAB:UndefinedFunction``). Both returning exits are golden-pinned.

That enumeration settles B2 -- the ``sort(M(:,3))`` that sorts by P-offset where R was meant.
It is not an open bug but dead: it sits below both the throw and the empty return, so no input
reaches it. Transliterated below anyway, unreachable and marked, as the evidence. See E26.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabUndefinedError
from ecgdeli._matlab.processing.check_position_ecg_waves import Check_Position_ECG_Waves
from ecgdeli._matlab.processing.check_small_rr import Check_Small_RR
from ecgdeli.compat import F64, argsort_stable, mmedian, mround

#: Identical to Sync_Beats'.
_TIME_LIMIT_MS = 100.0
_VOTING_THRESHOLD = 0.5
_MIN_BEATS = 3

_N_COLUMNS = 13
_R_COLUMN = 5
_CLASS_COLUMN = 12  # 0-based index of MATLAB's column 13 -- the one thing this file adds
_WAVE_COLUMNS = 12

#: MATLAB's own words for the undefined Sync_Class, measured and pinned.
_SYNC_CLASS_MESSAGE = "Undefined function 'Sync_Class' for input arguments of type 'double'."


def Sync_Channels(FPT_Cell: Sequence[ArrayLike], samplerate: float) -> tuple[F64, list[F64]]:
    """What ``Sync_Beats`` would be if ``Sync_Class`` existed.

    Raises:
        MatlabUndefinedError: ``MATLAB:UndefinedFunction`` as soon as any beat clears the vote
            -- for any multi-channel input with any agreement between channels, immediately.
            See B1.
    """
    cells: list[F64] = [_as_table(c) for c in FPT_Cell]
    n_channels = len(cells)
    fs = float(samplerate)

    # Reached before Sync_Class can be. One of the two exits that work.
    if n_channels == 1:
        return cells[0], [cells[0]]

    M: list[F64] = []
    synced: list[list[F64]] = [[] for _ in range(n_channels)]

    for n in range(n_channels):
        rows = cells[n].shape[0]
        comp_mat = np.zeros((rows, n_channels), dtype=np.float64)
        pos_mat = np.zeros((rows, n_channels), dtype=np.intp)
        samp: F64 = np.zeros((rows, n_channels, _WAVE_COLUMNS), dtype=np.float64)
        # The one matrix Sync_Beats does not have.
        class_mat = np.zeros((rows, n_channels), dtype=np.float64)

        for i in range(rows):
            for j in range(n_channels):
                if cells[j].size == 0:
                    continue
                dt = 1000.0 / fs * np.abs(cells[n][i, _R_COLUMN] - cells[j][:, _R_COLUMN])
                pos = int(np.argmin(dt))
                if float(dt[pos]) <= _TIME_LIMIT_MS:
                    comp_mat[i, j] = 1
                    pos_mat[i, j] = pos + 1  # 1-based, as MATLAB's is. See E23.
                    samp[i, j, :] = cells[j][pos, :_WAVE_COLUMNS]
                    # Reads column 13, so an input narrower than 13 dies here -- a different
                    # throw, from the same defect.
                    class_mat[i, j] = cells[j][pos, _CLASS_COLUMN]

            voted = comp_mat[i, :] == 1
            if float(voted.sum()) / n_channels >= _VOTING_THRESHOLD:
                # Identical to Sync_Beats' twelve medians, B34 and all.
                row: F64 = np.zeros(_N_COLUMNS, dtype=np.float64)
                row[:_WAVE_COLUMNS] = mround(mmedian(samp[i, voted, :], axis=0))

                # PARITY(B1): the source calls ``Sync_Class(...)``, which does not exist
                # anywhere -- one commit (the initial import) added the call and no definition,
                # so the function has never been able to run. Measured:
                # MATLAB:UndefinedFunction. No `fixed` branch, deliberately: what a "synced
                # class" should be is unknowable (no sibling computes one, no caller consumes
                # one), so any guess would put the port's only unvalidatable branch behind the
                # fidelity flag. Same posture as B29 and B32.
                raise MatlabUndefinedError("MATLAB:UndefinedFunction", _SYNC_CLASS_MESSAGE)

    # Everything below is UNREACHABLE. Kept, not deleted -- see the module docstring. The only
    # way out of the loop without throwing is `M` empty, so the `isempty(M)` guard always fires
    # and everything past it (where B2 lives) can never execute.

    # The second exit that works.
    if len(M) == 0:
        return np.zeros((0, _N_COLUMNS)), [np.zeros((0, _N_COLUMNS)) for _ in range(n_channels)]

    fpt_synced: F64 = np.asarray(M, dtype=np.float64)  # pragma: no cover
    cell_arrays: list[F64] = [np.asarray(r, dtype=np.float64) for r in synced]  # pragma: no cover

    # PARITY(B2): dead code -- see the module docstring.  # pragma: no cover
    #
    # The source sorts by ``M(:,3)`` (the P-wave offset) where both siblings sort by column 6
    # (R peak), and never applies the permutation to FPT_Synced -- Sync_Beats' permuting
    # assignment was deleted from this copy, leaving only its trailing comment. The `unique`
    # below then recomputes `ind` from the unsorted table while the cell arrays are already
    # permuted, so the two outputs lose all row correspondence. Transliterated exactly,
    # unreachable; no golden exists and none can.
    ind = argsort_stable(fpt_synced[:, 2])  # pragma: no cover
    cell_arrays = [c[ind, :] for c in cell_arrays]  # pragma: no cover

    _, uniq = np.unique(fpt_synced[:, _R_COLUMN], return_index=True)  # pragma: no cover
    uniq = np.sort(uniq)  # pragma: no cover
    fpt_synced = fpt_synced[uniq, :]  # pragma: no cover
    cell_arrays = [c[uniq, :] for c in cell_arrays]  # pragma: no cover

    fpt_synced, removed_index = Check_Small_RR(fpt_synced, fs)  # pragma: no cover
    if removed_index.size > 0:  # pragma: no cover
        cell_arrays = [np.delete(c, removed_index - 1, axis=0) for c in cell_arrays]

    fpt_synced, remove = Check_Position_ECG_Waves(fpt_synced)  # pragma: no cover
    if remove.size > 0:  # pragma: no cover
        cell_arrays = [np.delete(c, remove - 1, axis=0) for c in cell_arrays]

    if fpt_synced.shape[0] < _MIN_BEATS:  # pragma: no cover
        return np.zeros((0, _N_COLUMNS)), [np.zeros((0, _N_COLUMNS)) for _ in range(n_channels)]

    return fpt_synced, cell_arrays  # pragma: no cover


def _as_table(c: ArrayLike) -> F64:
    """A channel's FPT as a 2-D float64 array. MATLAB's `[]` becomes (0, 13)."""
    arr = np.asarray(c, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, _N_COLUMNS), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr.copy()
