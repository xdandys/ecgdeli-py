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
reaches it. R4a removed the transliterated block; the reachability proof lives in the register
(porting/PARITY.md) and in :func:`test_b2_is_dead_code`, which enumerates the three exits. See E26.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabUndefinedError
from ecgdeli.compat import F64, mmedian, mround

#: Identical to Sync_Beats'.
_TIME_LIMIT_MS = 100.0
_VOTING_THRESHOLD = 0.5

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

    # The loop either throws (B1: a passing vote calls the undefined ``Sync_Class``) or falls
    # through with no beat ever accepted -- so this empty return is the only reachable post-loop
    # path. MATLAB's transliterated sort/unique/Check_Small_RR block (B2, sorting by P-offset
    # where R was meant) sat below here, unreachable below the throw, and was removed in R4a.
    # See porting/PARITY.md.
    return np.zeros((0, _N_COLUMNS)), [np.zeros((0, _N_COLUMNS)) for _ in range(n_channels)]


def _as_table(c: ArrayLike) -> F64:
    """A channel's FPT as a 2-D float64 array. MATLAB's `[]` becomes (0, 13)."""
    arr = np.asarray(c, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, _N_COLUMNS), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr.copy()
