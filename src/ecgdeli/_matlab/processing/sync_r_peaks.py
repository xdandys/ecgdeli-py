"""Port of ``ECG_Processing/Sync_R_Peaks.m``."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabIndexError
from ecgdeli._fidelity import strict_matlab
from ecgdeli._matlab.processing.check_small_rr import Check_Small_RR
from ecgdeli.compat import F64, argsort_stable, mround

#: `Sync_R_Peaks.m:64`. Two R peaks from different channels are the same beat if they are
#: within this many milliseconds of each other.
_TIME_LIMIT_MS = 100.0

#: `Sync_R_Peaks.m:67`. A beat is accepted if at least half the channels voted for it.
_VOTING_THRESHOLD = 0.5

#: The row a synced table carries: 13 wide, with only column 6 (R) populated. Every other
#: column stays at the `0` "not detected" sentinel, because this function syncs R peaks and
#: nothing else. `:107`.
_N_COLUMNS = 13
_R_COLUMN = 5  # 0-based index of MATLAB's column 6


def Sync_R_Peaks(FPT_Cell: Sequence[ArrayLike], samplerate: float) -> tuple[F64, list[F64]]:
    """``Sync_R_Peaks.m:40``: vote R peaks from several channels into one table.

    Every channel's table is compared against every other. A beat is accepted when at least
    half the channels have an R peak within 100 ms of it, and its position becomes the
    ``round(median(...))`` of the voting channels' values (``:105``). Accepted beats are
    then removed from all channels and the outer loop moves on, so each pass sees fewer
    beats.

    Only ``QRS_Detection.m:251`` calls this, and it passes the *three detection repetitions*
    of a single lead -- not twelve ECG leads. The "channels" are methods, not electrodes.

    Returns MATLAB's two outputs. The second is discarded by the only caller.

    Raises:
        MatlabIndexError: in ``matlab`` fidelity, when no beat clears the vote. See B3.
    """
    # MATLAB is pass-by-value and this function deletes rows from FPT_Cell (`:118`). Copy,
    # or we would silently prune the caller's tables.
    cells: list[F64] = [np.asarray(c, dtype=np.float64).copy() for c in FPT_Cell]
    n_channels = len(cells)
    fs = float(samplerate)

    # `:46-51`. The single-channel early return -- and note what it skips: no voting, and
    # crucially **no Check_Small_RR**. A one-channel table comes back exactly as it went in,
    # short RR intervals and all. Every other path prunes them. (MATLAB also prints here;
    # we stay silent, as the filtering ports do.)
    if n_channels == 1:
        return cells[0], [cells[0]]

    M: list[F64] = []
    synced: list[list[F64]] = [[] for _ in range(n_channels)]

    for n in range(n_channels):
        rows = cells[n].shape[0]
        comp_mat = np.zeros((rows, n_channels), dtype=np.float64)
        pos_mat = np.zeros((rows, n_channels), dtype=np.intp)
        samp_point_r_mat = np.zeros((rows, n_channels), dtype=np.float64)

        for i in range(rows):
            for j in range(n_channels):
                if cells[j].size == 0:  # `:88`
                    continue
                # `:94`. MATLAB's `min` returns the FIRST index on a tie, and so does
                # np.argmin -- load-bearing when two beats sit equidistant.
                dt = 1000.0 / fs * np.abs(cells[n][i, _R_COLUMN] - cells[j][:, _R_COLUMN])
                pos = int(np.argmin(dt))
                if float(dt[pos]) <= _TIME_LIMIT_MS:
                    comp_mat[i, j] = 1
                    # `:97`. pos_mat holds MATLAB's **1-based** row number, and it must:
                    # `:118` uses `pos_mat(:,j) > 0` as the "was this beat matched" test,
                    # and 0 is its "no match" fill. Store 0-based positions here and the
                    # beat that matched at row 1 reads as unmatched and is never deleted.
                    # See E23 -- that was this port's own bug, not MATLAB's, and it stood
                    # green through all of Stage 4.
                    pos_mat[i, j] = pos + 1
                    samp_point_r_mat[i, j] = cells[j][pos, _R_COLUMN]

            voted = comp_mat[i, :] == 1
            if float(voted.sum()) / n_channels >= _VOTING_THRESHOLD:  # `:104`
                # `:105`. mround, not np.round: an even number of voting channels makes the
                # median a .5 constantly, and that is exactly where banker's rounding and
                # MATLAB's round-half-away-from-zero part company.
                rpos = float(mround(float(np.median(samp_point_r_mat[i, voted]))))

                row: F64 = np.zeros(_N_COLUMNS, dtype=np.float64)
                row[_R_COLUMN] = rpos
                M.append(row)

                # `:108-114`. A channel that voted contributes its OWN R peak; a channel
                # that did not gets the consensus row instead. So FPT_Cell_Synced is not a
                # subset of the input -- it carries values no channel actually detected.
                for lead in range(n_channels):
                    if comp_mat[i, lead]:
                        own: F64 = np.zeros(_N_COLUMNS, dtype=np.float64)
                        own[_R_COLUMN] = cells[lead][pos_mat[i, lead] - 1, _R_COLUMN]
                        synced[lead].append(own)
                    else:
                        synced[lead].append(row.copy())

        # PARITY(B30): `:118` is commented "Remove beats that were accepted" -- but pos_mat
        # was written at `:97` for every beat that MATCHED within Time_Limit, whether or not
        # it went on to clear the vote at `:104`. So this also deletes beats the vote
        # REJECTED, and they end up in neither M nor the surviving FPT_Cell: they are simply
        # dropped. Both siblings do the same (`Sync_Beats.m:153`, `Sync_Channels.m:156`).
        for j in range(n_channels):
            hit = pos_mat[:, j] > 0
            if bool(np.any(hit)):
                cells[j] = np.delete(cells[j], pos_mat[hit, j] - 1, axis=0)

    # PARITY(B3): `:122-123`. Both siblings guard here -- `Sync_Beats.m:158` and
    # `Sync_Channels.m:161` are byte-for-byte `if isempty(M) ... FPT_Synced=[]; return`.
    # Sync_R_Peaks has no such guard, so when nothing clears the vote, `:122` builds a 0x13
    # zeros table happily and then `:123` does `sort(M(:,6))` on `M == []` and dies.
    #
    # Measured, not inferred: tests/goldens/crash/B3_sync_r_peaks_empty.npz pins
    # `MATLAB:badsubscript` / "Index in position 2 exceeds array bounds.", and its
    # stack_line field reads 123 -- confirming the throw is one line BELOW where the guard
    # belongs (PORTING-PLAN E13; the register said :122).
    if len(M) == 0:
        if strict_matlab():
            raise MatlabIndexError(
                "MATLAB:badsubscript", "Index in position 2 exceeds array bounds."
            )
        # `fixed`: the guard its siblings already have. This is not a judgement call --
        # Sync_Beats and Sync_Channels *are* the specification of what was meant.
        return np.zeros((0, _N_COLUMNS)), [np.zeros((0, _N_COLUMNS)) for _ in range(n_channels)]

    M_arr: F64 = np.asarray(M, dtype=np.float64)
    cell_arrays: list[F64] = [np.asarray(rows_, dtype=np.float64) for rows_ in synced]

    # `:122`. The output width is taken from channel 1's (already row-pruned) table rather
    # than being hard-coded to 13 -- so an empty channel 1 would yield a 0-column result.
    # Both siblings just write `FPT_Synced = M`. Replicated.
    width = cells[0].shape[1] if cells[0].ndim == 2 else _N_COLUMNS
    fpt_synced: F64 = np.zeros((M_arr.shape[0], width), dtype=np.float64)

    # `:123`. MATLAB's sort is stable; np.argsort is not, by default. Equal R peaks are the
    # norm here -- that is the entire reason unique() runs two lines later -- so the
    # permutation that ties resolve to decides which channel's row survives.
    ind = argsort_stable(M_arr[:, _R_COLUMN])
    fpt_synced[:, _R_COLUMN] = M_arr[ind, _R_COLUMN]
    cell_arrays = [c[ind, :] for c in cell_arrays]

    # `:129`. MATLAB's unique returns the FIRST occurrence of each value, and M is already
    # sorted, so this keeps the first row of each run of equal R peaks.
    _, uniq = np.unique(fpt_synced[:, _R_COLUMN], return_index=True)
    uniq = np.sort(uniq)
    fpt_synced = fpt_synced[uniq, :]
    cell_arrays = [c[uniq, :] for c in cell_arrays]

    # `:137-140`.
    fpt_synced, removed_index = Check_Small_RR(fpt_synced, fs)
    if removed_index.size > 0:
        cell_arrays = [np.delete(c, removed_index - 1, axis=0) for c in cell_arrays]

    return fpt_synced, cell_arrays
