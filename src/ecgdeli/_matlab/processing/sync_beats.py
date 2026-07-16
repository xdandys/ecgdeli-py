"""Port of ``ECG_Processing/Sync_Beats.m``.

The cross-channel vote: twelve independent per-lead FPTs go in, one ``FPT_MultiChannel`` comes
out, plus a row-aligned per-lead table for each input. ``Annotate_ECG_Multi`` calls it twice
and it is the only reason ``FPT_MultiChannel`` exists.

**Not factored against its two siblings, deliberately.** ``Sync_R_Peaks`` and ``Sync_Channels``
share a ~60-line skeleton with this file, but the three differ precisely in their guards, and
fusing them would silently repair B2, B3 and the single-channel asymmetry at once. Each copy
carries the PARITY comment for what makes it different.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._fidelity import strict_matlab
from ecgdeli._matlab.processing.check_position_ecg_waves import Check_Position_ECG_Waves
from ecgdeli._matlab.processing.check_small_rr import Check_Small_RR
from ecgdeli.compat import F64, argsort_stable, mmedian, mround

#: Two R peaks from different channels are the same beat if within this many milliseconds of
#: each other. The test is `<=`, inclusive.
_TIME_LIMIT_MS = 100.0

#: A beat is accepted when at least half the channels voted for it. The test is `>=`,
#: inclusive -- and with two channels that makes the vote vacuous (see D7 below).
_VOTING_THRESHOLD = 0.5

#: Fewer than three surviving beats and everything is emptied.
_MIN_BEATS = 3

_N_COLUMNS = 13
_R_COLUMN = 5  # 0-based index of MATLAB's column 6
_WAVE_COLUMNS = 12  # columns 1-12 are fiducial points; 13 is the class label


def Sync_Beats(FPT_Cell: Sequence[ArrayLike], samplerate: float) -> tuple[F64, list[F64]]:
    """Vote the per-lead FPTs of one signal into a single table.

    Each channel's table is compared against every other. A beat is accepted when at least
    half the channels carry an R peak within 100 ms of it, and each of its twelve fiducial
    points becomes the ``round(median(...))`` of the *voting* channels' values. Accepted beats
    are then deleted from every channel and the outer loop moves on, so each pass sees fewer
    beats.

    Returns MATLAB's two outputs:

    * ``FPT_Synced`` -- the consensus table, 13 wide, **column 13 always 0** (hard-coded; only
      ``Sync_Channels`` ever tried to fill it, and it cannot run);
    * ``FPT_Cell_Synced`` -- one table per input channel, all **row-aligned** with each
      other and with ``FPT_Synced``.

    The second output is not a subset of the input. See B35.
    """
    # MATLAB is pass-by-value and this function deletes rows from FPT_Cell. Copy, or we would
    # silently prune the caller's tables.
    cells: list[F64] = [_as_table(c) for c in FPT_Cell]
    n_channels = len(cells)
    fs = float(samplerate)

    # The single-channel early return -- and note what it skips: not just the voting but
    # Check_Small_RR, Check_Position_ECG_Waves and the < 3 check, all three. A one-channel
    # table comes back exactly as it went in, short RR intervals and mis-ordered waves and all.
    # Every other path prunes them.
    if n_channels == 1:
        return cells[0], [cells[0]]

    M: list[F64] = []
    synced: list[list[F64]] = [[] for _ in range(n_channels)]

    for n in range(n_channels):
        rows = cells[n].shape[0]

        # Matrices sized (beats of channel n) x (channels); re-sized each outer pass because
        # cells[n] shrinks as beats are deleted.
        comp_mat = np.zeros((rows, n_channels), dtype=np.float64)
        pos_mat = np.zeros((rows, n_channels), dtype=np.intp)
        samp: F64 = np.zeros((rows, n_channels, _WAVE_COLUMNS), dtype=np.float64)

        for i in range(rows):
            for j in range(n_channels):
                if cells[j].size == 0:
                    continue

                # MATLAB's `min` returns the FIRST index on a tie, and so does np.argmin --
                # load-bearing when two beats sit equidistant.
                dt = 1000.0 / fs * np.abs(cells[n][i, _R_COLUMN] - cells[j][:, _R_COLUMN])
                pos = int(np.argmin(dt))
                if float(dt[pos]) <= _TIME_LIMIT_MS:  # inclusive
                    comp_mat[i, j] = 1
                    # pos_mat holds MATLAB's **1-based** row number, and it must: the deletion
                    # below uses `pos_mat(:,j) > 0` as its "was this beat matched" test, with 0
                    # the "no match" fill. Store 0-based and a beat matched at row 1 reads as
                    # unmatched and is never deleted. See E23.
                    pos_mat[i, j] = pos + 1
                    # All twelve fiducial columns. Column 13 is NOT read.
                    samp[i, j, :] = cells[j][pos, :_WAVE_COLUMNS]

            # D7: comp_mat[i, n] is always 1 -- a beat always matches itself -- so with
            # n_channels == 2 the self-vote alone gives V = 0.5 and `>=` accepts it. The
            # two-channel vote is vacuous: every beat of every lead is accepted, including one
            # the other lead never saw. Most of the corpus is 2-lead, so this is the common case.
            voted = comp_mat[i, :] == 1
            if float(voted.sum()) / n_channels >= _VOTING_THRESHOLD:
                # Twelve `round(median(...))` over the VOTING channels only.
                #
                # mround, not np.round: an even number of voting channels makes the median a
                # `.5` constantly, exactly where banker's rounding and MATLAB's
                # round-half-away-from-zero part company.
                #
                # PARITY(B34): no `> 0` mask. A lead that matched the R peak but detected no P
                # contributes its `0` sentinel to the P columns as a value, dragging the
                # consensus toward zero. Latent on the QRS-only path; goes live once
                # T_Detection/P_Detection run. Replicated; no fix -- the "right" consensus P
                # when half the leads found none is a clinical judgement the source never makes.
                row: F64 = np.zeros(_N_COLUMNS, dtype=np.float64)
                row[:_WAVE_COLUMNS] = mround(mmedian(samp[i, voted, :], axis=0))
                # Column 13 is hard-coded 0. Sync_Beats never assigns a class.
                M.append(row)

                # PARITY(B35): a channel that VOTED contributes its own twelve fiducials; a
                # channel that did NOT gets the cross-channel median row written into its table
                # for a beat it never detected. So ``FPT_Cell_Synced{i}``, documented as "the
                # FPT table of every channel", carries values that channel never produced.
                #
                # This is the branch FPT_Synced cannot see, which is why Stage 5 banks the
                # second output. See E24.
                for lead in range(n_channels):
                    if comp_mat[i, lead]:
                        own: F64 = np.zeros(_N_COLUMNS, dtype=np.float64)
                        own[:_WAVE_COLUMNS] = cells[lead][pos_mat[i, lead] - 1, :_WAVE_COLUMNS]
                        synced[lead].append(own)
                    else:
                        synced[lead].append(row.copy())

        # PARITY(B30): the deletion is commented "Remove beats that were accepted" -- but
        # pos_mat was written for every beat that MATCHED within Time_Limit, whether or not it
        # cleared the vote. So this also deletes the beats the vote REJECTED: they end up in
        # neither M nor the surviving FPT_Cell and are simply destroyed. All three siblings do
        # this, which says copy-paste rather than three independent slips. `fixed` deletes only
        # the beats that actually cleared the vote (the line's own comment is the spec).
        drop = pos_mat > 0
        if not strict_matlab():
            accepted = (comp_mat.sum(axis=1) / n_channels) >= _VOTING_THRESHOLD
            drop = drop & accepted[:, None]
        for j in range(n_channels):
            if bool(np.any(drop[:, j])):
                cells[j] = np.delete(cells[j], pos_mat[drop[:, j], j] - 1, axis=0)

    # The guard Sync_R_Peaks does not have (B3).
    if len(M) == 0:
        return np.zeros((0, _N_COLUMNS)), [np.zeros((0, _N_COLUMNS)) for _ in range(n_channels)]

    fpt_synced: F64 = np.asarray(M, dtype=np.float64)
    cell_arrays: list[F64] = [np.asarray(rows_, dtype=np.float64) for rows_ in synced]

    # MATLAB's sort is stable; np.argsort is not, by default. Equal R peaks are the norm here
    # -- the entire reason `unique` runs below -- so how ties resolve decides which channel's
    # row survives.
    #
    # PARITY(B37): MATLAB permutes only columns 1:12, leaving column 13 unsorted -- latent
    # forever because Sync_Beats hard-codes column 13 to 0, so permuting it or not is the same
    # row. R4a permutes the full row (output-identical; test_column_13_is_always_zero guards the
    # column-13-is-0 premise the deletion rests on).
    ind = argsort_stable(fpt_synced[:, _R_COLUMN])
    fpt_synced = fpt_synced[ind, :]
    cell_arrays = [c[ind, :] for c in cell_arrays]

    # MATLAB's `unique` returns the FIRST occurrence of each value, and the table is already
    # sorted, so this keeps the first row of each run of equal R peaks. Afterward column 6 is
    # DISTINCT, so Check_Small_RR's value-based `removed_index` (B31) cannot misfire here --
    # B31 is unreachable from all three callers. See E25.
    _, uniq = np.unique(fpt_synced[:, _R_COLUMN], return_index=True)
    uniq = np.sort(uniq)
    fpt_synced = fpt_synced[uniq, :]
    cell_arrays = [c[uniq, :] for c in cell_arrays]

    fpt_synced, removed_index = Check_Small_RR(fpt_synced, fs)
    if removed_index.size > 0:
        cell_arrays = [np.delete(c, removed_index - 1, axis=0) for c in cell_arrays]

    # On a QRS-only table this is a no-op: Check_Position_ECG_Waves needs two of columns
    # 2/6/11 non-degenerate, and only column 6 is populated, so nothing is removed. A port that
    # "helpfully" ran the check anyway would prune beats MATLAB keeps.
    fpt_synced, remove = Check_Position_ECG_Waves(fpt_synced)
    if remove.size > 0:
        cell_arrays = [np.delete(c, remove - 1, axis=0) for c in cell_arrays]

    # No `return` in MATLAB here: it falls through to `disp('Done')`. Every output is emptied,
    # not just FPT_Synced.
    if fpt_synced.shape[0] < _MIN_BEATS:
        return np.zeros((0, _N_COLUMNS)), [np.zeros((0, _N_COLUMNS)) for _ in range(n_channels)]

    return fpt_synced, cell_arrays


def _as_table(c: ArrayLike) -> F64:
    """A channel's FPT as a 2-D float64 array. MATLAB's `[]` becomes (0, 13)."""
    arr = np.asarray(c, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, _N_COLUMNS), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr.copy()
