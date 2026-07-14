"""Port of ``ECG_Processing/Sync_Beats.m``.

The cross-channel vote: twelve independent per-lead FPTs go in, one
``FPT_MultiChannel`` comes out, plus a row-aligned per-lead table for each input.
``Annotate_ECG_Multi`` calls it twice (``:117`` and ``:138``) and it is the only reason
``FPT_MultiChannel`` exists.

**It is not factored against its two siblings, deliberately.** ``Sync_R_Peaks`` (Stage 3)
and ``Sync_Channels`` share a ~60-line skeleton with this file, and hoisting it is the
single easiest way to lose the parity gate. The three differ precisely in their *guards*:
``Sync_R_Peaks`` has no ``isempty(M)`` check (that absence **is** B3), no
``Check_Position_ECG_Waves`` and no ``< 3`` check; ``Sync_Channels`` reads column 13 and
dies on a function that does not exist. Fuse them and B2, B3 and the single-channel
asymmetry are all silently repaired at once -- the exact trap ``_shared.py`` records for B4.
The duplication here mirrors the source's own copy-paste lineage, and each copy carries the
PARITY comment for what makes it different.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._fidelity import strict_matlab
from ecgdeli._matlab.processing.check_position_ecg_waves import Check_Position_ECG_Waves
from ecgdeli._matlab.processing.check_small_rr import Check_Small_RR
from ecgdeli.compat import F64, argsort_stable, mmedian, mround

#: `Sync_Beats.m:65`. Two R peaks from different channels are the same beat if they are
#: within this many milliseconds of each other. The test at `:107` is `<=`, inclusive.
_TIME_LIMIT_MS = 100.0

#: `Sync_Beats.m:68`. A beat is accepted when at least half the channels voted for it. The
#: test at `:128` is `>=`, inclusive -- and see the D7 note in `_vote` below, because with
#: two channels that makes the vote vacuous.
_VOTING_THRESHOLD = 0.5

#: `Sync_Beats.m:195`. Fewer than three surviving beats and *everything* is emptied.
_MIN_BEATS = 3

_N_COLUMNS = 13
_R_COLUMN = 5  # 0-based index of MATLAB's column 6
_WAVE_COLUMNS = 12  # columns 1-12 are fiducial points; 13 is the class label


def Sync_Beats(FPT_Cell: Sequence[ArrayLike], samplerate: float) -> tuple[F64, list[F64]]:
    """``Sync_Beats.m:42``: vote the per-lead FPTs of one signal into a single table.

    Each channel's table is compared against every other. A beat is accepted when at least
    half the channels carry an R peak within 100 ms of it, and each of its twelve fiducial
    points becomes the ``round(median(...))`` of the *voting* channels' values (``:129-140``).
    Accepted beats are then deleted from every channel and the outer loop moves on, so each
    pass sees fewer beats.

    Returns MATLAB's two outputs:

    * ``FPT_Synced`` -- the consensus table, 13 wide, **column 13 always 0** (``:142``
      hard-codes it; only ``Sync_Channels`` ever tried to fill it, and it cannot run);
    * ``FPT_Cell_Synced`` -- one table per input channel, all **row-aligned** with each
      other and with ``FPT_Synced``.

    The second output is not a subset of the input. See B35.
    """
    # MATLAB is pass-by-value and this function deletes rows from FPT_Cell (`:153`). Copy,
    # or we would silently prune the caller's tables.
    cells: list[F64] = [_as_table(c) for c in FPT_Cell]
    n_channels = len(cells)
    fs = float(samplerate)

    # `:50-55`. The single-channel early return -- and note what it skips. Not just the
    # voting: **Check_Small_RR, Check_Position_ECG_Waves and the < 3 check, all three.** A
    # one-channel table comes back exactly as it went in, sub-250 ms RR intervals and waves
    # in the wrong order and all. Every other path prunes them. Measured on golden
    # `stage5/sync_beats__single_channel`, whose input carries a 100 ms RR *and* a beat
    # whose T peak precedes its own R: 5 beats in, 5 beats out, untouched.
    if n_channels == 1:
        return cells[0], [cells[0]]

    M: list[F64] = []
    synced: list[list[F64]] = [[] for _ in range(n_channels)]

    for n in range(n_channels):
        rows = cells[n].shape[0]

        # `:80-93`. Thirteen matrices, (beats of channel n) x (channels). MATLAB re-sizes
        # them on every outer pass because cells[n] shrinks at `:153`.
        comp_mat = np.zeros((rows, n_channels), dtype=np.float64)
        pos_mat = np.zeros((rows, n_channels), dtype=np.intp)
        samp: F64 = np.zeros((rows, n_channels, _WAVE_COLUMNS), dtype=np.float64)

        for i in range(rows):
            for j in range(n_channels):
                if cells[j].size == 0:  # `:100-101`
                    continue

                # `:106`. MATLAB's `min` returns the FIRST index on a tie, and so does
                # np.argmin -- load-bearing when two beats sit equidistant.
                dt = 1000.0 / fs * np.abs(cells[n][i, _R_COLUMN] - cells[j][:, _R_COLUMN])
                pos = int(np.argmin(dt))
                if float(dt[pos]) <= _TIME_LIMIT_MS:  # `:107`, inclusive
                    comp_mat[i, j] = 1
                    # `:109`. pos_mat holds MATLAB's **1-based** row number, and it must:
                    # `:153` uses `pos_mat(:,j) > 0` as its "was this beat matched" test,
                    # and 0 is the "no match" fill. Store 0-based positions and the beat
                    # that matched at row 1 reads as unmatched and is never deleted. See
                    # E23 -- Stage 3 made exactly that mistake in `Sync_R_Peaks`, and it
                    # survived the whole 218-record Stage-4 sweep.
                    pos_mat[i, j] = pos + 1
                    # `:110-121`. All twelve fiducial columns. Column 13 is NOT read.
                    samp[i, j, :] = cells[j][pos, :_WAVE_COLUMNS]

            # `:127-128`. D7: comp_mat[i, n] is always 1 -- a beat always matches itself --
            # so with n_channels == 2 the self-vote alone gives V = 0.5 and `>=` accepts it.
            # **The two-channel vote is vacuous: every beat of every lead is accepted,
            # including one the other lead never saw.** 83 of the 218 corpus records are
            # 2-lead, so this is the common case, not a corner. Golden
            # `stage5/sync_beats__two_channel_vacuous_vote` pins it.
            voted = comp_mat[i, :] == 1
            if float(voted.sum()) / n_channels >= _VOTING_THRESHOLD:
                # `:129-140`. Twelve `round(median(...))` over the VOTING channels only.
                #
                # mround, not np.round: an even number of voting channels makes the median
                # a `.5` constantly (two leads 4 samples apart median to x.5), and that is
                # exactly where banker's rounding and MATLAB's round-half-away-from-zero
                # part company. Golden `sync_beats__fabricated_row` has R = 3403 from
                # median(3400, 3405) = 3402.5 -- np.round gives 3402.
                #
                # PARITY(B34): there is no `> 0` mask. A lead that matched the R peak but
                # detected no P wave contributes its `0` "not detected" sentinel to the P
                # columns *as a value*, dragging the consensus P/T positions toward zero.
                # Latent on the QRS-only path, where every P/T column is 0 in every lead
                # and the median is 0 either way. It goes live at `Annotate_ECG_Multi.m:138`
                # once T_Detection and P_Detection have run -- i.e. it is Stage 10's
                # problem, found here. Replicated; no fix, because what the consensus P
                # position *should* be when half the leads found no P is a clinical
                # judgement the source never makes.
                row: F64 = np.zeros(_N_COLUMNS, dtype=np.float64)
                row[:_WAVE_COLUMNS] = mround(mmedian(samp[i, voted, :], axis=0))
                # `:142`. Column 13 is hard-coded 0. Sync_Beats never assigns a class.
                M.append(row)

                # `:143-149`. PARITY(B35): a channel that VOTED contributes its own twelve
                # fiducials; a channel that did NOT gets `M(end,:)` -- the cross-channel
                # median row -- written into its table for a beat it never detected. So
                # `FPT_Cell_Synced{i}`, documented as "the FPT table of every channel",
                # silently is not: it carries values that channel never produced.
                #
                # **This is the branch FPT_Synced cannot see**, which is why Stage 5 banks
                # the second output and does not trust the 218-record FPT_MC_qrs net alone
                # (E21, one level up). Measured: it fires 15 times on incartdb__I01, 8 on
                # qtdb__sel104, 2 on mitdb__106 -- and **0 times on example10s**, the single
                # record PORTING-PLAN §7's gate names. The gate was blind to it. See E24.
                for lead in range(n_channels):
                    if comp_mat[i, lead]:
                        own: F64 = np.zeros(_N_COLUMNS, dtype=np.float64)
                        own[:_WAVE_COLUMNS] = cells[lead][pos_mat[i, lead] - 1, :_WAVE_COLUMNS]
                        synced[lead].append(own)
                    else:
                        synced[lead].append(row.copy())

        # PARITY(B30): `:153` is commented "Remove beats that were accepted" -- but pos_mat
        # was written at `:109` for every beat that MATCHED within Time_Limit, whether or
        # not it went on to clear the vote at `:128`. So this also deletes the beats the
        # vote REJECTED: they end up in neither M nor the surviving FPT_Cell and are simply
        # destroyed. Golden `stage5/sync_beats__matched_but_rejected`: five channels, a beat
        # at 5000 present in only two of them, V = 0.4 -- rejected, then deleted from both
        # channels that had it. It survives nowhere.
        #
        # All three siblings do this (`Sync_R_Peaks.m:118`, `Sync_Channels.m:156`), which
        # says copy-paste rather than three independent slips.
        #
        # `fixed` deletes only the beats that actually cleared the vote. That is not an
        # invention: the line's own comment is the specification, and the code does
        # something else.
        drop = pos_mat > 0
        if not strict_matlab():
            accepted = (comp_mat.sum(axis=1) / n_channels) >= _VOTING_THRESHOLD
            drop = drop & accepted[:, None]
        for j in range(n_channels):
            if bool(np.any(drop[:, j])):
                cells[j] = np.delete(cells[j], pos_mat[drop[:, j], j] - 1, axis=0)

    # `:158-162`. The guard Sync_R_Peaks does not have (B3).
    if len(M) == 0:
        return np.zeros((0, _N_COLUMNS)), [np.zeros((0, _N_COLUMNS)) for _ in range(n_channels)]

    fpt_synced: F64 = np.asarray(M, dtype=np.float64)
    cell_arrays: list[F64] = [np.asarray(rows_, dtype=np.float64) for rows_ in synced]

    # `:166-171`. MATLAB's sort is stable; np.argsort is not, by default. Equal R peaks are
    # the norm here -- that is the entire reason `unique` runs two lines later -- so the
    # permutation that ties resolve to decides which channel's row survives.
    #
    # PARITY(B37): `:168` writes `FPT_Synced(:,1:12) = M(ind,1:12)`, so **column 13 is left
    # unpermuted**. Latent only because `:142` hard-codes it to 0. It is the same
    # copy-paste lineage as B2, and it would bite the moment anyone populated the class
    # column. Replicated by permuting only 1:12, exactly as written.
    ind = argsort_stable(fpt_synced[:, _R_COLUMN])
    fpt_synced[:, :_WAVE_COLUMNS] = fpt_synced[ind, :_WAVE_COLUMNS]
    cell_arrays = [c[ind, :] for c in cell_arrays]

    # `:173-177`. MATLAB's `unique` returns the FIRST occurrence of each value, and the
    # table is already sorted, so this keeps the first row of each run of equal R peaks.
    #
    # It also has a consequence the register got wrong: after this line column 6 is
    # DISTINCT, so `Check_Small_RR`'s value-based `removed_index` (B31) cannot misfire
    # here. B31 is unreachable from all three of its callers -- every one of them runs
    # `unique` on column 6 immediately before calling it. See E25.
    _, uniq = np.unique(fpt_synced[:, _R_COLUMN], return_index=True)
    uniq = np.sort(uniq)
    fpt_synced = fpt_synced[uniq, :]
    cell_arrays = [c[uniq, :] for c in cell_arrays]

    # `:181-184`.
    fpt_synced, removed_index = Check_Small_RR(fpt_synced, fs)
    if removed_index.size > 0:
        cell_arrays = [np.delete(c, removed_index - 1, axis=0) for c in cell_arrays]

    # `:188-191`. On a QRS-only table this is a **no-op**: `Check_Position_ECG_Waves.m:51`
    # needs at least two of columns 2/6/11 to be non-degenerate, and only column 6 is
    # populated, so the whole body is skipped and nothing is removed. Pinned by
    # `stage5/sync_beats__check_position_noop` -- a port that "helpfully" ran the check
    # anyway would prune beats MATLAB keeps.
    fpt_synced, remove = Check_Position_ECG_Waves(fpt_synced)
    if remove.size > 0:
        cell_arrays = [np.delete(c, remove - 1, axis=0) for c in cell_arrays]

    # `:195-201`. Note there is no `return` here: MATLAB falls through to `disp('Done')`.
    # Every output is emptied, not just FPT_Synced.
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
