"""Port of ``ECG_Processing/Sync_Channels.m`` -- a function that cannot complete.

``Sync_Channels`` is a stale copy of :func:`~ecgdeli._matlab.processing.sync_beats.Sync_Beats`
with class handling bolted on. Nothing calls it. **It calls ``Sync_Class``, which does not
exist** -- not as a file, not as a subfunction, not anywhere in the submodule, and not
anywhere in its git history: the initial import added the *call* and never the definition
(B1). So the function throws at ``:143`` the moment a beat clears the vote.

D2 says port everything runnable, and this is what "runnable" turns out to mean here. The
function has exactly **three exits**, and two of them return normally:

===========================  ==============================================================
``N_Channels == 1``          ``:51-56``, the early return -- reached before ``Sync_Class``
                             exists to be called. Returns the input verbatim.
no beat clears the vote      ``:161-165``, ``isempty(M)`` -- ``:143`` sits *inside* the
                             ``if V >= Voting_Threshhold`` block, so if nothing is ever
                             accepted it is never reached, and the function returns ``[]``.
at least one beat accepted   ``:143`` -- **throws** ``MATLAB:UndefinedFunction``.
===========================  ==============================================================

Both returning exits are golden-pinned (``stage5/sync_channels``), measured on the real
MATLAB while the licence lived. They could not have been after 2026-08-03.

**And that enumeration settles B2.** The register carried B2 -- the ``sort(M(:,3))`` at
``:169``, sorting by P-offset where R was meant -- as an open bug. It is not open. It is
**dead**: ``:169`` is below the throw *and* below the empty return, so **no input reaches
it**. It is transliterated below anyway, unreachable and marked, because deleting it would
erase the evidence for that claim. See E26.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabUndefinedError
from ecgdeli._matlab.processing.check_position_ecg_waves import Check_Position_ECG_Waves
from ecgdeli._matlab.processing.check_small_rr import Check_Small_RR
from ecgdeli.compat import F64, argsort_stable, mmedian, mround

#: `Sync_Channels.m:66` / `:69` / `:197`. Identical to Sync_Beats'.
_TIME_LIMIT_MS = 100.0
_VOTING_THRESHOLD = 0.5
_MIN_BEATS = 3

_N_COLUMNS = 13
_R_COLUMN = 5
_CLASS_COLUMN = 12  # 0-based index of MATLAB's column 13 -- the one thing this file adds
_WAVE_COLUMNS = 12

#: `Sync_Channels.m:143`. MATLAB's own words, measured and pinned in
#: `stage5/sync_channels::sync_class_throw` (and `crash/B1_sync_channels` since Stage 0).
_SYNC_CLASS_MESSAGE = "Undefined function 'Sync_Class' for input arguments of type 'double'."


def Sync_Channels(FPT_Cell: Sequence[ArrayLike], samplerate: float) -> tuple[F64, list[F64]]:
    """``Sync_Channels.m:43``: what ``Sync_Beats`` would be if ``Sync_Class`` existed.

    Raises:
        MatlabUndefinedError: ``MATLAB:UndefinedFunction`` at ``:143`` as soon as any beat
            clears the vote -- which, for any input with more than one channel and any
            agreement at all between them, is immediately. See B1.
    """
    cells: list[F64] = [_as_table(c) for c in FPT_Cell]
    n_channels = len(cells)
    fs = float(samplerate)

    # `:51-56`. Reached before Sync_Class can be. This is one of the two exits that work.
    if n_channels == 1:
        return cells[0], [cells[0]]

    M: list[F64] = []
    synced: list[list[F64]] = [[] for _ in range(n_channels)]

    for n in range(n_channels):
        rows = cells[n].shape[0]
        comp_mat = np.zeros((rows, n_channels), dtype=np.float64)
        pos_mat = np.zeros((rows, n_channels), dtype=np.intp)
        samp: F64 = np.zeros((rows, n_channels, _WAVE_COLUMNS), dtype=np.float64)
        # `:95`. The one matrix Sync_Beats does not have.
        class_mat = np.zeros((rows, n_channels), dtype=np.float64)

        for i in range(rows):
            for j in range(n_channels):
                if cells[j].size == 0:  # `:102-103`
                    continue
                dt = 1000.0 / fs * np.abs(cells[n][i, _R_COLUMN] - cells[j][:, _R_COLUMN])
                pos = int(np.argmin(dt))
                if float(dt[pos]) <= _TIME_LIMIT_MS:  # `:109`
                    comp_mat[i, j] = 1
                    pos_mat[i, j] = pos + 1  # 1-based, as MATLAB's is. See E23.
                    samp[i, j, :] = cells[j][pos, :_WAVE_COLUMNS]
                    # `:124`. Reads column 13, so an input narrower than 13 dies here
                    # rather than at :143 -- a different throw, from the same defect.
                    class_mat[i, j] = cells[j][pos, _CLASS_COLUMN]

            voted = comp_mat[i, :] == 1
            if float(voted.sum()) / n_channels >= _VOTING_THRESHOLD:  # `:130`
                # `:131-142`. Identical to Sync_Beats' twelve medians, B34 and all.
                row: F64 = np.zeros(_N_COLUMNS, dtype=np.float64)
                row[:_WAVE_COLUMNS] = mround(mmedian(samp[i, voted, :], axis=0))

                # PARITY(B1): `:143`.
                #
                #     Class = Sync_Class(class_mat(i, comp_mat(i,:)==1));
                #
                # `Sync_Class` does not exist. Not in ECG_Processing/, not in Filtering/,
                # not as a subfunction, not in any commit -- `git log -S "Sync_Class"`
                # returns exactly one commit, the initial import, which added this line and
                # no definition. The function has never been able to run.
                #
                # Measured: MATLAB:UndefinedFunction at Sync_Channels:143, banked in
                # `crash/B1_sync_channels` (Stage 0) and re-measured in
                # `stage5/sync_channels::sync_class_throw`.
                #
                # **No `fixed` branch, deliberately.** What a "synced class" should be is
                # unknowable: no sibling computes one, no comment describes one, no caller
                # consumes one. A majority vote, a mode, a max -- each is a guess, and each
                # would put the port's only unvalidatable branch behind a flag whose entire
                # purpose is to be *better*, not merely different. Same posture as B29 and
                # B32; this is the third.
                raise MatlabUndefinedError("MATLAB:UndefinedFunction", _SYNC_CLASS_MESSAGE)

    # ------------------------------------------------------------------------------------
    # Everything below is UNREACHABLE. Kept, not deleted -- see the module docstring.
    #
    # The only way out of the loop above without throwing is for `M` to be empty (no beat
    # ever cleared the vote, so `:143` was never reached). The `isempty(M)` guard therefore
    # always fires, and `:167` onward -- which is where B2 lives -- can never execute.
    # ------------------------------------------------------------------------------------

    # `:161-165`. The second exit that works. Golden: `sync_channels::no_beat_accepted`.
    if len(M) == 0:
        return np.zeros((0, _N_COLUMNS)), [np.zeros((0, _N_COLUMNS)) for _ in range(n_channels)]

    fpt_synced: F64 = np.asarray(M, dtype=np.float64)  # pragma: no cover
    cell_arrays: list[F64] = [np.asarray(r, dtype=np.float64) for r in synced]  # pragma: no cover

    # PARITY(B2): `:169-173`, and this is dead code -- see the module docstring.  # pragma: no cover
    #
    # Two defects, one line apart:
    #
    #   `:169`  [~,ind] = sort(M(:,3));     <- column 3 is the P-wave OFFSET.
    #                                          Sync_Beats.m:167 and Sync_R_Peaks.m:123 both
    #                                          sort by column 6, the R peak. This one does not.
    #   `:170`  FPT_Synced = M;             <- and the permutation is never applied to it.
    #
    # The register says the permutation "is applied to one output but not the other". It is
    # sharper than that: Sync_Beats.m:168's `FPT_Synced(:,1:12) = M(ind,1:12);` was
    # **deleted outright** from this copy, and only its trailing comment
    # (`%Relocate positions of all ECG waves`) survives, sitting on the bare assignment as
    # a fossil of the statement that used to be there. `ind` is applied to
    # FPT_Cell_Synced at `:172` and to nothing else.
    #
    # The damage then compounds at `:175`: `unique` recomputes `ind` from the *unsorted*
    # FPT_Synced while FPT_Cell_Synced has already been permuted by the col-3 order, so the
    # two come back bearing no row correspondence to each other at all.
    #
    # Transliterated exactly, and unreachable. No golden exists for it and none can.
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
