"""Port of ``ECG_Processing/Check_Small_RR.m``."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._fidelity import strict_matlab
from ecgdeli.compat import F64, Idx

#: An RR interval at or below this is unphysiological (250 ms is 240 bpm). The comparison is
#: `<=`, inclusive: exactly 250 ms is removed.
_RR_LIMIT_MS = 250.0


def Check_Small_RR(FPT: ArrayLike, samplerate: float) -> tuple[F64, Idx]:
    """Drop one R peak from every RR interval under 250 ms.

    Reads column 6 only. Returns the pruned table and the 1-based row numbers of the removed
    beats; all three callers (Sync_R_Peaks, Sync_Beats, Sync_Channels) use the latter to
    delete the same rows from their per-channel tables.

    Which of the two R peaks goes is decided by a roughness vote -- and that vote is
    inverted. See B6 below.
    """
    fpt = np.asarray(FPT, dtype=np.float64)
    if fpt.ndim == 1:
        fpt = fpt[None, :]

    fpt_checked: F64 = fpt.copy()
    if fpt.size == 0:
        return fpt_checked, np.zeros(0, dtype=np.intp)

    fs = float(samplerate)

    def short_rr_rows(table: F64) -> Idx:
        """1-based row numbers k where RR(k) = R(k+1) - R(k) is <= 250 ms."""
        if table.shape[0] < 2:
            return np.zeros(0, dtype=np.intp)
        rr = np.abs(np.diff(table[:, 5])) / fs * 1000.0
        return (np.flatnonzero(rr <= _RR_LIMIT_MS) + 1).astype(np.intp)

    rr250pos = short_rr_rows(fpt_checked)

    while rr250pos.size > 0:
        remove: list[int] = []
        n = fpt_checked.shape[0]

        for k in rr250pos:
            k = int(k)
            if 3 <= k <= n - 3:
                # Six R peaks around the offending pair. Rloc[2] is beat k and Rloc[3] is
                # beat k+1 -- the two candidates.
                rloc = fpt_checked[[k - 3, k - 2, k - 1, k, k + 1, k + 2], 5]

                # RR1 is the RR series with beat k dropped; RR2 with beat k+1 dropped. d1/d2
                # are how RAGGED each hypothesis leaves the rhythm, so the SMALLER d wins.
                rr1 = np.diff(np.concatenate([rloc[0:2], rloc[3:6]]))
                rr2 = np.diff(np.concatenate([rloc[0:3], rloc[4:6]]))
                d1 = float(np.sum(np.abs(np.diff(rr1))))
                d2 = float(np.sum(np.abs(np.diff(rr2))))

                # PARITY(B6): MATLAB tests `if d1 > d2` then removes beat k, but d1 > d2 says
                # "dropping k leaves the ROUGHER rhythm" -- the argument for dropping k+1.
                # The comparison is backwards, so it keeps the artefact and deletes the real
                # beat. `fixed` restores the intended comparison.
                drop_k = d1 > d2 if strict_matlab() else d1 < d2
                remove.append(k if drop_k else k + 1)
            elif k < 3:
                # Too close to the start for the six-beat window: drop the later.
                remove.append(k + 1)
            else:
                # Too close to the end: drop the earlier.
                remove.append(k)

        # `remove` can hold DUPLICATES -- three consecutive short RRs nominate the same row
        # twice. MATLAB's `FPT_Checked(remove,:)=[]` deletes each row once, as does np.delete.
        # Do not tidy into a set.
        fpt_checked = np.delete(fpt_checked, np.asarray(remove, dtype=np.intp) - 1, axis=0)
        rr250pos = short_rr_rows(fpt_checked)

    # PARITY(B31): removed_index is computed BY VALUE (`~ismember(FPT(:,6), FPT_Checked(:,6))`),
    # not by position, so two beats sharing an R sample value both report as removed. That is
    # reachable (Sync_R_Peaks fills column 6 with a cross-channel median that can collide), so
    # a position-based `np.setdiff1d` here would be a behaviour change, not a cleanup.
    removed_index: Idx = np.flatnonzero(~np.isin(fpt[:, 5], fpt_checked[:, 5])).astype(np.intp) + 1

    return fpt_checked, removed_index
