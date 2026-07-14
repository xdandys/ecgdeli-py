"""Port of ``ECG_Processing/Check_Small_RR.m``."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._fidelity import strict_matlab
from ecgdeli.compat import F64, Idx

#: `Check_Small_RR.m:48`. An RR interval at or below this is unphysiological -- 250 ms is
#: 240 bpm. The comparison is `<=`, inclusive: exactly 250 ms is removed.
_RR_LIMIT_MS = 250.0


def Check_Small_RR(FPT: ArrayLike, samplerate: float) -> tuple[F64, Idx]:
    """``Check_Small_RR.m:43``: drop one R peak from every RR interval under 250 ms.

    Reads **column 6 only**. Returns the pruned table and the **1-based** row numbers of
    the removed beats; all three callers (``Sync_R_Peaks.m:137``, ``Sync_Beats.m:181``,
    ``Sync_Channels.m:183``) use the latter to delete the same rows from their per-channel
    tables.

    Which of the two R peaks goes is decided by a roughness vote (``:53-63``) -- and that
    vote is inverted. See B6 below.
    """
    fpt = np.asarray(FPT, dtype=np.float64)
    if fpt.ndim == 1:
        fpt = fpt[None, :]

    fpt_checked: F64 = fpt.copy()
    if fpt.size == 0:
        return fpt_checked, np.zeros(0, dtype=np.intp)

    fs = float(samplerate)

    def short_rr_rows(table: F64) -> Idx:
        """`:47-48`. 1-based row numbers k where RR(k) = R(k+1) - R(k) is <= 250 ms."""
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
                # `:54`. Six R peaks around the offending pair. Rloc[2] is beat k and
                # Rloc[3] is beat k+1 -- the two candidates.
                rloc = fpt_checked[[k - 3, k - 2, k - 1, k, k + 1, k + 2], 5]

                # `:55-56`. RR1 is the RR series with beat k dropped; RR2 with beat k+1
                # dropped. d1/d2 are how RAGGED each hypothesis leaves the rhythm, so the
                # SMALLER d is the better hypothesis.
                rr1 = np.diff(np.concatenate([rloc[0:2], rloc[3:6]]))
                rr2 = np.diff(np.concatenate([rloc[0:3], rloc[4:6]]))
                d1 = float(np.sum(np.abs(np.diff(rr1))))
                d2 = float(np.sum(np.abs(np.diff(rr2))))

                # PARITY(B6): `Check_Small_RR.m:59` tests `if d1 > d2` and then removes
                # beat k. But d1 > d2 says "dropping k leaves the ROUGHER rhythm" -- which
                # is the argument for dropping k+1 instead. The comparison is backwards, so
                # the function keeps the artefact and deletes the real beat.
                #
                # Measured, not inferred. Golden `check_small_rr_synth`, case
                # `roughness_drops_true_beat_A`: R = [1000 1800 2600 2700 3400 4200 5000
                # 5800] at 1 kHz, a spurious detection at 2700 sitting 100 ms after the true
                # beat at 2600. Dropping 2700 leaves a perfect 800 ms rhythm (d2 = 0);
                # dropping 2600 leaves 800, 900, 700, 800 (d1 = 400). MATLAB drops **2600**.
                # Case `..._B` is the mirror image and takes the other arm of the `if` --
                # and also drops the true beat. Both arms, both wrong.
                #
                # The register said "appears inverted" (PORTING-PLAN B6). It is inverted.
                #
                # `fixed` restores the intended comparison. Whether that actually improves
                # delineation against cardiologist annotations is Stage 10's question (§6.5)
                # -- this branch is what lets Stage 10 ask it.
                drop_k = d1 > d2 if strict_matlab() else d1 < d2
                remove.append(k if drop_k else k + 1)
            elif k < 3:
                # `:64-65`. Too close to the start for the six-beat window: drop the later.
                remove.append(k + 1)
            else:
                # `:66-67`. Too close to the end: drop the earlier.
                remove.append(k)

        # `:71`. `remove` can hold DUPLICATES -- three consecutive short RRs make the loop
        # nominate the same row twice. MATLAB's `FPT_Checked(remove,:)=[]` deletes each row
        # once regardless, and so does np.delete. Do not "tidy" this into a set: the
        # duplicate is evidence the loop ran, and de-duplicating changes nothing but hides it.
        fpt_checked = np.delete(fpt_checked, np.asarray(remove, dtype=np.intp) - 1, axis=0)
        rr250pos = short_rr_rows(fpt_checked)

    # PARITY(B31): `:77` computes removed_index BY VALUE -- `~ismember(FPT(:,6),
    # FPT_Checked(:,6))` -- not by position. Two beats sharing an R sample value therefore
    # both report as removed (or neither does). That is reachable: `Sync_R_Peaks.m:105`
    # fills column 6 with `round(median(...))` across channels, which can collide. Every
    # caller uses this to delete rows from its per-channel tables, so a misreport silently
    # misaligns the channels against each other. Replicated -- and note it is why a
    # position-based `np.setdiff1d` here would be a *behaviour change*, not a cleanup.
    removed_index: Idx = np.flatnonzero(~np.isin(fpt[:, 5], fpt_checked[:, 5])).astype(np.intp) + 1

    return fpt_checked, removed_index
