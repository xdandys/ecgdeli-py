"""Parse WFDB delineation annotations into per-beat 0-based fiducials.

Both expert databases the clinical gate uses encode a wave as an onset/peak/offset
triple in the annotation *symbol* stream:

* ``(`` -- a wave **onset**
* ``p`` / ``t`` -- a **P** / **T** wave peak
* a beat label (``N``, ``V``, ``L``, ...) -- a **QRS** peak
* ``)`` -- a wave **offset**

Onsets and offsets are frequently absent for a given wave (QTDB in particular often
marks ``t )`` with no ``(``), so the grammar is walked loosely: peaks anchor waves,
and a bare ``(`` / ``)`` attaches to the adjacent peak when present.

Beats are then assembled by anchoring on each QRS peak and attaching the P wave that
falls in ``(prev QRS, this QRS)`` and the T wave that falls in ``(this QRS, next QRS)``.
This is robust to a missing P or T and never invents a fiducial.

**No index shift anywhere.** WFDB samples are 0-based and the :class:`ecgdeli.fpt.FPT`
facade is 0-based, so the comparison path carries no ``+-1`` (PORTING-PLAN.md D4, gate
part 3). This module is pure -- it takes plain arrays, never imports ``wfdb`` -- so the
grammar is unit-testable offline.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

#: WFDB P- and T-wave peak symbols.
_P_SYM = "p"
_T_SYM = "t"

#: WFDB beat-annotation labels -- any of these marks a QRS peak. Covers the standard
#: beat codes (normal, bundle-branch, ectopic, paced, fusion, unclassifiable). QTDB's
#: ``.q1c`` and LUDB's per-lead files use ``N`` almost exclusively, but an arrhythmia
#: record can carry any of these and every one of them is still a QRS complex.
_BEAT_SYMS = frozenset("NLRBAaJSVreFjnE/fQ?")

#: The canonical fiducial order for the (n_beats, 9) arrays this module and the cache
#: agree on. Matches :class:`ecgdeli.fpt.Wave` naming; QRS peak sits where R does.
FIDUCIALS: tuple[str, ...] = (
    "p_on",
    "p_peak",
    "p_off",
    "qrs_on",
    "qrs_peak",
    "qrs_off",
    "t_on",
    "t_peak",
    "t_off",
)


class _Wave(NamedTuple):
    kind: str  # "P" | "QRS" | "T"
    onset: float
    peak: float
    offset: float


def _classify(sym: str) -> str | None:
    if sym == _P_SYM:
        return "P"
    if sym == _T_SYM:
        return "T"
    if sym in _BEAT_SYMS:
        return "QRS"
    return None


def parse_waves(symbols: Sequence[str], samples: npt.ArrayLike) -> list[_Wave]:
    """Walk one annotator's symbol stream into a flat, ordered list of waves.

    ``symbols`` and ``samples`` must already be restricted to a single annotated
    channel and sorted by sample (WFDB returns them sorted).
    """
    samp = np.asarray(samples, dtype=np.float64)
    if len(symbols) != len(samp):
        raise ValueError(f"symbols ({len(symbols)}) and samples ({len(samp)}) length mismatch")

    waves: list[_Wave] = []
    pending_onset: float = np.nan
    for sym, s in zip(symbols, samp, strict=True):
        if sym == "(":
            pending_onset = float(s)
            continue
        if sym == ")":
            # Attach to the most recent wave that has no offset yet.
            if waves and np.isnan(waves[-1].offset):
                w = waves[-1]
                waves[-1] = _Wave(w.kind, w.onset, w.peak, float(s))
            pending_onset = np.nan
            continue
        kind = _classify(sym)
        if kind is None:
            pending_onset = np.nan  # an unrelated symbol breaks a dangling onset
            continue
        waves.append(_Wave(kind, pending_onset, float(s), np.nan))
        pending_onset = np.nan
    return waves


def beats_from_waves(waves: Sequence[_Wave]) -> npt.NDArray[np.float64]:
    """Assemble waves into an ``(n_beats, 9)`` fiducial table (columns = :data:`FIDUCIALS`).

    One row per QRS peak; the P wave in ``(prev QRS, this QRS)`` and the T wave in
    ``(this QRS, next QRS)`` are attached by position. ``NaN`` where a fiducial is
    absent. Rows are ordered by QRS peak.
    """
    qrs = [w for w in waves if w.kind == "QRS"]
    p_waves = [w for w in waves if w.kind == "P"]
    t_waves = [w for w in waves if w.kind == "T"]
    qrs.sort(key=lambda w: w.peak)

    table = np.full((len(qrs), len(FIDUCIALS)), np.nan, dtype=np.float64)
    for i, q in enumerate(qrs):
        prev_peak = qrs[i - 1].peak if i > 0 else -np.inf
        next_peak = qrs[i + 1].peak if i + 1 < len(qrs) else np.inf

        table[i, 3:6] = (q.onset, q.peak, q.offset)  # qrs_on, qrs_peak, qrs_off

        # P wave: the latest P whose peak sits between the previous and this QRS.
        p = _closest_in(p_waves, prev_peak, q.peak, prefer="last")
        if p is not None:
            table[i, 0:3] = (p.onset, p.peak, p.offset)

        # T wave: the earliest T whose peak sits between this and the next QRS.
        t = _closest_in(t_waves, q.peak, next_peak, prefer="first")
        if t is not None:
            table[i, 6:9] = (t.onset, t.peak, t.offset)
    return table


def _closest_in(waves: Sequence[_Wave], low: float, high: float, *, prefer: str) -> _Wave | None:
    inside = [w for w in waves if low < w.peak < high]
    if not inside:
        return None
    return inside[-1] if prefer == "last" else inside[0]


def parse_annotation(
    symbols: Sequence[str],
    samples: npt.ArrayLike,
    chan: npt.ArrayLike | None = None,
    *,
    keep_chan: int | None = None,
) -> npt.NDArray[np.float64]:
    """Parse a full annotation object into an ``(n_beats, 9)`` fiducial table.

    ``keep_chan`` restricts to one annotated channel (used for QTDB, whose ``.q1c``
    marks a single lead). If ``None`` and multiple channels are present, the lowest
    channel index is used and the rest ignored. LUDB per-lead files carry a single
    channel, so ``chan`` there is homogeneous and the filter is a no-op.
    """
    symbols = list(symbols)
    samples = np.asarray(samples, dtype=np.float64)

    if chan is not None:
        chan = np.asarray(chan)
        want = keep_chan if keep_chan is not None else int(chan.min()) if len(chan) else 0
        mask = chan == want
        symbols = [s for s, m in zip(symbols, mask, strict=True) if m]
        samples = samples[mask]

    return beats_from_waves(parse_waves(symbols, samples))
