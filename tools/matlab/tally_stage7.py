"""Branch reachability for ``T_Detection``, counted over the 1849 corpus lead-records.

Stage 10's coverage gate (PORTING-PLAN §6.2) requires every uncovered branch to be either
given a fixture or documented as genuinely unreachable. "Uncovered and unexplained" is not an
acceptable end state -- so this answers, for every decision in the function, *how often does
real data go this way?* -- and commits the answer.

The counts feed three things:
  * PARITY.md's Stage-7 findings (which branches only Group C reaches);
  * the ``@pytest.mark.slow`` assertions that pin the headline numbers (B23 -> 178 leads);
  * Stage 8/9/10, which inherit the same cascades in ``Check_T_Wave`` and the feature layer.

Run: ``uv run python tools/matlab/tally_stage7.py``
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from ecgdeli._matlab.processing._shared import poincare_score  # noqa: E402
from ecgdeli.compat import mfindpeaks, mround, mstd  # noqa: E402

DEEP = REPO / "tests" / "goldens" / "full" / "deep"

lead_hits: Counter[str] = Counter()  # how many LEADS reach the branch at least once
beat_hits: Counter[str] = Counter()  # how many BEATS take it
totals = Counter[str]()


def tally_lead(lead: Path) -> None:
    d = lead / "T_Detection"
    w = np.load(d / "T_Detection__wavelet.npz")
    e = np.load(d / "T_Detection__exit.npz")
    tp = np.load(d / "T_Detection__tpos.npz")
    it = np.load(d / "T_Detection__ttype.npz")
    ip = np.load(d / "T_Detection__isopos_raw.npz")
    mp = np.load(d / "T_Detection__mpsp.npz")

    fs = float(np.asarray(e["samplerate"]).ravel()[0])
    fpt = np.asarray(e["FPT"], dtype=np.float64)
    n = fpt.shape[0]
    lvl = int(np.asarray(w["lvl"]).ravel()[0])
    TPOS = np.asarray(tp["TPOS_vector"], dtype=np.float64).ravel()
    T_type = float(np.asarray(it["T_type"]).ravel()[0])
    iso_raw = np.asarray(ip["isoPosition"], dtype=np.float64).ravel()
    ind = np.asarray(mp["Ind_QRS_normal"], dtype=np.float64).ravel()
    RR = np.diff(fpt[:, 5])
    nxt = float(np.min(RR) * 1.9) if RR.size else np.nan
    n_signal = int(np.asarray(w["signal"]).size)

    seen: set[str] = set()

    def hit(key: str, beats: int = 1) -> None:
        beat_hits[key] += beats
        seen.add(key)

    # ---- the wavelet level (B15's whole mechanism) -------------------------------------
    hit(f"lvl == {lvl}", n)
    totals["beats"] += n

    # ---- `:116-123` the TPOS search bound ----------------------------------------------
    for i in range(1, n + 1):
        if i == n or fpt[i, 5] - fpt[i - 1, 5] >= nxt:
            if i == 1 or fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:
                hit(":118 fixed 0.4 s window")
            else:
                hit(":120 B12 -- the DEAD bound (previous R midpoint)")
        else:
            hit(":123 next-R midpoint")

    # ---- `:126-135` which fallback resolves an empty search ----------------------------
    # (recomputed rather than inferred: the checkpoint banks TPOS, not which arm wrote it)
    _pks, locs_all = mfindpeaks(np.abs(np.asarray(w["Dx"], dtype=np.float64)[:, lvl - 1]))
    locs = locs_all.astype(np.float64)
    for i in range(1, n + 1):
        left = fpt[i - 1, 7] + mround(75e-3 * fs)
        if i == n or fpt[i, 5] - fpt[i - 1, 5] >= nxt:
            if i == 1 or fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:
                right = fpt[i - 1, 7] + mround(0.4 * fs)
            else:
                right = mround(0.5 * (fpt[i - 2, 5] + fpt[i - 1, 5]))
        else:
            right = mround(0.5 * (fpt[i - 1, 5] + fpt[i, 5]))
        if np.flatnonzero((locs > left) & (locs < right)).size:
            hit(":138 a WT peak was found")
            continue
        if i == n or fpt[i, 5] - fpt[i - 1, 5] >= nxt:
            if i == 1 or fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:
                hit(":128 fallback QRSoff + 75 ms")
            elif i == n and fpt[i - 1, 5] + abs(fpt[i - 2, 5] - TPOS[i - 2]) > n_signal:
                hit(":130 fallback len(signal) - 3   <-- the magic clamp")
            else:
                hit(":132 fallback R + |prev R - prev TPOS|")
        else:
            hit(":135 fallback 2/3 R + 1/3 nextR")

    # ---- `:149` the isoline's gap branch ------------------------------------------------
    for i in range(2, n + 1):
        if fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:
            hit(":151/:154 isoline post-pause window")
            if fpt[i - 1, 3] - 1 * fs < 1:
                # The BRANCH is live on real data. The CRASH is not: it needs the window to
                # run off the front, i.e. FPT(i,4) <= round(0.5*fs), and the guard only
                # checked for a full SECOND. Count them separately -- conflating "the branch
                # ran" with "the branch threw" is how a crash door gets called unreachable.
                hit(":151 the half-second window (taken safely)")
                if fpt[i - 1, 3] - mround(0.5 * fs) < 1:
                    hit(":151 the half-second window UNDERFLOWS  <-- the crash door")
        else:
            hit(":170 isoline inter-beat window")

    # ---- B19 / B13 -----------------------------------------------------------------------
    if np.isnan(iso_raw).any():
        hit(":196 B19 -- the NaN repair loop RUNS")
    if np.isnan(iso_raw[:1]).any():
        hit(":199 B19 -- isoPosition(1) DELETED")

    # ---- `:217` the Ind_QRS_normal door, and B23 ---------------------------------------
    X = np.column_stack([RR[:-1], RR[1:]]) if RR.size >= 2 else np.zeros((0, 2))
    if X.size:
        SCORE = poincare_score(X)
        Thl1 = 2.5 * mstd(np.abs(SCORE[:, 0]))
        pre = np.flatnonzero((SCORE[:, 0] >= -Thl1) & (SCORE[:, 1] <= 0)) + 2
        if len(pre) < 2:
            # It DOES fire -- 39 leads. What it never does is *rescue* a B23 lead: all 178
            # NaN leads reach the empty selection through the TRIM below, where this guard
            # has already been evaluated (against the pre-trim length) and passed.
            hit(":218 the author's <2 fallback (fires, but never on a B23 lead)")
        else:
            hit(":220 the (2:end-1) trim  <-- B23's door")
    if np.isnan(T_type):
        hit(":253 B23 -- T_type is NaN -> every beat takes the NEGATIVE arm")
    elif T_type > 0:
        hit("T_type = +1")
    else:
        hit("T_type = -1")
    if ind.size == 0:
        hit("Ind_QRS_normal is EMPTY -> MP/SP are 0x2")

    # ---- `:243` the quantiles see the zero rows the `:236` continue left behind ---------
    MP = np.asarray(mp["MP"], dtype=np.float64)
    if MP.size and np.any(np.all(MP == 0, axis=1)):
        hit(":236 a `continue` left a [0,0] row in MP -> it enters the quantiles")

    # ---- `:524-532` the L-point cascade -------------------------------------------------
    if np.all(fpt[:, 9] != 0) and np.all(fpt[:, 7] != 0):
        hit(":526 L point from QRS offset (k=0.50)")
    elif np.all(fpt[:, 9] != 0) and np.all(fpt[:, 6] != 0):
        hit(":529 L point from the S peak  (k=0.55)")
    else:
        hit(":532 L point from the R peak  (k=0.60)")
    if np.isnan(fpt[:, 9]).any():
        hit("E16: a NaN T-onset passed `all(FPT(:,10)~=0)` into column 9")

    for k in seen:
        lead_hits[k] += 1


def main() -> None:
    leads = [
        lead
        for rec in sorted(p for p in DEEP.iterdir() if p.is_dir())
        for lead in sorted(rec.glob("lead*"))
        if (lead / "T_Detection" / "T_Detection__exit.npz").exists()
    ]
    for lead in leads:
        tally_lead(lead)

    n = len(leads)
    print(f"T_Detection branch reachability -- {n} corpus lead-records, {totals['beats']} beats.\n")
    print("| Branch | leads | beats |")
    print("|---|---:|---:|")
    for k, _v in sorted(lead_hits.items(), key=lambda kv: -kv[1]):
        print(f"| `{k}` | {lead_hits[k]} | {beat_hits[k]} |")

    print("\n**Reached by NO corpus lead** (Group C, or genuinely dead):\n")
    expected: list[str] = [
        ":196 B19 -- the NaN repair loop RUNS",
        ":199 B19 -- isoPosition(1) DELETED",
        ":151 the half-second window UNDERFLOWS  <-- the crash door",
        ":236 a `continue` left a [0,0] row in MP -> it enters the quantiles",
        "E16: a NaN T-onset passed `all(FPT(:,10)~=0)` into column 9",
    ]
    for k in expected:
        got: Any = lead_hits.get(k, 0)
        mark = "0 -- fixture only" if got == 0 else f"{got}  <-- NOW REACHABLE, update PARITY"
        print(f"* `{k}` -> {mark}")


if __name__ == "__main__":
    main()
