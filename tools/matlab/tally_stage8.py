#!/usr/bin/env python
"""Gate B for Stage 8 -- which ``P_Detection`` branches does the corpus actually reach?

Walks all 1849 banked corpus lead-records, replays each decision in the function from the
checkpoints, and counts how many leads and how many beats take each arm. Then prints the
branches that **no** corpus lead reaches, against a hardcoded ``EXPECTED_DEAD`` set: if one of
them goes live, the register is wrong and says so out loud.

It also answers the question that decides Stage 8's gate, and that no previous stage had to
ask: **how often is the P peak numerically undecidable?**

``:203`` sorts ``all_wt_max`` by ``|amplitude|`` descending and the winner *is* the P peak. When
the top two candidates' amplitudes agree to within a few ULP -- which happens, because the
wavelet response of a symmetric feature is symmetric -- the winner is decided by float noise
that no reimplementation can control. MATLAB's own two values in ``qtdb__sel104`` lead 2 differ
by **one ULP** (7e-18 on 0.024). Neither implementation is "right"; the algorithm is chaotic
at that point. This script measures how many beats sit in that regime, so the gate can pin the
number instead of pretending it is zero.

Run: ``uv run python tools/matlab/tally_stage8.py``
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEEP = ROOT / "tests" / "goldens" / "full" / "deep"
sys.path.insert(0, str(ROOT / "src"))

from ecgdeli._matlab.processing import p_detection as P  # noqa: E402, N812
from ecgdeli._matlab.processing.remove_qrst import Remove_QRST  # noqa: E402
from ecgdeli.compat import mround, msortrows  # noqa: E402

#: Two |amplitudes| this close are a coin-flip: a 1-ULP difference upstream reverses them.
#: 1e-12 relative is ~4 orders of magnitude above the observed noise floor, so a beat flagged
#: here is genuinely undecidable rather than merely close.
TIE_RTOL = 1e-12

#: Branches the register says nothing reaches. A branch that goes live invalidates a PARITY
#: entry, and the whole point of a reachability tally is to notice.
EXPECTED_DEAD = {
    "205_empty_all_wt_max",
    "227_retry_body",
    "230_retry_exhausted",
    "239_second_search_p",
    "285_sp_le_1",
    "290_left_pad",
    "294_right_pad",
    "472_search_p_wtmax_zero",
    "b48_phantom_rows",
    "clip_left",
    "clip_right",
    "170_widening",
    "165_off1_clamp",
    "104_low_fs",
}


def leads() -> list[tuple[str, str, Path]]:
    out = []
    for rec in sorted(DEEP.iterdir()):
        if not rec.is_dir():
            continue
        for lead in sorted(rec.iterdir()):
            d = lead / "P_Detection"
            if (d / "P_Detection__exit.npz").exists():
                out.append((rec.name, lead.name, d))
    return out


def main() -> int:
    all_leads = leads()
    if not all_leads:
        print(f"no deep goldens under {DEEP} -- run `make goldens-deep`")
        return 1
    print(f"tally_stage8: {len(all_leads)} corpus lead-records\n")

    lead_hits: Counter[str] = Counter()
    beat_hits: Counter[str] = Counter()
    n_beats = 0
    n_leads_ok = 0

    # The headline measurement.
    tie_beats = 0
    tie_leads: set[str] = set()
    flipped_beats = 0
    flipped_leads: set[str] = set()
    exact_leads = 0

    for rec, lead, d in all_leads:
        try:
            ex = np.load(d / "P_Detection__exit.npz", allow_pickle=True)
            sig = ex["signal"].astype(np.float64)
            fs = float(ex["samplerate"].item())
            gold_fpt = ex["FPT"].astype(np.float64)
        except Exception as exc:  # a half-written sweep is a real thing; say so, do not crash
            print(f"  !! {rec}/{lead}: unreadable ({exc})")
            continue

        fpt_in = gold_fpt.copy()
        fpt_in[:, 0:3] = 0.0  # P_Detection writes 1-3 and nothing else

        try:
            filt = P._gauss_bandpass(sig, fs)
            rep, ant = Remove_QRST(filt, fs, fpt_in)
            sum_sig = P._wavelet(rep, sig.size, fs)
            on, off, rpeak, d_sum, d_filt = P._intervals(sum_sig, filt, fpt_in, ant, fs)
        except Exception:
            lead_hits["THREW_before_search"] += 1
            continue

        n_leads_ok += 1
        lead_flag: set[str] = set()

        if int(np.floor(np.log2(fs / 2 / 7))) < 1:
            lead_flag.add("104_low_fs")
        if (fpt_in[:, 4] - mround(35e-3 * fs))[1] <= 0:
            lead_flag.add("165_off1_clamp")
        # `:170` -- recompute the pre-widening `on > off`, because _intervals already widened.
        rr = (rpeak - np.roll(rpeak, 1))[1:]
        on_raw = np.asarray(rpeak[:-1] + mround(rr * ant), dtype=np.float64) - mround(35e-3 * fs)
        off_raw = (fpt_in[:, 4] - mround(35e-3 * fs))[1:].copy()
        if off_raw[0] <= 0:
            off_raw[0] = 1
        if np.any(on_raw > off_raw):
            lead_flag.add("170_widening")

        p_width = int(mround(0.1 * fs / 4))
        n_sig = int(sig.size)

        for i in range(1, int(off.size)):
            n_beats += 1
            r_lo, r_hi = int(rpeak[i - 1]), int(rpeak[i])
            d_i = d_sum[r_lo - 1 : r_hi]
            head, tail = d_i[:-1], d_i[1:]
            pos = np.flatnonzero((head >= 0) & (tail < 0)) + 1
            neg = np.flatnonzero((head < 0) & (tail >= 0)) + 1
            n_all = pos.size + neg.size
            n_rows = n_all if n_all else P._b48_phantom_rows(int(d_i.size))

            if n_all == 0:
                beat_hits["b48_phantom_rows" if n_rows else "205_empty_all_wt_max"] += 1
                lead_flag.add("b48_phantom_rows" if n_rows else "205_empty_all_wt_max")
                continue

            a_wt = np.zeros((n_all, 6))
            a_wt[:, 0] = np.concatenate([pos, neg])
            a_wt[:, 2] = -1.0
            a_wt[: pos.size, 2] = 1.0
            a_wt[:, 0] += rpeak[i - 1]
            a_wt[:, 1] = sum_sig[a_wt[:, 0].astype(int) - 1]
            a_wt[:, 3], a_wt[:, 4] = on[i - 1], off[i - 1]
            a_wt[:, 5] = np.abs(a_wt[:, 1])
            a_wt = msortrows(a_wt, [-6, -1])

            # ---- THE MEASUREMENT. Is the winner decided by float noise?
            if a_wt.shape[0] > 1:
                top, second = a_wt[0, 5], a_wt[1, 5]
                if top > 0 and abs(top - second) <= TIE_RTOL * top and a_wt[0, 0] != a_wt[1, 0]:
                    tie_beats += 1
                    tie_leads.add(f"{rec}/{lead}")

            w = int(a_wt[0, 0])
            if w - p_width < 0:
                beat_hits["clip_left"] += 1
                lead_flag.add("clip_left")
            elif w + p_width > n_sig:
                beat_hits["clip_right"] += 1
                lead_flag.add("clip_right")

            # `:224` entry / `:227` continue -- B17's two contradictory predicates.
            try:
                row = P._search_p(
                    np.asarray(rep, dtype=np.float64).ravel(order="F"), a_wt[0, :], fs, 1.0
                )
                if row[0] != 0:
                    entered = P._b17_entry(row, d_filt, on[i - 1])
                    if entered:
                        beat_hits["224_retry_entry"] += 1
                        lead_flag.add("224_retry_entry")
                    # THE BODY RUNS ONLY ON THE CONJUNCTION. Counting `:227`'s predicate on
                    # its own is meaningless -- it is inside `:224`'s `if`, so it is never
                    # even evaluated unless the entry test passed. (This script counted them
                    # independently at first and reported the "dead" retry loop firing on
                    # 1366 leads. It does not. The conjunction is the branch.)
                    if entered and P._b17_continue(row, d_filt, on[i - 1]):
                        beat_hits["227_retry_body"] += 1
                        lead_flag.add("227_retry_body")
                    # Why it is dead, in one line: entry is `(A and B) or p<=on`, continue is
                    # `(A xor B) and p>=on`, and `A and B` excludes `A xor B` -- so both can
                    # hold only when `p == on(i)` EXACTLY and the candidate is an extremum.
                    if row[0] == on[i - 1]:
                        beat_hits["p_equals_on_exactly"] += 1
                        lead_flag.add("p_equals_on_exactly")
                # B17's real consequence: a P peak outside its own declared window.
                if not (on[i - 1] <= row[0] <= off[i - 1]):
                    beat_hits["p_outside_on_off"] += 1
                    lead_flag.add("p_outside_on_off")
            except Exception:
                beat_hits["224_threw"] += 1

        # ---- the template blocks.
        n_p = max(0, int(off.size) - 1)
        numberit = int(np.ceil(max(n_p, 5) / 50)) if n_p else 0
        for a_blk in range(1, numberit + 1):
            lo = (numberit - 1) * 50 if a_blk == numberit else (a_blk - 1) * 50
            hi = n_p if a_blk == numberit else a_blk * 50
            if hi - lo <= 1:
                lead_flag.add("285_sp_le_1")
                beat_hits["285_sp_le_1"] += 1
        if numberit > 1:
            lead_flag.add("numberit_gt_1")

        # ---- did the port reproduce MATLAB's P columns exactly?
        try:
            out = P.P_Detection(sig, fs, fpt_in.copy())
            if np.array_equal(out[:, 0:3], gold_fpt[:, 0:3]):
                exact_leads += 1
            else:
                flipped_beats += int(np.sum(out[:, 1] != gold_fpt[:, 1]))
                flipped_leads.add(f"{rec}/{lead}")
        except Exception:
            lead_flag.add("THREW_in_P_Detection")

        for f in lead_flag:
            lead_hits[f] += 1

    # ------------------------------------------------------------------ report
    print(f"{'branch':28s} {'leads':>7s} {'beats':>9s}")
    print("-" * 48)
    for k in sorted(set(lead_hits) | set(beat_hits)):
        print(f"{k:28s} {lead_hits.get(k, 0):7d} {beat_hits.get(k, 0):9d}")

    print(f"\ntotal: {n_leads_ok} leads, {n_beats} beats")

    dead = sorted(k for k in EXPECTED_DEAD if lead_hits.get(k, 0) == 0)
    live = sorted(k for k in EXPECTED_DEAD if lead_hits.get(k, 0) > 0)
    print(f"\nReached by NO corpus lead ({len(dead)}):")
    for k in dead:
        print(f"  {k}")
    if live:
        print("\n!! EXPECTED DEAD BUT NOW REACHABLE -- update PARITY:")
        for k in live:
            print(f"  {k}  ({lead_hits[k]} leads)")

    print("\n" + "=" * 78)
    print("THE NUMERICAL-TIE MEASUREMENT (Stage 8's headline; see PARITY / E37)")
    print("=" * 78)
    print(
        f"  beats where the top-2 |amp| agree to {TIE_RTOL:g} relative : {tie_beats:6d}"
        f" / {n_beats}  ({100 * tie_beats / max(n_beats, 1):.3f} %)"
    )
    print(
        f"  leads containing at least one such beat                    : {len(tie_leads):6d}"
        f" / {n_leads_ok}  ({100 * len(tie_leads) / max(n_leads_ok, 1):.2f} %)"
    )
    print(
        f"  leads where the port reproduces MATLAB's P columns EXACTLY : {exact_leads:6d}"
        f" / {n_leads_ok}  ({100 * exact_leads / max(n_leads_ok, 1):.2f} %)"
    )
    print(
        f"  leads that differ                                          : "
        f"{len(flipped_leads):6d}  ({flipped_beats} P peaks)"
    )
    if flipped_leads:
        print("\n  differing leads (first 20):")
        for lead in sorted(flipped_leads)[:20]:
            mark = "TIE" if lead in tie_leads else "??? NOT A TIE -- INVESTIGATE"
            print(f"    {lead:44s} {mark}")
        unexplained = sorted(flipped_leads - tie_leads)
        if unexplained:
            print(
                f"\n  !! {len(unexplained)} differing lead(s) are NOT explained by a "
                f"near-tie. Those are REAL BUGS:"
            )
            for lead in unexplained[:20]:
                print(f"    {lead}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
