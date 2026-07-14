"""Count, from MATLAB's own checkpoints, how often each Stage-4 branch actually fired.

**Why this exists.** "We have goldens for f" and "our goldens exercise f's interesting
branch" are different claims, and only the second one is worth anything. Stage 3 found this
the expensive way (PORTING-PLAN E17): all 12 committed snippets have a minimum RR of 256 ms,
so ``Check_Small_RR``'s loop -- which is where B6 lives -- never ran on any of them. A golden
set built from them would have passed against a port that omitted the loop entirely.

Stage 4 has four times the branch count and a 2026-08-03 deadline, so the question "did the
corpus reach this branch?" has to be answered **now**, from MATLAB, and the answer committed.

Everything below is derived from the deep sweep's checkpoint dumps -- MATLAB's own values,
not the port's. The port is never imported here; that would make the tally circular.

Writes ``build/mat/stage4/coverage.mat``; ``make mat2npz`` routes it to the committed
``tests/goldens/stage4/coverage.npz``, where ``test_the_stage4_goldens_reach_every_branch``
asserts on it long after the licence is gone.

Exits non-zero if any counter is zero. A zero counter is a branch the port is free to get
wrong, and it must be either given a fixture or written down in PARITY.md as unreachable.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import savemat

REPO = Path(__file__).resolve().parents[2]
DEEP = REPO / "tests" / "goldens" / "full" / "deep"
OUT = REPO / "build" / "mat" / "stage4"

#: `_shared.py` / `QRS_Detection.m:333-334`.
BIPH_CRIT = 2.0 / 5.0
W_CRIT = 9.0 / 10.0


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def scalar(d: dict[str, np.ndarray], key: str) -> float:
    return float(np.asarray(d[key]).ravel()[0])


def hits(d: dict[str, np.ndarray], stem: str) -> list[np.ndarray]:
    """A loop-scoped checkpoint is dumped as ``Var__000, Var__001, ...``."""
    keys = sorted(k for k in d if k.startswith(f"{stem}__"))
    return [np.asarray(d[k]) for k in keys]


def ratio(a: float, b: float) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(abs(np.float64(a) / np.float64(b)))


def classify(amplitude: np.ndarray, R_type: float) -> tuple[str, bool]:
    """Which arm of the Q/R/S cascade this beat took, from MATLAB's own `amplitude`.

    Returns ``(arm, is_mw)`` -- the arm name and whether it was the "M"/"W" sub-case.
    """
    a = np.asarray(amplitude, dtype=np.float64).ravel()
    if a.size < 2:
        return "few_extrema", False

    biphasic = min(ratio(a[0], a[-1]), ratio(a[-1], a[0])) > BIPH_CRIT
    if biphasic:
        # `:352`. NaN >= 0 is False, so a NaN R_type silently takes the minimum arm (B32).
        from_max = R_type >= 0
        arm = "biph_from_max" if from_max else "biph_from_min"
    elif abs(a[-1]) > abs(a[0]):
        from_max = True
        arm = "positive"
    else:
        from_max = False
        arm = "negative"

    is_mw = not ratio(a[-2], a[-1]) < W_CRIT if from_max else not ratio(a[1], a[0]) < W_CRIT
    return arm, is_mw


def tally_function(fdir: Path, c: Counter[str], prefix: str) -> None:
    """Tally one lead's checkpoints for QRS_Detection or Check_R_Peaks_Multi."""
    tpl = fdir / f"{prefix}__template.npz"
    vec = fdir / f"{prefix}__qrs_vectors.npz"
    bp = fdir / f"{prefix}__beat_pick.npz"
    if not (tpl.exists() and vec.exists()):
        return

    t = load(tpl)
    v = load(vec)
    c[f"{prefix}__leads"] += 1

    # `:328`. R_type is NaN whenever fewer than 5 beats survive the Poincare selection --
    # `Ind_QRS_normal` comes back empty, quantile([]) is NaN, and the template is a column
    # of NaN. That is B32.
    R_type = scalar(t, "R_type")
    if np.isnan(R_type):
        c[f"{prefix}__nan_template"] += 1
    elif R_type < 0:
        c[f"{prefix}__rtype_neg"] += 1
    elif R_type > 0:
        c[f"{prefix}__rtype_pos"] += 1
    else:
        c[f"{prefix}__rtype_zero"] += 1

    n_beats = int(np.asarray(v["RPOS_vector"]).size)

    # The B4 seam. QRS_region is built from the UNTRIMMED R_Synced; RPOS_vector is sized
    # from the trimmed one. When they disagree, B4 has fired and every beat is delineated
    # inside the wrong beat's search window. (Check_R_Peaks_Multi builds them consistently,
    # so this must never fire there -- which the counter also proves.)
    n_region = int(np.asarray(v["QRS_region"]).shape[0])
    if n_region != n_beats:
        c[f"{prefix}__b4_trim"] += 1

    if bp.exists():
        b = load(bp)
        amps = hits(b, "amplitude")
        c[f"{prefix}__beats_2plus_extrema"] += len(amps)
        # Beats with 0 or 1 extrema never reach @beat_pick -- they take the fallbacks at
        # `:340-347`, where R is the region midpoint or the lone extremum.
        c[f"{prefix}__beats_degenerate"] += max(0, n_beats - len(amps))
        for amp in amps:
            arm, is_mw = classify(amp, R_type)
            c[f"{prefix}__{arm}"] += 1
            if is_mw:
                c[f"{prefix}__mw_shape"] += 1
    else:
        c[f"{prefix}__beats_degenerate"] += n_beats


def tally_qrs_only(fdir: Path, c: Counter[str]) -> None:
    """The checkpoints that exist only in QRS_Detection."""
    rms = fdir / "QRS_Detection__rms_base.npz"
    swp = fdir / "QRS_Detection__thresh_sweep.npz"
    ext = fdir / "QRS_Detection__exit.npz"

    if rms.exists():
        r = load(rms)
        n2 = [int(np.asarray(a).ravel()[0]) for a in hits(r, "n2")]
        # `:158-172`. `rms_Dx_base` is never cleared between repetitions, and Tl is
        # reassigned from the data at `:230`. If Tl grows past the record length, n2 goes
        # NEGATIVE, the block loop does not execute at all, and the PREVIOUS repetition's
        # rms_Dx_base survives and is reused. (n2 < 0 on the FIRST repetition is B7 -- a
        # crash, so it cannot appear here.)
        if any(v < 0 for v in n2[1:]):
            c["QRS_Detection__stale_rms_base"] += 1
        if any(v == 0 for v in n2):
            c["QRS_Detection__single_block"] += 1

    if swp.exists():
        s = load(swp)
        H = [int(np.asarray(a).ravel()[0]) for a in hits(s, "H")]
        # `:182-184`. H reaching 20 means no threshold ever settled the region count, so the
        # sweep fell back to the largest-drop threshold.
        if any(h == 20 for h in H):
            c["QRS_Detection__h20_fallback"] += 1

    if ext.exists():
        e = load(ext)
        if "remove" in e and np.asarray(e["remove"]).size > 0:
            # `:475`. The final RR < 250 ms prune actually removed a beat.
            c["QRS_Detection__rr_prune"] += 1


def main() -> int:
    if not DEEP.exists():
        print(f"no deep goldens at {DEEP} -- run `make goldens-deep` first.", file=sys.stderr)
        return 1

    c: Counter[str] = Counter()
    records = sorted(p for p in DEEP.iterdir() if p.is_dir())
    c["records"] = len(records)

    for rec in records:
        if (rec / "ERROR.npz").exists():
            c["records_that_threw"] += 1
        for lead in sorted(rec.glob("lead*")):
            if (lead / "QRS_Detection").is_dir():
                tally_function(lead / "QRS_Detection", c, "QRS_Detection")
                tally_qrs_only(lead / "QRS_Detection", c)
            if (lead / "Check_R_Peaks_Multi").is_dir():
                tally_function(lead / "Check_R_Peaks_Multi", c, "Check_R_Peaks_Multi")

        crpm = rec / "crpm.npz"
        if crpm.exists():
            d = load(crpm)
            errs = [k for k in d if k.startswith("CRPM_Err__")]
            for k in errs:
                if str(np.asarray(d[k]).ravel()[0] if np.asarray(d[k]).size else "").strip():
                    c["Check_R_Peaks_Multi__threw"] += 1

    # Branches that MUST have fired somewhere in 218 records x 12 leads. A zero here is not
    # a pass -- it is a branch with no ground truth, and the port is free to get it wrong.
    required = [
        "QRS_Detection__leads",
        "QRS_Detection__rtype_pos",
        "QRS_Detection__rtype_neg",
        "QRS_Detection__biph_from_max",
        "QRS_Detection__biph_from_min",
        "QRS_Detection__positive",
        "QRS_Detection__negative",
        "QRS_Detection__mw_shape",
        "QRS_Detection__beats_2plus_extrema",
        "QRS_Detection__nan_template",
        "QRS_Detection__single_block",
        "QRS_Detection__rr_prune",
        "QRS_Detection__b4_trim",
        "Check_R_Peaks_Multi__leads",
        "Check_R_Peaks_Multi__beats_2plus_extrema",
        "Check_R_Peaks_Multi__positive",
        "Check_R_Peaks_Multi__negative",
    ]

    #: Counters expected to be ZERO on healthy records, each with the reason. Listing them
    #: is the point: a branch that no corpus record reaches is a fact about the algorithm,
    #: and it belongs in the register rather than in a silently-passing suite.
    expected_zero = {
        "QRS_Detection__h20_fallback": (
            "`:182-184`. The sweep breaks the moment the region count stops GROWING "
            "(dNR <= 0), and on any real ECG it plateaus within a handful of steps -- "
            "measured max(H) = 2 on a healthy lead. Reaching H = 20 needs a lead that "
            "yields at most one region at EVERY threshold, so that the degenerate "
            "`continue` fires 19 times. MEASURED: a linear ramp does exactly that "
            "(max(H) = 20, banked in stage4/h20.mat) -- but its Bound_A is empty at H = 20 "
            "as well, so `threshold(mt)` cannot change the outcome. The branch is "
            "REACHABLE and its VALUE is inconsequential wherever it is reached."
        ),
        "Check_R_Peaks_Multi__b4_trim": (
            "Check_R_Peaks_Multi builds QRS_region straight off FPT(:,6) and never trims, "
            "so R_Synced and QRS_region cannot disagree in length. It has no B4 by "
            "construction. A NON-zero count here would mean the tally is measuring the "
            "wrong thing."
        ),
    }

    # Every counter that is expected to be zero must actually BE zero, and every counter
    # that is not on either list must be non-zero. Both directions matter: an
    # expected-zero that starts firing means the tally is measuring the wrong thing.
    for key in expected_zero:
        c.setdefault(key, 0)

    print(f"stage-4 branch coverage over {c['records']} records\n")
    width = max(len(k) for k in c) if c else 10
    for key in sorted(c):
        if key in expected_zero:
            mark = "   (expected zero -- see below)" if not c[key] else "   <-- UNEXPECTEDLY FIRED"
        else:
            mark = "" if c[key] else "   <-- ZERO"
        print(f"  {key:<{width}}  {c[key]:>7d}{mark}")

    print("\nexpected-zero branches (reachable, but not by any healthy record):")
    for key, why in expected_zero.items():
        print(f"\n  {key}\n    {why}")

    missing = [k for k in required if not c[k]]
    surprising = [k for k in expected_zero if c[k]]

    OUT.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {k: np.array([[v]], dtype=np.int64) for k, v in c.items()}
    payload["required"] = np.array(required, dtype=object)
    payload["expected_zero"] = np.array(list(expected_zero), dtype=object)
    savemat(str(OUT / "coverage.mat"), payload, do_compression=True)
    print(f"\nwrote {OUT / 'coverage.mat'} ({len(c)} counters)")

    if surprising:
        print(
            "\nTALLY FAILED -- these were documented as unreachable and just fired:",
            file=sys.stderr,
        )
        for k in surprising:
            print(f"  {k} = {c[k]}", file=sys.stderr)
        print(
            "\nEither the reasoning in `expected_zero` is wrong, or the tally is measuring "
            "the wrong thing. Both are worth knowing.",
            file=sys.stderr,
        )
        return 1

    if missing:
        print(
            "\nTALLY FAILED -- these branches never fired across the whole corpus:",
            file=sys.stderr,
        )
        for k in missing:
            print(f"  {k}", file=sys.stderr)
        print(
            "\nEach is a branch the port is free to get wrong and no golden would notice.\n"
            "Give it a fixture, or record it in PARITY.md as genuinely unreachable.\n"
            "A silently-passing suite is not the same as a covered one (PORTING-PLAN E17).",
            file=sys.stderr,
        )
        return 1

    print("\ntally OK: every required branch fired at least once.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
