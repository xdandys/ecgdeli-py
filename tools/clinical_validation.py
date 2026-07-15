"""Stage 10, part 3 -- clinical validation of ECGdeli's delineation.

Runs the exact ``Annotate_ExampleECG.m`` pipeline (frequency filter -> notch ->
isoline -> ``Annotate_ECG_Multi``) on every QTDB and LUDB record that carries expert
annotations, in **both** fidelity modes, and reports the standard delineation metrics
(R-peak sensitivity/PPV; per-fiducial boundary error vs the CSE/IEC limits) side by
side. This is the payoff for the bug-for-bug fidelity policy (PORTING-PLAN.md §6.5):
it turns the bug register into evidence -- does ``fixed`` mode (B11's T off-by-one,
B9's normal-beat selection, ...) measurably beat ``strict_matlab`` against
cardiologists, or was the MATLAB behaviour load-bearing?

Comparisons reported:
* **LUDB** -- per-lead: each expert-annotated lead vs that lead's ``FPT_Cell``.
* **QTDB** -- both, per the plan: the annotated lead vs its ``FPT_Cell`` *and* vs the
  multichannel consensus ``FPT_MultiChannel``.

No MATLAB, no goldens: the reference is PhysioNet's experts. No ``+-1`` anywhere -- the
wfdb annotations and the ``FPT`` facade are both 0-based (D4). Reads only the cached
``data/ann`` / ``data/raw`` (populated by ``tools/fetch_annotations.py``); never the
network. ``wfdb`` is not imported here.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

import ecgdeli
from ecgdeli import Fidelity
from ecgdeli._matlab.filtering import (
    ECG_High_Low_Filter,
    Isoline_Correction,
    Notch_Filter,
)
from ecgdeli._matlab.processing import Annotate_ECG_Multi
from ecgdeli.fpt import FPT, Wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clinical.annotations import FIDUCIALS
from clinical.metrics import (
    CSE_2SD_MS,
    SCORED_FIDUCIALS,
    DetectionCounts,
    ErrorAccumulator,
    boundary_errors,
    match_beats,
)

REPO = Path(__file__).resolve().parents[1]
ANN = REPO / "data" / "ann"
RAW = REPO / "data" / "raw"
REPORT = REPO / "porting" / "CLINICAL.md"

MODES: tuple[Fidelity, ...] = ("matlab", "fixed")

#: Databases whose annotation is *complete* (every beat marked), so PPV is meaningful.
#: LUDB marks every beat of its 10 s window per lead. QTDB's ``.q1c`` is a delineation
#: of a *subset* of beats (often non-contiguous), so a detected beat with no nearby
#: annotation is not a false positive -- PPV against it understates precision and is
#: reported as n/a. Sensitivity (did we detect each expert-marked beat?) is meaningful
#: for both.
COMPLETE_ANNOTATION: frozenset[str] = frozenset({"ludb"})

#: Annotation-table column index for each fiducial name (FIDUCIALS order).
_REF_COL = {name: i for i, name in enumerate(FIDUCIALS)}

#: Which FPT wave supplies each scored fiducial's detected sample.
_DET_WAVE: dict[str, Wave] = {
    "p_on": Wave.P_ON,
    "p_peak": Wave.P_PEAK,
    "p_off": Wave.P_OFF,
    "qrs_on": Wave.QRS_ON,
    "qrs_off": Wave.QRS_OFF,
    "t_on": Wave.T_ON,
    "t_peak": Wave.T_PEAK,
    "t_off": Wave.T_OFF,
}

#: The scored fiducials that also exist as reference columns (T onset is absent in
#: QTDB's q1c, but present in LUDB; boundary_errors skips whatever the ref lacks).
_REF_COLUMNS = {f: _REF_COL[f] for f in SCORED_FIDUCIALS}


def run_pipeline(signal: npt.NDArray[np.float64], fs: float) -> tuple[FPT, list[FPT]]:
    """The Annotate_ExampleECG.m chain -> (consensus FPT, per-lead FPTs), 0-based.

    Filters run on the **raw** signal (the example discards the baseline-removed
    branch, feeding only the frequency-filtered + isoline-corrected signal to the
    annotator). Whatever fidelity mode is active at call time governs.
    """
    # The ported detectors faithfully reproduce MATLAB's `disp` chatter ("Detecting P
    # Waves...", "Done"); swallow it so the report is the only thing on stdout.
    with contextlib.redirect_stdout(io.StringIO()):
        x = ECG_High_Low_Filter(signal, fs, 1, 40)
        x = Notch_Filter(x, fs, 50, 1)
        x, *_ = Isoline_Correction(x)
        fpt_multi, fpt_cell = Annotate_ECG_Multi(x, fs)
    consensus = FPT.from_matlab(fpt_multi)
    per_lead = [FPT.from_matlab(t) for t in fpt_cell]
    return consensus, per_lead


def _det_samples(fpt: FPT) -> dict[str, npt.NDArray[np.float64]]:
    s = fpt.samples  # (N, 12) 0-based, NaN where missing
    return {name: s[:, wave] for name, wave in _DET_WAVE.items()}


def _score(ref_table: npt.NDArray[np.float64], fpt: FPT, fs: float) -> dict[str, Any]:
    """Match one reference table against one FPT and return counts + raw errors (ms)."""
    ref_qrs = ref_table[:, _REF_COL["qrs_peak"]]
    matched, counts = match_beats(ref_qrs, fpt.samples[:, Wave.R_PEAK], fs)
    acc = boundary_errors(matched, ref_table, _det_samples(fpt), _REF_COLUMNS, fs)
    return {
        "counts": [counts.tp, counts.fn, counts.fp],
        "errors": {f: acc.errors[f] for f in SCORED_FIDUCIALS},
    }


def _process_record(db: str, npz_path: str) -> dict[str, Any]:
    """One record, both fidelity modes. Runs in a worker process.

    ``fidelity`` is a module-global, so the two modes run **sequentially** here; the
    process isolation of the pool is what keeps concurrent records from colliding.
    """
    rec_id = Path(npz_path).stem
    result: dict[str, Any] = {"db": db, "id": rec_id, "error": None, "comparisons": {}}
    try:
        with np.load(npz_path, allow_pickle=False) as d:
            fs = float(d["fs"])
            leads = [str(x) for x in d["leads"]]
            chans = [int(c) for c in d["chans"]]
            ref_tables = {lead: d[f"ann__{lead}"] for lead in leads}
        signal = np.load(RAW / db / f"{rec_id}.npy")

        for mode in MODES:
            with ecgdeli.fidelity(mode):
                consensus, per_lead = run_pipeline(signal, fs)

            per_lead_scores = []
            consensus_scores = []
            for lead, chan in zip(leads, chans, strict=True):
                if chan < len(per_lead):
                    per_lead_scores.append(_score(ref_tables[lead], per_lead[chan], fs))
                consensus_scores.append(_score(ref_tables[lead], consensus, fs))

            result["comparisons"].setdefault("perlead", {})[mode] = per_lead_scores
            if db == "qtdb":
                result["comparisons"].setdefault("consensus", {})[mode] = consensus_scores
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


# --------------------------------------------------------------------------- aggregation


@dataclass
class Aggregate:
    counts: DetectionCounts
    errors: ErrorAccumulator

    @classmethod
    def empty(cls) -> Aggregate:
        return cls(DetectionCounts(), ErrorAccumulator())

    def add_scores(self, scores: list[dict[str, Any]]) -> None:
        for s in scores:
            tp, fn, fp = s["counts"]
            self.counts += DetectionCounts(tp, fn, fp)
            for f in SCORED_FIDUCIALS:
                self.errors.add(f, s["errors"][f])


def _aggregate(results: list[dict[str, Any]]) -> dict[tuple[str, str, str], Aggregate]:
    """Pool per-record scores into ``(db, comparison, mode) -> Aggregate``."""
    agg: dict[tuple[str, str, str], Aggregate] = {}
    for r in results:
        if r["error"]:
            continue
        for comparison, per_mode in r["comparisons"].items():
            for mode, scores in per_mode.items():
                key = (r["db"], comparison, mode)
                agg.setdefault(key, Aggregate.empty()).add_scores(scores)
    return agg


# ------------------------------------------------------------------------------- report


def _fmt_detection(agg: Aggregate, *, complete: bool) -> str:
    c = agg.counts
    ppv = f"PPV {100 * c.ppv:.2f}%" if complete else "PPV n/a (partial reference)"
    fp = f", FP {c.fp}" if complete else ""
    return f"Se {100 * c.sensitivity:.2f}% | {ppv} (TP {c.tp}, FN {c.fn}{fp})"


def _error_rows(agg_matlab: Aggregate, agg_fixed: Aggregate) -> list[str]:
    rows = []
    for f in SCORED_FIDUCIALS:
        m = agg_matlab.errors.summary(f)
        x = agg_fixed.errors.summary(f)
        limit = CSE_2SD_MS.get(f)
        lim_s = f"{limit:.1f}" if limit is not None else "--"

        def cell(s: dict[str, float], limit: float | None = limit) -> str:
            if s["n"] == 0:
                return "n/a"
            verdict = ""
            if limit is not None and np.isfinite(s["two_sd"]):
                verdict = " OK" if s["two_sd"] <= limit else " OVER"
            return f"{s['mean']:+.1f}+/-{s['sd']:.1f} (n={s['n']}){verdict}"

        rows.append(f"| {f} | {lim_s} | {cell(m)} | {cell(x)} |")
    return rows


def build_report(agg: dict[tuple[str, str, str], Aggregate], meta: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Clinical validation — Stage 10, gate part 3\n")
    lines.append(
        "Delineation metrics for ECGdeli against the **QTDB** and **LUDB** expert "
        "cardiologist annotations, in both fidelity modes. Boundary error is signed "
        "**detected - reference** in ms (mean +/- SD); the CSE column is the CSE/IEC "
        "60601-2-51 2*SD tolerance limit, and a fiducial's SD is flagged `OVER` when "
        "`2*SD` exceeds it. R-peak matching window +/-150 ms.\n"
    )
    lines.append(
        f"- Records scored: {meta['scored']} of {meta['total']} "
        f"({meta['failed']} raised and were recorded as failures).\n"
        "- **No MATLAB, no goldens** — the reference is PhysioNet's experts. The "
        "comparison path is 0-based on both sides, with no `+/-1` (D4).\n"
        "- Pipeline: `ECG_High_Low_Filter(sig,1,40)` → `Notch_Filter(sig,50,1)` → "
        "`Isoline_Correction` → `Annotate_ECG_Multi`, exactly as `Annotate_ExampleECG.m`.\n"
        "- The `matlab`-vs-`fixed` comparison is the point (§6.5). See "
        "`porting/PARITY.md` (Stage 10 clinical findings) for which bug-register entries "
        "these numbers support and which they argue against.\n"
    )

    comparisons = [
        ("ludb", "perlead", "LUDB — per lead (all 12 leads, per-lead expert delineation)"),
        ("qtdb", "perlead", "QTDB — annotated lead vs its per-lead `FPT_Cell`"),
        ("qtdb", "consensus", "QTDB — annotated lead vs multichannel consensus `FPT_MultiChannel`"),
    ]
    for db, comparison, title in comparisons:
        m = agg.get((db, comparison, "matlab"))
        x = agg.get((db, comparison, "fixed"))
        if m is None or x is None:
            continue
        complete = db in COMPLETE_ANNOTATION
        lines.append(f"\n## {title}\n")
        lines.append(f"- R-peak, `matlab`: {_fmt_detection(m, complete=complete)}")
        lines.append(f"- R-peak, `fixed` : {_fmt_detection(x, complete=complete)}\n")
        lines.append("| fiducial | CSE 2*SD (ms) | `matlab` error (ms) | `fixed` error (ms) |")
        lines.append("|---|---|---|---|")
        lines.extend(_error_rows(m, x))

    lines.append(
        "\n## Notes\n"
        "- **PPV is reported only for LUDB.** QTDB's `.q1c` delineates a *subset* of "
        "beats (frequently two non-contiguous runs), so a detected beat with no nearby "
        "annotation is an unannotated true beat, not a false positive. Detection is "
        "scored only within +-1.5x(median RR) of an annotated beat; QTDB's sensitivity "
        "is meaningful, its PPV is not.\n"
        "- The pipeline hardcodes a **50 Hz notch** (as `Annotate_ExampleECG.m` does), "
        "applied uniformly even to the 60 Hz-mains US databases; delineation is robust "
        "to residual mains so boundary metrics are not materially affected.\n"
        "- QTDB `.q1c` does not mark **T onset**, so `t_on` is `n/a` for QTDB; LUDB marks it.\n"
        "- `mean +/- SD` pools every matched beat across all scored records/leads.\n"
    )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------- driver


def _discover() -> list[tuple[str, str]]:
    jobs: list[tuple[str, str]] = []
    for db in ("ludb", "qtdb"):
        d = ANN / db
        if d.exists():
            jobs.extend((db, str(p)) for p in sorted(d.glob("*.npz")))
    return jobs


def run(jobs: list[tuple[str, str]], workers: int) -> list[dict[str, Any]]:
    if workers == 1:
        return [_process_record(db, path) for db, path in jobs]
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_process_record, db, path) for db, path in jobs]
        for i, fut in enumerate(futures, 1):
            r = fut.result()
            results.append(r)
            tag = "ERR " + r["error"] if r["error"] else "ok"
            print(f"  [{i}/{len(jobs)}] {r['db']}/{r['id']}: {tag}", file=sys.stderr)
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="worker processes")
    ap.add_argument("--limit", type=int, default=0, help="cap records (debug)")
    ap.add_argument("--no-write", action="store_true", help="print only, do not write CLINICAL.md")
    args = ap.parse_args()

    jobs = _discover()
    if not jobs:
        print(
            "No annotations found under data/ann. Run "
            "`uv run python tools/fetch_annotations.py --freeze` first.",
            file=sys.stderr,
        )
        return 1
    if args.limit:
        jobs = jobs[: args.limit]

    print(f"scoring {len(jobs)} records with {args.jobs} workers ...", file=sys.stderr)
    results = run(jobs, args.jobs)

    failed = sum(1 for r in results if r["error"])
    meta = {"total": len(results), "failed": failed, "scored": len(results) - failed}
    agg = _aggregate(results)
    report = build_report(agg, meta)

    print(report)
    if not args.no_write:
        REPORT.write_text(report)
        print(f"wrote {REPORT.relative_to(REPO)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
