"""Delineation metrics against expert annotations (PORTING-PLAN.md §6.5).

Two families, both computed the standard way:

* **R-peak detection** -- sensitivity and PPV, matching detected R peaks to the
  reference QRS annotations within a temporal window.
* **Boundary error** -- for each matched beat, the signed error (ms) between the
  detected and reference fiducial, summarised as ``mean +- SD`` per fiducial and
  compared against the CSE/IEC tolerance limits.

Pure NumPy; no ``wfdb``, no ``ecgdeli`` import. Fiducial arrays are the 0-based
sample views (``FPT.samples`` on the port side, the parsed annotation tables on the
reference side), so nothing here shifts an index -- the comparison path is
``+-1``-free by construction (D4).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

#: Default R-peak matching window. A detected R within +-150 ms of a reference QRS is
#: a true positive. 150 ms is the conventional tolerance for QRS *detection* scoring
#: (well below a physiological RR), distinct from the much tighter *boundary* limits.
DEFAULT_MATCH_MS: float = 150.0

#: CSE / IEC 60601-2-51 two-sigma tolerance limits (ms) for delineation boundary
#: error. The five fiducials the standard specifies; peaks and T onset have no
#: standard limit and are reported without a pass/fail verdict.
#: Source: CSE Working Party; IEC 60601-2-51:2003. Values as used across the
#: delineation literature (e.g. Martinez et al. 2004, wavedet validation).
CSE_2SD_MS: dict[str, float] = {
    "p_on": 10.2,
    "p_off": 12.7,
    "qrs_on": 6.5,
    "qrs_off": 11.6,
    "t_off": 30.6,
}

#: The fiducials scored for boundary error, in report order. Peaks and T onset are
#: scored too (informational), but only the CSE five carry a verdict.
SCORED_FIDUCIALS: tuple[str, ...] = (
    "p_on",
    "p_peak",
    "p_off",
    "qrs_on",
    "qrs_off",
    "t_on",
    "t_peak",
    "t_off",
)


@dataclass
class DetectionCounts:
    """R-peak detection tallies, accumulable across records/leads."""

    tp: int = 0
    fn: int = 0
    fp: int = 0

    @property
    def sensitivity(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else float("nan")

    @property
    def ppv(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else float("nan")

    def __iadd__(self, other: DetectionCounts) -> DetectionCounts:
        self.tp += other.tp
        self.fn += other.fn
        self.fp += other.fp
        return self


@dataclass
class ErrorAccumulator:
    """Signed boundary errors (ms) per fiducial, accumulated as raw samples of error."""

    errors: dict[str, list[float]] = field(
        default_factory=lambda: {f: [] for f in SCORED_FIDUCIALS}
    )

    def add(self, fiducial: str, errs_ms: npt.ArrayLike) -> None:
        arr = np.asarray(errs_ms, dtype=np.float64)
        self.errors[fiducial].extend(arr[np.isfinite(arr)].tolist())

    def extend(self, other: ErrorAccumulator) -> None:
        for f in SCORED_FIDUCIALS:
            self.errors[f].extend(other.errors[f])

    def summary(self, fiducial: str) -> dict[str, float]:
        vals = np.asarray(self.errors[fiducial], dtype=np.float64)
        if vals.size == 0:
            return {"n": 0, "mean": float("nan"), "sd": float("nan"), "two_sd": float("nan")}
        # Sample SD (ddof=1) is the CSE convention; guard the single-sample case.
        sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        return {
            "n": int(vals.size),
            "mean": float(np.mean(vals)),
            "sd": sd,
            "two_sd": 2.0 * sd,
        }


def match_beats(
    reference: npt.ArrayLike,
    detected: npt.ArrayLike,
    fs: float,
    window_ms: float = DEFAULT_MATCH_MS,
) -> tuple[npt.NDArray[np.int64], DetectionCounts]:
    """Greedy nearest one-to-one matching of detected R peaks to reference QRS peaks.

    Both inputs are 0-based sample positions (``NaN`` entries ignored). Returns an
    ``(n_matched, 2)`` array of ``[ref_index, det_index]`` pairs and the
    detection tally. Candidate pairs within ``window_ms`` are assigned in ascending
    distance order, each reference and detection used at most once -- the standard
    stable one-to-one scheme, robust to the odd double-detection.

    Detection is scored **only within the annotated region**, via two filters that
    together drop detections there is no reference to judge:

    * a **span** bound ``[min(ref) - window, max(ref) + window]`` -- drops the partial
      first/last beat that ECGdeli detects at a record's edge but that the expert did
      not mark (LUDB's 10 s windows), which would otherwise inflate the false-positive
      count with beats no annotator ever saw;
    * a **radius** bound of ``max(window, 1.5 x median reference RR)`` from the nearest
      reference beat -- drops detections stranded in an unannotated *interior* gap
      (QTDB's ``.q1c`` sometimes marks two runs a minute apart), while keeping a genuine
      extra beat adjacent to an annotated one as a false positive.

    Neither drops a detection that sits on a real annotated beat, so sensitivity is
    untouched; both only bound where a *false positive* can be counted.
    """
    ref = np.asarray(reference, dtype=np.float64)
    det = np.asarray(detected, dtype=np.float64)
    ref_idx = np.nonzero(np.isfinite(ref))[0]
    det_idx = np.nonzero(np.isfinite(det))[0]

    window = window_ms / 1000.0 * fs

    if ref_idx.size and det_idx.size:
        ref_pos = np.sort(ref[ref_idx])
        median_rr = float(np.median(np.diff(ref_pos))) if ref_pos.size > 1 else np.inf
        eval_radius = max(window, 1.5 * median_rr)
        det_pos = det[det_idx]
        in_span = (det_pos >= ref_pos[0] - window) & (det_pos <= ref_pos[-1] + window)
        near = np.min(np.abs(det_pos[:, None] - ref_pos[None, :]), axis=1) <= eval_radius
        det_idx = det_idx[in_span & near]
    pairs: list[tuple[float, int, int]] = []
    for ri in ref_idx:
        d = np.abs(det[det_idx] - ref[ri])
        for k, dist in zip(det_idx, d, strict=True):
            if dist <= window:
                pairs.append((float(dist), int(ri), int(k)))
    pairs.sort(key=lambda t: t[0])

    used_ref: set[int] = set()
    used_det: set[int] = set()
    matched: list[tuple[int, int]] = []
    for _dist, mri, mdi in pairs:
        if mri in used_ref or mdi in used_det:
            continue
        used_ref.add(mri)
        used_det.add(mdi)
        matched.append((mri, mdi))

    counts = DetectionCounts(
        tp=len(matched),
        fn=len(ref_idx) - len(matched),
        fp=len(det_idx) - len(matched),
    )
    matched.sort(key=lambda p: p[0])
    return np.asarray(matched, dtype=np.int64).reshape(-1, 2), counts


def boundary_errors(
    matched: npt.NDArray[np.int64],
    ref_table: npt.ArrayLike,
    det_samples: Mapping[str, npt.ArrayLike],
    ref_columns: Mapping[str, int],
    fs: float,
) -> ErrorAccumulator:
    """Signed detected-minus-reference boundary error (ms) for each matched beat.

    ``ref_table`` is the ``(n_beats, 9)`` annotation table; ``ref_columns`` maps a
    scored fiducial name to its column there. ``det_samples`` maps the same names to
    the port's per-beat 0-based sample vectors (``NaN`` where absent). Only beats
    where *both* sides carry the fiducial contribute.
    """
    ref_tbl = np.asarray(ref_table, dtype=np.float64)
    acc = ErrorAccumulator()
    if matched.size == 0:
        return acc
    ri, di = matched[:, 0], matched[:, 1]

    for fiducial in SCORED_FIDUCIALS:
        if fiducial not in ref_columns:
            continue
        ref_vals = ref_tbl[ri, ref_columns[fiducial]]
        det_vals = np.asarray(det_samples[fiducial], dtype=np.float64)[di]
        errs_ms = (det_vals - ref_vals) / fs * 1000.0
        acc.add(fiducial, errs_ms)
    return acc
