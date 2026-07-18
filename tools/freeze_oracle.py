"""R0a: freeze the current Python pipeline output as the characterization oracle.

The refactor arc (``porting/REFACTOR-PLAN.md``) changes how the library is written, never what
it computes. The safety net is a *characterization* ("golden-master") oracle: freeze the current,
known-good output over a representative record set **now**, then require every later stage to
reproduce it bit-for-bit. This needs no MATLAB -- the corpora already live in ``data/``.

Two record sources, in **disjoint id namespaces** so they never collide:

* ``manifest`` -- the 218 curated corpus records (``data/manifest.json``). QTDB entries here are
  windowed (first 2500 samples); these cross-check against the existing ``full/deep`` MATLAB tree.
* ``clinical`` -- the full-record LUDB(200)+QTDB(105) set (``data/manifest.clinical.json``, ids
  ``clin__<db>__<stem>``). The full QTDB records (~225k samples) are a *different signal* from the
  windowed corpus ones, hence the separate namespace. These cross-check against ``broad_clinical``.

Both modes are frozen with an **explicit** ``mode`` key -- never relying on the ``matlab`` default.

Two output roots mirror the deep/broad tiering (the committed golden footprint is already near the
16 MiB ``check-size`` cap):

* ``tests/goldens/oracle/<id>/<mode>.npz`` -- **committed** curated subset (one per (db, fs)),
  the net that survives a fresh clone.
* ``tests/goldens/full/oracle/<id>/<mode>.npz`` -- **gitignored** (under the existing ``full/**``
  rule) complete freeze, regenerated locally with ``make oracle-full``.

Usage::

    uv run python tools/freeze_oracle.py                 # committed Tier-1 subset, both modes
    uv run python tools/freeze_oracle.py --tier full --records all --jobs $(nproc)
    uv run python tools/freeze_oracle.py --subset ptbxl__... --dry-run
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import scipy
from scipy.io import loadmat

import ecgdeli
from ecgdeli import Annotation, Fidelity

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "data" / "manifest.json"
CLINICAL_MANIFEST = REPO / "data" / "manifest.clinical.json"
ORACLE_DIR = REPO / "tests" / "goldens" / "oracle"
ORACLE_FULL_DIR = REPO / "tests" / "goldens" / "full" / "oracle"

MODES: tuple[Fidelity, ...] = ("matlab", "fixed")
SCHEMA_VERSION = "1"

#: Committed Tier-1 records embed their (windowed) input signal so the net is self-contained --
#: CI has no ``data/`` (only ``uv sync`` + pytest), and the full ptbdb record alone is ~11 MB.
#: A 5000-sample window keeps every committed record small while still exercising many beats and the
#: full P/QRS/T/sync path. The gitignored full net loads full signals from ``data/`` instead.
TIER1_WINDOW = 5000

#: Interval feature fields on :class:`ecgdeli.fpt.Intervals`, frozen verbatim.
_IV_FIELDS = ("p_duration", "qrs_duration", "t_duration", "pq", "pr", "qt", "rr")


@dataclass(frozen=True)
class Record:
    """One freezable record: an id, its source signal on disk, and its rate."""

    id: str
    db: str
    fs: float
    source: Literal["manifest", "clinical"]
    mat: str  # repo-relative path to the .mat holding {signal, fs}

    def load(self) -> npt.NDArray[np.float64]:
        return np.asarray(loadmat(REPO / self.mat)["signal"], dtype=np.float64)


def _read_manifest(path: Path, source: Literal["manifest", "clinical"]) -> list[Record]:
    if not path.exists():
        return []
    rows = json.loads(path.read_text())
    return [
        Record(id=r["id"], db=r["db"], fs=float(r["fs"]), source=source, mat=r["mat"]) for r in rows
    ]


def enumerate_records(which: Literal["manifest", "clinical", "all"]) -> list[Record]:
    """All freezable records for a selection. Namespaces are disjoint, so no dedup is needed."""
    manifest = _read_manifest(MANIFEST, "manifest")
    clinical = _read_manifest(CLINICAL_MANIFEST, "clinical")
    if which == "manifest":
        return manifest
    if which == "clinical":
        return clinical
    return manifest + clinical


def tier1_ids() -> list[str]:
    """The committed subset: one manifest record per distinct (db, fs) -- every db, every rate.

    Deterministic from the manifest (first id per group, manifest order), so it never drifts and
    needs no hand-maintained allowlist. ~a dozen records; comfortably under the size cap.
    """
    seen: dict[tuple[str, float], str] = {}
    for r in _read_manifest(MANIFEST, "manifest"):
        seen.setdefault((r.db, r.fs), r.id)
    return sorted(seen.values())


# --------------------------------------------------------------------------- pipeline + packing


def _nan_signature(ann: Annotation) -> str:
    """A hash of the sentinel (missing/not-detected) pattern across every FPT.

    A changed sentinel *policy* is exactly the silent break the regression net must catch, and it
    would not always move a numeric value. This collapses the whole pattern to one cheap scalar the
    test can compare before the heavier per-cell asserts.
    """
    h = hashlib.blake2b(digest_size=16)
    for fpt in (ann.consensus, *ann.leads):
        t = fpt.to_matlab()
        h.update(np.ascontiguousarray(np.isnan(t)).tobytes())
        h.update(np.ascontiguousarray((t == 0) & ~np.isnan(t)).tobytes())
    return h.hexdigest()


def run_pipeline(signal: npt.NDArray[np.float64], fs: float, mode: Fidelity) -> dict[str, Any]:
    """Run filter -> annotate -> intervals -> p_morphology in one mode; pack outputs to a flat dict.

    Mirrors ``tools/clinical_validation.py::run_pipeline`` and the example
    (``examples/annotate_example_ecg.py``): filters and annotation on the frequency-filtered +
    isoline-corrected signal, P morphology on the **raw** signal.
    """
    with ecgdeli.fidelity(mode), contextlib.redirect_stdout(io.StringIO()):
        filtered = ecgdeli.filter_ecg(signal, fs)
        ann = ecgdeli.annotate(filtered, fs)
        iv = ann.intervals()
        pm = ecgdeli.p_morphology(signal, fs, ann)

    out: dict[str, Any] = {
        "n_beats": np.int64(ann.n_beats),
        "n_leads": np.int64(ann.n_leads),
        "nan_signature": np.str_(_nan_signature(ann)),
        # Public 0-based contract, re-encoded to the exact-comparable raw 1-based table.
        # to_matlab() genuinely re-encodes the table the core emitted (sentinels intact), so these
        # keys double as the 1-based internal FPT freeze at the annotate boundary -- one layer.
        "consensus_fpt": ann.consensus.to_matlab(),
        "pmorph_labels": pm.labels,
        "pmorph_peaks_present": np.array([p is not None for p in pm.peaks], dtype=bool),
    }
    for i, lead in enumerate(ann.leads, start=1):
        out[f"lead{i:02d}_fpt"] = lead.to_matlab()
    for f in _IV_FIELDS:
        out[f"iv_{f}"] = np.asarray(getattr(iv, f), dtype=np.float64)
    for i, peaks in enumerate(pm.peaks, start=1):
        if peaks is not None:
            out[f"pmorph_peaks_lead{i:02d}"] = np.asarray(peaks, dtype=np.float64)
    out["raised"] = np.bool_(False)
    return out


def characterize(signal: npt.NDArray[np.float64], fs: float, mode: Fidelity) -> dict[str, Any]:
    """Run the pipeline, capturing a **crash as part of the characterization**.

    Some records legitimately throw in ``matlab`` mode -- ECGdeli reproduces MATLAB's own boundary
    bugs bug-for-bug ("crashes are goldens"), e.g. ``p_morphology_core`` indexing off the last
    sample. A refactor that changed *whether* such a record crashes is exactly the kind of drift the
    net must catch, so the crash (exception type + message) is frozen, not dropped. Never raises:
    returns either the output dict or a ``{"raised": True, ...}`` marker.
    """
    try:
        return run_pipeline(signal, fs, mode)
    except Exception as exc:  # any crash is a frozen behavior, not a freezer failure
        return {
            "raised": np.bool_(True),
            "exc_type": np.str_(type(exc).__name__),
            "exc_message": np.str_(str(exc)),
        }


def _provenance(
    rec: Record, mode: Fidelity, signal_shape: tuple[int, ...], windowed: bool
) -> dict[str, Any]:
    return {
        "schema_version": np.str_(SCHEMA_VERSION),
        "record_id": np.str_(rec.id),
        "db": np.str_(rec.db),
        "source": np.str_(rec.source),
        "mode": np.str_(mode),
        "fs": np.float64(rec.fs),
        "mat_path": np.str_(rec.mat),
        "windowed": np.bool_(windowed),
        "signal_shape": np.asarray(signal_shape, dtype=np.int64),
        "git_sha": np.str_(_GIT_SHA),
        "git_dirty": np.bool_(_GIT_DIRTY),
        "numpy_version": np.str_(np.__version__),
        "scipy_version": np.str_(scipy.__version__),
        "ecgdeli_version": np.str_(ecgdeli.__version__),
        "created_utc": np.str_(datetime.now(UTC).isoformat()),
    }


def _git(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


_GIT_SHA = _git("rev-parse", "HEAD")
_GIT_DIRTY = bool(_git("status", "--porcelain"))


def freeze_one(
    rec: Record,
    modes: tuple[Fidelity, ...],
    root: Path,
    force: bool,
    window: int,
    store_input: bool,
) -> str:
    """Freeze one record (both modes -> one npz per mode). Returns a short status string.

    ``window`` (>0) truncates the input to its first N samples; ``store_input`` embeds that signal
    in the npz so the golden is self-contained (used for the committed Tier-1 net).
    """
    out_dir = root / rec.id
    signal = rec.load()
    if window:
        signal = signal[:window]
    statuses = []
    for mode in modes:
        dst = out_dir / f"{mode}.npz"
        if dst.exists() and not force:
            with np.load(dst, allow_pickle=False) as d:
                if str(d["git_sha"]) == _GIT_SHA and not _GIT_DIRTY:
                    statuses.append(f"{mode}:skip")
                    continue
        payload = _provenance(rec, mode, signal.shape, windowed=bool(window))
        if store_input:
            payload["signal"] = np.asarray(signal, dtype=np.float64)
        payload |= characterize(signal, rec.fs, mode)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, **payload)
        statuses.append(f"{mode}:{'crash' if bool(payload['raised']) else 'ok'}")
    return " ".join(statuses)


def _freeze_worker(
    args: tuple[Record, tuple[Fidelity, ...], Path, bool, int, bool],
) -> tuple[str, str]:
    rec, modes, root, force, window, store_input = args
    try:
        return rec.id, freeze_one(rec, modes, root, force, window, store_input)
    except Exception as exc:
        return rec.id, f"ERROR: {type(exc).__name__}: {exc}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", choices=("manifest", "clinical", "all"), default="manifest")
    ap.add_argument(
        "--modes", default="matlab,fixed", help="comma-separated subset of matlab,fixed"
    )
    ap.add_argument("--tier", choices=("committed", "full"), default="committed")
    ap.add_argument("--subset", default="", help="comma-separated record-id allowlist")
    ap.add_argument(
        "--jobs", type=int, default=1, help="processes (never threads: fidelity is global)"
    )
    ap.add_argument("--force", action="store_true", help="regenerate even if git_sha matches")
    ap.add_argument(
        "--window",
        type=int,
        default=-1,
        help="truncate input to first N samples (default: TIER1_WINDOW committed, full otherwise)",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    modes: tuple[Fidelity, ...] = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    committed = args.tier == "committed"
    root = ORACLE_DIR if committed else ORACLE_FULL_DIR
    # Committed records window + embed their signal (self-contained for CI); the full net loads full
    # signals from data/ and stores none. --window overrides the default either way.
    window = (TIER1_WINDOW if committed else 0) if args.window < 0 else args.window
    store_input = committed

    records = enumerate_records(args.records)
    if committed:
        # The committed subset is fixed (one per (db, fs)); --records is ignored for it.
        keep = set(tier1_ids())
        records = [r for r in enumerate_records("manifest") if r.id in keep]
    if args.subset:
        want = {s.strip() for s in args.subset.split(",")}
        records = [r for r in records if r.id in want]

    print(f"freeze_oracle: {len(records)} records x {len(modes)} modes -> {root.relative_to(REPO)}")
    if args.dry_run:
        for r in records:
            print(f"  {r.id}  ({r.db}, {r.fs:g} Hz, {r.source})")
        return 0

    work = [(r, modes, root, args.force, window, store_input) for r in records]
    n_err = 0
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results: Iterator[tuple[str, str]] = pool.map(_freeze_worker, work)
            for i, (rid, status) in enumerate(results, 1):
                n_err += "ERROR" in status
                print(f"[{i:4d}/{len(work)}] {rid:32s} {status}", file=sys.stderr)
    else:
        for i, w in enumerate(work, 1):
            rid, status = _freeze_worker(w)
            n_err += "ERROR" in status
            print(f"[{i:4d}/{len(work)}] {rid:32s} {status}", file=sys.stderr)

    print(f"done: {len(records)} records, {n_err} errors")
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
