"""Fetch the QTDB + LUDB **expert delineation annotations** and pin them.

The clinical-validation gate (Stage 10, part 3; PORTING-PLAN.md §6.5) compares
ECGdeli's delineation against cardiologist annotations. Those annotations are *not*
fetched by ``fetch_corpus.py`` -- it caches only ``p_signal``. This script adds the
missing layer: for every QTDB and LUDB record it downloads the signal (reusing the
``data/raw`` cache) and the expert annotations, parses them into 0-based per-beat
fiducial tables (``tools/clinical/annotations.py``), and caches one ``.npz`` per
record under ``data/ann/<db>/<name>.npz``.

Two modes, mirroring ``fetch_corpus.py``:

``--freeze``
    Resolve the full record lists from PhysioNet, fetch, parse, and write
    ``tools/annotations.lock.toml`` with a SHA-256 per cached ``.npz`` (§6.3). The
    only mode allowed to mint hashes.

default
    Read the lock, refetch anything missing, and re-verify every SHA-256.

Databases:
* **QTDB** -- one manually-reviewed lead per record (``.q1c``); ~30 beats. Not every
  record carries a ``.q1c``; those without are skipped, loudly and counted.
* **LUDB** -- all 12 leads annotated independently (per-lead extensions ``i``..``v6``).

``wfdb`` is a dev dependency only and is imported *here*, never in ``ecgdeli`` or in
the pure parser. The runner and the pytest gate read the cached ``.npz`` and never
touch the network.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import tomli_w
import wfdb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clinical.annotations import FIDUCIALS, parse_annotation

REPO = Path(__file__).resolve().parents[1]
LOCK = REPO / "tools" / "annotations.lock.toml"
DATA = REPO / "data"
RAW = DATA / "raw"
ANN = DATA / "ann"

# LUDB lead order == the 12 standard leads, which are also the per-lead annotation
# file extensions.
_LUDB_LEADS = ("i", "ii", "iii", "avr", "avl", "avf", "v1", "v2", "v3", "v4", "v5", "v6")

DBS: dict[str, dict[str, Any]] = {
    "qtdb": {
        "pn_dir": "qtdb",
        "list": "qtdb",
        "kind": "single",  # one annotated lead, extension q1c
        "ext": "q1c",
    },
    "ludb": {
        "pn_dir": "ludb/1.0.1/data",
        "list": "ludb/1.0.1",
        "kind": "perlead",  # 12 per-lead extensions
        "record_prefix": "data/",
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        data: dict[str, Any] = tomllib.load(fh)
    return data


def _record_list(db: str, cfg: dict[str, Any]) -> list[str]:
    """The full record list for a database, stripped of any path prefix."""
    listed: list[str] | None = None
    for attempt in range(3):
        try:
            listed = list(wfdb.get_record_list(cfg["list"]))
            break
        except Exception as exc:
            print(f"  RECORDS listing for {db} failed (attempt {attempt + 1}/3): {exc}")
            time.sleep(5 * (attempt + 1))
    if listed is None:
        raise RuntimeError(f"could not list {db} RECORDS after 3 attempts")

    prefix = cfg.get("record_prefix", "")
    return [r.strip().removeprefix(prefix) for r in listed if r.strip().startswith(prefix)]


def _signal(db: str, cfg: dict[str, Any], name: str) -> tuple[np.ndarray, list[str], float]:
    """Full decoded signal + lead names + fs, caching ``p_signal`` under data/raw."""
    npy = RAW / db / f"{name}.npy"
    rec = wfdb.rdrecord(name, pn_dir=cfg["pn_dir"])
    sig = np.asarray(rec.p_signal, dtype=np.float64)
    if not npy.exists():
        npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy, sig)
    return sig, list(rec.sig_name), float(rec.fs)


def _build(db: str, cfg: dict[str, Any], name: str) -> Path | None:
    """Fetch + parse one record's annotations; cache to data/ann/<db>/<name>.npz.

    Returns the cache path, or ``None`` if the record has no expert annotation (a
    QTDB record without a ``.q1c``).
    """
    _sig, sig_names, fs = _signal(db, cfg, name)

    leads: list[str] = []
    chans: list[int] = []
    tables: dict[str, np.ndarray] = {}

    if cfg["kind"] == "single":
        try:
            ann = wfdb.rdann(name, cfg["ext"], pn_dir=cfg["pn_dir"])
        except Exception as exc:
            print(f"  SKIP {db}/{name}: no {cfg['ext']} annotation ({type(exc).__name__})")
            return None
        chan = np.asarray(ann.chan)
        want = int(chan.min()) if len(chan) else 0
        table = parse_annotation(ann.symbol, ann.sample, ann.chan, keep_chan=want)
        if table.shape[0] == 0:
            print(f"  SKIP {db}/{name}: {cfg['ext']} parsed to zero beats")
            return None
        lead_name = sig_names[want] if want < len(sig_names) else f"lead{want}"
        leads.append(lead_name)
        chans.append(want)
        tables[f"ann__{lead_name}"] = table
    else:  # perlead
        for chan_idx, lead in enumerate(_LUDB_LEADS):
            try:
                ann = wfdb.rdann(name, lead, pn_dir=cfg["pn_dir"])
            except Exception as exc:
                print(f"  SKIP {db}/{name} lead {lead}: {type(exc).__name__}")
                continue
            table = parse_annotation(ann.symbol, ann.sample)
            if table.shape[0] == 0:
                continue
            leads.append(lead)
            chans.append(chan_idx)
            tables[f"ann__{lead}"] = table
        if not leads:
            print(f"  SKIP {db}/{name}: no per-lead annotations parsed")
            return None

    out = ANN / db / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "fs": np.asarray(fs, dtype=np.float64),
        "leads": np.asarray(leads),
        "chans": np.asarray(chans, dtype=np.int64),
        "fiducials": np.asarray(FIDUCIALS),
        **tables,
    }
    np.savez_compressed(out, **arrays)  # type: ignore[arg-type]  # numpy stub kwds quirk
    return out


def freeze() -> int:
    lock: dict[str, Any] = {"meta": {"schema": 1, "frozen": True}, "record": []}
    for db, cfg in DBS.items():
        records = _record_list(db, cfg)
        print(f"{db}: {len(records)} records")
        kept = 0
        for name in records:
            try:
                out = _build(db, cfg, name)
            except Exception as exc:
                print(f"  ERROR {db}/{name}: {exc}")
                continue
            if out is None:
                continue
            kept += 1
            lock["record"].append(
                {
                    "db": db,
                    "id": name,
                    "npz": str(out.relative_to(REPO)),
                    "sha256": _sha256(out),
                }
            )
        print(f"  {db}: {kept} records with expert annotations")

    LOCK.write_bytes(tomli_w.dumps(lock).encode())
    print(f"\nfroze {len(lock['record'])} annotation records -> {LOCK.relative_to(REPO)}")
    return 0


def verify() -> int:
    if not LOCK.exists():
        print(
            "tools/annotations.lock.toml is missing. Run "
            "`uv run python tools/fetch_annotations.py --freeze` once to resolve the "
            "record lists against PhysioNet and pin the hashes.",
            file=sys.stderr,
        )
        return 1

    lock = _load(LOCK)
    bad: list[str] = []
    missing = 0
    for rec in lock["record"]:
        npz = REPO / rec["npz"]
        if not npz.exists():
            print(f"  refetch {rec['db']}/{rec['id']}")
            _build(rec["db"], DBS[rec["db"]], rec["id"])
            missing += 1
        actual = _sha256(npz)
        if actual != rec["sha256"]:
            bad.append(f"{rec['db']}/{rec['id']}: {actual} != {rec['sha256']}")

    if bad:
        print("ANNOTATION HASH MISMATCH -- upstream data changed:", file=sys.stderr)
        for b in bad:
            print(f"  {b}", file=sys.stderr)
        return 1

    print(f"annotations OK: {len(lock['record'])} records verified ({missing} refetched)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--freeze",
        action="store_true",
        help="resolve record lists, fetch, and write annotations.lock.toml",
    )
    args = ap.parse_args()

    DATA.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True)
    ANN.mkdir(exist_ok=True)
    return freeze() if args.freeze else verify()


if __name__ == "__main__":
    raise SystemExit(main())
