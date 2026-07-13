"""Fetch the pinned test corpus from PhysioNet, and pin it.

Two modes, and the split matters:

``--freeze``
    Resolve ``tools/corpus.toml`` (the human-reviewed *spec*) against PhysioNet's
    own RECORDS manifests, download everything, hash it, and write
    ``tools/corpus.lock.toml`` (the *evidence*). This is the only mode allowed to
    invent hashes.

default
    Read the lock, download whatever is missing, and re-verify **every** SHA-256.
    A mismatch is fatal. PhysioNet does occasionally revise a database, and a
    silently-shifted record would silently invalidate every golden generated
    from it -- which is exactly the kind of failure that surfaces as an
    inexplicable Stage-7 mismatch weeks later.

``wfdb`` is a dev dependency only. ``ecgdeli`` itself never imports it: the
library reads NumPy arrays, and corpus plumbing has no business inside it.

Output: ``data/mat/<db>__<id>.mat`` holding ``signal`` and ``fs``, plus
``data/manifest.json``. MATLAB therefore never has to decode WFDB -- Python owns
that, and gen_goldens.m just loads .mat files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import tomli_w
import wfdb
from scipy.io import savemat

REPO = Path(__file__).resolve().parents[1]
SPEC = REPO / "tools" / "corpus.toml"
LOCK = REPO / "tools" / "corpus.lock.toml"
DATA = REPO / "data"
RAW = DATA / "raw"
MATS = DATA / "mat"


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


def _records_for(db: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve `must` + a deterministic stride over the database's RECORDS file."""
    must = cfg.get("must", [])
    chosen = [{"id": m["id"], "why": m["why"]} for m in must]
    have = {c["id"] for c in chosen}

    want = int(cfg.get("sample", 0))
    if want <= 0:
        return chosen

    # A transient DNS blip here once collapsed PTB-XL from 62 records to 2 -- and
    # reported ZERO skips, so the corpus looked complete. PTB-XL is the 500 Hz
    # source, i.e. the entire decimate(r=1) landmine. Silently under-covering a
    # database is far worse than failing: the coverage gate would then be resting
    # on records that were never fetched. So retry, then give up loudly.
    listed: list[str] | None = None
    for attempt in range(3):
        try:
            listed = list(wfdb.get_record_list(cfg["pn_dir"].split("/")[0]))
            break
        except Exception as exc:
            print(f"  RECORDS listing for {db} failed (attempt {attempt + 1}/3): {exc}")
            time.sleep(5 * (attempt + 1))

    if listed is None:
        raise RuntimeError(
            f"could not list {db} RECORDS after 3 attempts. Refusing to freeze a "
            f"corpus that silently omits {want} records from {db} -- the branch "
            f"coverage those records exist to provide would be missing, and nothing "
            f"downstream would say so."
        )

    # RECORDS may mix rates (PTB-XL lists records100/ at 100 Hz alongside
    # records500/), and `fs` in the spec is a promise the goldens rely on.
    prefix = cfg.get("record_prefix", "")
    pool = [
        r.strip()
        for r in listed
        if r.strip() and r.strip().startswith(prefix) and r.strip() not in have
    ]
    if not pool:
        raise RuntimeError(
            f"{db}: RECORDS listed {len(listed)} entries but none matched "
            f"record_prefix={prefix!r}. The spec and the database disagree."
        )

    # Deterministic stride, not random: the corpus must be reproducible, and
    # ECGdeli has no RNG anywhere on a live path -- neither should its harness.
    stride = max(1, len(pool) // want)
    for rid in pool[::stride][:want]:
        chosen.append({"id": rid, "why": f"{db} coverage sample"})
    return chosen


def _download(db: str, cfg: dict[str, Any], rid: str) -> list[Path]:
    """Pull one record over the WFDB HTTP interface and cache it as .npy.

    Caching the decoded physical signal, rather than the raw .hea/.dat pair,
    means the hash we pin covers exactly the numbers that reach MATLAB -- which
    is the thing a silent upstream revision would change.
    """
    pn_dir = cfg["pn_dir"]
    name = rid
    if "/" in rid:  # PTB ids look like 'patient104/s0306lre'
        sub, name = rid.rsplit("/", 1)
        pn_dir = f"{pn_dir}/{sub}"

    npy = RAW / db / f"{name}.npy"
    if npy.exists():
        return [npy]

    rec = wfdb.rdrecord(name, pn_dir=pn_dir)
    sig = np.asarray(rec.p_signal, dtype=np.float64)

    npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy, sig)
    return [npy]


def _to_mat(db: str, rid: str, cfg: dict[str, Any], full: bool) -> Path:
    name = rid.rsplit("/", 1)[-1]
    sig = np.load(RAW / db / f"{name}.npy")

    if not full and "window" in cfg:
        a, b = cfg["window"]
        sig = sig[a : min(b, len(sig))]

    # A NaN in p_signal means an unreadable sample. ECGdeli has no NaN handling
    # on its input path, so carrying one in would test our NaN behaviour rather
    # than MATLAB's algorithm. Drop such records loudly instead.
    if not np.isfinite(sig).all():
        raise ValueError(f"{db}/{rid}: non-finite samples in the window")

    out = MATS / f"{db}__{name}{'__full' if full else ''}.mat"
    out.parent.mkdir(parents=True, exist_ok=True)
    savemat(out, {"signal": sig, "fs": float(cfg["fs"])}, do_compression=True)
    return out


def freeze() -> int:
    spec = _load(SPEC)
    lock: dict[str, Any] = {"meta": {"schema": 1, "frozen": True}, "record": []}

    full_wanted = {(r["db"], r["id"]) for r in spec.get("full_length", {}).get("record", [])}

    for db, cfg in spec.get("db", {}).items():
        records = _records_for(db, cfg)
        print(f"{db}: {len(records)} records")
        for r in records:
            rid = r["id"]
            try:
                files = _download(db, cfg, rid)
            except Exception as exc:
                print(f"  SKIP {db}/{rid}: {exc}")
                continue

            for full in {False, True} if (db, rid) in full_wanted else {False}:
                try:
                    mat = _to_mat(db, rid, cfg, full)
                except ValueError as exc:
                    print(f"  SKIP {db}/{rid}: {exc}")
                    continue
                lock["record"].append(
                    {
                        "db": db,
                        "id": rid,
                        "why": r["why"],
                        "fs": cfg["fs"],
                        "full_length": full,
                        "mat": str(mat.relative_to(REPO)),
                        "sha256": _sha256(mat),
                        "raw_sha256": [_sha256(f) for f in files],
                    }
                )
            print(f"  {db}/{rid}")

    LOCK.write_bytes(tomli_w.dumps(lock).encode())
    print(f"\nfroze {len(lock['record'])} records -> {LOCK.relative_to(REPO)}")
    _write_manifest(lock)
    return 0


def verify() -> int:
    if not LOCK.exists():
        print(
            "tools/corpus.lock.toml is missing. Run `make corpus-freeze` once to "
            "resolve tools/corpus.toml against PhysioNet and pin the hashes.",
            file=sys.stderr,
        )
        return 1

    lock = _load(LOCK)
    spec = _load(SPEC)
    bad: list[str] = []
    missing = 0

    for rec in lock["record"]:
        mat = REPO / rec["mat"]
        if not mat.exists():
            cfg = spec["db"][rec["db"]]
            print(f"  refetch {rec['db']}/{rec['id']}")
            _download(rec["db"], cfg, rec["id"])
            _to_mat(rec["db"], rec["id"], cfg, rec["full_length"])
            missing += 1

        actual = _sha256(mat)
        if actual != rec["sha256"]:
            bad.append(f"{rec['db']}/{rec['id']}: {actual} != {rec['sha256']}")

    if bad:
        print("CORPUS HASH MISMATCH -- the upstream data has changed:", file=sys.stderr)
        for b in bad:
            print(f"  {b}", file=sys.stderr)
        print(
            "\nEvery golden generated from these records is now suspect. "
            "Investigate before re-freezing.",
            file=sys.stderr,
        )
        return 1

    print(f"corpus OK: {len(lock['record'])} records verified ({missing} refetched)")
    _write_manifest(lock)
    return 0


def _write_manifest(lock: dict[str, Any]) -> None:
    """The list gen_goldens.m iterates. MATLAB never touches WFDB."""
    manifest = [
        {
            "id": f"{r['db']}__{r['id'].replace('/', '_')}"
            + ("__full" if r["full_length"] else ""),
            "db": r["db"],
            "fs": r["fs"],
            "mat": r["mat"],
            "why": r["why"],
        }
        for r in lock["record"]
    ]
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"manifest: data/manifest.json ({len(manifest)} records)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--freeze",
        action="store_true",
        help="resolve the spec, download, and write corpus.lock.toml "
        "(the only mode that mints hashes)",
    )
    args = ap.parse_args()

    DATA.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True)
    MATS.mkdir(exist_ok=True)

    return freeze() if args.freeze else verify()


if __name__ == "__main__":
    raise SystemExit(main())
