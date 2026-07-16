"""R0b: materialize the full-record LUDB+QTDB clinical set for the last MATLAB bank.

The 218-record corpus MATLAB oracle (``tests/goldens/full/{deep,broad}``) is already
banked, but it covers only the 41 LUDB + 36 QTDB that are in ``data/manifest.json`` -- and
those are stored **windowed** (QTDB to the first 2500 samples). The clinical net that
``tools/clinical_validation.py`` actually scores runs on the **full** raw records
(``data/raw/{ludb,qtdb}/*.npy`` -- QTDB ``sel*`` are ~225k samples). To cross-check the
Python "matlab"-mode oracle against MATLAB ground truth over the full clinical set, we bank
those full records once, before the R2026a trial expires (2026-08-03).

This writes:

* ``data/mat/clinical/<db>__<stem>.mat`` -- ``{signal, fs}`` for every full clinical record.
* ``data/manifest.clinical.json`` -- the resolved manifest ``gen_goldens.m`` consumes, one
  entry per record with an id in a namespace **disjoint** from the corpus manifest
  (``clin__<db>__<stem>``) so the two never collide (a windowed ``qtdb__sel100`` and the full
  ``clin__qtdb__sel100`` are different signals).

Run once, then ``gen_goldens('pristine', 'data/manifest.clinical.json',
'build/mat/broad_clinical')`` + ``make mat2npz``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import savemat

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data" / "raw"
ANN = REPO / "data" / "ann"
MATS = REPO / "data" / "mat" / "clinical"
MANIFEST = REPO / "data" / "manifest.clinical.json"

#: The two databases with cardiologist delineations (the clinical gate, part 3).
DBS = ("ludb", "qtdb")


def _records_for(db: str) -> list[str]:
    """Record stems for one db, ordered like the annotation dir (numeric for LUDB)."""
    stems = [p.stem for p in sorted((RAW / db).glob("*.npy"))]
    if db == "ludb":  # 1, 2, ... 200 -- numeric, not lexical (10 before 2)
        stems.sort(key=int)
    return stems


def _fs(db: str, stem: str) -> float:
    with np.load(ANN / db / f"{stem}.npz", allow_pickle=False) as d:
        return float(d["fs"])


def main() -> int:
    MATS.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for db in DBS:
        stems = _records_for(db)
        print(f"{db}: {len(stems)} records")
        for stem in stems:
            sig = np.load(RAW / db / f"{stem}.npy")
            if not np.isfinite(sig).all():
                # ECGdeli has no NaN handling on its input path; carrying one in would
                # test our NaN behaviour rather than MATLAB's algorithm. Drop loudly.
                raise ValueError(f"{db}/{stem}: non-finite samples in the full record")
            fs = _fs(db, stem)
            mat = MATS / f"{db}__{stem}.mat"
            savemat(
                mat, {"signal": np.asarray(sig, dtype=np.float64), "fs": fs}, do_compression=True
            )
            records.append(
                {
                    "id": f"clin__{db}__{stem}",
                    "db": db,
                    "fs": fs,
                    "mat": str(mat.relative_to(REPO)),
                    "why": "full-record clinical set (R0b permanent MATLAB oracle)",
                }
            )

    MANIFEST.write_text(json.dumps(records, indent=1) + "\n")
    print(f"wrote {len(records)} records -> {MANIFEST.relative_to(REPO)}")
    print(f"  .mat under {MATS.relative_to(REPO)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
