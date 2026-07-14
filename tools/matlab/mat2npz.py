"""Convert the MATLAB golden dumps to compressed .npz, and pin their provenance.

Routing: Tier-1 goldens are committed and live under ``tests/goldens/``; Tier-2
and Tier-3 goldens are gitignored and live under ``tests/goldens/full/``. The
source directory decides which, so nothing large can wander into git by accident.

Every run writes ``MANIFEST.json``: a SHA-256 per golden, plus the MATLAB
version, the pinned submodule commit, and the hash of ``checkpoints.toml``. A
golden can therefore never drift silently away from the source it was generated
from -- if the submodule moves or a checkpoint site is edited, the manifest says
so and the goldens are known to be stale rather than quietly wrong.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

REPO = Path(__file__).resolve().parents[2]
GOLDENS = REPO / "tests" / "goldens"
FULL = GOLDENS / "full"
CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints.toml"

#: source dir under build/mat  ->  destination, and whether it is committed
ROUTES: dict[str, tuple[Path, bool]] = {
    "compat": (GOLDENS / "compat", True),
    "crash": (GOLDENS / "crash", True),
    "filtering_t1": (GOLDENS / "filtering", True),
    "snippets": (GOLDENS / "snippets_fpt", True),
    "stage3": (GOLDENS / "stage3", True),
    "filtering": (FULL / "filtering", False),
    "deep": (FULL / "deep", False),
    "broad": (FULL / "broad", False),
}
SKIP = {"inert"}  # scratch output of the G-instr-2 run


def _flatten(key: str, val: Any, into: dict[str, np.ndarray]) -> None:
    """Unpack one loadmat value into flat, allow_pickle-free arrays.

    Multi-hit checkpoints arrive as MATLAB cells (one entry per loop iteration).
    They become ``Bound_A__000``, ``Bound_A__001``, ... so a test can address a
    single iteration without unpickling anything.
    """
    arr = np.asarray(val)

    if arr.dtype == object:
        flat = arr.ravel()
        if flat.size == 1:
            _flatten(key, flat[0], into)
            return
        for i, item in enumerate(flat):
            sub = np.asarray(item)
            if sub.dtype == object:
                _flatten(f"{key}__{i:03d}", sub, into)
            else:
                into[f"{key}__{i:03d}"] = sub
        return

    if arr.dtype.names:  # a MATLAB struct
        for name in arr.dtype.names:
            _flatten(f"{key}.{name}", arr[name], into)
        return

    into[key] = arr


def _convert(src: Path, dst: Path) -> int:
    mat = loadmat(src, squeeze_me=False, struct_as_record=True)
    data: dict[str, np.ndarray] = {}
    for key, val in mat.items():
        if key.startswith("__"):
            continue
        _flatten(key, val, data)

    dst.parent.mkdir(parents=True, exist_ok=True)
    # numpy's stub types the keyword-splat slot as `allow_pickle: bool`, so a
    # **dict[str, ndarray] splat is a false positive here.
    np.savez_compressed(dst, **data)  # type: ignore[arg-type]
    return len(data)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _matlab_version() -> str:
    try:
        out = subprocess.run(
            ["matlab", "-batch", "fprintf('%s', version)"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _submodule_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO / "porting" / "original"), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def main() -> int:
    matdir = REPO / (sys.argv[1] if len(sys.argv) > 1 else "build/mat")
    if not matdir.exists():
        print(f"nothing to convert: {matdir} does not exist", file=sys.stderr)
        return 0

    entries: dict[str, dict[str, Any]] = {}
    n_files = 0

    for group_dir in sorted(p for p in matdir.iterdir() if p.is_dir()):
        group = group_dir.name
        if group in SKIP:
            continue
        if group not in ROUTES:
            print(f"warning: no route for build/mat/{group}/ -- skipped", file=sys.stderr)
            continue

        dest_root, committed = ROUTES[group]
        for src in sorted(group_dir.rglob("*.mat")):
            rel = src.relative_to(group_dir).with_suffix(".npz")
            dst = dest_root / rel
            n_keys = _convert(src, dst)
            n_files += 1
            entries[str(dst.relative_to(GOLDENS))] = {
                "sha256": _sha256(dst),
                "bytes": dst.stat().st_size,
                "arrays": n_keys,
                "committed": committed,
            }

    manifest = {
        "matlab_version": _matlab_version(),
        "submodule_commit": _submodule_commit(),
        "checkpoints_sha256": _sha256(CHECKPOINTS) if CHECKPOINTS.exists() else None,
        "goldens": entries,
    }
    GOLDENS.mkdir(parents=True, exist_ok=True)
    (GOLDENS / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    committed_bytes = sum(e["bytes"] for e in entries.values() if e["committed"])
    full_bytes = sum(e["bytes"] for e in entries.values() if not e["committed"])
    print(f"converted {n_files} .mat -> .npz")
    print(f"  committed (Tier 1): {committed_bytes:,} B  -- `make check-size` enforces the cap")
    print(f"  gitignored (Tier 2/3): {full_bytes:,} B")
    print(f"  manifest: {(GOLDENS / 'MANIFEST.json').relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
