"""G-instr-2: prove the checkpoint lines change nothing.

Runs the ECGdeli demo pipeline three ways and demands bit-identical fiducial
point tables:

1. ``pristine``            -- the untouched source
2. ``instr``, disarmed     -- the inserted lines execute, but return immediately
3. ``instr``, armed        -- the inserted lines actually snapshot workspaces

(1) vs (2) shows that *inserting* the calls perturbs nothing. (2) vs (3) shows
that *capturing* perturbs nothing either -- ``evalin`` can read a workspace, but
if a checkpoint ever assigned into one, or a size guard silently truncated a
variable, this is where it would show.

Each run is a separate ``matlab -batch`` process, because MATLAB caches
functions by name and the two trees share all 25 names.

Comparison is **exact**. Not ``allclose`` -- these are the same computation on
the same bytes, so any difference at all is a defect, and a tolerance would hide
precisely the one-sample index shifts the whole port is trying to detect.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "build" / "mat" / "inert"

#: The armed run buffers every lead's locals until flush, so it runs on a slice.
#: Inertness does not depend on record length; memory does.
ARMED_SAMPLES = 30_000  # 30 s @ 1000 Hz, ~40 beats, all 12 leads


def _run(tree: str, ckptdir: str, nsamples: int, outfile: Path) -> None:
    cmd = f"addpath('tools/matlab'); run_pipeline('{tree}', '{ckptdir}', {nsamples}, '{outfile}')"
    proc = subprocess.run(["matlab", "-batch", cmd], cwd=REPO, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"MATLAB failed for tree={tree!r} (exit {proc.returncode})")
    for line in proc.stdout.splitlines():
        if line.startswith("  "):
            print(line)


def _fpts(path: Path) -> dict[str, Any]:
    mat = loadmat(path, squeeze_me=False, struct_as_record=True)
    cell = mat["FPT_Cell"]
    leads = {f"FPT_Cell[{i}]": np.asarray(c) for i, c in enumerate(cell.ravel())}
    return {"FPT_MultiChannel": np.asarray(mat["FPT_MultiChannel"]), **leads}


def _compare(label: str, a: Path, b: Path) -> list[str]:
    left, right = _fpts(a), _fpts(b)
    problems: list[str] = []

    if left.keys() != right.keys():
        problems.append(f"{label}: different lead counts ({len(left)} vs {len(right)})")
        return problems

    for key, want in left.items():
        got = right[key]
        if got.shape != want.shape:
            problems.append(f"{label}: {key} shape {got.shape} != {want.shape}")
            continue
        # NaN is a legitimate FPT value (T_Detection writes it for failed beats),
        # so compare NaN-structurally rather than with ==.
        same = (got == want) | (np.isnan(got) & np.isnan(want))
        if not same.all():
            n = int((~same).sum())
            r, c = (int(x[0]) for x in np.nonzero(~same))
            problems.append(
                f"{label}: {key} differs in {n} cell(s); "
                f"first at beat {r}, column {c + 1}: {got[r, c]!r} vs {want[r, c]!r}"
            )
    return problems


def main() -> int:
    if shutil.which("matlab") is None:
        print("matlab not found on PATH -- cannot run G-instr-2", file=sys.stderr)
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = OUT / "ckpt"

    print("G-instr-2: proving the instrumentation is inert\n")

    print("[1/4] pristine, full record")
    _run("pristine", "", 0, OUT / "pristine_full.mat")

    print("[2/4] instr, checkpoints DISARMED, full record")
    _run("instr", "", 0, OUT / "instr_off_full.mat")

    print(f"[3/4] pristine, {ARMED_SAMPLES // 1000} s slice")
    _run("pristine", "", ARMED_SAMPLES, OUT / "pristine_slice.mat")

    print(f"[4/4] instr, checkpoints ARMED, {ARMED_SAMPLES // 1000} s slice")
    _run("instr", str(ckpt), ARMED_SAMPLES, OUT / "instr_on_slice.mat")

    problems: list[str] = []
    problems += _compare(
        "inserted-but-disarmed (full record)",
        OUT / "pristine_full.mat",
        OUT / "instr_off_full.mat",
    )
    problems += _compare(
        "armed-and-capturing (slice)",
        OUT / "pristine_slice.mat",
        OUT / "instr_on_slice.mat",
    )

    print()
    if problems:
        print("G-instr-2 FAILED:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 1

    n_ckpt = len(list(ckpt.glob("*.mat"))) if ckpt.exists() else 0
    print(
        "G-instr-2 OK: FPT_MultiChannel and all 12 FPT_Cell entries are bit-identical\n"
        "  across pristine / instrumented-disarmed / instrumented-armed.\n"
        f"  ({n_ckpt} checkpoint .mat files were written during the armed run.)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
