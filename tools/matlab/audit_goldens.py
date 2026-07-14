"""Assert that every declared checkpoint actually fired.

A checkpoint site that never fires is a checkpoint you *think* you have and
don't -- and you find out in Stage 7, at the moment you needed it to bisect a
failure, with the MATLAB license already expired.

So: walk the generated deep goldens, collect the tags that produced a file, and
diff against the tags declared in ``checkpoints.toml``. Some tags are *expected*
never to fire on healthy records (the crash and empty-FPT exits); those are
listed below, and the audit reports them separately rather than passing them
silently.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPEC = Path(__file__).resolve().parent / "checkpoints.toml"
DEEP = REPO / "tests" / "goldens" / "full" / "deep"

#: Exits reachable only on pathological input. The synthetic corpus cases and
#: tests/goldens/crash/ cover these; a healthy record must NOT hit them.
EXPECTED_SILENT = {
    "QRS_Detection@exit_flat",
    "QRS_Detection@exit_no_qrs",
    "QRS_Detection@exit_too_few",
    "Check_R_Peaks_Multi@exit_too_few",
    "P_Detection@exit_too_many_args",
}


def main() -> int:
    with SPEC.open("rb") as fh:
        spec = tomllib.load(fh)

    declared = {site["tag"] for f in spec.get("file", []) for site in f.get("site", [])}

    if not DEEP.exists():
        print(
            f"no deep goldens at {DEEP.relative_to(REPO)} -- run `make goldens-deep` first.\n"
            f"({len(declared)} checkpoint tags are declared and awaiting a run.)",
            file=sys.stderr,
        )
        return 1

    # Checkpoint files are named <Function>__<site>. The per-record outputs
    # (filtered.npz, fpt.npz) sit in the same tree and are not checkpoints.
    fired = {p.stem.replace("__", "@") for p in DEEP.rglob("*.npz") if "__" in p.stem}

    missing = declared - fired - EXPECTED_SILENT
    silent = (declared & EXPECTED_SILENT) - fired
    unknown = fired - declared

    print(f"declared: {len(declared)}   fired: {len(fired & declared)}")

    if silent:
        print("\nexpected-silent (pathological-input exits, covered by crash goldens):")
        for tag in sorted(silent):
            print(f"  {tag}")

    if unknown:
        print(
            "\nfired but not declared (stale goldens? re-run `make goldens-deep`):",
            file=sys.stderr,
        )
        for tag in sorted(unknown):
            print(f"  {tag}", file=sys.stderr)

    if missing:
        print("\nAUDIT FAILED -- declared but never fired:", file=sys.stderr)
        for tag in sorted(missing):
            print(f"  {tag}", file=sys.stderr)
        print(
            "\nEach of these is a checkpoint the port believes it has. Either the "
            "corpus lacks a record that reaches the site, or the site is dead code.\n"
            "Add a record, or move the tag to EXPECTED_SILENT with a reason.",
            file=sys.stderr,
        )
        return 1

    print("\naudit OK: every declared checkpoint fired at least once.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
