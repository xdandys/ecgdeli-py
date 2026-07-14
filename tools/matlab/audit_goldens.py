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
from typing import Any

import numpy as np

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


#: Declared-but-never-landed variables that are UNDERSTOOD and accepted. Each entry is a
#: checkpoint whose site fires before the named variables exist. Moving the site would shift
#: every line number below it and invalidate the 9.9 GB sweep's `to_pristine_line` map (E40),
#: so the gap is recorded rather than "fixed".
KNOWN_VAR_GAPS: set[tuple[str, frozenset[str]]] = {
    # A HARNESS gap. `P_Detection.m:260` fires before `:266`/`:270` assign these. Both are
    # constants (`numberofwaves = 50`, `segmint = round(0.15*fs)`) and both are in `@exit`, so
    # nothing is lost -- but the gap was invisible for the entire project until Stage 8 looked.
    ("P_Detection@p_peaks", frozenset({"numberofwaves", "segmint"})),
    # NOT a harness gap -- a FINDING, and one this audit rediscovered on its own. `dIso` is
    # assigned only inside B19's NaN-repair loop (`T_Detection.m:201-202`), so its absence from
    # all 1849 lead-records is the one-bit proof that **B19 never executes anywhere on the
    # corpus**. Stage 7 built its `synth__b19_interpolate` fixture precisely because of this.
    # The variable is *supposed* to be missing; if it ever appears here, B19 went live and the
    # register is wrong.
    ("T_Detection@isopos", frozenset({"dIso"})),
}


def _audit_declared_vars(spec: dict[str, Any]) -> dict[str, set[str]]:
    """For every site with a ``vars`` list: which of them never appear in any golden?"""
    gaps: dict[str, set[str]] = {}
    for f in spec.get("file", []):
        for site in f.get("site", []):
            declared_vars = set(site.get("vars", []))
            if not declared_vars:
                continue  # no varlist -> ECGDELI_CKPT snapshots everything; nothing promised
            stem = site["tag"].replace("@", "__")
            landed: set[str] = set()
            for npz in DEEP.rglob(f"{stem}.npz"):
                try:
                    with np.load(npz, allow_pickle=False) as z:
                        # mat2npz expands a multi-hit `var` to `var__000`, `var__001`, ...
                        landed |= {k.split("__")[0] for k in z.files}
                except Exception:
                    continue
                if declared_vars <= landed:
                    break  # this site is fully covered; no need to open 1848 more files
            missing = declared_vars - landed
            if missing:
                gaps[site["tag"]] = missing
    return gaps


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

    # A tag that fired is not a variable that landed.
    #
    # ``ECGDELI_CKPT`` iterates ``evalin('caller','whos')`` and **silently skips** any name in
    # its varlist that does not exist *yet*. So a checkpoint declared with `vars = [...]` can
    # fire on all 1849 records and still be missing half of what it promised -- and nothing
    # noticed, because this script only ever asked whether the TAG produced a file.
    #
    # Stage 8 found the live case: ``P_Detection@p_peaks`` declares ``numberofwaves`` and
    # ``segmint``, which are assigned at `:266`/`:270` -- but the checkpoint fires at `:260`.
    # Both have been absent from every golden this project has ever generated. Harmless here
    # (they are constants, and both are in ``@exit``), but the *gap* is not harmless: a future
    # stage can lose a variable it genuinely needs and find out only when the golden is
    # unbuyable. Same species as E11 and E20 -- a harness that cannot fail.
    missing_vars = _audit_declared_vars(spec)
    if missing_vars:
        print("\nDECLARED VARS THAT NEVER LANDED (the checkpoint fired; the variable did not):")
        for tag, names in sorted(missing_vars.items()):
            print(f"  {tag}: {', '.join(sorted(names))}")
        for tag, names in sorted(missing_vars.items()):
            if (tag, frozenset(names)) not in KNOWN_VAR_GAPS:
                print(
                    f"\nAUDIT FAILED -- {tag} promises {sorted(names)} and delivers nothing.\n"
                    f"The site fires BEFORE those variables are assigned. Either move the site\n"
                    f"(which shifts every line number below it -- see E40) or record the gap in\n"
                    f"KNOWN_VAR_GAPS with a reason.",
                    file=sys.stderr,
                )
                return 1
        print("  (all known and recorded; see KNOWN_VAR_GAPS)")

    print("\naudit OK: every declared checkpoint fired, and every declared var landed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
