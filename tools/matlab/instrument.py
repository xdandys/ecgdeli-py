"""Build the two flat MATLAB trees the golden harness runs against.

    build/matlab/pristine/   26 byte-identical copies of the ECGdeli source
    build/matlab/instr/      the same 26 files + inserted ECGDELI_CKPT lines
    build/matlab/rig/        ECGDELI_CKPT{,_BEGIN,_FLUSH}.m

**Why flat, and why never the submodule itself.** ``Annotate_ECG_Multi.m:51``
runs ``addpath(genpath('../Filtering'))``. That is relative to MATLAB's *cwd*,
not to the file. If cwd ever lands inside ``porting/original/ECG_Processing/``,
it resolves -- and quietly prepends the *pristine* ``Filtering/`` ahead of the
instrumented copies, so goldens get generated from a hybrid tree with no error
anywhere. A flat tree has no ``Filtering`` sibling, so it can never resolve.

**Why this is insert-only.** The instrumenter adds whole new lines and never
touches an existing one. That is what makes ``verify`` a proof rather than a
smoke test: delete every ``ECGDELI_CKPT(...)`` line from ``instr/`` and you must
get ``pristine/`` back, byte for byte. Combined with the MATLAB-side inertness
run (``make instrument-inert``), that pins down both halves of the claim -- the
edits are removable *and* they change nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
ORIGINAL = REPO / "porting" / "original"
SOURCE_DIRS = ("ECG_Processing", "Filtering")
BUILD = REPO / "build" / "matlab"
PRISTINE = BUILD / "pristine"
INSTR = BUILD / "instr"
RIG = BUILD / "rig"
RIG_SRC = Path(__file__).resolve().parent / "rig"
SPEC = Path(__file__).resolve().parent / "checkpoints.toml"

CKPT_LINE = re.compile(r"^\s*ECGDELI_CKPT\(")


class InstrumentError(RuntimeError):
    """A precondition failed. Always fatal -- never degrade to a partial tree."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_files() -> list[Path]:
    files = sorted(p for d in SOURCE_DIRS for p in (ORIGINAL / d).glob("*.m"))
    if not files:
        raise InstrumentError(f"no .m files under {ORIGINAL}. Run `git submodule update --init`.")
    seen: dict[str, Path] = {}
    for p in files:
        if p.name in seen:
            raise InstrumentError(f"basename collision in the flat tree: {p} vs {seen[p.name]}")
        seen[p.name] = p
    return files


def _load_spec() -> dict[str, Any]:
    with SPEC.open("rb") as fh:
        spec: dict[str, Any] = tomllib.load(fh)
    return spec


def _render(site: dict[str, Any], indent: str) -> str:
    tag = site["tag"]
    if "vars" in site:
        names = ",".join(f"'{v}'" for v in site["vars"])
        return f"{indent}ECGDELI_CKPT('{tag}', {{{names}}});"
    return f"{indent}ECGDELI_CKPT('{tag}');"


def _instrument_one(src: Path, sites: list[dict[str, Any]]) -> str:
    lines = src.read_text().split("\n")

    # Insert from the bottom up so earlier insertions never shift later anchors.
    for site in sorted(sites, key=lambda s: int(s["line"]), reverse=True):
        line_no = int(site["line"])
        where = site["where"]
        tag = site["tag"]

        if not 1 <= line_no <= len(lines):
            raise InstrumentError(
                f"{src.name}: site {tag} names line {line_no}; file has {len(lines)}"
            )

        anchor = lines[line_no - 1]
        expected = site["expect"]
        if anchor.rstrip() != expected:
            raise InstrumentError(
                f"{src.name}:{line_no} anchor drift for {tag}\n"
                f"  expected: {expected!r}\n"
                f"  found:    {anchor.rstrip()!r}\n"
                "The SHA-256 gate should have caught this first -- if it didn't, "
                "checkpoints.toml and the submodule disagree about the source."
            )
        if where not in ("before", "after"):
            raise InstrumentError(f"{src.name}: site {tag} has where={where!r}")

        indent = anchor[: len(anchor) - len(anchor.lstrip())]
        at = line_no - 1 if where == "before" else line_no
        lines.insert(at, _render(site, indent))

    return "\n".join(lines)


def build() -> int:
    spec = _load_spec()
    by_path: dict[str, dict[str, Any]] = {f["path"]: f for f in spec.get("file", [])}

    for d in (PRISTINE, INSTR, RIG):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    for m in RIG_SRC.glob("*.m"):
        shutil.copy2(m, RIG / m.name)

    n_sites = 0
    for src in _source_files():
        rel = f"{src.parent.name}/{src.name}"
        shutil.copy2(src, PRISTINE / src.name)

        entry = by_path.pop(rel, None)
        if entry is None:
            shutil.copy2(src, INSTR / src.name)
            continue

        actual = _sha256(src)
        if actual != entry["sha256"]:
            raise InstrumentError(
                f"{rel} has changed since checkpoints.toml was written.\n"
                f"  pinned: {entry['sha256']}\n"
                f"  actual: {actual}\n"
                "Line-number anchors are only safe while the source is pinned. "
                "Re-audit the sites, then update the hash."
            )

        sites = entry.get("site", [])
        (INSTR / src.name).write_text(_instrument_one(src, sites))
        n_sites += len(sites)
        print(f"  instrumented {rel:<42} {len(sites):>2} site(s)")

    if by_path:
        raise InstrumentError(
            "checkpoints.toml names files that do not exist in the submodule: "
            + ", ".join(sorted(by_path))
        )

    print(
        f"\nbuilt {PRISTINE.relative_to(REPO)} and {INSTR.relative_to(REPO)}: {n_sites} sites total"
    )
    return 0


def verify() -> int:
    """G-instr-1: stripping the checkpoint lines must reproduce the original exactly."""
    build()
    print()

    bad: list[str] = []
    for instr_file in sorted(INSTR.glob("*.m")):
        pristine_file = PRISTINE / instr_file.name
        stripped = "\n".join(
            ln for ln in instr_file.read_text().split("\n") if not CKPT_LINE.match(ln)
        )
        if stripped != pristine_file.read_text():
            bad.append(instr_file.name)

    if bad:
        print("G-instr-1 FAILED -- instrumentation is not insert-only:", file=sys.stderr)
        for name in bad:
            print(f"  {name}", file=sys.stderr)
        return 1

    print(
        f"G-instr-1 OK: all {len(list(INSTR.glob('*.m')))} instrumented files strip back "
        f"to byte-identical originals."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("build", "verify"))
    args = ap.parse_args()

    try:
        return build() if args.command == "build" else verify()
    except InstrumentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
