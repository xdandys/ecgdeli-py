#!/usr/bin/env python
"""Gate C for Stage 8 -- **can the gate fail?**

The port was exact on the first run for the fifth stage running. That proves the code is
right. It proves **nothing** about whether the gates would have caught it being wrong.

So: break one thing at a time, and see which gate notices. A row that is entirely ``.`` is a
**documented blindness**, not a pass -- it means that if the port had that bug, every test in
the suite would still be green. Stage 7 found five such rows; this project has now shipped
seven gates that could not fail (E11, E14, E17, E21, E24, E29, and Stage 8's own -- the plan's
written gate for this stage is *unachievable*, see E37).

Three flavours of sabotage, and all three have caught something real in this project:

  (a) a replicated MATLAB defect **repaired** -- does any gate notice the bug is gone?
  (b) a compat primitive spelled the naive NumPy way (``mround`` -> ``np.round``,
      ``mconv_same`` -> ``np.convolve``, ``mmean_rows`` -> ``axis=0``, ...);
  (c) structural slips a "tidy" port would make -- the ones the module docstring forbids.

Run: ``uv run python tools/matlab/sabotage_stage8.py``
Paste the matrix into ``porting/PARITY.md``.
"""

from __future__ import annotations

import contextlib
import io
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEEP = ROOT / "tests" / "goldens" / "full" / "deep"
S8 = ROOT / "tests" / "goldens" / "stage8"
S8_FULL = ROOT / "tests" / "goldens" / "full" / "stage8"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ecgdeli._matlab.processing import p_detection as P  # noqa: E402, N812
from ecgdeli._matlab.processing.remove_qrst import Remove_QRST  # noqa: E402

#: How many corpus lead-records to sweep. The full 1849 takes ~70 s per sabotage x 20
#: sabotages; 120 leads spread across every database and rate is enough to separate "this
#: gate moves" from "this gate is blind", which is the only question being asked.
N_LEADS = 120

#: The 21 leads where a 1-ULP tie already makes the port differ (E37). They are excluded from
#: the "moved" count, or every sabotage would inherit 21 free hits and the matrix would lie.
from tests.test_p_detection import KNOWN_TIE_LEADS  # noqa: E402

# ======================================================================================
# The gates. Each is a banked checkpoint variable, in pipeline order. A sabotage "moves" a
# gate if the port's value for it stops matching MATLAB's.
# ======================================================================================

# NOTE: `p_pos` and `FPTp` were originally listed here too and were, on inspection, three
# copies of `FPT[1:3]` under different names -- a matrix with duplicate columns overstates its
# own coverage, which is the exact failure mode Gate C exists to catch. They are gone. What is
# left is seven genuinely distinct observables.
GATES = [
    "filtsig",
    "replaced",
    "sum_sig",
    "on/off",
    "wt_amp",
    "p",
    "FPTp",
    "FPT[1:3]",
]


@contextmanager
def _patch(attr: str, value: Any) -> Iterator[None]:
    previous = getattr(P, attr)
    setattr(P, attr, value)
    try:
        yield
    finally:
        setattr(P, attr, previous)


@contextmanager
def _patch_many(pairs: list[tuple[str, Any]]) -> Iterator[None]:
    with contextlib.ExitStack() as stack:
        for attr, value in pairs:
            stack.enter_context(_patch(attr, value))
        yield


# ======================================================================================
# The sabotages.
# ======================================================================================


def _naive_convolve(x: Any, h: Any) -> Any:
    """NumPy's ``'same'`` offset is ``(len(h)-1)//2``; MATLAB's is ``len(h)//2``. Even kernels."""
    return np.convolve(np.asarray(x, float).ravel(), np.asarray(h, float).ravel(), "same")


def _naive_mean(a: Any) -> Any:
    """``axis=0`` -- immune to `:328`'s crash on a one-row ``segments_fil``. See B47/E38."""
    m = np.asarray(a, float)
    with np.errstate(invalid="ignore"):
        return m.mean(axis=0).reshape(1, -1)


def _naive_sortrows(a: Any, cols: Any) -> Any:
    """An UNSTABLE sort, and no descending tie-break on the position column."""
    m = np.asarray(a, float)
    return m[np.argsort(-m[:, 5], kind="quicksort")]


def _naive_dsearchn(pts: Any, qry: Any) -> Any:
    """Ties to the UPPER index instead of the lower."""
    p = np.asarray(pts, float).ravel()
    q = np.asarray(qry, float).ravel()
    d = np.abs(p[None, :] - q[:, None])
    return (d.shape[1] - 1 - np.argmin(d[:, ::-1], axis=1) + 1).astype(np.intp)


SABOTAGES: list[tuple[str, list[tuple[str, Any]]]] = [
    # ---- (a) replicated defects, repaired one at a time.
    ("B16 repaired (clamp col 7)", [("_b16_clamp_column", lambda: 7)]),
    # B17's fixed arm was RETRACTED in Stage 10 (clinical: it degrades P). This row is now a
    # sabotage-only deviation from the matlab baseline -- resurrecting the loop must still be
    # noticed by a gate, which is exactly what keeps the retracted path honest.
    ("B17 loop resurrected (sabotage-only)", [("_b17_continue_matches_entry", lambda: True)]),
    ("B18 repaired (block-local p_pos)", [("_b18_block_local", lambda: True)]),
    ("B45 repaired (index spaces aligned)", [("_b45_align_index_spaces", lambda: True)]),
    ("B46 repaired (clip reconstruction)", [("_b46_search_p_clip", lambda: True)]),
    ("B47 repaired (guards fire)", [("_b47_clip_guard_inclusive", lambda: True)]),
    ("B48 repaired (no phantom rows)", [("_b48_phantom_rows", lambda n: 0)]),
    # ---- (b) compat primitives, spelled the naive NumPy way.
    ("mround -> np.round (banker's)", [("mround", np.round)]),
    ("mconv_same -> np.convolve", [("mconv_same", _naive_convolve)]),
    ("mmean_rows -> axis=0", [("mmean_rows", _naive_mean)]),
    ("msortrows -> unstable, no tie-break", [("msortrows", _naive_sortrows)]),
    ("dsearchn -> upper tie", [("dsearchn", _naive_dsearchn)]),
    ("mstd -> ddof=0", [("mstd", lambda x, axis=None: np.std(np.asarray(x, float), axis=axis))]),
    ("mmedian -> np.median", [("mmedian", lambda x, axis=None: np.median(x, axis=axis))]),
    # ---- (c) structural slips a "tidy" port would make.
    ("search_p gets filteredsignal", [("_SEARCH_P_USES_REPLACED", False)]),
    ("wavelet level x+1, not x", [("_WAVELET_LEVEL_OFFSET", 1)]),
    ("spline bank normalized", [("_SPLINE_HIGHPASS", [0.0, -np.sqrt(2), np.sqrt(2), 0.0])]),
    ("HP kernel: no identity spike", [("_HP_IDENTITY_SPIKE", False)]),
]


# ======================================================================================
# Running one lead through the port, gate by gate.
# ======================================================================================


def _stage_values(sig: Any, fs: float, fpt_in: Any) -> dict[str, Any] | None:
    """Run the port and return one array per gate. ``None`` if it threw."""
    try:
        filt = P._gauss_bandpass(sig, fs)
        rep, ant = Remove_QRST(filt, fs, fpt_in)
        replaced = np.asarray(rep, dtype=np.float64).ravel(order="F")
        sum_sig = P._wavelet(rep, sig.size, fs)
        on, off, rpeak, d_sum, d_filt = P._intervals(sum_sig, filt, fpt_in, ant, fs)
        # HONOUR the _SEARCH_P_USES_REPLACED flag here, exactly as P_Detection does. The
        # first version of this function hardcoded `replaced`, so the `p` gate could not see
        # the "search_p gets filteredsignal" sabotage AT ALL and the row came back blind --
        # a gate that cannot fail, inside the script whose whole job is to find gates that
        # cannot fail. Gate C caught Gate C.
        search_signal = (
            replaced
            if P._SEARCH_P_USES_REPLACED
            else np.asarray(filt, dtype=np.float64).ravel(order="F")
        )
        p = P._search_intervals(search_signal, sum_sig, d_sum, d_filt, rpeak, on, off, fs, 1.0)
        fptp0 = np.zeros((p.shape[0], 3))
        fptp0[:, 1] = p[:, 0]
        fptp = P._templates(p, fptp0, fpt_in.copy(), sum_sig, fs, sig.size)
        out = P.P_Detection(sig, fs, fpt_in.copy())
    except Exception:
        return None
    return {
        "filtsig": np.asarray(filt, float).ravel(),
        "replaced": replaced,
        "sum_sig": sum_sig,
        "on/off": np.concatenate([on, off]),
        # The AMPLITUDE and IDENTIFIER of the winning extremum -- i.e. what `:203`'s sort
        # actually decided, as distinct from where it landed (which is `p`).
        "wt_amp": p[:, 1:3].ravel(),
        "p": p.ravel(),  # all five columns; see the search_p sabotage
        "FPTp": fptp.ravel(),  # Pon/Poff, pre-extrapolation
        "FPT[1:3]": out[:, 0:3].ravel(),  # the function's actual output
    }


def _leads(limit: int) -> list[tuple[str, Any, float, Any]]:
    out: list[tuple[str, Any, float, Any]] = []
    if not DEEP.exists():
        return out
    records = sorted(p for p in DEEP.iterdir() if p.is_dir())
    step = max(1, len(records) // max(1, limit // 4))
    for rec in records[::step]:
        for lead in sorted(rec.iterdir()):
            f = lead / "P_Detection" / "P_Detection__exit.npz"
            if not f.exists():
                continue
            key = f"{rec.name}/{lead.name}"
            if key in KNOWN_TIE_LEADS:
                continue  # already differs for a reason that is not a bug (E37)
            try:
                with np.load(f, allow_pickle=False) as z:
                    sig = z["signal"].astype(np.float64)
                    fs = float(z["samplerate"].item())
                    fpt = z["FPT"].astype(np.float64)
            except Exception:
                continue
            fpt_in = fpt.copy()
            fpt_in[:, 0:3] = 0.0
            out.append((key, sig, fs, fpt_in))
            if len(out) >= limit:
                return out
    return out


def main() -> int:
    leads = _leads(N_LEADS)
    if not leads:
        print(f"no deep goldens under {DEEP} -- run `make goldens-deep`")
        return 1
    print(f"sabotage_stage8: {len(leads)} corpus lead-records (near-tie leads excluded)\n")

    # The unsabotaged baseline MUST be green, or the matrix means nothing.
    baseline: dict[str, list[Any]] = {g: [] for g in GATES}
    with contextlib.redirect_stdout(io.StringIO()):
        for _key, sig, fs, fpt_in in leads:
            vals = _stage_values(sig, fs, fpt_in)
            for g in GATES:
                baseline[g].append(None if vals is None else vals[g])
    n_ok = sum(1 for v in baseline["FPT[1:3]"] if v is not None)
    print(f"baseline: {n_ok}/{len(leads)} leads run clean\n")

    width = max(len(n) for n, _ in SABOTAGES)
    header = " " * (width + 2) + "  ".join(f"{g[:9]:>9s}" for g in GATES)
    print(header)
    print("-" * len(header))

    for name, patches in SABOTAGES:
        moved: dict[str, int] = {g: 0 for g in GATES}
        threw = 0
        with contextlib.redirect_stdout(io.StringIO()), _patch_many(patches):
            for i, (_key, sig, fs, fpt_in) in enumerate(leads):
                vals = _stage_values(sig, fs, fpt_in)
                if vals is None:
                    threw += 1
                    for g in GATES:
                        if baseline[g][i] is not None:
                            moved[g] += 1
                    continue
                for g in GATES:
                    base = baseline[g][i]
                    if base is None:
                        continue
                    got = vals[g]
                    if got.shape != base.shape or not np.allclose(
                        got, base, rtol=0, atol=1e-12, equal_nan=True
                    ):
                        moved[g] += 1
        cells = "  ".join(f"{moved[g]:>9d}" if moved[g] else f"{'.':>9s}" for g in GATES)
        blind = " <- BLIND" if not any(moved.values()) else ""
        print(f"{name:<{width}}  {cells}{blind}")

    print(
        "\nA row of all '.' is a DOCUMENTED BLINDNESS, not a pass: if the port had that bug,\n"
        "every test in the suite would still be green. Explain each one in PARITY, naming the\n"
        "fixture that covers it -- or go and compose the gate that can see it."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
