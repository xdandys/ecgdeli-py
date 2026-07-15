#!/usr/bin/env python
"""Gate C for Stage 9 -- **can the gate fail?**

Both functions were exact on the first run (436/436 corpus leads, 8/8 committed). That
proves the code is right; it proves nothing about whether the gate would have caught it
being wrong. So: break one thing at a time and see which observable moves away from MATLAB.

A row that is entirely ``.`` is a **documented blindness** -- if the port had that bug, every
Stage-9 test would still be green. B20 is the headline case: the corpus never reaches its
S-wave L-point arm (column 8 is always populated on a real FPT), so repairing B20 moves **0**
corpus leads. It is caught only by the synthetic ``b20__sw_lpoint_arm`` fixture, which is
exactly why that fixture exists.

Four observables (gates), each a banked golden array:

  ctw_FPT   -- Check_T_Wave's output FPT columns 9-12
  ct_ecg_T  -- Create_Template('ECG') Template
  ct_qrs_T  -- Create_Template('QRS') Template
  ct_qrs_M  -- Create_Template('QRS') Template_matrix   (B22's target)

Run: ``uv run python tools/matlab/sabotage_stage9.py``
Paste the matrix into ``porting/PARITY.md``.
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S9 = ROOT / "tests" / "goldens" / "stage9"
S9_FULL = ROOT / "tests" / "goldens" / "full" / "stage9"
sys.path.insert(0, str(ROOT / "src"))

from ecgdeli._matlab.processing import check_t_wave as CTW  # noqa: E402, N812
from ecgdeli._matlab.processing import create_template as CT  # noqa: E402, N812

#: How many corpus leads to sweep. The committed 8 plus a spread of Tier-2 is enough to
#: separate "this gate moves" from "this gate is blind".
N_LEADS = 140

GATES = ["ctw_FPT", "ct_ecg_T", "ct_qrs_T", "ct_qrs_M"]


@contextmanager
def _patch(mod: Any, attr: str, value: Any) -> Iterator[None]:
    previous = getattr(mod, attr)
    setattr(mod, attr, value)
    try:
        yield
    finally:
        setattr(mod, attr, previous)


@contextmanager
def _patch_many(patches: list[tuple[Any, str, Any]]) -> Iterator[None]:
    with contextlib.ExitStack() as stack:
        for mod, attr, value in patches:
            stack.enter_context(_patch(mod, attr, value))
        yield


# ---- naive compat spellings a "tidy" port would reach for. -----------------------------


def _naive_round(x: Any) -> Any:
    """Banker's rounding -- MATLAB rounds ties AWAY from zero."""
    return np.round(np.asarray(x, dtype=np.float64))


def _naive_quantile(x: Any, p: Any) -> Any:
    """NumPy's linear interpolation -- MATLAB uses Hazen and omits NaN."""
    return np.quantile(np.asarray(x, dtype=np.float64), p)


def _naive_std(x: Any, axis: Any = None) -> Any:
    """``ddof=0`` -- MATLAB's ``std`` is ``ddof=1``."""
    return np.std(np.asarray(x, dtype=np.float64), axis=axis)


def _multiply_poincare(X: Any, index: Any = slice(None)) -> Any:
    """E27: multiply by the reciprocal instead of dividing -- one ULP, and it matters."""
    x = np.asarray(X, dtype=np.float64)
    mu = x[index].mean(axis=0)
    rot = np.array([[1.0, -1.0], [1.0, 1.0]])
    return ((x - mu) * (1.0 / np.sqrt(2.0))) @ rot


def _naive_msort(v: Any) -> tuple[Any, Any]:
    """An UNSTABLE sort -- ties no longer keep input order (Check_T_Wave.m:167)."""
    v = np.asarray(v, dtype=np.float64)
    order = np.argsort(v, kind="quicksort")
    return v[order], (order + 1).astype(np.intp)


# ---- the sabotages: (label, [(module, attr, value), ...]). -----------------------------

SABOTAGES: list[tuple[str, list[tuple[Any, str, Any]]]] = [
    # (a) replicated defects, repaired one at a time.
    ("B9 twin repaired (select)", [(CTW, "_b9_use_selection", lambda: True)]),
    ("B20 repaired (fix paren)", [(CTW, "_b20_fixed_paren", lambda: True)]),
    ("B22 repaired (de-mean matrix)", [(CT, "_b22_demean_matrix", lambda: True)]),
    ("B21 'fixed' (avg all columns)", [(CT, "_b21_columns_by_beat_number", lambda: False)]),
    # (b) compat primitives spelled the naive NumPy way.
    ("mround -> banker's", [(CTW, "mround", _naive_round), (CT, "mround", _naive_round)]),
    (
        "mquantile -> linear",
        [(CTW, "mquantile", _naive_quantile), (CT, "mquantile", _naive_quantile)],
    ),
    ("mstd -> ddof=0", [(CTW, "mstd", _naive_std), (CT, "mstd", _naive_std)]),
    ("msort -> unstable", [(CTW, "msort", _naive_msort)]),
    # (c) E27 -- the poincare rotation as a multiply.
    (
        "poincare -> *(1/sqrt2)",
        [(CTW, "poincare_score", _multiply_poincare), (CT, "poincare_score", _multiply_poincare)],
    ),
]


def _leads() -> list[Path]:
    """The committed 8 plus a spread of the Tier-2 corpus, up to ``N_LEADS``."""
    leads = sorted(S9.glob("sweep__*.npz"))
    if S9_FULL.exists():
        full = sorted(S9_FULL.glob("sweep__*.npz"))
        step = max(1, len(full) // max(1, N_LEADS))
        leads += full[::step]
    return leads[:N_LEADS]


def _load(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _observables(g: dict[str, Any]) -> dict[str, Any] | None:
    """Run the port and return one array per gate. ``None`` if anything threw."""
    sig = g["signal"].ravel()
    fs = float(g["fs"].reshape(-1)[0])
    fpt = g["FPT"].astype(np.float64)
    try:
        ctw = CTW.Check_T_Wave(sig, fs, fpt)[:, 8:12]
        ecg_t, _, _, _ = CT.Create_Template(sig, fs, fpt, "ECG")
        qrs_t, _, _, qrs_m = CT.Create_Template(sig, fs, fpt, "QRS")
    except Exception:
        return None
    return {
        "ctw_FPT": np.asarray(ctw, dtype=np.float64).ravel(),
        "ct_ecg_T": np.asarray(ecg_t, dtype=np.float64).ravel(),
        "ct_qrs_T": np.asarray(qrs_t, dtype=np.float64).ravel(),
        "ct_qrs_M": np.asarray(qrs_m, dtype=np.float64).ravel(),
    }


def _differs(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is not b
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return True
    return not np.allclose(
        np.nan_to_num(a, nan=-7.0), np.nan_to_num(b, nan=-7.0), rtol=1e-9, atol=1e-12
    )


def main() -> int:
    leads = _leads()
    if not leads:
        print("no Stage 9 goldens found; run `make goldens` first")
        return 1

    baseline = [(_load(p), None) for p in leads]
    baseline = [(g, _observables(g)) for g, _ in baseline]

    header = "sabotage".ljust(34) + "  ".join(gk.rjust(9) for gk in GATES)
    print(header)
    print("-" * len(header))

    for label, patches in SABOTAGES:
        moved = {gk: 0 for gk in GATES}
        with _patch_many(patches):
            for g, base in baseline:
                if base is None:
                    continue
                sab = _observables(g)
                for gk in GATES:
                    b = base.get(gk)
                    s = sab.get(gk) if sab is not None else None
                    if _differs(b, s):
                        moved[gk] += 1
        cells = "  ".join((str(moved[gk]) if moved[gk] else ".").rjust(9) for gk in GATES)
        print(label.ljust(34) + cells)

    print(
        f"\n{len([b for _, b in baseline if b is not None])} leads swept "
        f"(of {len(baseline)}).  '.' = the gate never noticed this sabotage."
    )
    print(
        "B20's row is expected to be blank except on the synthetic b20 fixture: the corpus "
        "never reaches its S-wave arm. That blindness is the reason b20__sw_lpoint_arm exists."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
