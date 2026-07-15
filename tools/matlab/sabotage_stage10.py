#!/usr/bin/env python
"""Gate C for Stage 10 -- **can the feature gate fail?**

The two feature functions were exact on the first run. That proves the code is right; it proves
nothing about whether the gate would catch it being wrong. So: break one thing at a time and see
which observable moves.

The three observables are the banked outputs: ``amp`` (12xNx5 amplitudes), ``intv_lw`` (LxNx7
lead-wise durations), ``intv_sync`` (Nx8 synchronised durations + QTc). A sabotage "moves" an
observable when the port's array stops matching MATLAB's.

Because the feature functions are short leaves, the sabotaged variants are reimplemented HERE,
parameterised by one flag each, rather than adding sabotage-only seams to the source. The
safeguard is the same as every Gate C: the **unflagged baseline must reproduce the golden
exactly** on every fixture, or the matrix means nothing. If it does, each flag flips exactly one
thing away from that faithful baseline.

A row of all ``.`` is a DOCUMENTED BLINDNESS -- if the port had that bug, every Stage-10 test
would still be green. Explain it in PARITY and name the covering fixture.

Run: ``uv run python tools/matlab/sabotage_stage10.py``; paste the matrix into ``PARITY.md``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S10 = ROOT / "tests" / "goldens" / "stage10"
S10_FULL = ROOT / "tests" / "goldens" / "full" / "stage10"
sys.path.insert(0, str(ROOT / "src"))

from ecgdeli.compat import maxk, mink  # noqa: E402

OBSERVABLES = ["amp", "intv_lw", "intv_sync"]

# The 500 Hz assumption baked into B25's `2.*` factor. A record at exactly 500 Hz is INVISIBLE to
# the B25 repair, so the sabotage that applies the real factor cannot move it -- the matrix must
# show that, not hide it.


def _amp(cell: list[Any], signal: Any, *, lo_clamp: bool, hi_clamp: bool, p_col: int) -> Any:
    fpt = np.stack([np.asarray(t, float) for t in cell], axis=2)
    sig = np.asarray(signal, float)
    if sig.ndim == 1:
        sig = sig.reshape(-1, 1)
    n = sig.shape[0]
    out = np.zeros((max(12, sig.shape[1]), fpt.shape[0], 5))
    if hi_clamp:
        fpt[fpt > n] = n
    if lo_clamp:
        fpt[fpt <= 0] = 1.0
    cols = (p_col, 4, 5, 6, 10)
    for lead in range(sig.shape[1]):
        for feat, col in enumerate(cols):
            out[lead, :, feat] = sig[fpt[:, col, lead].astype(np.intp) - 1, lead]
    return out


def _interval(
    cell: list[Any],
    mc: Any,
    fs: float,
    *,
    factor: float,
    nan_mask: bool,
    nan_last: bool,
) -> tuple[Any, Any]:
    fpt = np.stack([np.asarray(t, float) for t in cell], axis=2)
    mch = np.asarray(mc, float)
    lw = np.zeros((len(cell), fpt.shape[0], 7))
    lw[:, :, 0] = factor * (fpt[:, 2, :] - fpt[:, 0, :]).T
    lw[:, :, 1] = factor * (fpt[:, 7, :] - fpt[:, 3, :]).T
    lw[:, :, 2] = factor * (fpt[:, 11, :] - fpt[:, 9, :]).T
    lw[:, :, 3] = factor * (fpt[:, 3, :] - fpt[:, 0, :]).T
    lw[:, :, 4] = factor * (fpt[:, 5, :] - fpt[:, 0, :]).T
    lw[:, :, 5] = factor * (fpt[:, 11, :] - fpt[:, 3, :]).T
    rr = factor * np.diff(fpt[:, 5, :], axis=0).T
    lw[:, :, 6] = np.concatenate([rr, rr[:, -1:]], axis=1)

    if nan_mask:
        fpt[fpt < 5] = np.nan

    def top(a: Any, k: int) -> Any:
        if nan_last:
            return maxk(a, k, axis=1) if k > 0 else a
        m = np.asarray(a, float)  # NaN-FIRST: the naive descending sort
        return np.sort(np.where(np.isnan(m), np.inf, m), axis=1)[:, ::-1][:, :2]

    def bot(a: Any, k: int) -> Any:
        if nan_last:
            return mink(a, k, axis=1)
        m = np.asarray(a, float)
        return np.sort(np.where(np.isnan(m), -np.inf, m), axis=1)[:, :2]

    sy = np.zeros((fpt.shape[0], 8))
    for i, (off, on) in enumerate([(2, 0), (7, 3), (11, 9), (3, 0), (5, 0), (11, 3)]):
        sy[:, i] = factor * (top(fpt[:, off, :], 2)[:, 1] - bot(fpt[:, on, :], 2)[:, 1])
    rrm = factor * np.diff(mch[:, 5])
    rrm = np.append(rrm, rrm[-1] if rrm.size else np.nan)
    sy[:, 6] = 1000.0 * (sy[:, 5] / 1000.0 + 0.154 * (1.0 - 0.001 * rrm))
    sy[:, 7] = rrm
    return lw, sy


def _run(g: dict[str, Any], **k: Any) -> dict[str, Any | None]:
    """Return one array per observable, or ``None`` for a part that threw (e.g. dropping the
    ``> N`` clamp lets an out-of-range index crash the amplitude read -- that crash IS the
    divergence and counts as a move)."""
    cell = [g["FPT_Cell"][:, :, i].astype(float) for i in range(g["FPT_Cell"].shape[2])]
    sig = g["signal"].astype(float)
    mc = g["FPT_MultiChannel"].astype(float)
    fs = float(g["fs"].reshape(-1)[0])
    try:
        amp: Any | None = _amp(
            cell,
            sig,
            lo_clamp=k.get("lo_clamp", True),
            hi_clamp=k.get("hi_clamp", True),
            p_col=k.get("p_col", 1),
        )
    except (IndexError, ValueError):
        amp = None
    try:
        lw: Any | None
        sy: Any | None
        lw, sy = _interval(
            cell,
            mc,
            fs,
            factor=k.get("factor", 2.0) if not k.get("real_fs") else 1000.0 / fs,
            nan_mask=k.get("nan_mask", True),
            nan_last=k.get("nan_last", True),
        )
    except (IndexError, ValueError):
        lw = sy = None
    return {"amp": amp, "intv_lw": lw, "intv_sync": sy}


SABOTAGES: list[tuple[str, dict[str, Any]]] = [
    ("B25 repaired (real 1000/fs factor)", {"real_fs": True}),
    ("amp: drop the <=0 -> 1 clamp", {"lo_clamp": False}),
    ("amp: drop the > N -> N clamp", {"hi_clamp": False}),
    ("amp: read P from col 1 not col 2", {"p_col": 0}),
    ("interval: drop the < 5 -> NaN mask", {"nan_mask": False}),
    ("interval: maxk/mink NaN-first", {"nan_last": False}),
]


def _fixtures() -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    for root in (S10, S10_FULL):
        for p in sorted(root.glob("sweep__*.npz")):
            with np.load(p, allow_pickle=False) as z:
                out.append((p.stem, {k: z[k] for k in z.files}))
    return out


def _differs(a: Any, b: Any) -> bool:
    if a is None:  # the port threw where MATLAB produced a value -- a divergence
        return True
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=1e-9, equal_nan=True)


def main() -> int:
    fixtures = _fixtures()
    if not fixtures:
        print(f"no stage10 goldens under {S10} / {S10_FULL} -- run `make goldens`")
        return 1

    # Baseline: the unflagged reimplementation MUST reproduce every golden, or nothing below means
    # anything (E11/E21: a gate whose own baseline is wrong is a gate that cannot fail).
    bad = [name for name, g in fixtures for k in OBSERVABLES if _differs(_run(g)[k], g[k])]
    if bad:
        print(f"BASELINE NOT GREEN on {len(bad)} fixture-observables, e.g. {bad[:3]} -- fix first.")
        return 1
    print(f"sabotage_stage10: {len(fixtures)} fixtures, baseline green on all three observables\n")

    width = max(len(n) for n, _ in SABOTAGES)
    header = " " * (width + 2) + "  ".join(f"{o:>10s}" for o in OBSERVABLES)
    print(header)
    print("-" * len(header))
    for name, flags in SABOTAGES:
        moved = {o: 0 for o in OBSERVABLES}
        for _stem, g in fixtures:
            out = _run(g, **flags)
            for o in OBSERVABLES:
                if _differs(out[o], g[o]):
                    moved[o] += 1
        cells = "  ".join(f"{moved[o]:>10d}" if moved[o] else f"{'.':>10s}" for o in OBSERVABLES)
        blind = " <- BLIND" if not any(moved.values()) else ""
        print(f"{name:<{width}}  {cells}{blind}")

    print(
        "\nA row of all '.' is a DOCUMENTED BLINDNESS, not a pass. Note that 'B25 repaired' moves\n"
        "only the non-500 Hz fixtures: at 500 Hz the 2.* factor is already correct, so the bug is\n"
        "invisible there -- which is exactly why B25 shipped unnoticed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
