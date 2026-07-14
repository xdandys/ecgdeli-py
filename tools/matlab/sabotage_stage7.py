"""Gate C -- would Stage 7's gates have caught the port being wrong?

The port was exact on the first run, on all 1849 corpus lead-records, for the fourth stage
running. That proves the *code* is right. It proves nothing at all about whether the **gates**
would have caught it being wrong -- and this project has now shipped six gates that could not
fail (E11, E14, E17, E21, E24, E29). Stage 6's lesson, verbatim: *ask what a checkpoint
cannot move, before trusting what it can.*

So: break one thing, re-run every gate, count the lead-records that go red. A sabotage that
moves **nothing** is a documented blindness, not a pass -- and the two most important rows of
the table below are exactly those.

Run: ``uv run python tools/matlab/sabotage_stage7.py``   (~20 s per row, 1849 leads each)
Output is committed to ``porting/PARITY.md``.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from ecgdeli._matlab.processing import _shared  # noqa: E402
from ecgdeli._matlab.processing import t_detection as T  # noqa: E402, N812

DEEP = REPO / "tests" / "goldens" / "full" / "deep"
TAGS = ("wavelet", "tpos", "isopos_raw", "isopos", "mpsp", "ttype", "tpeak", "delineate", "exit")

#: The gates, in pipeline order. Each is one banked checkpoint variable.
GATES = (
    "signal",
    "Dx",
    "TPOS_vector",
    "isoPosition",
    "T_type",
    "TPEAK_vector",
    "TON_vector",
    "TOFF_vector",
    "FPT[9:12]",
)


# --------------------------------------------------------------------------------------
# The sabotages. Each swaps ONE thing for a plausible-but-wrong twin.
#
# Two flavours:
#   * a replicated MATLAB defect, repaired  -- does any gate notice the bug is gone?
#   * a compat primitive, spelled naively   -- does any gate notice MATLAB's semantics?
# --------------------------------------------------------------------------------------


@contextmanager
def sabotage(name: str) -> Iterator[None]:
    saved: dict[str, Any] = {}

    def patch(mod: Any, attr: str, value: Any) -> None:
        saved[f"{mod.__name__}.{attr}"] = (mod, attr, getattr(mod, attr))
        setattr(mod, attr, value)

    # -- the replicated defects, each repaired in isolation ------------------------------
    if name == "B9  MP/SP loop counter":
        patch(T, "_b9_use_selection", lambda: True)
    elif name == "B11 the missing -1 (30 sites)":
        patch(T, "_b11_off", lambda: 1)
    elif name == "B12 dead search bound":
        # There is no "fix" to apply -- the `find` at `:120` is provably empty. The nearest
        # well-defined alternative is `:118`'s fixed 0.4 s window. If no gate moves, the branch
        # is not merely dead, it is UNOBSERVABLE, and PARITY must say so rather than implying
        # the 1849-lead sweep constrains it.
        patch(T, "_B12_USE_FIXED_WINDOW", True)
    elif name == "B13 stale zerocrossings":
        patch(T, "_b13_clear_zerocrossings", lambda: True)
    elif name == "B15 hardcoded Dx(...,5)":
        patch(T, "_b15_column", lambda lvl: lvl)
    elif name == "B19 isoPosition(1)=[]":
        patch(T, "_b19_keep_length", lambda: True)
    elif name == "B23 pre-trim length test":
        patch(T, "_b23_test_after_trim", lambda: True)

    # -- the compat primitives, spelled the naive NumPy way -------------------------------
    elif name == "mround -> banker's":
        patch(T, "mround", np.round)
    elif name == "mstd -> ddof=0":
        patch(T, "mstd", lambda x, axis=None: np.std(np.asarray(x, float), axis=axis))
    elif name == "mquantile -> linear":
        patch(
            T,
            "mquantile",
            lambda x, p: (
                float(np.quantile(np.asarray(x, float), p))
                if np.asarray(x, float).size
                else float("nan")
            ),
        )
    elif name == "mmedian -> np.median":
        patch(
            T,
            "mmedian",
            lambda x, axis=None: (
                float(np.median(np.asarray(x, float)))
                if np.asarray(x, float).size
                else float("nan")
            ),
        )
    elif name == "mnanmean -> np.mean":
        patch(T, "mnanmean", lambda x: float(np.mean(np.asarray(x, float))))
    elif name == "mfindpeaks -> scipy midpoint":
        import scipy.signal as sps

        def naive(x: Any) -> tuple[Any, Any]:
            v = np.asarray(x, float).ravel()
            pk, _ = sps.find_peaks(v)  # SciPy's plateau MIDPOINT, not MATLAB's first index
            return v[pk], (pk + 1).astype(np.intp)

        patch(T, "mfindpeaks", naive)
    elif name == "argsort_stable -> unstable":
        patch(T, "argsort_stable", lambda x: np.argsort(np.asarray(x, float), kind="quicksort"))
    elif name == "poincare * 1/sqrt(2)":
        rot = np.array([[1.0, -1.0], [1.0, 1.0]])
        patch(
            _shared,
            "poincare_score",
            lambda X, index=slice(None): ((X - X[index].mean(axis=0)) * (1.0 / np.sqrt(2.0))) @ rot,
        )
        patch(T, "poincare_score", _shared.poincare_score)

    # -- structural slips a "tidy" port would make ---------------------------------------
    elif name == "TOFF_vector zero-init":
        # `:394` inits with NaN, so `:508`'s nanmean is a PREFIX mean. Zeros make it a mean
        # over the whole array -- the exact mistake the PORTING-PLAN's own §7 text invites.
        patch(T, "_TOFF_INIT", 0.0)
    elif name == "baseline pass 2 from signal":
        # `:71` feeds `baseline` back into itself. Passing `signal` is the obvious reading.
        patch(T, "_BASELINE2_FROM_SIGNAL", True)
    else:
        raise SystemExit(f"unknown sabotage {name!r}")

    try:
        yield
    finally:
        for mod, attr, old in saved.values():
            setattr(mod, attr, old)


SABOTAGES = (
    "B9  MP/SP loop counter",
    "B11 the missing -1 (30 sites)",
    "B12 dead search bound",
    "B13 stale zerocrossings",
    "B15 hardcoded Dx(...,5)",
    "B19 isoPosition(1)=[]",
    "B23 pre-trim length test",
    "mround -> banker's",
    "mstd -> ddof=0",
    "mquantile -> linear",
    "mmedian -> np.median",
    "mnanmean -> np.mean",
    "mfindpeaks -> scipy midpoint",
    "argsort_stable -> unstable",
    "poincare * 1/sqrt(2)",
    "TOFF_vector zero-init",
    "baseline pass 2 from signal",
)


# --------------------------------------------------------------------------------------


def _leads() -> list[Path]:
    out = []
    for rec in sorted(p for p in DEEP.iterdir() if p.is_dir()):
        for lead in sorted(rec.glob("lead*")):
            if (lead / "T_Detection" / "T_Detection__exit.npz").exists():
                out.append(lead)
    return out


def _run_one(lead: Path) -> dict[str, bool]:
    """Run every stage on one lead and report which gates are RED."""
    d = lead / "T_Detection"
    g = {t: np.load(d / f"T_Detection__{t}.npz") for t in TAGS}
    sig = np.asarray(g["wavelet"]["signal_prefiltered"], dtype=np.float64).ravel()
    fs = float(np.asarray(g["exit"]["samplerate"]).ravel()[0])
    fo = np.asarray(g["exit"]["FPT"], dtype=np.float64)
    fi = fo.copy()
    fi[:, 8:12] = 0.0
    n = fi.shape[0]

    red = dict.fromkeys(GATES, False)
    try:
        s_f, s_pre, iv = T._prefilter(sig, fs, fi)
        Dx, lvl = T._wavelet(s_f, fs)
        TPOS, RR, nxt = T._tpos(Dx, lvl, fi, fs, s_f.size, n)
        iso = T._repair_isoline(T._isoline(Dx, fi, fs, nxt, n))
        tt = T._t_type(Dx, s_f, fi, TPOS, lvl, fs, nxt, n)
        TPEAK = T._tpeak(Dx, s_f, s_pre, fi, TPOS, iso, iv, tt, lvl, fs, RR, nxt, n)
        TON, TOFF = T._delineate(Dx, s_f, s_pre, fi, TPEAK, iso, iv, lvl, fs, nxt, n)
        out = T._place_l_point(fi.copy(), TON, TPEAK, TOFF)
    except Exception:
        # A sabotage that CRASHES is caught by every gate; that is a red row, not an error.
        return dict.fromkeys(GATES, True)

    def neq(a: Any, b: Any, exact: bool = True) -> bool:
        x = np.asarray(a, dtype=np.float64).ravel()
        y = np.asarray(b, dtype=np.float64).ravel()
        if x.shape != y.shape:
            return True
        if exact:
            return not bool(np.array_equal(x, y, equal_nan=True))
        # ATOL_T_CHAIN (see tests/test_t_detection.py): the five-filter composition that
        # produces T's input drifts to 2.9e-11 worst-case across the corpus. Integers stay
        # exact; only these two float arrays need the loosened bound.
        return not bool(np.allclose(x, y, rtol=1e-9, atol=1e-10, equal_nan=True))

    red["signal"] = neq(s_f, g["wavelet"]["signal"], exact=False)
    red["Dx"] = neq(Dx, g["wavelet"]["Dx"], exact=False)
    red["TPOS_vector"] = neq(TPOS, g["tpos"]["TPOS_vector"])
    red["isoPosition"] = neq(iso, g["isopos"]["isoPosition"])
    want_tt = float(np.asarray(g["ttype"]["T_type"]).ravel()[0])
    red["T_type"] = not (tt == want_tt or (np.isnan(tt) and np.isnan(want_tt)))
    red["TPEAK_vector"] = neq(TPEAK, g["tpeak"]["TPEAK_vector"])
    red["TON_vector"] = neq(TON, g["delineate"]["TON_vector"])
    red["TOFF_vector"] = neq(TOFF, g["delineate"]["TOFF_vector"])
    red["FPT[9:12]"] = neq(out[:, 8:12], fo[:, 8:12])
    return red


def gates(leads: list[Path]) -> dict[str, int]:
    tally = dict.fromkeys(GATES, 0)
    for lead in leads:
        for k, v in _run_one(lead).items():
            tally[k] += int(v)
    return tally


def main() -> None:
    leads = _leads()
    print(f"Gate C -- Stage 7. {len(leads)} corpus lead-records per row.\n")

    baseline = gates(leads)
    if any(baseline.values()):
        raise SystemExit(f"the UNSABOTAGED port is not green: {baseline}")
    print("baseline (no sabotage): all gates green on every lead.\n")

    head = "| Sabotage | " + " | ".join(GATES) + " |"
    print(head)
    print("|" + "---|" * (len(GATES) + 1))

    for name in SABOTAGES:
        with sabotage(name):
            t = gates(leads)
        cells = " | ".join("." if t[k] == 0 else str(t[k]) for k in GATES)
        blind = " **BLIND**" if not any(t.values()) else ""
        print(f"| `{name}` | {cells} |{blind}")

    print(
        f"\n`.` = the gate did not move on any of the {len(leads)} lead-records.\n"
        "A row that is entirely `.` is a **documented blindness**, not a pass: nothing in "
        "this stage's Tier-2 gate would notice that change. Those rows are why Group C "
        "(the MATLAB fixtures in tests/goldens/stage7/) exists."
    )


if __name__ == "__main__":
    main()
