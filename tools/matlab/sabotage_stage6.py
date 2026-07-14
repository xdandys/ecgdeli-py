"""Stage 6's Gate C: sabotage each defect in-tree, re-run every gate, print the counts.

The port was exact on the first run, on every corpus lead. That proves the code is right; it
proves nothing at all about whether the GATES would have caught it being wrong. This script
answers that, per (sabotage, gate) pair, and its output is committed to PARITY.md.

Run: `uv run python tools/matlab/sabotage_stage6.py`
"""

# This file exists to reach into other modules and replace their internals with
# plausible-but-wrong twins. `mypy --strict` is right that that is not something a library
# should do, and wrong that this is a library -- so the three error codes it raises for
# exactly that act are waived here, and nowhere else. Every other strict check still applies.
# mypy: disable-error-code="attr-defined, assignment, return-value"

from __future__ import annotations

import glob
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

import ecgdeli._matlab.processing.remove_pqrs as pqrs_mod
import ecgdeli._matlab.processing.remove_qrs_single as single_mod
import ecgdeli._matlab.processing.remove_qrst as qrst_mod
from ecgdeli._matlab.filtering import ECG_Baseline_Removal, ECG_High_Low_Filter

DEEP = "tests/goldens/full/deep"
SWEEP = "tests/goldens/full/stage6"
ROT = np.array([[1.0, -1.0], [1.0, 1.0]])

# Keep the composition gate to a subset: it runs a Butterworth filtfilt plus two median
# baseline passes per lead, and the point is the RED/BLIND verdict, not the exact count.
COMP_LEADS = 60


# ------------------------------------------------------------------------- the sabotages


@contextmanager
def sabotage(name: str) -> Iterator[None]:
    """Swap one thing for its plausible-but-wrong twin, then put it back."""
    orig: dict[str, Any] = {}
    try:
        if name == "none":
            pass

        elif name == "poincare_multiply":
            # E27. The "simplification" that reads as free and is not.
            orig["p"] = qrst_mod.poincare_score
            qrst_mod.poincare_score = lambda X, index=slice(None): (
                ((X - X[index].mean(axis=0)) * (1 / np.sqrt(2.0))) @ ROT
            )

        elif name == "qrst_rightclip_this_beat":
            # `:110` reads FPT(i+1,6). Read this beat's R instead -- the natural misreading.
            orig["src"] = qrst_mod.Remove_QRST
            qrst_mod.Remove_QRST = _qrst_variant(right_clip_next=False)

        elif name == "qrst_leftclip_lt":
            # `:104` tests `<= 1`; both siblings test `< 1`. Unify them.
            orig["src"] = qrst_mod.Remove_QRST
            qrst_mod.Remove_QRST = _qrst_variant(left_clip_le=False)

        elif name == "qrst_loop_all_beats":
            # `:99` stops one beat short. "Fix" it.
            orig["src"] = qrst_mod.Remove_QRST
            qrst_mod.Remove_QRST = _qrst_variant(loop_all=True)

        elif name == "pqrs_span_7":
            orig["s"] = pqrs_mod._SIGMOID_SPAN
            pqrs_mod._SIGMOID_SPAN = 7.0

        elif name == "pqrs_no_baseline":
            orig["b"] = pqrs_mod.ECG_Baseline_Removal
            pqrs_mod.ECG_Baseline_Removal = lambda s, fs, w, o: (
                s,
                np.zeros_like(np.ravel(s)),
            )

        elif name == "single_span_6":
            orig["s"] = single_mod._SIGMOID_SPAN
            single_mod._SIGMOID_SPAN = 6.0

        elif name == "mround_banker":
            # The compat primitive the whole project is built on.
            for m in (qrst_mod, pqrs_mod, single_mod):
                orig[f"r{id(m)}"] = m.mround
                m.mround = np.round

        elif name == "mstd_ddof0":
            orig["s"] = qrst_mod.mstd
            qrst_mod.mstd = lambda x, axis=None: np.std(x, axis=axis)

        elif name == "mmin2_naive":
            # NumPy's min, which PROPAGATES NaN where MATLAB omits it.
            orig["m"] = qrst_mod.mmin2
            qrst_mod.mmin2 = lambda a, b: float(np.minimum(a, b))
        else:
            raise ValueError(name)
        yield
    finally:
        if name == "poincare_multiply":
            qrst_mod.poincare_score = orig["p"]
        elif name in ("qrst_rightclip_this_beat", "qrst_leftclip_lt", "qrst_loop_all_beats"):
            qrst_mod.Remove_QRST = orig["src"]
        elif name == "pqrs_span_7":
            pqrs_mod._SIGMOID_SPAN = orig["s"]
        elif name == "pqrs_no_baseline":
            pqrs_mod.ECG_Baseline_Removal = orig["b"]
        elif name == "single_span_6":
            single_mod._SIGMOID_SPAN = orig["s"]
        elif name == "mround_banker":
            for m in (qrst_mod, pqrs_mod, single_mod):
                m.mround = orig[f"r{id(m)}"]
        elif name == "mstd_ddof0":
            qrst_mod.mstd = orig["s"]
        elif name == "mmin2_naive":
            qrst_mod.mmin2 = orig["m"]


def _qrst_variant(
    *, right_clip_next: bool = True, left_clip_le: bool = True, loop_all: bool = False
) -> Callable[..., Any]:
    """A Remove_QRST whose three window decisions can each be individually broken."""
    real = qrst_mod.Remove_QRST

    def variant(signal: Any, samplerate: float, FPT: Any) -> Any:
        sig = np.asarray(signal).ravel()
        fpt = np.asarray(FPT, dtype=np.float64)
        _, perc = real(signal, samplerate, FPT)  # perc is not what we are breaking
        sig_killed = np.array(sig, copy=True)
        n = sig.size
        rpeak = fpt[:, 5]
        RRint = np.diff(rpeak)
        last = fpt.shape[0] if loop_all else fpt.shape[0] - 1
        for i in range(last):
            R = int(rpeak[i])
            L = int(qrst_mod.mround(fpt[i, 5] - fpt[i, 4] + 30e-3 * samplerate))
            Rr = int(qrst_mod.mround((RRint[i] if i < RRint.size else RRint[-1]) * perc))
            clipped = (R - L <= 1) if left_clip_le else (R - L < 1)
            probe = rpeak[i + 1] if (right_clip_next and i + 1 < fpt.shape[0]) else rpeak[i]
            if clipped:
                c = qrst_mod._sigmoid(R + Rr, sig.dtype)
                y1, y2 = sig[0], sig[R + Rr]
                sig_killed[0 : R + Rr] = (y2 - y1) * c + y1
            elif probe + Rr > n:
                c = qrst_mod._sigmoid(n - R + L + 1, sig.dtype)
                y1, y2 = sig[R - L - 2], sig[-1]
                sig_killed[R - L - 1 :] = (y2 - y1) * c + y1
            else:
                c = qrst_mod._sigmoid(1 + Rr + L, sig.dtype)
                y1, y2 = sig[R - L - 2], sig[R + Rr]
                sig_killed[R - L - 1 : R + Rr] = (y2 - y1) * c + y1
        return sig_killed, perc

    return variant


# ------------------------------------------------------------------------------ the gates


def _deep_cases() -> list[tuple[str, dict[str, Any]]]:
    out = []
    for rec in sorted(os.listdir(DEEP)):
        for lead in sorted(glob.glob(f"{DEEP}/{rec}/lead*")):
            p = f"{lead}/P_Detection/P_Detection__exit.npz"
            t = f"{lead}/T_Detection/T_Detection__exit.npz"
            d: dict[str, Any] = {}
            if os.path.exists(p):
                with np.load(p) as z:
                    keys = ("filteredsignal", "FPT", "ant", "replaced_signal", "samplerate")
                    d["p"] = {k: z[k] for k in keys}
            if os.path.exists(t):
                with np.load(t) as z:
                    keys = ("signal_prefiltered", "FPT", "intervalSigmoid", "signal", "samplerate")
                    d["t"] = {k: z[k] for k in keys}
            if d:
                out.append((f"{rec}/{os.path.basename(lead)}", d))
    return out


DEEP_CASES = _deep_cases()
SWEEP_FILES = sorted(glob.glob(f"{SWEEP}/*.npz"))


def gates() -> dict[str, int]:
    """Count RED lead-records per gate."""
    red = dict.fromkeys(COLS, 0)

    for i, (_name, d) in enumerate(DEEP_CASES):
        if "p" in d:
            g = d["p"]
            fpt = np.asarray(g["FPT"], dtype=np.float64)
            if fpt.shape[0] >= 3:
                fs = float(np.asarray(g["samplerate"]).ravel()[0])
                try:
                    got, perc = qrst_mod.Remove_QRST(g["filteredsignal"], fs, fpt)
                    if not np.allclose(got, g["replaced_signal"].ravel(), rtol=1e-9, atol=1e-12):
                        red["qrst_sig"] += 1
                    if perc != float(np.asarray(g["ant"]).ravel()[0]):
                        red["qrst_perc"] += 1
                except Exception:
                    red["qrst_sig"] += 1
                    red["qrst_perc"] += 1
        if "t" in d:
            g = d["t"]
            fs = float(np.asarray(g["samplerate"]).ravel()[0])
            fpt = np.asarray(g["FPT"], dtype=np.float64)
            try:
                rs, isig = pqrs_mod.Remove_PQRS(g["signal_prefiltered"], fs, fpt)
                if not np.array_equal(isig, np.asarray(g["intervalSigmoid"], dtype=np.float64)):
                    red["pqrs_isig"] += 1
                if i < COMP_LEADS:
                    s = np.ravel(ECG_High_Low_Filter(rs, fs, 0.3, 20, "B"))
                    _, bl = ECG_Baseline_Removal(s, fs, 750e-3, 0.75)
                    _, bl = ECG_Baseline_Removal(np.ravel(bl), fs, 2, 0.75)
                    if not np.allclose(s - np.ravel(bl), g["signal"].ravel(), rtol=1e-9, atol=1e-9):
                        red["composition"] += 1
            except Exception:
                red["pqrs_isig"] += 1

    for f in SWEEP_FILES:
        with np.load(f) as z:
            fs = float(np.asarray(z["fs"]).ravel()[0])
            nl = int(np.asarray(z["nleads"]).ravel()[0])
            sig = np.asarray(z["signal"])
            for k in range(1, nl + 1):
                if f"pqrs_replaced_{k:02d}" not in z.files:
                    continue
                fpt = np.asarray(z[f"FPT_{k:02d}"], dtype=np.float64)
                x = sig[:, k - 1]
                try:
                    rs, _ = pqrs_mod.Remove_PQRS(x, fs, fpt)
                    want = z[f"pqrs_replaced_{k:02d}"].ravel()
                    if not np.allclose(rs, want, rtol=1e-9, atol=1e-12):
                        red["pqrs_replaced"] += 1
                except Exception:
                    red["pqrs_replaced"] += 1
                try:
                    r1, _, _ = single_mod.Remove_QRS_single(x, fs, fpt)
                    want = z[f"single_replaced_{k:02d}"].ravel()
                    if not np.allclose(r1, want, rtol=1e-9, atol=1e-12):
                        red["single_replaced"] += 1
                except Exception:
                    red["single_replaced"] += 1
    return red


COLS = ["qrst_sig", "qrst_perc", "pqrs_isig", "pqrs_replaced", "composition", "single_replaced"]

SABOTAGES = [
    "none",
    "poincare_multiply",
    "qrst_rightclip_this_beat",
    "qrst_leftclip_lt",
    "qrst_loop_all_beats",
    "pqrs_span_7",
    "pqrs_no_baseline",
    "single_span_6",
    "mround_banker",
    "mstd_ddof0",
    "mmin2_naive",
]

HEAD = {
    "qrst_sig": "QRST sig(1849)",
    "qrst_perc": "QRST perc(1849)",
    "pqrs_isig": "PQRS isig(1849)",
    "pqrs_replaced": "PQRS repl(1837)",
    "composition": f"compos({COMP_LEADS})",
    "single_replaced": "SINGLE repl(1837)",
}

if __name__ == "__main__":
    print(f"| {'Sabotage':28s} | " + " | ".join(HEAD[c] for c in COLS) + " |")
    print("|" + "-" * 30 + "|" + "|".join("-" * (len(HEAD[c]) + 2) for c in COLS) + "|")
    for s in SABOTAGES:
        with sabotage(s):
            r = gates()
        cells = " | ".join(f"{r[c]:>{len(HEAD[c])}d}" for c in COLS)
        print(f"| {s:28s} | {cells} |")
