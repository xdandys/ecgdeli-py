#!/usr/bin/env python3
"""Filter, annotate, and visualise a 12-lead ECG with the public :mod:`ecgdeli` API.

A Python port of the toolbox's own ``Annotate_ExampleECG.m``, using **only** the public API. It

1. filters a 12-lead record,
2. delineates every lead (P, QRS, T),
3. draws the three figures the MATLAB script draws, and
4. classifies the P-wave morphology.

The figures index the signal *directly* with the 0-based facade FPT positions -- there is no
``+1`` / ``-1`` anywhere, which is the whole point of the 0-based API (PORTING-PLAN D4).

By default it runs on ECGdeli's own bundled record, plotting **lead II** -- the clean standard
rhythm lead. The MATLAB original instead plots lead index 2 (lead III) while naming the variable
``FPT_LeadI``; that mislabelling is defect **B28**, and ``--lead 2`` reproduces it exactly.
``--signal`` accepts any ``.npz`` / ``.mat`` record, e.g. a cardiologist-delineated LUDB one::

    # the clean default (bundled record, lead II)
    uv run --extra examples python examples/annotate_example_ecg.py --out figures/

    # reproduce Annotate_ExampleECG.m's figure exactly (lead III, B28)
    uv run --extra examples python examples/annotate_example_ecg.py --lead 2 --out figures/

    # a different, cardiologist-delineated record from the committed oracle corpus
    uv run --extra examples python examples/annotate_example_ecg.py \\
        --signal tests/goldens/oracle/ludb__data_1/matlab.npz --out figures/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import ecgdeli
from ecgdeli import PShape, Wave

_REPO_ROOT = Path(__file__).resolve().parent.parent

# ECGdeli's own bundled example record (12-lead, 1000 Hz), shipped in the submodule -- always
# present, so the example runs straight from a checkout with no corpus download.
_DEFAULT_SIGNAL = _REPO_ROOT / "porting" / "original" / "Example" / "s0273lre_signal.mat"

# Standard 12-lead order, for readable titles. A record with a different order still works; only
# the labels would be off.
_LEAD_NAMES = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")

# The three fiducial groups the example scatters, with the MATLAB colours (green/red/blue).
_GROUPS = (
    ("P wave", "tab:green", (Wave.P_ON, Wave.P_PEAK, Wave.P_OFF)),
    ("QRS complex", "tab:red", (Wave.QRS_ON, Wave.R_PEAK, Wave.QRS_OFF)),
    ("T wave", "tab:blue", (Wave.T_ON, Wave.T_PEAK, Wave.T_OFF)),
)

_LEAD_II = 1
_LEAD_V1 = 6


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--signal", type=Path, default=_DEFAULT_SIGNAL, help="path to a .npz or .mat ECG record"
    )
    p.add_argument(
        "--fs",
        type=float,
        default=1000.0,
        help="sample rate in Hz if the file has none (default 1000)",
    )
    p.add_argument(
        "--lead", type=int, default=_LEAD_II, help="lead to annotate in figure 2 (0-based)"
    )
    p.add_argument(
        "--samples", type=int, default=None, help="use only the first N samples (default: all)"
    )
    p.add_argument(
        "--out", type=Path, default=None, help="directory to save PNGs into (default: show)"
    )
    return p.parse_args()


def _load_signal(path: Path, fs_fallback: float) -> tuple[np.ndarray, float]:
    """Load ``signal`` (and ``fs`` if present) from a ``.npz`` or MATLAB ``.mat`` file."""
    contents = dict(np.load(path)) if path.suffix == ".npz" else loadmat(path)
    signal = np.asarray(contents["signal"], dtype=np.float64)
    fs = float(np.ravel(contents["fs"])[0]) if "fs" in contents else fs_fallback
    return signal, fs


def _lead_label(lead: int) -> str:
    name = f" ({_LEAD_NAMES[lead]})" if 0 <= lead < len(_LEAD_NAMES) else ""
    return f"lead index {lead}{name}"


def _fiducial_scatter(ax, lead: ecgdeli.FPT, signal: np.ndarray) -> None:  # type: ignore[no-untyped-def]
    """Scatter P/QRS/T fiducials onto ``signal``, indexing it directly with 0-based positions."""
    for label, colour, waves in _GROUPS:
        cols = [int(w) for w in waves]
        positions = lead.positions[:, cols]  # (n_beats, 3), MISSING where absent
        # Detected, and within this signal: the last beat's T offset routinely runs a few
        # samples past the end of a record (see FPT.amplitudes), so guard before indexing.
        keep = lead.valid[:, cols] & (positions < signal.size)
        idx = positions[keep]  # 1-D, real 0-based sample indices -- index directly, no shift
        ax.scatter(idx, signal[idx], s=30, c=colour, label=label, zorder=3)


def main() -> int:
    args = _parse_args()

    try:
        import matplotlib
    except ImportError:
        print(
            "This example needs matplotlib. Install it with: pip install 'ecgdeli[examples]'",
            file=sys.stderr,
        )
        return 1
    if args.out is not None:
        matplotlib.use("Agg")  # headless: render straight to files
    import matplotlib.pyplot as plt

    if not args.signal.exists():
        print(f"signal not found: {args.signal}", file=sys.stderr)
        return 1
    raw, fs = _load_signal(args.signal, args.fs)
    if args.samples is not None:
        raw = raw[: args.samples]
    print(
        f"loaded {raw.shape[0]} samples x {raw.shape[1]} leads @ {fs:g} Hz from {args.signal.name}"
    )

    # --- Figure 1: the filtering stages, lead I (index 0), first ~5 s -----------------------
    # This is NOT one linear cascade. Baseline removal is a *side-branch*: the MATLAB example
    # plots it but feeds the annotator the frequency-filtered path instead. That path is the
    # real chain -- band-pass -> notch -> isoline -- built up stage by stage below (each line
    # consumes the previous one). Running it in a single call is exactly filter_ecg(raw, fs).
    baseline = ecgdeli.remove_baseline(raw, fs)  # side-branch: plotted, not fed onward
    bandpassed = ecgdeli.bandpass_filter(raw, fs)  # raw -> band-pass
    notched = ecgdeli.notch_filter(bandpassed, fs)  #     -> notch
    filtered = ecgdeli.correct_isoline(notched)  #     -> isoline  (== filter_ecg(raw, fs))

    span = slice(0, min(int(5 * fs), raw.shape[0]))
    fig1, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    panels = (
        ("Unfiltered lead I", raw),
        ("Baseline removal (side-branch)", baseline),
        ("Band-pass + notch", notched),
        ("Isoline correction", filtered),
    )
    for ax, (title, sig) in zip(axes, panels, strict=True):
        ax.plot(sig[span, 0], lw=1.0)
        ax.set_title(title)
        ax.set_xlabel("samples")
    axes[0].set_ylabel("voltage in mV")
    fig1.tight_layout()

    # --- Annotate on the filtered signal ---------------------------------------------------
    ann = ecgdeli.annotate(filtered, fs)
    print(ann)

    # --- Figure 2: one lead with its P/QRS/T fiducials -------------------------------------
    fig2, ax = plt.subplots(figsize=(14, 4))
    ax.plot(filtered[:, args.lead], lw=0.9, c="0.4", label="ECG signal", zorder=1)
    _fiducial_scatter(ax, ann.leads[args.lead], filtered[:, args.lead])
    # Zoom to the first few seconds so the fiducials stay legible on a long record; all beats
    # are still annotated (and all of them feed figure 3).
    ax.set_xlim(0, min(int(6 * fs), filtered.shape[0]))
    ax.set_title(f"Annotated ECG ({_lead_label(args.lead)})")
    ax.set_xlabel("samples")
    ax.set_ylabel("voltage in mV")
    ax.legend(loc="upper right")
    fig2.tight_layout()

    # --- Figure 3: R-peak amplitude across beats, leads II and V1 --------------------------
    beats = np.arange(ann.n_beats)
    r_ii = ann.leads[_LEAD_II].amplitudes(filtered[:, _LEAD_II])[:, Wave.R_PEAK]
    r_v1 = ann.leads[_LEAD_V1].amplitudes(filtered[:, _LEAD_V1])[:, Wave.R_PEAK]
    fig3, ax = plt.subplots(figsize=(9, 4))
    ax.scatter(beats, r_ii, marker="+", c="tab:red", label="R amplitude in II")
    ax.scatter(
        beats, r_v1, marker="o", facecolors="none", edgecolors="tab:red", label="R amplitude in V1"
    )
    ax.set_title("R-peak amplitude per beat")
    ax.set_xlabel("beat ID")
    ax.set_ylabel("R peak amplitude in mV")
    ax.legend()
    fig3.tight_layout()

    # --- P-wave morphology (on the RAW signal, as in the example) --------------------------
    morph = ecgdeli.p_morphology(raw, fs, ann)
    print("\nDominant P-wave morphology per lead:")
    for lead in range(morph.labels.shape[1]):
        column = morph.labels[:, lead]
        values, counts = np.unique(column, return_counts=True)
        dominant = int(values[int(np.argmax(counts))])
        print(f"  {_lead_label(lead):18s}: {PShape(dominant).name}")

    # --- Output ----------------------------------------------------------------------------
    figures = {"cascade": fig1, "annotated": fig2, "r_amplitude": fig3}
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, fig in figures.items():
            path = args.out / f"{name}.png"
            fig.savefig(path, dpi=120)
            print(f"wrote {path}")
    else:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
