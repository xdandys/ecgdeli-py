#!/usr/bin/env python3
"""Filter, annotate, and visualise a 12-lead ECG with the public :mod:`ecgdeli` API.

A Python port of the toolbox's own ``Annotate_ExampleECG.m``, using **only** the public API. It

1. filters a 12-lead record,
2. delineates every lead (P, QRS, T),
3. draws the three figures the MATLAB script draws, and
4. classifies the P-wave morphology.

The figures index the signal *directly* with the 0-based facade FPT positions -- there is no
``+1`` / ``-1`` anywhere, which is the whole point of the 0-based API (D4).

By default it runs on ECGdeli's own bundled record, plotting **lead II** -- the clean standard
rhythm lead. The MATLAB original instead plots lead index 2 (lead III) while naming the variable
``FPT_LeadI``; that mislabelling is defect **B28**, and ``--lead 2`` reproduces it exactly.
``--signal`` accepts any ``.npz`` / ``.mat`` record, e.g. a cardiologist-delineated LUDB one::

    # the clean default: writes examples/annotated_ecg.png (bundled record, lead II)
    uv run --extra examples python examples/annotate_example_ecg.py

    # reproduce Annotate_ExampleECG.m's figure exactly (lead III, B28)
    uv run --extra examples python examples/annotate_example_ecg.py --lead 2

    # a different, cardiologist-delineated record from the committed oracle corpus
    uv run --extra examples python examples/annotate_example_ecg.py \\
        --signal tests/goldens/oracle/ludb__data_1/matlab.npz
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

# ECGdeli's own bundled example record (12-lead, 1000 Hz), vendored under examples/data -- always
# present, so the example runs straight from a checkout with no corpus download.
_DEFAULT_SIGNAL = _REPO_ROOT / "examples" / "data" / "s0273lre_signal.mat"

# Standard 12-lead order, for readable titles. A record with a different order still works; only
# the labels would be off.
_LEAD_NAMES = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")

# The three fiducial groups figure 2 draws, as (label, colour, (on, peak, off)) with the MATLAB
# colours (green/red/blue). The peak is drawn as a dot; the on/off pair as dashed vlines.
_GROUPS = (
    ("P", "tab:green", (Wave.P_ON, Wave.P_PEAK, Wave.P_OFF)),
    ("QRS", "tab:red", (Wave.QRS_ON, Wave.R_PEAK, Wave.QRS_OFF)),
    ("T", "tab:blue", (Wave.T_ON, Wave.T_PEAK, Wave.T_OFF)),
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
        "--out",
        type=Path,
        default=_REPO_ROOT / "examples" / "annotated_ecg.png",
        help="path for the annotated-ECG PNG, figure 2 (default: examples/annotated_ecg.png)",
    )
    p.add_argument(
        "--show", action="store_true", help="also display all three figures in a window"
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


def _positions(lead: ecgdeli.FPT, wave: Wave, stop: int) -> np.ndarray:
    """Valid 0-based sample positions of ``wave`` that fall within the first ``stop`` samples."""
    col = int(wave)
    pos = lead.positions[:, col]  # (n_beats,), MISSING where the wave is absent
    return pos[lead.valid[:, col] & (pos < stop)]


def _draw_fiducials(  # type: ignore[no-untyped-def]
    ax, lead: ecgdeli.FPT, signal: np.ndarray, fs: float, stop: int
) -> None:
    """Overlay P/QRS/T fiducials on ``signal``, ecg-kit style: the peak as a coloured dot, the
    on/off pair as dashed vlines in the same hue. Positions index ``signal`` directly (0-based
    facade, no +1/-1), scaled to seconds for the time axis."""
    for label, colour, (on, peak, off) in _GROUPS:
        pk = _positions(lead, peak, stop)
        ax.plot(pk / fs, signal[pk], "o", color=colour, ms=6, label=f"{label} peak", zorder=3)
        for boundary in (on, off):
            for m in _positions(lead, boundary, stop):
                ax.axvline(m / fs, color=colour, ls="--", lw=1.0, alpha=0.8, zorder=2)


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
    if not args.show:
        matplotlib.use("Agg")  # headless: render figure 2 straight to a file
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

    # --- Figure 2: one lead with its P/QRS/T fiducials, ecg-kit style ----------------------
    # A gray ECG trace over a time axis, peaks as coloured dots, on/off boundaries as dashed
    # vertical lines in the same hue. Zoom to the first few seconds so the marks stay legible
    # on a long record; every beat is still annotated (and all of them feed figure 3).
    stop = min(int(6 * fs), filtered.shape[0])
    lead_sig = filtered[:, args.lead]
    t = np.arange(stop) / fs
    fig2, ax = plt.subplots(figsize=(12, 4))
    label = f"ECG ({_lead_label(args.lead)})"
    ax.plot(t, lead_sig[:stop], color="0.3", lw=0.8, label=label, zorder=1)
    _draw_fiducials(ax, ann.leads[args.lead], lead_sig, fs, stop)
    ax.set_title("ECGdeli delineation — peaks (dots) and on/off boundaries (dashed)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("amplitude (mV)")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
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
    # Only figure 2 (the annotated ECG) is written to a PNG, like ecg-kit-py's example. The
    # cascade and R-amplitude figures are still drawn, but shown only with --show.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig2.savefig(args.out, dpi=120)
    print(f"wrote {args.out}")
    if args.show:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
