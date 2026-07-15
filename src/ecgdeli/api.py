"""The user-facing API: filter, annotate, and read fiducials -- all 0-based (D3/D4).

This is the one module allowed to bridge both worlds. It calls the 1-based ``_matlab/``
transliteration and hands back the 0-based :class:`~ecgdeli.fpt.FPT` facade, so nothing a
caller touches here is ever 1-based and no fiducial position is ever a raw ``-1``. The
transliteration stays sealed behind :mod:`ecgdeli._matlab`; ``tests/test_architecture.py``
lists ``ecgdeli.api`` among the modules ``_matlab/`` may not import back.

The surface is a small layered toolkit rather than one do-everything call:

* **filter primitives** -- :func:`remove_baseline`, :func:`bandpass_filter`,
  :func:`notch_filter`, :func:`correct_isoline`. Each is ``signal -> signal``, same shape.
* **a batteries-included preset** -- :func:`filter_ecg`, the exact chain the ECGdeli example
  feeds its annotator.
* **annotation** -- :func:`annotate` returning a rich :class:`Annotation`, and
  :func:`p_morphology` returning :class:`PMorphology`.

Signal orientation, stated once and enforced by :func:`_as_signal`: **samples are rows, leads
are columns.** A 1-D array is a single lead. The MATLAB core silently treats a leads-by-samples
matrix as a very short recording; the facade instead raises and tells you to transpose.

Every function respects the active :func:`ecgdeli.set_fidelity` mode, because it flows straight
through to the mode-sensitive core.
"""

from __future__ import annotations

import contextlib
import io
from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

import numpy as np
import numpy.typing as npt

from ecgdeli._matlab.filtering import (
    ECG_Baseline_Removal,
    ECG_High_Low_Filter,
    Isoline_Correction,
    Notch_Filter,
)
from ecgdeli._matlab.processing import Annotate_ECG_Multi, Get_P_Morphology
from ecgdeli.compat import F64
from ecgdeli.fpt import FPT, Intervals

__all__ = [
    "Annotation",
    "PMorphology",
    "PShape",
    "Waves",
    "annotate",
    "bandpass_filter",
    "correct_isoline",
    "filter_ecg",
    "notch_filter",
    "p_morphology",
    "remove_baseline",
]

#: The eight process flags of ``Annotate_ECG_Multi.m:89-92``, verbatim and case-sensitive.
Waves = Literal["all", "PQRST", "QRS", "PQRS", "QRST", "P", "T", "PT"]

_WAVES: tuple[Waves, ...] = ("all", "PQRST", "QRS", "PQRS", "QRST", "P", "T", "PT")


def _as_signal(signal: npt.ArrayLike) -> F64:
    """Coerce to ``float64`` and enforce the samples-by-leads orientation.

    Raises:
        ValueError: for a >2-D array, or a 2-D array with more columns than rows -- which is
            a leads-by-samples matrix a caller forgot to transpose (an ECG always has far more
            samples than leads). The MATLAB core would annotate it as a handful of samples; we
            refuse it loudly instead.
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim not in (1, 2):
        raise ValueError(
            f"signal must be 1-D (one lead) or 2-D (samples x leads); got {sig.ndim}-D"
        )
    if sig.ndim == 2 and sig.shape[1] > sig.shape[0]:
        raise ValueError(
            f"signal is {sig.shape} -- more leads than samples. ecgdeli expects samples x "
            "leads; if your array is leads x samples, pass signal.T."
        )
    return sig


def _restore(out: npt.ArrayLike, was_1d: bool) -> F64:
    """Match the primitive's output shape to its input: a 1-D lead stays 1-D."""
    arr = np.asarray(out, dtype=np.float64)
    return arr.reshape(-1) if was_1d else arr


@contextlib.contextmanager
def _maybe_quiet(verbose: bool) -> Iterator[None]:
    """Swallow the detectors' ported ``disp`` chatter unless the caller asked to see it.

    ``P_Detection`` and friends faithfully reproduce MATLAB's "Detecting P Waves..." / "Done"
    prints. That is correct for the parity core and noise for an API, so it is off by default.
    """
    if verbose:
        yield
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            yield


# --------------------------------------------------------------------------- filtering


def remove_baseline(
    signal: npt.ArrayLike, fs: float, *, window: float = 1.0, overlap: float = 0.5
) -> F64:
    """Remove baseline wander with a sliding-median estimate (``ECG_Baseline_Removal.m``).

    Args:
        signal: samples x leads; a 1-D array is one lead.
        fs: sampling rate in Hz.
        window: median window length in **seconds**.
        overlap: window overlap, a fraction in ``[0, 1]``.

    Returns:
        The wander-subtracted signal, same shape as the input. (The estimated baseline is the
        function's second MATLAB output and is dropped here; reach into
        ``ecgdeli._matlab.filtering`` if you need it.)
    """
    sig = _as_signal(signal)
    filtered, _baseline = ECG_Baseline_Removal(sig, fs, window, overlap)
    return _restore(filtered, sig.ndim == 1)


def bandpass_filter(
    signal: npt.ArrayLike, fs: float, *, low: float = 1.0, high: float = 40.0
) -> F64:
    """Band-pass by a high-pass then a low-pass Butterworth (``ECG_High_Low_Filter.m``).

    This is a high-pass composed with a low-pass, not a single band-pass design, so isoline
    correction runs once inside each sub-filter -- a faithful quirk of the source. The exotic
    ``'Gauss'`` / ``'Smooth'`` kernels (and their B29 defect) are left in the parity core.

    Args:
        signal: samples x leads; a 1-D array is one lead.
        fs: sampling rate in Hz.
        low: high-pass corner in Hz (the low edge of the passband).
        high: low-pass corner in Hz (the high edge of the passband).

    Returns:
        The filtered signal, same shape as the input.
    """
    sig = _as_signal(signal)
    return _restore(ECG_High_Low_Filter(sig, fs, low, high), sig.ndim == 1)


def notch_filter(
    signal: npt.ArrayLike, fs: float, *, freq: float = 50.0, width: float = 1.0
) -> F64:
    """Notch out power-line interference (``Notch_Filter.m``).

    Args:
        signal: samples x leads; a 1-D array is one lead.
        fs: sampling rate in Hz.
        freq: notch centre frequency in Hz -- 50 (Europe) or 60 (North America).
        width: notch width in Hz.

    Returns:
        The notched signal, same shape as the input.
    """
    sig = _as_signal(signal)
    return _restore(Notch_Filter(sig, fs, freq, width), sig.ndim == 1)


def correct_isoline(signal: npt.ArrayLike, *, bins: int | None = None) -> F64:
    """Subtract each lead's modal amplitude to sit the isoline on zero (``Isoline_Correction.m``).

    Args:
        signal: samples x leads; a 1-D array is one lead.
        bins: histogram bin count; ``None`` uses the MATLAB default.

    Returns:
        The corrected signal, same shape as the input. (The per-lead offset is a further MATLAB
        output, dropped here.)

    Note:
        The offset is a histogram bin *centre*, not a sample value, so the corrected signal does
        not generally contain an exact zero.
    """
    sig = _as_signal(signal)
    corrected, *_ = Isoline_Correction(sig, bins)
    return _restore(corrected, sig.ndim == 1)


def filter_ecg(
    signal: npt.ArrayLike,
    fs: float,
    *,
    low: float = 1.0,
    high: float = 40.0,
    notch: float | None = 50.0,
    baseline: bool = False,
) -> F64:
    """The standard ECGdeli filter chain: band-pass, notch, isoline correction.

    The defaults reproduce ``Annotate_ExampleECG.m`` exactly -- ``bandpass(1, 40)`` ->
    ``notch(50)`` -> ``isoline`` -- so ``annotate(filter_ecg(raw, fs), fs)`` is the whole
    reference pipeline. Baseline removal is **off by default**: the example plots it but does
    *not* feed it to the annotator, and matching that is what keeps this usable as the annotate
    input. Flip ``baseline=True`` (or call :func:`remove_baseline` yourself for custom window /
    overlap) when you do want it.

    Args:
        signal: samples x leads; a 1-D array is one lead.
        fs: sampling rate in Hz.
        low: high-pass corner in Hz.
        high: low-pass corner in Hz.
        notch: power-line frequency to notch out (50 or 60), or ``None`` to skip the notch.
        baseline: if ``True``, remove baseline wander first (1 s window, 0.5 overlap).

    Returns:
        The filtered signal, same shape as the input.
    """
    sig = _as_signal(signal)
    x: F64 = sig
    if baseline:
        x, _ = ECG_Baseline_Removal(x, fs, 1.0, 0.5)
    x = ECG_High_Low_Filter(x, fs, low, high)
    if notch is not None:
        x = Notch_Filter(x, fs, notch, 1.0)
    x, *_ = Isoline_Correction(x)
    return _restore(x, sig.ndim == 1)


# --------------------------------------------------------------------------- annotation


@dataclass(frozen=True, slots=True, repr=False)
class Annotation:
    """The result of :func:`annotate`: a cross-lead consensus plus one table per lead.

    Attributes:
        consensus: the beat-synchronised, cross-lead consensus FPT (MATLAB's
            ``FPT_MultiChannel``) -- one row per beat, medianed across the leads that saw it.
        leads: the per-lead FPTs (MATLAB's ``FPT_Cell``), row-aligned to ``consensus``.
        fs: the sampling rate the annotation was computed at, in Hz. Kept so interval features
            need not be handed it again.

    Fiducial positions are 0-based; missing detections are unusable as indices (see
    :class:`~ecgdeli.fpt.FPT`). For amplitude/interval features per lead, use the FPT accessors
    directly: ``ann.leads[i].amplitudes(signal[:, i])`` and ``ann.leads[i].intervals(fs)``.
    """

    consensus: FPT
    leads: tuple[FPT, ...]
    fs: float

    @property
    def n_beats(self) -> int:
        """Beats in the consensus table."""
        return len(self.consensus)

    @property
    def n_leads(self) -> int:
        """Number of leads annotated."""
        return len(self.leads)

    def __len__(self) -> int:
        return self.n_beats

    def intervals(self) -> Intervals:
        """Consensus interval features in milliseconds (delegates to :meth:`FPT.intervals`)."""
        return self.consensus.intervals(self.fs)

    def __repr__(self) -> str:
        return f"Annotation({self.n_beats} beats, {self.n_leads} leads, fs={self.fs:g} Hz)"


def annotate(
    signal: npt.ArrayLike,
    fs: float,
    *,
    waves: Waves = "all",
    reference: FPT | None = None,
    verbose: bool = False,
) -> Annotation:
    """Detect P/QRS/T fiducials on every lead and reconcile them (``Annotate_ECG_Multi.m``).

    Args:
        signal: the **filtered** ECG, samples x leads (a 1-D array is one lead). Filter it first
            with :func:`filter_ecg`.
        fs: sampling rate in Hz.
        waves: which waves to delineate -- one of ``"all"`` (default), ``"PQRST"``, ``"QRS"``,
            ``"PQRS"``, ``"QRST"``, ``"P"``, ``"T"``, ``"PT"``. Only the columns of the flagged
            waves are populated; the rest stay "not detected".
        reference: a precomputed consensus FPT. When given, every lead's R peaks are re-checked
            against it (``Check_R_Peaks_Multi``) instead of detected from scratch, and the first
            beat-sync is skipped. Pass an :class:`FPT` so it goes through the safe adapter.
        verbose: let the detectors' MATLAB-style progress prints through (off by default).

    Returns:
        An :class:`Annotation` (0-based).

    Raises:
        ValueError: for an unknown ``waves`` flag, or a mis-oriented signal (see
            :func:`_as_signal`).
        TypeError: if ``reference`` is not an :class:`FPT`.
    """
    if waves not in _WAVES:
        raise ValueError(f"waves must be one of {_WAVES}; got {waves!r}")
    if reference is not None and not isinstance(reference, FPT):
        raise TypeError(
            f"reference must be an ecgdeli.FPT (or None); got {type(reference).__name__}"
        )

    sig = _as_signal(signal)
    extra: tuple[object, ...] = (waves,) if reference is None else (waves, reference.to_matlab())

    with _maybe_quiet(verbose):
        multichannel, cell = Annotate_ECG_Multi(sig, fs, *extra)

    return Annotation(
        consensus=FPT.from_matlab(multichannel),
        leads=tuple(FPT.from_matlab(table) for table in cell),
        fs=float(fs),
    )


# --------------------------------------------------------------------------- P morphology


class PShape(IntEnum):
    """The P-wave morphology labels of ``Get_P_Morphology`` -- sign is polarity, magnitude shape.

    Magnitude 1/2/3 is monophasic / biphasic / M-shaped (notched); ``0`` means no shape could be
    determined. These are exactly the integer values stored in :attr:`PMorphology.labels`, so
    ``PShape(labels[beat, lead])`` names any cell.
    """

    UNDETECTABLE = 0
    POSITIVE_MONOPHASIC = 1
    NEGATIVE_MONOPHASIC = -1
    POSITIVE_BIPHASIC = 2
    NEGATIVE_BIPHASIC = -2
    POSITIVE_M_SHAPED = 3
    NEGATIVE_M_SHAPED = -3


@dataclass(frozen=True, slots=True)
class PMorphology:
    """The result of :func:`p_morphology`.

    Attributes:
        labels: ``(n_beats, n_leads)`` integer :class:`PShape` codes.
        peaks: one entry per lead -- an ``(n_beats, 2)`` array of P-wave peak locations, or
            ``None`` for a lead with no beats. Locations are in the function's internal padded
            frame and are provided verbatim; ``labels`` is the interpreted result most callers
            want.
    """

    labels: npt.NDArray[np.int64]
    peaks: list[F64 | None]


def p_morphology(
    signal: npt.ArrayLike, fs: float, annotation: Annotation, *, verbose: bool = False
) -> PMorphology:
    """Classify each detected P wave's morphology (``Get_P_Morphology.m``).

    Args:
        signal: the ECG to analyse, samples x leads. The function does its own internal
            filtering, so this is normally the **raw** (unfiltered) signal -- as in the example.
        fs: sampling rate in Hz. (The internal filters hardcode 1000 Hz -- defect B27 -- so this
            only affects the ``fixed``-mode redesign.)
        annotation: an :class:`Annotation` whose P columns are populated, i.e. produced with
            ``waves`` in ``{"all", "PQRST", "PQRS", "P", "PT"}``.
        verbose: let the function's MATLAB-style progress prints through (off by default).

    Returns:
        A :class:`PMorphology`.
    """
    sig = _as_signal(signal)
    tables = [lead.to_matlab() for lead in annotation.leads]
    with _maybe_quiet(verbose):
        pmorph, peaks = Get_P_Morphology(sig, fs, tables)
    return PMorphology(labels=np.asarray(pmorph).astype(np.int64), peaks=list(peaks))
