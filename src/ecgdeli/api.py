"""The user-facing API: filter, annotate, and read fiducials -- all 0-based.

This is the one module allowed to bridge both worlds. It calls the 1-based ``core/``
transliteration and hands back the 0-based :class:`~ecgdeli.fpt.FPT` facade, so nothing a
caller touches here is ever 1-based and no fiducial position is ever a raw ``-1``.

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

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

import numpy as np
import numpy.typing as npt

from ecgdeli.compat import F64
from ecgdeli.core.filtering import (
    ecg_baseline_removal,
    ecg_high_low_filter,
    isoline_correction,
)
from ecgdeli.core.filtering import (
    notch_filter as _notch_filter,  # facade owns the `notch_filter` name
)
from ecgdeli.core.processing import annotate_multi, p_morphology_core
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

#: The eight process flags of ``annotate_multi``, verbatim and case-sensitive.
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


def _as_fs(fs: float) -> float:
    """Validate the sampling rate: a positive, finite number of Hz.

    Raises:
        ValueError: if ``fs`` is not a finite number greater than zero. Left unchecked it flows
            into window/Nyquist arithmetic deep in the core and surfaces as an opaque numpy
            warning or an empty result rather than a clear complaint about the rate.
    """
    f = float(fs)
    if not np.isfinite(f) or f <= 0.0:
        raise ValueError(f"fs must be a positive, finite number in Hz; got {fs!r}")
    return f


def _check_band(low: float, high: float, fs: float) -> None:
    """Reject band corners a Butterworth design cannot honour (needs ``0 < low < high < fs/2``)."""
    if not 0 < low < high:
        raise ValueError(
            f"band corners must satisfy 0 < low < high; got low={low!r}, high={high!r}"
        )
    if high >= fs / 2:
        raise ValueError(
            f"high corner must be below the Nyquist frequency fs/2 = {fs / 2:g} Hz; got {high!r}"
        )


def _check_notch(freq: float, width: float, fs: float) -> None:
    """Reject a notch outside ``(0, fs/2)`` or a non-positive width."""
    if not 0 < freq < fs / 2:
        raise ValueError(f"notch freq must be in (0, fs/2 = {fs / 2:g}) Hz; got {freq!r}")
    if width <= 0:
        raise ValueError(f"notch width must be positive in Hz; got {width!r}")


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
        ``ecgdeli.core.filtering`` if you need it.)

    Raises:
        ValueError: for a non-positive ``fs``, a non-positive ``window``, or an ``overlap``
            outside ``[0, 1]`` (see :func:`_as_fs`, :func:`_as_signal`).
    """
    sig = _as_signal(signal)
    fs = _as_fs(fs)
    if window <= 0:
        raise ValueError(f"window must be a positive length in seconds; got {window!r}")
    if not 0 <= overlap <= 1:
        raise ValueError(f"overlap must be a fraction in [0, 1]; got {overlap!r}")
    filtered, _baseline = ecg_baseline_removal(sig, fs, window, overlap)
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

    Raises:
        ValueError: for a non-positive ``fs`` or corners not satisfying ``0 < low < high < fs/2``.
    """
    sig = _as_signal(signal)
    fs = _as_fs(fs)
    _check_band(low, high, fs)
    return _restore(ecg_high_low_filter(sig, fs, low, high), sig.ndim == 1)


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

    Raises:
        ValueError: for a non-positive ``fs``, a ``freq`` outside ``(0, fs/2)``, or a
            non-positive ``width``.
    """
    sig = _as_signal(signal)
    fs = _as_fs(fs)
    _check_notch(freq, width, fs)
    return _restore(_notch_filter(sig, fs, freq, width), sig.ndim == 1)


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

    Raises:
        ValueError: if ``bins`` is given but is not a positive integer.
    """
    sig = _as_signal(signal)
    if bins is not None and bins < 1:
        raise ValueError(f"bins must be a positive integer; got {bins!r}")
    corrected, *_ = isoline_correction(sig, bins)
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

    Raises:
        ValueError: for a non-positive ``fs``, corners not satisfying ``0 < low < high < fs/2``,
            or a ``notch`` outside ``(0, fs/2)``.
    """
    sig = _as_signal(signal)
    fs = _as_fs(fs)
    _check_band(low, high, fs)
    if notch is not None:
        _check_notch(notch, 1.0, fs)
    x: F64 = sig
    if baseline:
        x, _ = ecg_baseline_removal(x, fs, 1.0, 0.5)
    x = ecg_high_low_filter(x, fs, low, high)
    if notch is not None:
        x = _notch_filter(x, fs, notch, 1.0)
    x, *_ = isoline_correction(x)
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
            against it (``check_r_peaks``) instead of detected from scratch, and the first
            beat-sync is skipped. Pass an :class:`FPT` so it goes through the safe adapter.

    Returns:
        An :class:`Annotation` (0-based).

    Raises:
        ValueError: for a non-positive ``fs``, an unknown ``waves`` flag, or a mis-oriented
            signal (see :func:`_as_fs`, :func:`_as_signal`).
        TypeError: if ``reference`` is not an :class:`FPT`.
    """
    if waves not in _WAVES:
        raise ValueError(f"waves must be one of {_WAVES}; got {waves!r}")
    if reference is not None and not isinstance(reference, FPT):
        raise TypeError(
            f"reference must be an ecgdeli.FPT (or None); got {type(reference).__name__}"
        )

    sig = _as_signal(signal)
    fs = _as_fs(fs)
    extra: tuple[object, ...] = (waves,) if reference is None else (waves, reference.to_matlab())

    multichannel, cell = annotate_multi(sig, fs, *extra)

    return Annotation(
        consensus=FPT.from_matlab(multichannel),
        leads=tuple(FPT.from_matlab(table) for table in cell),
        fs=float(fs),
    )


# --------------------------------------------------------------------------- P morphology


class PShape(IntEnum):
    """The P-wave morphology labels of ``p_morphology_core`` -- sign is polarity, magnitude shape.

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


def p_morphology(signal: npt.ArrayLike, fs: float, annotation: Annotation) -> PMorphology:
    """Classify each detected P wave's morphology (``Get_P_Morphology.m``).

    Args:
        signal: the ECG to analyse, samples x leads. The function does its own internal
            filtering, so this is normally the **raw** (unfiltered) signal -- as in the example.
        fs: sampling rate in Hz. (The internal filters hardcode 1000 Hz -- defect B27 -- so this
            only affects the ``fixed``-mode redesign.)
        annotation: an :class:`Annotation` whose P columns are populated, i.e. produced with
            ``waves`` in ``{"all", "PQRST", "PQRS", "P", "PT"}``.

    Returns:
        A :class:`PMorphology`.

    Raises:
        ValueError: for a non-positive ``fs`` or a mis-oriented signal (see :func:`_as_fs`,
            :func:`_as_signal`).
    """
    sig = _as_signal(signal)
    fs = _as_fs(fs)
    tables = [lead.to_matlab() for lead in annotation.leads]
    pmorph, peaks = p_morphology_core(sig, fs, tables)
    return PMorphology(labels=np.asarray(pmorph).astype(np.int64), peaks=list(peaks))
