"""MATLAB semantics for NumPy/SciPy primitives.

Every function here exists because the obvious translation is **silently wrong** --
it returns a plausible number rather than raising, so the error surfaces hundreds of
lines downstream as a one-sample shift in a fiducial point. The traps, one line each:

* ``round``      -- MATLAB rounds half **away from zero**; NumPy uses banker's rounding.
* ``quantile``   -- MATLAB uses the **Hazen** rule and **omits** NaN; NumPy interpolates
                    linearly and propagates NaN.
* ``std``/``var``-- MATLAB defaults to ``ddof=1`` and returns **0** for a single sample;
                    NumPy defaults to ``ddof=0`` and returns NaN *with a warning*.
* ``hist``       -- the legacy ``hist(v,n)`` bins are **right-closed** ``(a,b]``;
                    ``np.histogram`` is left-closed, so every value that lands exactly on
                    an edge -- which quantised ADC data does constantly -- goes elsewhere.
* ``conv``       -- MATLAB's ``'same'`` offset is ``len(h)//2``; NumPy's is
                    ``(len(h)-1)//2``. They differ for **even** kernels, which is exactly
                    what ``round(8*sigma)`` produces at fs = 257 and fs = 500.
* ``findpeaks``  -- on a flat plateau MATLAB reports the **first** index; SciPy reports
                    the midpoint. Locations are **1-based**.
* ``decimate``   -- ``r == 1`` is an exact **passthrough** in MATLAB (SciPy filters and
                    corrupts), and for ``r > 1`` the kept samples do **not** start at 0.
* ``filtfilt``   -- MATLAB's edge-transient length uses the filter order with **trailing
                    zeros stripped**, and ECGdeli applies it **per second-order section**,
                    which is not ``sosfiltfilt``.
* ``swt``        -- MATLAB returns levels finest-first; PyWavelets returns coarsest-first.
* ``sort``       -- MATLAB's sort is **stable**; ``np.argsort`` is not, by default.
* ``maxk``/``mink`` -- MATLAB sorts NaN **last**; ``np.sort(x)[::-1]`` puts it first, and
                    NaN is the FPT's "detection failed" sentinel.

This module is the **single** file in ``src/`` permitted to call the raw primitives:
``tests/test_architecture.py`` bans ``np.round``/``np.quantile``/``np.std``/... everywhere
else and exempts exactly this path. Keep it a module, not a package, or that exemption
stops matching.

Every function below is pinned by a golden dumped from MATLAB R2026a; see
``tests/test_compat.py`` and ``tools/matlab/gen_compat_goldens.m``.
"""

from __future__ import annotations

import warnings
from typing import Any, Literal, TypeAlias, overload

import numpy as np
import numpy.typing as npt
import pywt
import scipy.interpolate
import scipy.signal

__all__ = [
    "argsort_stable",
    "dsearchn",
    "fspecial_gaussian",
    "maxk",
    "mconv_same",
    "mdecimate",
    "mfiltfilt",
    "mfiltfilt_sos",
    "mfindpeaks",
    "mfindpeaks_opts",
    "mhist",
    "mink",
    "mlinspace",
    "mmax2",
    "mmean_rows",
    "mmedian",
    "mmin2",
    "mnanmean",
    "mpadarray",
    "mpca_mahal",
    "mpchip",
    "mquantile",
    "mround",
    "msmooth",
    "msort",
    "msortrows",
    "mstd",
    "mswt",
    "mvar",
    "wextend_sp0",
]

F64: TypeAlias = npt.NDArray[np.float64]
Idx: TypeAlias = npt.NDArray[np.intp]

_EPS = float(np.finfo(np.float64).eps)


# --------------------------------------------------------------------------------------
# Private shims. SciPy and PyWavelets ship no type stubs, so under `ignore_missing_imports`
# everything they return is `Any` -- and returning `Any` from an annotated function is a
# `mypy --strict` error. Coercing with `np.asarray(..., dtype=np.float64)` satisfies the
# checker *and* actually converts, unlike `cast`, which merely asserts. Confine the whole
# untyped boundary here; below this point the module is statically-typed NumPy.
# --------------------------------------------------------------------------------------


def _vec(x: npt.ArrayLike) -> F64:
    """MATLAB column-vector semantics: a flat, contiguous float64 vector."""
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64).ravel())


def _sp_filtfilt(b: F64, a: F64, x: F64, padlen: int) -> F64:
    out: Any = scipy.signal.filtfilt(b, a, x, padtype="odd", padlen=padlen)
    return np.asarray(out, dtype=np.float64)


def _sp_cheby1(order: int, ripple_db: float, wn: float) -> tuple[F64, F64]:
    b: Any
    a: Any
    b, a = scipy.signal.cheby1(order, ripple_db, wn)
    return np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64)


def _sp_plateau_left_edges(x: F64) -> Idx:
    """SciPy reports a plateau's *midpoint* in ``peaks``; MATLAB reports its first index.

    ``plateau_size=1`` filters nothing out -- it just makes SciPy also return the
    ``left_edges`` property, which is precisely MATLAB's answer.
    """
    props: Any
    _, props = scipy.signal.find_peaks(x, plateau_size=1)
    return np.asarray(props["left_edges"], dtype=np.intp)


def _sp_peak_prominences(x: F64, peaks: Idx) -> tuple[F64, Idx, Idx]:
    """``scipy.signal.peak_prominences`` with the untyped boundary confined here.

    ``wlen`` is left at its default (the whole signal), matching MATLAB ``findpeaks``, which
    searches to the nearest higher peak or the signal end with no window limit.
    """
    prom: Any
    lb: Any
    rb: Any
    prom, lb, rb = scipy.signal.peak_prominences(x, peaks)
    return (
        np.asarray(prom, dtype=np.float64),
        np.asarray(lb, dtype=np.intp),
        np.asarray(rb, dtype=np.intp),
    )


def _sp_peak_widths(x: F64, peaks: Idx, prom_data: tuple[F64, Idx, Idx]) -> F64:
    """``scipy.signal.peak_widths`` at half prominence (MATLAB ``WidthReference='halfprom'``).

    The explicit ``prominence_data`` bounds the crossing search by the *same* left/right bases
    the prominence used, so the width can never drift from a silent prominence recompute.
    """
    out: Any = scipy.signal.peak_widths(x, peaks, rel_height=0.5, prominence_data=prom_data)
    return np.asarray(out[0], dtype=np.float64)


def _select_by_distance(pos: F64, height: F64, distance: float) -> npt.NDArray[np.bool_]:
    """MATLAB ``findpeaks``' ``MinPeakDistance``: greedy, tallest kept first.

    Walk peaks from tallest to shortest; each still-kept peak evicts every other kept peak
    strictly nearer than ``distance`` in ``pos`` (X-location) units. MATLAB applies this
    **after** the prominence cut, so it runs on the already-filtered set -- unlike scipy's
    combined ``find_peaks(distance=, prominence=)``, which filters by distance first and can
    evict a peak the prominence cut would have removed anyway. ``<`` (not ``<=``) keeps peaks
    exactly ``distance`` apart, matching MATLAB's "separated by at least MinPeakDistance".
    """
    keep = np.ones(pos.size, dtype=np.bool_)
    for i in np.argsort(height, kind="stable")[::-1]:  # tallest first, stable ties
        if not keep[i]:
            continue
        too_close = np.abs(pos - pos[i]) < distance
        too_close[i] = False
        keep[too_close] = False
    return keep


def _sp_pchip(xi: F64, yi: F64, xq: F64) -> F64:
    interp: Any = scipy.interpolate.PchipInterpolator(xi, yi, extrapolate=True)
    return np.asarray(interp(xq), dtype=np.float64)


def _pywt_swt(x: F64, level: int, filters: tuple[F64, F64] | str) -> list[Any]:
    """PyWavelets' SWT, which reproduces MATLAB's ``swt`` exactly at ``norm=False``.

    MATLAB's four-argument ``swt(X, N, Lo_D, Hi_D)`` takes a raw *decomposition* filter
    bank -- which is what ``pywt.Wavelet(filter_bank=...)`` accepts, in the same order and
    orientation. That is what lets one code path serve all three of ECGdeli's flavours,
    including P_Detection's unnormalized quadratic spline.
    """
    wav: Any
    if isinstance(filters, str):
        wav = pywt.Wavelet(filters)
    else:
        lo, hi = filters
        # The reconstruction half is never used (we only decompose), but pywt requires a
        # complete, equal-length bank.
        wav = pywt.Wavelet("ecgdeli_custom", filter_bank=[lo, hi, lo[::-1], hi[::-1]])
    coeffs: Any = pywt.swt(x, wav, level=level, trim_approx=False, norm=False)
    return list(coeffs)


# --------------------------------------------------------------------------------------
# 1. Rounding and statistics
# --------------------------------------------------------------------------------------


@overload
def mround(x: float) -> float: ...
@overload
def mround(x: npt.ArrayLike) -> F64: ...


def mround(x: npt.ArrayLike) -> Any:
    """MATLAB ``round``: nearest integer, ties **away from zero**.

    NumPy's ``round`` is already correctly rounded and differs from MATLAB *only* at
    exact ``.5`` ties, so patch exactly those and leave every other value untouched.

    Do **not** reach for ``sign(x) * floor(abs(x) + 0.5)``. It is the obvious formula and
    it is wrong: for ``x = 0.49999999999999994`` (the double just below a half),
    ``x + 0.5`` rounds *up* to exactly ``1.0``, so it returns 1 where MATLAB returns 0.

    ``copysign`` preserves MATLAB's signed zero -- ``round(-0.4)`` is ``-0``, not ``0``.
    NaN and +-Inf fall through the tie test (``nan == 0.5`` is False) and survive intact.
    """
    v = np.asarray(x, dtype=np.float64)
    truncated = np.trunc(v)
    ties = np.abs(v - truncated) == 0.5
    out: F64 = np.where(ties, truncated + np.copysign(1.0, v), np.round(v))
    return float(out) if out.ndim == 0 else out


def mlinspace(start: float, stop: float, num: float) -> F64:
    """MATLAB ``linspace``: a **non-positive** count yields an empty vector, not an error.

    ``linspace(-6, 6, -25)`` is ``1x0`` in MATLAB. ``np.linspace(-6, 6, -25)`` raises
    ``ValueError: Number of samples, -25, must be non-negative``.

    That is not a hypothetical. ``Remove_QRST.m:117`` builds its sigmoid over
    ``1 + Remove_R + Remove_L`` samples, and ``Remove_R = round(RRint(i) * perc)`` goes
    **negative** whenever the R column steps backwards -- which a hand-built or mis-synced
    FPT does. MATLAB then writes an empty ramp into an empty slice: a silent no-op, and the
    beat is simply not blanked. Measured on golden ``synth__qrs_single__left_clip``, where
    ``Remove_QRST`` is handed a non-monotone table and returns cleanly with ``num == -25``.

    **This is about the count, not the values.** The samples themselves stay NumPy's:
    MATLAB's ``linspace.m`` computes ``d1 + (0:n-1).*(d2-d1)/(n-1)`` and NumPy computes
    ``start + k*step``, which disagree in the last bit -- but replicating *that* does not
    buy bit-exactness either (the residual is ``exp``, not ``linspace``), so it is
    deliberately not attempted. See erratum E29.
    """
    n = int(num)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    out: F64 = np.linspace(float(start), float(stop), n)
    return out


def mmin2(a: float, b: float) -> float:
    """MATLAB two-argument ``min``: NaN is **omitted**, not propagated.

    ``min(NaN, 5)`` is ``5`` in MATLAB and ``nan`` in NumPy. Python's builtin ``min`` is
    worse than either -- it is *order-dependent* with NaN (``min(nan, 5)`` is ``nan`` but
    ``min(5, nan)`` is ``5``), so the naive translation is right half the time and there is
    no way to tell which half from reading it.

    ``Remove_QRST.m:49,50,81,82`` each wrap ``min(...)`` around a ``median(...)`` that
    *looks* like it can be NaN, which is why this exists.

    **It is currently inert, and that was measured rather than assumed.** Both NaN sources
    turn out to be closed: ``median(diff(FPT(:,6)))`` is NaN only for a **one-beat** FPT, and
    B41 throws at ``:60`` before the value can escape; and the fallback's
    ``median(X(index,2))`` is never empty, because both arms of ``:75-79`` yield a mask
    containing at least the rows that survived the loop. Sabotaging this function into
    ``np.minimum`` leaves **all 1849 corpus lead-records green** (PARITY, Stage 6 Gate C).

    Kept anyway: it is correct, it is four lines, its MATLAB golden is banked and cannot be
    re-made after 2026-08-03, and `Remove_QRST` is a public function that will accept an FPT
    from anywhere. But it is documented as inert rather than sold as a gate -- *a compat
    primitive added on a hypothesis the code then refutes is still worth banking; it is not
    worth believing in.*

    Measured against MATLAB R2026a (golden ``stage6/matlab_semantics``):
    ``min(NaN,5) == min(5,NaN) == max(NaN,5) == max(5,NaN) == 5``.
    """
    x, y = float(a), float(b)
    if np.isnan(x):
        return y
    if np.isnan(y):
        return x
    return x if x < y else y


def mmax2(a: float, b: float) -> float:
    """MATLAB two-argument ``max``: NaN is **omitted**. See :func:`mmin2`."""
    x, y = float(a), float(b)
    if np.isnan(x):
        return y
    if np.isnan(y):
        return x
    return x if x > y else y


@overload
def mquantile(x: npt.ArrayLike, p: float) -> float: ...
@overload
def mquantile(x: npt.ArrayLike, p: npt.ArrayLike) -> F64: ...


def mquantile(x: npt.ArrayLike, p: npt.ArrayLike) -> Any:
    """MATLAB ``quantile``: the **Hazen** rule, with NaN **omitted**.

    MATLAB places the sorted samples at plotting positions ``(i - 0.5) / n`` and clamps to
    the extremes outside ``[1/(2n), 1 - 1/(2n)]`` -- that is ``method="hazen"``, not
    NumPy's default ``"linear"``. ``quantile(1:4, 0.25)`` is 1.5 in MATLAB and 1.75 in
    NumPy. MATLAB also drops NaN silently, where NumPy propagates it.

    Empty (or all-NaN) input yields NaN, matching MATLAB. ECGdeli relies on this: several
    ``median``/``quantile`` calls have no empty-guard (B23).
    """
    probs = np.asarray(p, dtype=np.float64)
    v = _vec(x)
    v = v[~np.isnan(v)]
    if v.size == 0:
        empty: F64 = np.full(probs.shape, np.nan, dtype=np.float64)
        return float(empty) if empty.ndim == 0 else empty
    out: F64 = np.asarray(np.quantile(v, probs, method="hazen"), dtype=np.float64)
    return float(out) if out.ndim == 0 else out


def _first_nonsingleton(v: F64) -> int:
    """MATLAB reduces along the first non-singleton dimension."""
    for axis, size in enumerate(v.shape):
        if size != 1:
            return axis
    return 0


@overload
def mvar(x: npt.ArrayLike, axis: None = ...) -> Any: ...
@overload
def mvar(x: npt.ArrayLike, axis: int) -> F64: ...


def mvar(x: npt.ArrayLike, axis: int | None = None) -> Any:
    """MATLAB ``var``: ``ddof=1``, and **0** -- not NaN -- for a single sample.

    NumPy returns NaN *and* emits ``RuntimeWarning: Degrees of freedom <= 0``. MATLAB
    returns 0, silently. Across thousands of beats that warning is either noise or, under
    ``-W error``, a crash.
    """
    v = np.asarray(x, dtype=np.float64)
    if v.ndim == 0:
        return 0.0
    ax = _first_nonsingleton(v) if axis is None else axis
    if v.shape[ax] <= 1:
        zeros: F64 = np.zeros(np.delete(v.shape, ax), dtype=np.float64)
        return float(zeros) if zeros.ndim == 0 else zeros
    out: F64 = np.asarray(np.var(v, axis=ax, ddof=1), dtype=np.float64)
    return float(out) if out.ndim == 0 else out


@overload
def mstd(x: npt.ArrayLike, axis: None = ...) -> Any: ...
@overload
def mstd(x: npt.ArrayLike, axis: int) -> F64: ...


def mstd(x: npt.ArrayLike, axis: int | None = None) -> Any:
    """MATLAB ``std``: ``ddof=1``, and 0 for a single sample. See :func:`mvar`."""
    variance = mvar(x, axis)
    if isinstance(variance, float):
        return float(np.sqrt(variance))
    out: F64 = np.sqrt(variance)
    return out


def mnanmean(x: npt.ArrayLike) -> float:
    """MATLAB ``nanmean``: the mean of the non-NaN values, NaN if there are none.

    ``T_Detection.m:201,508``. NumPy's ``nanmean`` agrees on the *value* but warns on an
    all-NaN slice; dropping the NaNs first is silent by construction.
    """
    v = _vec(x)
    v = v[~np.isnan(v)]
    return float("nan") if v.size == 0 else float(v.mean())


def mmean_rows(a: npt.ArrayLike) -> F64:
    """MATLAB ``mean(M)`` on a 2-D matrix: reduce along the **first non-singleton** dimension.

    NumPy's ``M.mean(axis=0)`` is right for a ``(k>1, n)`` matrix and **wrong for a ``(1, n)``
    one** -- MATLAB collapses that to a *scalar*, because its first non-singleton dimension is
    the second one. That is not a curiosity. ``P_Detection.m:308`` computes
    ``meansegments_pos = mean(segments_fil)`` where ``segments_fil`` is
    ``segments_pos(acc, :)`` and ``acc`` is the PCA/Mahalanobis outlier mask: when the mask
    keeps exactly **one** segment, ``meansegments_pos`` becomes a scalar and `:328`'s
    ``meansegments_pos(1, 1:segmint-1)`` throws ``MATLAB:badsubscript``. A port using
    ``axis=0`` is *immune* to that crash and would silently return an FPT where MATLAB dies.

    An empty ``(0, n)`` matrix gives a ``(1, n)`` row of NaN -- also measured, and it is the
    first step of the dead-lead cascade that ends at `:329`.

    Returns a ``(1, n)`` row, a ``(1, 1)`` scalar, or a ``(1, n)`` NaN row accordingly, so the
    caller indexes it exactly as MATLAB does and trips exactly where MATLAB trips.
    Golden: ``stage8/matlab_semantics.npz::mean_row_size`` / ``mean_matrix_size``.
    """
    matrix = np.asarray(a, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"mmean_rows expects a 2-D matrix, got {matrix.ndim}-D")
    if matrix.shape[0] == 1:
        out: F64 = np.array([[matrix.mean()]], dtype=np.float64)
        return out
    with warnings.catch_warnings():  # `mean of empty slice` -- MATLAB shrugs and returns NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        row: F64 = matrix.mean(axis=0).reshape(1, -1)
    return row


@overload
def mmedian(x: npt.ArrayLike, axis: None = ...) -> Any: ...
@overload
def mmedian(x: npt.ArrayLike, axis: int) -> F64: ...


def mmedian(x: npt.ArrayLike, axis: int | None = None) -> Any:
    """MATLAB ``median``: NaN on an empty vector, **silently**, and NaN-propagating.

    Two departures from NumPy, and B23 rides on the first:

    * ``median(zeros(0,1))`` is NaN in MATLAB. ``np.median([])`` is also NaN -- but it
      emits ``RuntimeWarning: Mean of empty slice``, so under ``-W error`` the port raises
      where MATLAB shrugs. ``T_Detection.m:253`` takes the median of an IQR selection that
      is **empty on 178 of the 1849 corpus lead-records**, which is the whole of B23:
      ``sign(NaN + NaN + NaN + NaN)`` is NaN, ``if T_type > 0`` is then *false*, and every
      beat silently takes the negative-T arm.
    * ``median`` does **not** omit NaN (unlike ``min``/``max``/``quantile``, which do), so a
      single NaN poisons the result. That is deliberate here and must not be "fixed" into
      ``nanmedian``.

    ``axis`` mirrors :func:`mvar`/:func:`mstd`: omit it for MATLAB's vector ``median(v)``,
    pass ``axis=0`` for its column-wise ``median(M)``. Both ``Sync_Beats`` and
    ``Sync_Channels`` take the column-wise form over the voting channels.

    Banked in ``goldens/stage7/matlab_semantics.npz`` and ``goldens/compat/mmedian.npz``.
    """
    if axis is None:
        v = _vec(x)
        if v.size == 0:
            return float("nan")
        return float(np.median(v))

    m = np.asarray(x, dtype=np.float64)
    if m.shape[axis] == 0:
        empty: F64 = np.full(np.delete(m.shape, axis), np.nan, dtype=np.float64)
        return empty
    out: F64 = np.asarray(np.median(m, axis=axis), dtype=np.float64)
    return out


# --------------------------------------------------------------------------------------
# 2. Histogram
# --------------------------------------------------------------------------------------


def mhist(v: npt.ArrayLike, n: int) -> tuple[Idx, F64]:
    """Legacy MATLAB ``hist(v, n)`` -> ``(counts, centers)``. ``Isoline_Correction.m:75``.

    Three things NumPy gets wrong.

    **Right-closed bins.** MATLAB's bins are ``(a, b]``, so a value sitting exactly on an
    edge falls into the **lower** bin. ``np.histogram`` is left-closed ``[a, b)`` and sends
    it to the upper one. On quantised ADC samples, values land on edges constantly.
    (MATLAB implements this as ``histc`` against edges nudged up by one ULP; searching the
    un-nudged edges with ``side="left"`` is exactly equivalent, since no double exists
    strictly between ``e`` and ``e + ulp(e)``.)

    **The edges come first; the centres are derived from them.** ``hist.m`` computes
    ``xx = miny + binwidth*(0:nbins)`` and only then ``x = xx(1:end-1) + binwidth/2``.
    Building the centres first and recovering the edges as ``centers[:-1] + width/2`` is
    algebraically identical and **not bit-identical** -- the two differ by an ULP. That
    sounds ignorable, and is, until the input is *quantised*: then samples sit exactly on an
    edge in their thousands, and one ULP decides which bin each of them falls into.

    It is a quantisation bug, not a sample-rate bug, so it lands on **real records at every
    rate** -- measured on the committed snippets, the centres-first construction misbins 86
    samples in one PTB-XL lead at 500 Hz and 10 in a QTDB lead at 250 Hz. It is invisible in
    most of the filtering goldens only because four of their five rates were *resampled* in
    MATLAB, and resampling smooths the quanta away. That is a property of the test fixture,
    not of the data anyone will actually feed this.

    Whether it does visible harm is then down to luck, which is the part worth being scared
    of. Usually the misbinned samples do not move the *argmax*, and the offset comes out
    right to an ULP. Sometimes they do: on the bundled 12-lead record at 1000 Hz, lead 10,
    512 bins, the mode shifts one bin and ``Isoline_Correction`` returns 0.601 instead of
    0.598 -- a **3e-3 DC error on the whole lead**, silently, with no NaN and no warning.

    The mode is the value callers use: ``Isoline_Correction`` takes the modal bin's centre as
    the isoline offset and subtracts it, and it runs at the tail of every filter in the
    toolbox.

    **Constant input.** A dead lead makes ``max == min``, and the bin width would be zero.
    ``hist.m`` instead widens the range so the constant lands exactly on a bin *centre* --
    which means the mode is the constant, the isoline offset is the constant, and the
    corrected lead comes out exactly zero instead of NaN.

    Returns bin **centers**, not edges: ``Isoline_Correction`` uses one as the offset.
    """
    y = _vec(v)
    lo = float(y.min())
    hi = float(y.max())
    if lo == hi:
        lo = lo - np.floor(n / 2) - 0.5
        hi = hi + np.ceil(n / 2) - 0.5

    width = (hi - lo) / n
    k = np.arange(n, dtype=np.float64)
    edges = lo + width * k[1:]
    centers: F64 = (lo + width * k) + width / 2.0
    binned = np.searchsorted(edges, y, side="left")
    counts: Idx = np.bincount(binned, minlength=n).astype(np.intp)
    return counts, centers


# --------------------------------------------------------------------------------------
# 3. Convolution and padding
# --------------------------------------------------------------------------------------


def mconv_same(x: npt.ArrayLike, h: npt.ArrayLike) -> F64:
    """MATLAB ``conv(x, h, 'same')``: the centre slice starts at ``len(h) // 2``.

    NumPy's ``'same'`` starts at ``(len(h) - 1) // 2``. The two agree for odd kernels and
    differ by one sample for **even** ones -- and P_Detection's Gaussian low-pass has
    length ``round(8 * sigma)``, which is even at fs = 257 **and** fs = 500.
    """
    xv = _vec(x)
    hv = _vec(h)
    full: F64 = np.convolve(xv, hv)
    start = hv.size // 2
    return full[start : start + xv.size]


def wextend_sp0(x: npt.ArrayLike, n: int, mode: Literal["l", "r", "b"] = "b") -> F64:
    """MATLAB ``wextend(1, 'sp0', x, n, mode)``: order-0 smooth padding = edge replication."""
    widths = {"l": (n, 0), "r": (0, n), "b": (n, n)}[mode]
    return np.pad(_vec(x), widths, mode="edge")


def mpadarray(
    x: npt.ArrayLike,
    n: int,
    value: float | Literal["replicate", "symmetric"] = 0.0,
    direction: Literal["pre", "post", "both"] = "both",
) -> F64:
    """MATLAB ``padarray`` (Image Processing Toolbox), 1-D.

    ``Get_P_Morphology.m:86`` pads one-sided with a **scalar** value
    (``padarray(v, 25, v(1), 'pre')``), so both the scalar and the one-sided forms are live
    -- not just the named modes.
    """
    widths = {"pre": (n, 0), "post": (0, n), "both": (n, n)}[direction]
    v = _vec(x)
    if value == "replicate":
        return np.pad(v, widths, mode="edge")
    if value == "symmetric":
        return np.pad(v, widths, mode="symmetric")
    return np.pad(v, widths, mode="constant", constant_values=float(value))


# --------------------------------------------------------------------------------------
# 4. Peaks
# --------------------------------------------------------------------------------------


def mfindpeaks(x: npt.ArrayLike) -> tuple[F64, Idx]:
    """MATLAB ``findpeaks(x)`` -> ``(pks, locs)``, with ``locs`` **1-based**.

    Endpoints are never peaks -- not even a flat one that is locally maximal. On a plateau
    MATLAB reports the **first** index; SciPy's ``peaks`` reports the midpoint.
    """
    v = _vec(x)
    if v.size < 3:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.intp)
    left = _sp_plateau_left_edges(v)
    return v[left], (left + 1).astype(np.intp)


def mfindpeaks_opts(
    x: npt.ArrayLike,
    loc: npt.ArrayLike,
    *,
    min_prominence: float,
    min_distance: float | None = None,
    sort_str: Literal["none", "ascend", "descend"] = "none",
) -> tuple[F64, Idx, F64, F64]:
    """MATLAB ``findpeaks(x, loc, 'MinPeakProminence', p, ...)`` -> ``(pks, locs, widths, proms)``.

    The four-output, explicit-location form ``Get_P_Morphology`` needs at every one of its ten
    call sites (``Get_P_Morphology.m:92,96,102,105,122,124,254,256,291,293``). ``loc`` is the
    X-location vector MATLAB returns positions in; the callers pass a 1-based contiguous
    sample-index range, so ``locs`` come back in *those* coordinates, not as 0-based peak
    offsets. The two-output call sites simply ignore ``widths``/``proms``.

    Pipeline order mirrors MATLAB exactly, because scipy's does not:

    1. local maxima -- reuse :func:`_sp_plateau_left_edges` (plateau -> first, endpoints never);
    2. prominence, then the ``MinPeakProminence`` cut;
    3. half-prominence width on the *survivors*;
    4. ``MinPeakDistance`` (greedy, tallest-first) -- run **after** the prominence cut;
    5. ``SortStr`` -- by peak height for ``ascend``/``descend``, by location for ``none``.

    ``width``/``prom`` ride along with their peak through steps 4-5. scipy's prominence and
    ``rel_height=0.5`` width reproduce MATLAB's to 0.0 relative error on the banked golden
    (``tests/goldens/compat/mfindpeaks_prom.npz``); the fidelity risk is the ordering, not the
    kernels. ``MinPeakDistance`` is measured in ``loc`` units, which is why the distance cut
    keys on ``pos = loc[peaks]`` rather than on the raw sample offsets.
    """
    v = _vec(x)
    locv = np.asarray(loc, dtype=np.float64).ravel()
    empty_f = np.empty(0, dtype=np.float64)
    empty_i = np.empty(0, dtype=np.intp)
    if v.size < 3:
        return empty_f, empty_i, empty_f, empty_f

    le = _sp_plateau_left_edges(v)
    if le.size == 0:
        return empty_f, empty_i, empty_f, empty_f

    prom, lb, rb = _sp_peak_prominences(v, le)
    keep = prom >= min_prominence
    le, prom, lb, rb = le[keep], prom[keep], lb[keep], rb[keep]
    if le.size == 0:
        return empty_f, empty_i, empty_f, empty_f

    width = _sp_peak_widths(v, le, (prom, lb, rb))
    pos = locv[le]

    if min_distance is not None:
        sel = _select_by_distance(pos, v[le], float(min_distance))
        le, prom, width, pos = le[sel], prom[sel], width[sel], pos[sel]

    if sort_str == "descend":
        order = argsort_stable(-v[le])
    elif sort_str == "ascend":
        order = argsort_stable(v[le])
    else:  # "none": location-ascending (le is already ascending; be explicit anyway)
        order = argsort_stable(pos)
    le, prom, width, pos = le[order], prom[order], width[order], pos[order]

    return v[le], pos.astype(np.intp), width, prom


# --------------------------------------------------------------------------------------
# 5. Resampling and filtering
# --------------------------------------------------------------------------------------


def _nfact(b: F64, a: F64) -> int:
    """MATLAB ``filtfilt``'s edge-transient length: ``3 * (filter_order)``.

    The order is taken from the coefficient vectors with **trailing zeros stripped**, and
    that is not a detail. ``zp2sos`` renders an odd-order filter's first section as a
    *first*-order one zero-padded to biquad width -- ``b = [b0, b1, 0]``, ``a = [1, a1, 0]``
    -- and every Butterworth in ECGdeli is order 3. Taking the raw length gives
    ``3 * (3 - 1) = 6`` where MATLAB uses ``3 * (2 - 1) = 3``, an error of ~1e-1 on a
    unit-amplitude signal. (Erratum E7.)
    """
    nb = np.trim_zeros(b, "b").size or 1
    na = np.trim_zeros(a, "b").size or 1
    return max(1, 3 * (max(nb, na) - 1))


def mfiltfilt(b: npt.ArrayLike, a: npt.ArrayLike, x: npt.ArrayLike) -> F64:
    """MATLAB ``filtfilt(b, a, x)``.

    SciPy's ``padtype`` already defaults to ``"odd"``; only ``padlen`` differs -- SciPy
    uses ``3 * max(len(a), len(b))`` where MATLAB uses :func:`_nfact`.
    """
    bb = _vec(b)
    aa = _vec(a)
    return _sp_filtfilt(bb, aa, _vec(x), _nfact(bb, aa))


def mfiltfilt_sos(sos: npt.ArrayLike, x: npt.ArrayLike) -> F64:
    """Apply a second-order-section cascade the way ECGdeli does: ``filtfilt`` **per row**.

    ``ECG_High_Filter.m:113`` and ``ECG_Low_Filter.m:128`` loop
    ``filtfilt(Bs(i,:), As(i,:), signal)`` over the sections. That is *not*
    ``scipy.signal.sosfiltfilt``, which pads once for the whole cascade -- the transient
    handling differs, and so does the answer.
    """
    y = _vec(x)
    for section in np.atleast_2d(np.asarray(sos, dtype=np.float64)):
        y = mfiltfilt(section[:3], section[3:], y)
    return y


def _filtmag_db(b: F64, a: F64, f: float) -> float:
    """``decimate.m``'s private magnitude probe, used by its order-reduction loop."""
    top = np.exp(-1j * np.arange(b.size) * np.pi * f) @ b
    bot = np.exp(-1j * np.arange(a.size) * np.pi * f) @ a
    return float(20.0 * np.log10(np.abs(top / bot)))


def mdecimate(x: npt.ArrayLike, r: int) -> F64:
    """MATLAB ``decimate(x, r)``: 8th-order Chebyshev-I, zero-phase, cutoff ``0.8 / r``.

    **Two traps, and both are live on real records.**

    ``r == 1`` is an exact **passthrough** -- MATLAB does not filter at all.
    ``scipy.signal.decimate(x, 1)`` runs the anti-alias filter and corrupts the signal.
    ``QRS_Detection`` decimates whenever ``fs > 400`` with ``r = floor(fs / 400)``, so
    every 500 Hz record hits ``r == 1``.

    For ``r > 1`` the kept samples do **not** start at index 0. ``decimate.m`` computes a
    1-based start offset that depends on the signal **length**::

        nbeg = r - (r * ceil(nd / r) - nd)

    For ``nd = 1000, r = 2`` that is 2, i.e. a 0-based offset of 1 -- and ``r = 2`` is
    exactly what fs = 1000 produces. A naive ``y[::r]`` therefore shifts **every R peak by
    one sample** on every 1000 Hz record. It is adversarial: for some ``(nd, r)`` pairs
    ``nbeg`` happens to be 1 and the naive slice is right, so the bug hides. (Erratum E6.)
    """
    v = _vec(x)
    if r == 1:
        return v.copy()

    order = 8
    ripple_db = 0.05
    b, a = _sp_cheby1(order, ripple_db, 0.8 / r)
    while bool(np.all(b == 0)) or abs(_filtmag_db(b, a, 0.8 / r) + ripple_db) > 1e-6:
        # decimate.m backs the order off until the Chebyshev design is numerically sound.
        # It never fires for the r <= 12 that ECGdeli can produce, but faithfulness is free.
        order -= 1
        if order == 0:
            raise ValueError(f"decimate: no stable Chebyshev design for r={r}")
        b, a = _sp_cheby1(order, ripple_db, 0.8 / r)

    y = mfiltfilt(b, a, v)
    nd = v.size
    nbeg = r - (r * -(-nd // r) - nd)
    return y[nbeg - 1 :: r]


# --------------------------------------------------------------------------------------
# 6. Wavelets
# --------------------------------------------------------------------------------------


def mswt(
    x: npt.ArrayLike,
    level: int,
    wavelet: str | tuple[npt.ArrayLike, npt.ArrayLike],
) -> tuple[F64, F64]:
    """MATLAB ``swt(x, level, ...)`` -> ``(swa, swd)``, each ``(level, N)``, **finest-first**.

    PyWavelets returns the levels **coarsest-first**, so MATLAB's ``swd(k, :)`` is
    ``coeffs[level - k][1]``. Reversing that here means no caller has to think about it.

    Serves all three of ECGdeli's flavours through one path::

        mswt(x, 4, "haar")       # QRS_Detection.m:129
        mswt(x, 5, "rbio3.3")    # T_Detection.m:94
        mswt(x, 4, (h, g))       # P_Detection.m:133 -- a raw, *unnormalized* bank
                                 #   h = [1/8, 3/8, 3/8, 1/8], g = [0, -2, 2, 0]

    The third is MATLAB's four-argument ``swt(X, N, Lo_D, Hi_D)`` form. It maps onto
    ``pywt.Wavelet(filter_bank=...)`` directly, filters un-reversed and un-normalized.

    The bidirectional (time-reversed) second pass that every detector performs stays in the
    **callers** -- it is algorithm, not compatibility.
    """
    v = _vec(x)
    stride = 1 << level
    if v.size % stride:
        raise ValueError(
            f"swt needs a length divisible by 2**level = {stride}, got {v.size}. "
            "ECGdeli pads to a power of two with wextend_sp0 before calling swt."
        )

    filters: tuple[F64, F64] | str
    filters = wavelet if isinstance(wavelet, str) else (_vec(wavelet[0]), _vec(wavelet[1]))
    coeffs = _pywt_swt(v, level, filters)

    swa = np.empty((level, v.size), dtype=np.float64)
    swd = np.empty((level, v.size), dtype=np.float64)
    for k in range(level):
        approx, detail = coeffs[level - k - 1]
        swa[k] = np.asarray(approx, dtype=np.float64)
        swd[k] = np.asarray(detail, dtype=np.float64)
    return swa, swd


# --------------------------------------------------------------------------------------
# 7. Kernels
# --------------------------------------------------------------------------------------


def fspecial_gaussian(shape: int | tuple[int, int], sigma: float) -> F64:
    """MATLAB ``fspecial('gaussian', shape, sigma)`` (Image Processing Toolbox).

    A sum-normalized Gaussian on an integer grid centred on the array. For **even** lengths
    the centre falls *between* samples -- and even is not exotic: the P_Detection low-pass
    kernel is ``round(8 * sigma)`` taps, which is 22 at fs = 257 and 42 at fs = 500.

    Returns 2-D, as MATLAB does; callers of the ``[n, 1]`` column form ravel it.

    The ``eps``-truncation step is unreachable at ECGdeli's parameters (it needs a half-width
    beyond ~8.5 sigma, and the widest kernel here is 4 sigma), but MATLAB does it, so we do
    it. A faithful port does not editorialise.
    """
    rows, cols = (shape, shape) if isinstance(shape, int) else shape
    y = (np.arange(rows, dtype=np.float64) - (rows - 1) / 2.0)[:, None]
    x = (np.arange(cols, dtype=np.float64) - (cols - 1) / 2.0)[None, :]
    h: F64 = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    h[h < _EPS * h.max()] = 0.0
    total = float(h.sum())
    return h / total if total != 0.0 else h


# --------------------------------------------------------------------------------------
# 8. Sorting and search
# --------------------------------------------------------------------------------------


def argsort_stable(x: npt.ArrayLike) -> Idx:
    """MATLAB's ``sort`` is **stable**; ``np.argsort`` defaults to an unstable quicksort.

    Ties are not academic here: ``Sync_Beats.m:167`` and ``Sync_R_Peaks.m:123`` sort R-peak
    positions gathered across channels, where duplicates are the norm, and the resulting
    permutation decides the output order. Returns **0-based** indices (see :func:`msort` for
    MATLAB's 1-based ones).
    """
    return np.argsort(_vec(x), kind="stable").astype(np.intp)


def msort(v: npt.ArrayLike) -> tuple[F64, Idx]:
    """MATLAB ``[sorted, idx] = sort(v)``, stable, with ``idx`` **1-based**."""
    order = argsort_stable(v)
    return _vec(v)[order], (order + 1).astype(np.intp)


def msortrows(a: npt.ArrayLike, cols: list[int] | tuple[int, ...]) -> F64:
    """MATLAB ``sortrows(A, cols)``: 1-based columns, a **negative** column = descending.

    ``P_Detection.m:203`` uses ``sortrows(all_wt_max, [-6 -1])``. ``np.lexsort`` takes its
    keys least-significant first, so the list is reversed; it is stable, like MATLAB.
    """
    matrix = np.asarray(a, dtype=np.float64)
    keys = [(-matrix[:, abs(c) - 1] if c < 0 else matrix[:, abs(c) - 1]) for c in cols]
    order = np.lexsort(tuple(reversed(keys)))
    return matrix[order]


def dsearchn(pts: npt.ArrayLike, qry: npt.ArrayLike) -> Idx:
    """MATLAB ``dsearchn(P, PQ)``, 1-D: the **1-based** index of the nearest point.

    Both call sites (``P_Detection.m:351,368``) are 1-D with a scalar query. On an exact
    tie MATLAB returns the **lower** index, which is what ``argmin`` does -- measured, not
    assumed (``msort.npz::dsearchn_tie``).
    """
    p = _vec(pts)
    q = _vec(qry)
    distance = np.abs(p[None, :] - q[:, None])
    return (np.argmin(distance, axis=1) + 1).astype(np.intp)


def _sorted_nan_last(v: F64, axis: int, *, descending: bool) -> F64:
    """Sort along ``axis`` with NaN forced to the **end**, whichever direction we sort.

    MATLAB's ``maxk``/``mink`` both put NaN last. ``np.sort`` does too (ascending), but
    ``np.sort(x)[::-1]`` -- the obvious way to get a descending sort -- flips them to the
    **front**, where ``maxk(..., 2)`` would then return two NaNs.
    """
    moved = np.moveaxis(v, axis, -1)
    key = np.where(np.isnan(moved), np.inf, -moved if descending else moved)
    order = np.argsort(key, axis=-1, kind="stable")
    out: F64 = np.take_along_axis(moved, order, axis=-1)
    return np.moveaxis(out, -1, axis)


def maxk(x: npt.ArrayLike, k: int, axis: int | None = None) -> F64:
    """MATLAB ``maxk``: the ``k`` largest values, sorted **descending**, NaN last.

    ``ExtractIntervalFeaturesFromFPT.m:71`` calls ``maxk(A, 2, 2)`` on FPT columns, where
    NaN is the "detection failed" sentinel -- so the NaN ordering is load-bearing, not a
    curiosity.
    """
    v = np.asarray(x, dtype=np.float64)
    ax = _first_nonsingleton(v) if axis is None else axis
    return _sorted_nan_last(v, ax, descending=True).take(np.arange(k), axis=ax)


def mink(x: npt.ArrayLike, k: int, axis: int | None = None) -> F64:
    """MATLAB ``mink``: the ``k`` smallest values, sorted **ascending**, NaN last."""
    v = np.asarray(x, dtype=np.float64)
    ax = _first_nonsingleton(v) if axis is None else axis
    return _sorted_nan_last(v, ax, descending=False).take(np.arange(k), axis=ax)


# --------------------------------------------------------------------------------------
# 9. Smoothing and interpolation
# --------------------------------------------------------------------------------------


def msmooth(y: npt.ArrayLike, span: int) -> F64:
    """Curve Fitting Toolbox ``smooth(y, span)``: a moving average. ``ECG_Low_Filter.m:110``.

    Two MATLAB-isms. An **even** span is silently reduced by one, so ``smooth(x, 4)`` *is*
    ``smooth(x, 3)``. And the end windows **shrink symmetrically** rather than being padded
    or truncated: ``out[0] == y[0]``, ``out[1] == mean(y[:3])``, and so on. A uniform filter
    or a plain convolution gets both ends wrong.
    """
    v = _vec(y)
    n = v.size
    width = min(int(span), n)
    if width % 2 == 0:
        width -= 1
    if width < 3:
        return v.copy()

    half = width // 2
    cumulative = np.concatenate(([0.0], np.cumsum(v)))
    i = np.arange(n)
    reach = np.minimum(np.minimum(i, n - 1 - i), half)  # the symmetric half-width at i
    out: F64 = (cumulative[i + reach + 1] - cumulative[i - reach]) / (2 * reach + 1)
    return out


def mpchip(xi: npt.ArrayLike, yi: npt.ArrayLike, xq: npt.ArrayLike) -> F64:
    """MATLAB ``pchip`` / ``interp1(..., 'pchip')``, **extrapolating** past the ends.

    ``ECG_Baseline_Removal.m:92`` interpolates window *centres* onto ``1:L``. The centres
    start half a window in and stop half a window short, so both ends are genuinely
    extrapolated with the end cubic -- not clamped, and not NaN.
    """
    return _sp_pchip(_vec(xi), _vec(yi), _vec(xq))


# --------------------------------------------------------------------------------------
# 10. Multivariate
# --------------------------------------------------------------------------------------


def mpca_mahal(a: npt.ArrayLike) -> F64:
    """``pca(A, 'NumComponents', 1)`` followed by ``mahal(score, score)``. ``P_Detection``.

    Against one component the Mahalanobis distance collapses to
    ``(s - mean(s))**2 / var(s, ddof=1)``, so the sign ambiguity of the principal axis --
    which NumPy and MATLAB resolve differently -- cancels: the score is only ever squared.
    Hence no scikit-learn, and no sign-flip heuristics.

    **A zero-variance score gives ``0/0`` -> all-NaN, and that is CORRECT.** The Stage-8 plan
    expected MATLAB's ``mahal`` to *throw* on a rank-0 score (a dead lead makes every segment
    identical) and treated the silent NaN here as a hole in the port. Measured against R2026a:
    MATLAB returns all-NaN too, without complaint (``stage8/matlab_semantics.npz::
    mahal_zero_var``). The feared hole was not there. The dead lead dies four lines further
    on, at ``P_Detection.m:329``, on an empty ``cumsum`` -- see B47.

    So the divide-by-zero is *replicated behaviour*, not an accident, and NumPy's
    ``RuntimeWarning`` is suppressed rather than left to surface as noise from a correct run.
    """
    matrix = np.asarray(a, dtype=np.float64)
    centred = matrix - matrix.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    score: F64 = centred @ vt[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        out: F64 = (score - score.mean()) ** 2 / np.var(score, ddof=1)
    return out
