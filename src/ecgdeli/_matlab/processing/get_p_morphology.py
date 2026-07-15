"""Port of ``ECG_Processing/Get_P_Morphology.m``.

Classifies each detected P wave as mono-, bi-, or M-shaped (with a ``+``/``-`` polarity) by
peak-picking a heavily low-pass-filtered, QRST-blanked copy of the signal. The file's own
header warns "This code is not tested for robustness on a wide range of signals. Expect NaN or
non-reliable outputs." -- so the fragility below is the *specification*, not accident, and is
reproduced rather than repaired.

A leaf: nothing in ECGdeli calls it. It is ported for completeness (D2) and is the last MATLAB
function in the toolbox to land.

What a reader must not "tidy"
-----------------------------

**The two low-pass filters ignore ``samplerate`` (B27).** ``:56`` and ``:224`` both hardcode
``designfilt(..., 'SampleRate', 1000)``, so the taps are record-independent -- there are exactly
two coefficient vectors in the whole function. ``matlab`` fidelity loads those pinned taps
(:mod:`ecgdeli._matlab.processing._fir_taps`); ``fixed`` re-designs at the true rate. This is the
only fidelity toggle here.

**MATLAB variables persist across loop iterations; Python locals do too, and that is the point.**
``prom``/``index``/``wd``/``posloc``/``negativeloc``/``index1``/``index2`` are assigned inside
guarded blocks and *read* whether or not the guard fired, so a beat can classify off the previous
beat's peak. Do not re-initialise them at the top of the beat loop -- the leakage is load-bearing.
``exist('x','var')`` is modelled with the :data:`_UNSET` sentinel; MATLAB ``[]`` (from
``max([])`` or ``locs([])``) with :data:`_EMPTY`.

**``:173`` uses ``|``, and inside an ``if`` MATLAB short-circuits ``|``/``&`` on scalars.** So
when the left clause is true the right is never evaluated. This is the only reason the line does
not crash: an empty ``prom`` (positive ``findpeaks`` found nothing) forces ``pks`` to NaN, which
makes the left clause true, so ``negmonoprom / prom`` on the empty ``prom`` -- which would throw
``MATLAB:nonLogicalConditional`` (``true && (1x0 logical)``) -- is unreachable, like B14. The
short-circuit is reproduced, and the throw on the dead path with it.

**The padded first-beat branch reads column 3 for the window but column 4 for the pad (`:85-86`),
and the M-shape pass uses column 4 for both (`:243-244`).** That asymmetry is a real slip; kept.

**``Confidencelvl`` (`:329-365`) is computed and printed but never returned.** It has no effect on
``PMorph``/``Peaks``; reproduced for fidelity, not exposed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabError
from ecgdeli._fidelity import strict_matlab
from ecgdeli._matlab.filtering.ecg_baseline_removal import ECG_Baseline_Removal
from ecgdeli._matlab.filtering.isoline_correction import Isoline_Correction
from ecgdeli._matlab.processing._fir_taps import design_lowpass_fir, matlab_taps
from ecgdeli._matlab.processing.remove_qrst import Remove_QRST
from ecgdeli.compat import F64, mfindpeaks_opts, mpadarray

#: `:43-44`. Baseline-removal window/overlap, in seconds / fraction. Not parameters.
_WINDOW_LENGTH = 0.3
_OVERLAP = 0.3

#: `:55`, `:223`. The two low-pass corners, in Hz -- the only values ``lpfrequency`` takes.
_LP_BIPHASIC = 15.0
_LP_MSHAPE = 45.0

#: `:81`, `:86`. The window is padded 25 samples each way ("0.025ms" per the source's comment;
#: it is 25 *samples*).
_PAD = 25

#: `:92` etc. The prominence floor every ``findpeaks`` call shares.
_MIN_PROM = 0.005
#: `:254` etc. The M-shape pass additionally separates its two peaks by this many samples.
_M_MIN_DIST = 15

#: ``exist('x','var') == false`` -- never assigned in this run.
_UNSET = object()
#: MATLAB ``[]`` -- assigned, but empty (``max([])``, ``locs([])``).
_EMPTY = object()


def _isempty(v: object) -> bool:
    """MATLAB ``isempty``: our ``[]`` marker, ``None``, or a zero-length array."""
    if v is _EMPTY or v is None:
        return True
    if isinstance(v, np.ndarray):
        return bool(v.size == 0)
    return False


def _max1(arr: F64) -> tuple[float | None, int | None]:
    """MATLAB ``[m, i] = max(arr)`` over a real vector: first max, NaN ignored, ``[]`` on empty.

    Returns ``(None, None)`` for ``max([])`` so callers can reproduce ``locs([])`` -> ``[]``.
    """
    a = np.asarray(arr, dtype=np.float64).ravel()
    if a.size == 0:
        return None, None
    finite = ~np.isnan(a)
    if not finite.any():
        return float("nan"), 1
    idx = int(np.argmax(np.where(finite, a, -np.inf)))
    return float(a[idx]), idx + 1


def _pk_set(peaks_cell: list[F64 | None], lead: int, row1: int, col1: int, val: float) -> None:
    """``Peaks{lead+1,1}(row1, col1) = val`` -- grow the per-lead matrix with zeros as MATLAB does.

    Every classified beat writes both columns, so the final matrix is ``(n_beats, 2)``; a lead
    with no beats keeps MATLAB's ``[]`` (here ``None``).
    """
    cur = peaks_cell[lead]
    if cur is None:
        cur = np.zeros((row1, 2), dtype=np.float64)
    elif cur.shape[0] < row1:
        cur = np.vstack([cur, np.zeros((row1 - cur.shape[0], 2), dtype=np.float64)])
    cur[row1 - 1, col1 - 1] = val
    peaks_cell[lead] = cur


def _lowpass_taps(lpfrequency: float, samplerate: float) -> F64:
    """B27: ``matlab`` mode uses the pinned 1000 Hz taps regardless of ``samplerate``; ``fixed``
    re-designs the equiripple low-pass at the true rate so the corner lands in the right place."""
    if strict_matlab():
        return matlab_taps(lpfrequency)
    return design_lowpass_fir(lpfrequency, float(samplerate))


def _prepare_lp(signal: F64, samplerate: float, fpt: Sequence[F64], lpfrequency: float) -> F64:
    """`:41-62` / `:212-228`: baseline removal -> isoline -> per-lead QRST blanking -> low-pass.

    ``filtfilt`` of a FIR filter is ``a = [1]``; it is applied per column, exactly as MATLAB
    filters the matrix column-wise.
    """
    from ecgdeli.compat import mfiltfilt

    sig, _ = ECG_Baseline_Removal(signal, samplerate, _WINDOW_LENGTH, _OVERLAP)
    sig, *_ = Isoline_Correction(sig)
    n_leads = sig.shape[1]
    killed = np.zeros_like(sig)
    for i in range(len(fpt)):  # `:50` iterates length(FPT), assumed == n_leads
        col, _ = Remove_QRST(sig[:, i], samplerate, fpt[i])
        killed[:, i] = col
    taps = _lowpass_taps(lpfrequency, samplerate)
    one = np.array([1.0], dtype=np.float64)
    lp = np.zeros_like(killed)
    for i in range(n_leads):
        lp[:, i] = mfiltfilt(taps, one, killed[:, i])
    return lp


def _biphasic_pass(  # a literal transliteration of `:76-202`; do not refactor into pieces
    signal_lp: F64,
    fpt: Sequence[F64],
    pmorph: F64,
    pks: F64,
    invpks: F64,
    negpks: F64,
    peaks_cell: list[F64 | None],
) -> int:
    """`:76-202`: the mono/biphasic pass. Returns the leaked final ``number`` (the `:197` block)."""
    n_leads = signal_lp.shape[1]
    n_samples = signal_lp.shape[0]
    pad_array = np.zeros((n_samples + _PAD, n_leads), dtype=np.float64)  # `:72`

    # Variables that persist across beats/leads (MATLAB never clears them mid-pass). `_UNSET`
    # models `exist(...,'var') == false`; the numeric ones start unset and are read only after a
    # beat has assigned them on any real signal.
    # These are dynamically typed in MATLAB (a findpeaks vector one moment, a scalar the next);
    # typing them ``Any`` keeps the transliteration literal instead of forcing casts the source
    # does not have.
    posloc: Any = _UNSET
    negativeloc: Any = _UNSET
    invloc: Any = None
    negloc: Any = None
    prom: Any = None
    wd: Any = None
    invprom: Any = None
    negprom: Any = None
    invwd: Any = None
    negwd: Any = None
    negmonopks = np.empty(0)
    negmonoprom: float | None = None
    prom_is_scalar = False
    last_number = -1

    for lead in range(n_leads):
        n_beats = fpt[lead].shape[0]
        for number in range(n_beats):  # `:78`
            last_number = number
            onset = fpt[lead][number, 0]
            off3 = fpt[lead][number, 2]
            col4 = fpt[lead][number, 3]

            if onset > _PAD:  # `:80`
                x_start = int(onset) - _PAD
                x_end = int(off3) + _PAD
                pad_array[0, lead] = np.nan  # `:82` sentinel: "no padding used"
            else:  # `:84-87`
                x_start = 1
                x_end = int(off3) + _PAD
                m = int(col4)
                pad_array[: m + _PAD, lead] = mpadarray(
                    signal_lp[:m, lead], _PAD, float(signal_lp[0, lead]), "pre"
                )
            xrange_vals = np.arange(x_start, x_end + 1)

            padded = not np.isnan(pad_array[0, lead])  # `:91`
            if padded:
                data = pad_array[:x_end, lead]
                xl = np.arange(1, x_end + 1)
                peaks, locs, width, prom = mfindpeaks_opts(
                    data, xl, min_prominence=_MIN_PROM, sort_str="descend"
                )
                prom_is_scalar = False
                negmonosig = -pad_array
                _, posidx = _max1(prom)  # `:94`
                posloc = locs[posidx - 1] if posidx is not None else _EMPTY  # `:95`
                negmonopks, negmonoloc, _, negmonoprom1 = mfindpeaks_opts(
                    negmonosig[:x_end, lead], xl, min_prominence=_MIN_PROM, sort_str="descend"
                )
                negmonoprom, negativeindex = _max1(negmonoprom1)  # `:98`
                negativeloc = (
                    negmonoloc[negativeindex - 1] if negativeindex is not None else _EMPTY
                )  # `:99`
            else:  # `:101-108`
                data = signal_lp[xrange_vals - 1, lead]
                peaks, locs, width, prom = mfindpeaks_opts(
                    data, xrange_vals, min_prominence=_MIN_PROM, sort_str="descend"
                )
                prom_is_scalar = False
                negmonosig = -signal_lp
                negmonopks, negmonoloc, _, negmonoprom1 = mfindpeaks_opts(
                    negmonosig[xrange_vals - 1, lead],
                    xrange_vals,
                    min_prominence=_MIN_PROM,
                    sort_str="descend",
                )
                negmonoprom, negmonoidx = _max1(negmonoprom1)  # `:106`
                negativeloc = negmonoloc[negmonoidx - 1] if negmonoidx is not None else _EMPTY

            if peaks.size > 0:  # `:110`
                prom, index = _max1(prom)
                assert index is not None  # peaks nonempty -> prom nonempty -> max has an index
                prom_is_scalar = True
                wd = float(width[index - 1])
                pks[number, lead] = peaks[index - 1]
                posloc = locs[index - 1]  # `:114`
            else:
                pks[number, lead] = np.nan  # `:116`

            if locs.size > 0:  # `:119`
                inv_signal_lp = -signal_lp
                r_lo = int(posloc)
                # `:122` neg peak behind the first positive peak (default location order)
                invpeaks, invloc_arr, invwidth, invprom_arr = mfindpeaks_opts(
                    inv_signal_lp[r_lo - 1 : x_end, lead],
                    np.arange(r_lo, x_end + 1),
                    min_prominence=_MIN_PROM,
                )
                # `:124` neg peak in front of the first positive peak
                negpeaks, negloc_arr, negwidth, negprom_arr = mfindpeaks_opts(
                    inv_signal_lp[x_start - 1 : r_lo, lead],
                    np.arange(x_start, r_lo + 1),
                    min_prominence=_MIN_PROM,
                )
                if invpeaks.size > 0:  # `:125`
                    invprom, invidx = _max1(invprom_arr)
                    assert invidx is not None
                    invpks[number, lead] = invpeaks[invidx - 1]
                    invwd = float(invwidth[invidx - 1])
                    invloc = invloc_arr[invidx - 1]
                else:
                    invpks[number, lead] = np.nan  # `:131`
                    invprom = 0.0
                if negpeaks.size > 0:  # `:134`
                    negprom, negidx = _max1(negprom_arr)
                    assert negidx is not None
                    negpks[number, lead] = negpeaks[negidx - 1]
                    negwd = float(negwidth[negidx - 1])
                    negloc = negloc_arr[negidx - 1]
                else:
                    negpks[number, lead] = np.nan  # `:140`
                    negprom = 0.0

            # `:145-160` prominence/width ratios (NaN/0-initialised each beat).
            prom_rel = np.nan
            width_rel = 0.0
            neg_prom_rel = np.nan
            neg_width_rel = 0.0
            if not np.isnan(pks[number, lead]) and not np.isnan(invpks[number, lead]):
                prom_rel = prom / invprom
                width_rel = wd / invwd
            if not np.isnan(pks[number, lead]) and not np.isnan(negpks[number, lead]):
                neg_prom_rel = prom / negprom
                neg_width_rel = wd / negwd

            row1 = number + 1
            if (  # `:162` positive biphasic
                not np.isnan(invpks[number, lead])
                and 7 / 20 < prom_rel < 20 / 7
                and 2 / 3 < width_rel < 3 / 2
                and invprom > negprom
            ):
                pmorph[number, lead] = 2
                _pk_set(peaks_cell, lead, row1, 1, float(posloc))
                _pk_set(peaks_cell, lead, row1, 2, float(invloc))
            elif (  # `:167` negative biphasic
                not np.isnan(negpks[number, lead])
                and 7 / 20 < neg_prom_rel < 20 / 7
                and 2 / 3 < neg_width_rel < 3 / 2
                and invprom < negprom
            ):
                pmorph[number, lead] = -2
                _pk_set(peaks_cell, lead, row1, 1, float(negloc))
                _pk_set(peaks_cell, lead, row1, 2, float(posloc))
            else:  # `:172` monophasic -- distinguish polarity
                # `:173`. The top-level operator is ``|``, and inside an ``if`` condition MATLAB
                # short-circuits ``|``/``&`` on scalar operands (unlike ``|`` in an assignment).
                # So when clause1 is true, clause2 is never evaluated -- which is the only reason
                # this line does not crash: an empty ``prom`` (positive ``findpeaks`` found
                # nothing) means ``pks`` is NaN, which makes clause1 true, so the empty-``prom``
                # division in clause2 is unreachable. The raise below reproduces the throw MATLAB
                # *would* give if that path were ever reached (``true && (1x0 logical)``).
                clause1 = bool(np.isnan(pks[number, lead]) and negmonopks.size > 0)
                if clause1:
                    take_neg = True
                elif _isempty(negmonoprom):
                    take_neg = False
                elif not prom_is_scalar:
                    raise MatlabError(
                        "MATLAB:nonLogicalConditional",
                        "Operands to the || and && operators must be convertible to "
                        "logical scalar values.",
                    )
                else:
                    take_neg = bool(negmonoprom / prom > 1)
                if take_neg:
                    pmorph[number, lead] = -1
                    if negativeloc is not _UNSET:  # `:175` exist('negativeloc','var')
                        _pk_set(peaks_cell, lead, row1, 1, float(negativeloc))
                        _pk_set(peaks_cell, lead, row1, 2, np.nan)
                    else:
                        _pk_set(peaks_cell, lead, row1, 1, np.nan)
                        _pk_set(peaks_cell, lead, row1, 2, np.nan)
                else:
                    pmorph[number, lead] = 1
                    if (  # `:184`
                        not _isempty(posloc)
                        and posloc is not _UNSET
                        and not np.isnan(pks[number, lead])
                    ):
                        _pk_set(peaks_cell, lead, row1, 1, float(posloc))
                        _pk_set(peaks_cell, lead, row1, 2, np.nan)
                    else:
                        _pk_set(peaks_cell, lead, row1, 1, np.nan)
                        _pk_set(peaks_cell, lead, row1, 2, np.nan)

    return last_number


def _mshape_pass(  # a literal transliteration of `:206-325`; do not refactor into pieces
    msignal_lp: F64,
    neg_msig: F64,
    fpt: Sequence[F64],
    pmorph: F64,
    peaks_cell: list[F64 | None],
) -> None:
    """`:206-325`: reclassify beats currently ``1``/``-1`` as ``3``/``-3`` if they are M-shaped."""
    n_leads = msignal_lp.shape[1]
    n_samples = msignal_lp.shape[0]
    pad_array = np.zeros((n_samples + _PAD, n_leads), dtype=np.float64)  # `:231`

    index1: Any = _UNSET
    index2: Any = _UNSET

    for lead in range(n_leads):
        n_beats = fpt[lead].shape[0]
        for number in range(n_beats):
            onset = fpt[lead][number, 0]
            col4 = fpt[lead][number, 3]

            if onset > _PAD:  # `:238`
                x_start = int(onset) - _PAD
                x_end = int(fpt[lead][number, 2]) + _PAD  # `:239` column 3
                pad_array[0, lead] = np.nan
            else:  # `:242-244` -- column 4 for BOTH the window and the pad
                x_start = 1
                x_end = int(col4) + _PAD
                m = int(col4)
                pad_array[: m + _PAD, lead] = mpadarray(
                    msignal_lp[:m, lead], _PAD, float(msignal_lp[0, lead]), "pre"
                )
            xrange_vals = np.arange(x_start, x_end + 1)
            padded = not np.isnan(pad_array[0, lead])
            row1 = number + 1

            for polarity in (1, -1):
                if pmorph[number, lead] != polarity:  # `:252` / `:289`
                    continue
                if padded:
                    src = pad_array[:x_end, lead]
                    xl = np.arange(1, x_end + 1)
                else:
                    base = msignal_lp if polarity == 1 else neg_msig  # `:256` vs `:293`
                    src = base[xrange_vals - 1, lead]
                    xl = xrange_vals
                mpeaks, mlocs, _, _ = mfindpeaks_opts(
                    src, xl, min_prominence=_MIN_PROM, min_distance=_M_MIN_DIST, sort_str="descend"
                )
                if mpeaks.size > 1:  # `:259` / `:296`
                    pks1 = float(mpeaks[0])
                    index1 = float(mlocs[0])
                    pks2 = float(mpeaks[1])
                    index2 = float(mlocs[1])
                else:
                    pks1 = np.nan
                    pks2 = np.nan
                if index1 is not _UNSET and index2 is not _UNSET:  # `:271` / `:308`
                    sep = abs(index1 - index2)
                    if (
                        not np.isnan(pks1)
                        and not np.isnan(pks2)
                        and 15 < sep < 45
                        and 0.45 < abs(pks1) / (abs(pks1) + abs(pks2)) < 0.6
                    ):
                        pmorph[number, lead] = 3 if polarity == 1 else -3
                        lo, hi = (index1, index2) if index1 < index2 else (index2, index1)
                        _pk_set(peaks_cell, lead, row1, 1, float(lo))
                        _pk_set(peaks_cell, lead, row1, 2, float(hi))


def _confidence(pmorph: F64, fpt: Sequence[F64]) -> None:
    """`:329-365`: per-lead dominant-shape verdict. Computed and printed, never returned."""
    labels = {
        1: "pos. monophasic",
        2: "neg. monophasic",
        3: "pos. biphasic",
        4: "neg. biphasic",
        5: "pos. m-shaped",
        6: "neg. m-shaped/notched",
    }
    n_rows = pmorph.shape[0]
    for lead in range(len(fpt)):
        col = pmorph[:, lead]
        shape = [
            int(np.sum(col == 1)),
            int(np.sum(col == -1)),
            int(np.sum(col == 2)),
            int(np.sum(col == -2)),
            int(np.sum(col == 3)),
            int(np.sum(col == -3)),
        ]
        dom = int(np.argmax(shape)) + 1  # first max, 1-based
        if n_rows and shape[dom - 1] > 0:
            conf = shape[dom - 1] / n_rows
            print(f"Lead no. {lead + 1} is {labels[dom]} with a probability of {conf:g}")


def Get_P_Morphology(
    signal: ArrayLike, samplerate: float, FPT: Sequence[ArrayLike]
) -> tuple[F64, list[F64 | None]]:
    """``Get_P_Morphology.m:1``: P-wave morphology for every detected P wave, per lead.

    Args:
        signal: the **unfiltered** ECG, samples x leads.
        samplerate: sample rate in Hz (ignored by the filters -- B27).
        FPT: the per-lead FPT cell (a sequence of ``(n_beats, >=4)`` 1-based tables) as
            ``Annotate_ECG_Multi`` produces.

    Returns:
        ``(PMorph, Peaks)``. ``PMorph`` is ``(n_beats, n_leads)`` of integer labels
        ``{-3,-2,-1,0,1,2,3}`` (``+/-`` polarity; 1 mono, 2 bi, 3 M-shaped; 0 undetectable).
        ``Peaks`` is a per-lead list of ``(n_beats, 2)`` peak-location tables (or ``None`` for a
        lead with no beats), in the padded 1-based frame.
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim == 1:
        sig = sig[:, None]
    fpt = [np.asarray(f, dtype=np.float64) for f in FPT]
    n_leads = sig.shape[1]

    # `:68-71`. Row count is taken from lead 1 only; a lead with more beats grows the arrays,
    # so preallocate to the widest lead to match MATLAB's final shape without auto-growth.
    n_rows = max((f.shape[0] for f in fpt), default=fpt[0].shape[0] if fpt else 0)
    n_rows = max(n_rows, fpt[0].shape[0]) if fpt else 0
    pks = np.zeros((n_rows, n_leads), dtype=np.float64)
    invpks = np.zeros((n_rows, n_leads), dtype=np.float64)
    negpks = np.zeros((n_rows, n_leads), dtype=np.float64)
    pmorph = np.zeros((n_rows, n_leads), dtype=np.float64)
    peaks_cell: list[F64 | None] = [None] * len(fpt)

    signal_lp = _prepare_lp(sig, samplerate, fpt, _LP_BIPHASIC)
    last_number = _biphasic_pass(signal_lp, fpt, pmorph, pks, invpks, negpks, peaks_cell)

    # `:197-202`. Keyed on the leaked final `number`: if that beat is NaN across every lead,
    # zero its whole PMorph row.
    if last_number >= 0 and bool(np.all(np.isnan(pks[last_number, :]))):
        pmorph[last_number, :] = 0
        print(f"No shape detection possible for P-wave no. {last_number + 1}")
    print("Checking for biphasic P-waves done, continuing with checking for M-shaped P-waves")

    # `:210-228`. Fresh baseline/isoline/QRST prep from the ORIGINAL signal, then the 45 Hz LP.
    msignal_lp = _prepare_lp(sig, samplerate, fpt, _LP_MSHAPE)
    neg_msig = -msignal_lp
    _mshape_pass(msignal_lp, neg_msig, fpt, pmorph, peaks_cell)

    _confidence(pmorph, fpt)
    print("Done")
    return pmorph, peaks_cell
