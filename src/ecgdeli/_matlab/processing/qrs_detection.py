"""Port of ``ECG_Processing/QRS_Detection.m``: detect and delineate the QRS complexes.

The anchor of the toolbox: everything downstream reads the R peaks this writes.

Pipeline: band-pass 0.5-30 Hz -> decimate towards 400 Hz -> pad to a power of two ->
bidirectional Haar SWT (forward + time-reversed, summed, which cancels Haar's group delay)
-> normalise and clip -> a descending adaptive-threshold sweep, three times over -> a 2-of-3
consensus vote across the three repetitions -> per-beat Q/R/S selection against a
dominant-polarity template.

The Q/R/S selection is shared verbatim with ``Check_R_Peaks_Multi`` and lives in
:mod:`._shared`.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabUndefinedError
from ecgdeli._fidelity import fix_active
from ecgdeli._matlab.filtering.ecg_high_low_filter import ECG_High_Low_Filter
from ecgdeli._matlab.processing._shared import select_qrs_peaks
from ecgdeli._matlab.processing.sync_r_peaks import Sync_R_Peaks
from ecgdeli.compat import F64, mdecimate, mquantile, mround, mstd, mswt, wextend_sp0

_N_COLUMNS = 13

#: Decimate towards -- not *to* -- 400 Hz: the ratio is `floor(fs/400)`, so 1000 Hz lands
#: on 500, not 400.
_F_DOWNSAMPLE = 400.0

#: Twenty thresholds, descending, three repetitions.
_N_THRESHOLDS = 20
_N_REP = 3

#: The initial baseline-block length, seconds. Reassigned from the data and carried into the
#: NEXT repetition -- which is the only coupling between them.
_TL_INIT = 4.0

_EPS = float(np.finfo(np.float64).eps)


def _wavelet_envelope(signal: F64, samplerate: float) -> tuple[F64, float]:
    """The bidirectional Haar detail envelope -> ``(Dx, saturation)``. Pure.

    Running the SWT forward and on the time-reversed signal and summing cancels Haar's causal
    half-sample asymmetry, giving a zero-phase QRS energy envelope.
    """
    # The level whose passband sits around 75 Hz -- computed at the DECIMATED rate.
    # fs_d = 500 -> 4; 400/360 -> 3; 250 -> 3; 200 -> 2.
    x = int(np.ceil(np.log2(samplerate / 2 / 30)))
    x = max(x, 1)

    # Extend to the next power of two -- and if the length ALREADY is one, double it. MATLAB's
    # `nextpow2` returns the EXPONENT, so `log2(n) == nextpow2(n)` is true exactly when n is a
    # power of two; the branch looks like a tautology but is not.
    n = signal.size
    exponent = int(np.ceil(np.log2(n))) if n > 1 else 0
    # MATLAB calls this `l`; ruff's E741 bans the bare name, so `L` -- N806 is waived here.
    L = 2 ** (exponent + 1) if float(np.log2(n)) == exponent else 2**exponent
    l1 = (L - n) // 2
    l2 = L - n - l1
    ecg_w = wextend_sp0(signal, l1, "r")
    ecg_w = wextend_sp0(ecg_w, l2, "l")

    # mswt is finest-first, so MATLAB's `swd(x,:)` is `swd[x-1]`. The reverse pass runs on the
    # flipped signal and is flipped back BEFORE the crop, so both land in the original frame.
    _, swd = mswt(ecg_w, x, "haar")
    Dx = swd[x - 1][l2 : L - l1]

    _, swd2 = mswt(ecg_w[::-1], x, "haar")
    Dx2 = swd2[x - 1][::-1][l2 : L - l1]

    # abs of the SUM, not the sum of abs. Then normalise by std (ddof=1) and clip at the 99th
    # percentile -- `saturation` is measured before the clip.
    Dx = np.abs(Dx + Dx2)
    Dx = Dx / mstd(Dx)
    saturation = float(mquantile(Dx, 0.99))
    Dx = np.where(Dx > saturation, saturation, Dx)
    return Dx, saturation


def QRS_Detection(signal: ArrayLike, samplerate: float, *varargin: str) -> F64:
    """Detect and delineate the QRS complexes of one lead.

    Args:
        signal: a single-lead ECG. A row vector is stood up, as MATLAB does; a matrix is a
            ``ValueError``.
        samplerate: Hz.
        *varargin: ``'peaksQRS'`` to take the plain max/min inside each region instead of
            running the dominant-type template, or ``'m'`` to mute (B24: the documented
            ``'mute'`` spelling cannot work).

    Returns:
        The raw **1-based** N x 13 FPT. Columns 4-8 (QRSon, Q, R, S, QRSoff) are written; the
        rest are 0, the "not detected" sentinel. An empty ``(0, 13)`` table stands for
        MATLAB's ``[]`` on the three early-return paths.

    Raises:
        MatlabUndefinedError: for a signal under 4 s (B7 -- the specified behaviour).
    """
    # PARITY(B24): MATLAB's documented 'mute' spelling is dead -- `size(varargin,1)` on a 1xN cell
    # is always 1, so only `varargin{1} == 'm'` could mute, and mute gates nothing but `disp`,
    # which the port does not do. So any option other than 'peaksQRS' is accepted and discarded.
    # R4a dropped the inert `_mute` read; the behaviour is pinned by
    # test_b24_the_mute_option_cannot_be_spelled.
    flag_posR = bool(varargin) and varargin[0] == "peaksQRS"

    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim > 2 or sig.size == 0 or (sig.ndim == 2 and min(sig.shape) != 1):
        raise ValueError("The input ECG signal must be a vector!")
    sig = sig.ravel()

    # A dead lead is not an error: MATLAB warns and hands back an empty table.
    if bool(np.all(np.abs(sig) < _EPS)):
        warnings.warn(
            "The signal values are too small to process. Returning empty FPT table",
            UserWarning,
            stacklevel=2,
        )
        return np.zeros((0, _N_COLUMNS))

    # 0.5-30 Hz band-pass.
    sig = ECG_High_Low_Filter(sig, samplerate, 0.5, 30, "B").ravel()

    # Only when fs > 400 -- so 500 Hz gives r = floor(500/400) = 1, and `decimate(x, 1)` IS
    # called. MATLAB passes straight through; scipy would corrupt the signal (mdecimate
    # handles it, E6). At r > 1 the kept samples do not start at phase 0 either.
    flagdownsample = samplerate > _F_DOWNSAMPLE
    oldsamplerate = samplerate
    oldsignal = sig
    r = 1
    if flagdownsample:
        r = int(np.floor(samplerate / _F_DOWNSAMPLE))
        sig = mdecimate(sig, r)
        samplerate = samplerate / r

    Dx, saturation = _wavelet_envelope(sig, samplerate)

    # Twenty thresholds descending from 1.0 to q95/q99 -- so the region count normally GROWS
    # as the sweep proceeds.
    Thend = float(mquantile(Dx, 0.95)) / saturation
    threshold = np.linspace(1.0, Thend, _N_THRESHOLDS)

    # `Tl` and `rms_Dx_base` are declared HERE, outside the repetition loop, and that is
    # load-bearing -- see the PARITY(B7) note below.
    Tl = _TL_INIT
    rms_Dx_base: F64 | None = None
    R_Cell: list[F64] = []

    Bound_A = np.zeros(0)
    Bound_B = np.zeros(0)

    for _j in range(_N_REP):
        # NR_vec IS reset every repetition; `rms_Dx_base` and `Tl` are NOT. Hoisting this loop
        # body into a helper would silently repair that asymmetry -- do not.
        NR_vec = np.zeros(_N_THRESHOLDS)

        n1 = int(np.floor(samplerate * Tl))
        n2 = int(np.floor(sig.size / n1)) - 1

        # PARITY(B7): `rms_Dx_base` is never preallocated. For a signal under `Tl` seconds,
        # `n1 > len(signal)`, so `n2 = -1`; `~n2` is FALSE in MATLAB, taking the per-block
        # `else` whose `for i=1:n2+1` is `for i=1:0` and does not run, so `rms_Dx_base` is
        # left undefined and the throw fires at first use below (stack_line = 186).
        #
        # `fixed` sets n2 = 0, routing a short signal into the whole-signal branch that
        # already exists three lines away -- the author's own `if ~n2` handling of "shorter
        # than one block"; the bug is that `< 0` does not reach it.
        if fix_active("B7") and n2 < 0:
            n2 = 0

        for i in range(1, n2 + 2):
            if not n2:
                # One block: the 95th percentile of the whole envelope, with 100 ms trimmed
                # off each end.
                edge = int(mround(0.1 * samplerate))
                rms_Dx_base = np.full(
                    Dx.size, mquantile(Dx[edge - 1 : Dx.size - edge], 0.95), dtype=np.float64
                )
            else:
                if rms_Dx_base is None:
                    rms_Dx_base = np.zeros(Dx.size)
                edge = int(mround(0.1 * samplerate))
                if i == 1:
                    # The first block's quantile skips the leading 100 ms.
                    value = mquantile(Dx[edge - 1 : n1], 0.95)
                    rms_Dx_base[0:n1] = value
                elif i == n2 + 1:
                    # The last block's quantile skips the trailing 100 ms -- but the
                    # ASSIGNMENT still covers them.
                    value = mquantile(Dx[(i - 1) * n1 : Dx.size - edge], 0.95)
                    rms_Dx_base[(i - 1) * n1 : Dx.size] = value
                else:
                    value = mquantile(Dx[(i - 1) * n1 : i * n1], 0.95)
                    rms_Dx_base[(i - 1) * n1 : i * n1] = value

        for H in range(1, _N_THRESHOLDS + 1):
            if rms_Dx_base is None:
                # B7's actual throw site. See above.
                raise MatlabUndefinedError(
                    "MATLAB:UndefinedFunction",
                    "Unrecognized function or variable 'rms_Dx_base'.",
                )

            if H == _N_THRESHOLDS:
                # No threshold settled the count, so fall back to the one that produced the
                # LARGEST DROP in regions. Note `threshold(mt)`, not `threshold(mt+1)`: mt
                # indexes the diff, and MATLAB's min returns the first tie, as does argmin.
                mt = int(np.argmin(np.diff(NR_vec[: H - 1])))
                rms_Dx = threshold[mt] * rms_Dx_base
            else:
                rms_Dx = threshold[H - 1] * rms_Dx_base

            # Rising and falling edges of the supra-threshold mask, forced to 0 at both ends
            # so the two boundary vectors always pair up. Bound_A is the first sample INSIDE a
            # region, Bound_B the last.
            Can_Sig_Dx = (Dx > rms_Dx).astype(np.float64)
            Can_Sig_Dx[0] = 0.0
            Can_Sig_Dx[-1] = 0.0
            a, b = Can_Sig_Dx[:-1], Can_Sig_Dx[1:]
            Bound_A = (np.flatnonzero((a == 0) & (b > 0)) + 2).astype(np.float64)
            Bound_B = (np.flatnonzero((a > 0) & (b == 0)) + 1).astype(np.float64)

            # Fuse regions less than 100 ms apart, repeatedly. MATLAB's `while min([]) < 0.1`
            # is FALSE, so a single region does not loop; NumPy raises on an empty reduction,
            # so the guard has to be explicit.
            while Bound_A.size >= 2:
                gaps = (Bound_A[1:] - Bound_B[:-1]) / samplerate
                if not gaps.min() < 0.1:
                    break
                ind = np.flatnonzero(gaps < 0.1)
                Bound_B = np.delete(Bound_B, ind)
                Bound_A = np.delete(Bound_A, ind + 1)

            # Drop regions shorter than 5 ms or longer than 250 ms. The duration is B - A,
            # not B - A + 1.
            duration = (Bound_B - Bound_A) / samplerate
            drop = (duration < 5e-3) | (duration > 0.25)
            Bound_A = Bound_A[~drop]
            Bound_B = Bound_B[~drop]

            # Stop at the first threshold where the region count stops growing. The regions in
            # force at the break are the CURRENT H's (or the degenerate iteration's if the
            # last one took `continue`). The loop's fall-through state is the answer; do not
            # hoist it into something that returns "the best bounds".
            NR_vec[H - 1] = Bound_A.size
            if H > 1:
                dNR = NR_vec[H - 1] - NR_vec[H - 2]
                if dNR <= 0 or H == _N_THRESHOLDS:
                    if Bound_A.size <= 1 or Bound_B.size <= 1:
                        continue
                    # The new block length: 4x the 98th-percentile RR. This carries into the
                    # next repetition.
                    Tl = float(mquantile(np.diff(Bound_A) / samplerate, 0.98)) * 4
                    break

        # The R peak is the region's MIDPOINT -- and (A+B)/2 lands on an exact .5 whenever the
        # region has even length, the hottest mround site in the project. np.round would break
        # ties to even and move R peaks.
        QRS_pos = 0.5 * (Bound_A + Bound_B)
        R_Cell.append(np.asarray(mround(QRS_pos), dtype=np.float64))

    # PARITY(B10): MATLAB's `cell(length(R_Cell))` builds a 3x3 cell (nine cells, six empty)
    # but `Sync_R_Peaks` reads only `length` and walks column 1, so a list of three is the
    # exact equivalent. The deep golden's `@synced` checkpoint dumps the real 3x3.
    FPT_Cell: list[F64] = []
    for cell in R_Cell:
        table = np.zeros((cell.size, _N_COLUMNS))
        table[:, 5] = cell
        FPT_Cell.append(table)

    # The 2-of-3 consensus vote. Can throw B3 when no beat is accepted by any pair.
    FPT_Synced, _ = Sync_R_Peaks(FPT_Cell, samplerate)
    R_Synced: F64 = FPT_Synced[:, 5]

    # Undo the decimation. Note `R_Synced * r` -- NOT `(R_Synced-1)*r + 1`, the true inverse.
    # The off-by-(r-1) is systematic and must be reproduced.
    if flagdownsample:
        samplerate = oldsamplerate
        sig = oldsignal
        R_Synced = R_Synced * r

    if R_Synced.size == 0:
        warnings.warn(
            "No QRS complexes were found. Returning an empty FPT table", UserWarning, stacklevel=2
        )
        return np.zeros((0, _N_COLUMNS))

    n = sig.size
    WB = int(mround(0.05 * samplerate))

    # PARITY(B4): QRS_region is built from the UNTRIMMED R_Synced but R_Synced is trimmed on
    # the next lines, so the beat loop indexes QRS_region with TRIMMED row numbers; if the
    # head trim drops k beats, beat i is delineated inside beat (i+k)'s window. `fixed` builds
    # it after the trims, the only alignment where QRS_region and RPOS_vector match.
    QRS_region: F64 | None = None
    if not fix_active("B4"):
        QRS_region = np.column_stack([R_Synced - WB, R_Synced + WB])

    # The head trim: drop leading beats whose window starts before sample 1.
    if R_Synced[0] - WB < 1:
        ind = np.flatnonzero(R_Synced - WB >= 1)
        R_Synced = R_Synced[ind[0] :] if ind.size else R_Synced[:0]

    # PARITY(B5): TWO defects. (a) it tests `R_Synced(1)+WB` where `R_Synced(end)+WB` is
    # meant, so it essentially never fires; (b) when it does, `R_Synced(ind:end)` keeps the
    # violating TAIL where `R_Synced(1:ind)` was meant. Repairing only (a) would be worse, so
    # `fixed` repairs both -- which also retires B33's QRS_Detection instance for free.
    if R_Synced.size:
        overruns = (R_Synced[0] if not fix_active("B5") else R_Synced[-1]) + WB > n
        if overruns:
            ind = np.flatnonzero(R_Synced + WB <= n)
            if not ind.size:
                R_Synced = R_Synced[:0]
            elif not fix_active("B5"):
                R_Synced = R_Synced[ind[-1] :]
            else:
                R_Synced = R_Synced[: ind[-1] + 1]

    if fix_active("B4"):
        QRS_region = np.column_stack([R_Synced - WB, R_Synced + WB])
    assert QRS_region is not None

    if R_Synced.size < 3:
        warnings.warn(
            "Too little QRS complexes were detected. Returning an empty FPT table",
            UserWarning,
            stacklevel=2,
        )
        return np.zeros((0, _N_COLUMNS))

    # PARITY(B26): 25 ms here, 20 ms in Check_R_Peaks_Multi, and both comments say 20 ms.
    # The sibling file is the specification of what was meant, so `fixed` uses 20.
    donoff = int(mround((20e-3 if fix_active("B26") else 25e-3) * samplerate))

    if not flag_posR:
        QRSon, QPOS, RPOS, SPOS, QRSoff = select_qrs_peaks(sig, R_Synced, QRS_region, WB, donoff)
    else:
        # The 'peaksQRS' path: the plain max/min inside each region, no template. Nothing in
        # ECGdeli calls it, so it has no golden. It inherits B4 and, unlike the default path,
        # clamps the region in place and clamps on/off for EVERY beat, not just first and last.
        QRS_region = np.clip(QRS_region, 1.0, float(n))
        n_beats = R_Synced.size
        RPOS = np.zeros(n_beats)
        QPOS = np.zeros(n_beats)
        SPOS = np.zeros(n_beats)
        for i in range(n_beats):
            lo = int(QRS_region[i, 0])
            hi = int(QRS_region[i, 1])
            # MATLAB's max/min return the FIRST index on a tie, as do argmax/argmin.
            rpeak = lo + int(np.argmax(sig[lo - 1 : hi]))
            speak = rpeak + int(np.argmin(sig[rpeak - 1 : hi]))
            qpeak = lo + int(np.argmin(sig[lo - 1 : rpeak]))
            RPOS[i] = rpeak
            SPOS[i] = speak
            QPOS[i] = qpeak
        QRSon = np.maximum(1.0, QPOS - donoff)
        QRSoff = np.minimum(SPOS + donoff, float(n))

    FPT = np.zeros((R_Synced.size, _N_COLUMNS))
    FPT[:, 3] = QRSon
    FPT[:, 4] = QPOS
    FPT[:, 5] = RPOS
    FPT[:, 6] = SPOS
    FPT[:, 7] = QRSoff

    # A final RR < 250 ms prune. NOT Check_Small_RR: a cruder single-pass version with a
    # strict `<`, always dropping the LATER beat of a pair, run at the ORIGINAL rate.
    remove = np.flatnonzero(np.diff(FPT[:, 5]) / samplerate < 0.25)
    FPT = np.delete(FPT, remove + 1, axis=0)

    return FPT
