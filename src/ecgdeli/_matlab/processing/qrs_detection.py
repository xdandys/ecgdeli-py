"""Port of ``ECG_Processing/QRS_Detection.m``.

The anchor of the whole toolbox: everything downstream reads the R peaks this writes
(``T_Detection`` reads columns 6 and 8, ``P_Detection`` reads 5 and 6).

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
from ecgdeli._fidelity import strict_matlab
from ecgdeli._matlab.filtering.ecg_high_low_filter import ECG_High_Low_Filter
from ecgdeli._matlab.processing._shared import select_qrs_peaks
from ecgdeli._matlab.processing.sync_r_peaks import Sync_R_Peaks
from ecgdeli.compat import F64, mdecimate, mquantile, mround, mstd, mswt, wextend_sp0

_N_COLUMNS = 13

#: `QRS_Detection.m:96`. Decimate towards -- not *to* -- 400 Hz: the ratio is
#: `floor(fs/400)`, so 1000 Hz lands on 500, not 400.
_F_DOWNSAMPLE = 400.0

#: `:144-149`. Twenty thresholds, descending, three repetitions.
_N_THRESHOLDS = 20
_N_REP = 3

#: `:148`. The initial baseline-block length, seconds. Reassigned from the data at `:230`
#: and carried into the NEXT repetition -- which is the only coupling between them.
_TL_INIT = 4.0

_EPS = float(np.finfo(np.float64).eps)


def _wavelet_envelope(signal: F64, samplerate: float) -> tuple[F64, float]:
    """`:108-140` -> ``(Dx, saturation)``. Pure; no state falls through.

    The bidirectional Haar detail at level ``x``. Running the SWT forward and on the
    time-reversed signal and summing cancels Haar's causal half-sample asymmetry, giving a
    zero-phase QRS energy envelope.
    """
    # `:111-114`. The level whose passband sits around 75 Hz -- computed at the DECIMATED
    # rate. fs_d = 500 -> 4; 400/360 -> 3; 250 -> 3; 200 -> 2.
    x = int(np.ceil(np.log2(samplerate / 2 / 30)))
    x = max(x, 1)

    # `:117-125`. Extend to the next power of two -- and if the length ALREADY is one,
    # double it. MATLAB's `nextpow2` returns the EXPONENT, so `log2(n) == nextpow2(n)` is
    # true exactly when n is a power of two; read as "the next power of two" it looks like a
    # tautology and the branch looks dead. It is not.
    n = signal.size
    exponent = int(np.ceil(np.log2(n))) if n > 1 else 0
    # MATLAB calls this `l`; ruff's E741 bans the bare name, so `L` -- N806 is waived here.
    L = 2 ** (exponent + 1) if float(np.log2(n)) == exponent else 2**exponent
    l1 = (L - n) // 2
    l2 = L - n - l1
    ecg_w = wextend_sp0(signal, l1, "r")
    ecg_w = wextend_sp0(ecg_w, l2, "l")

    # `:129-136`. mswt is finest-first, so MATLAB's `swd(x,:)` is `swd[x-1]`. The reverse
    # pass runs on the flipped signal and is flipped back BEFORE the crop, so both land in
    # the original signal's frame.
    _, swd = mswt(ecg_w, x, "haar")
    Dx = swd[x - 1][l2 : L - l1]

    _, swd2 = mswt(ecg_w[::-1], x, "haar")
    Dx2 = swd2[x - 1][::-1][l2 : L - l1]

    # `:137-140`. abs of the SUM, not the sum of abs. Then normalise by std (ddof=1) and
    # clip at the 99th percentile -- `saturation` is measured before the clip.
    Dx = np.abs(Dx + Dx2)
    Dx = Dx / mstd(Dx)
    saturation = float(mquantile(Dx, 0.99))
    Dx = np.where(Dx > saturation, saturation, Dx)
    return Dx, saturation


def QRS_Detection(signal: ArrayLike, samplerate: float, *varargin: str) -> F64:
    """``QRS_Detection.m:46``: detect and delineate the QRS complexes of one lead.

    Args:
        signal: a single-lead ECG. A row vector is stood up, as MATLAB does; a matrix is a
            ``ValueError``.
        samplerate: Hz.
        *varargin: ``'peaksQRS'`` to take the plain max/min inside each region instead of
            running the dominant-type template, or ``'m'`` to mute. See B24 for why
            ``'mute'`` -- the *documented* spelling -- cannot work.

    Returns:
        The raw **1-based** N x 13 FPT. Columns 4-8 (QRSon, Q, R, S, QRSoff) are written;
        the rest are 0, the "not detected" sentinel. An empty ``(0, 13)`` table stands for
        MATLAB's ``[]`` on the three early-return paths.

    Raises:
        MatlabUndefinedError: for a signal under 4 s. That is B7, and it is the specified
            behaviour, not an accident of the port.
    """
    flag_posR = False
    if varargin:
        if varargin[0] == "peaksQRS":
            flag_posR = True

        # PARITY(B24): `:53` reads
        #     if size(varargin,1) == 2 && strcmp(varargin{2},'mute') || strcmp(varargin{1},'m')
        # `varargin` is a 1xN cell, so `size(varargin,1)` is ALWAYS 1 and never 2. The
        # 'mute' spelling -- the one the help text documents -- is therefore DEAD CODE, and
        # since `&&` binds tighter than `||`, the whole left operand collapses to false.
        # Only `varargin{1} == 'm'` can mute, which also rules out combining it with
        # 'peaksQRS', as both are read from varargin{1}.
        #
        # `mute` gates nothing but `disp`, and the port does not print, so it is accepted
        # and discarded. Recorded as a deviation in PARITY.md rather than modelled.
        _mute = varargin[0] == "m"

    # `:67-74`.
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim > 2 or sig.size == 0 or (sig.ndim == 2 and min(sig.shape) != 1):
        raise ValueError("The input ECG signal must be a vector!")
    sig = sig.ravel()

    # `:76-81`. A dead lead is not an error: MATLAB warns and hands back an empty table.
    # Pinned by tests/goldens/crash/flat_lead.npz, whose `threw` field is 0.
    if bool(np.all(np.abs(sig) < _EPS)):
        warnings.warn(
            "The signal values are too small to process. Returning empty FPT table",
            UserWarning,
            stacklevel=2,
        )
        return np.zeros((0, _N_COLUMNS))

    # `:86-90`. 0.5-30 Hz. Note the comment says "Highpass 5Hz" and the code says 0.5.
    sig = ECG_High_Low_Filter(sig, samplerate, 0.5, 30, "B").ravel()

    # `:96-106`. Only when fs > 400 -- so 500 Hz gives r = floor(500/400) = 1, and
    # `decimate(x, 1)` IS called. MATLAB passes straight through; scipy would filter and
    # corrupt the signal (compat.mdecimate handles it, E6). At r > 1 the kept samples do
    # not start at phase 0 either.
    flagdownsample = samplerate > _F_DOWNSAMPLE
    oldsamplerate = samplerate
    oldsignal = sig
    r = 1
    if flagdownsample:
        r = int(np.floor(samplerate / _F_DOWNSAMPLE))
        sig = mdecimate(sig, r)
        samplerate = samplerate / r

    Dx, saturation = _wavelet_envelope(sig, samplerate)

    # `:144-146`. Twenty thresholds descending from 1.0 to q95/q99 -- so the region count
    # normally GROWS as the sweep proceeds.
    Thend = float(mquantile(Dx, 0.95)) / saturation
    threshold = np.linspace(1.0, Thend, _N_THRESHOLDS)

    # `:148-150`. `Tl` and `rms_Dx_base` are declared HERE, outside the repetition loop, and
    # that is load-bearing -- see the PARITY(B7) note below. `R_Cell=cell(length(Tl),1)` is
    # a 1x1 cell (length of the scalar 4) that grows to 3x1 in the loop; a list is exact.
    Tl = _TL_INIT
    rms_Dx_base: F64 | None = None
    R_Cell: list[F64] = []

    Bound_A = np.zeros(0)
    Bound_B = np.zeros(0)

    for _j in range(_N_REP):
        # `:156`. NR_vec IS reset every repetition. `rms_Dx_base` and `Tl`, three lines
        # away, are NOT. That asymmetry is the single most fixable-looking thing in the
        # file, and hoisting this loop body into a helper would silently repair it.
        NR_vec = np.zeros(_N_THRESHOLDS)

        n1 = int(np.floor(samplerate * Tl))
        n2 = int(np.floor(sig.size / n1)) - 1

        # PARITY(B7): `:156-172`. `rms_Dx_base` is never preallocated. For a signal under
        # `Tl` seconds, `n1 > len(signal)`, so `n2 = -1`; `~n2` is then FALSE (any non-zero
        # is truthy in MATLAB), which takes the per-block `else` -- whose loop header
        # `for i=1:n2+1` is `for i=1:0` and does not execute. `rms_Dx_base` is left
        # undefined and `:186` throws.
        #
        # Measured: tests/goldens/crash/B7_short_signal.npz pins `MATLAB:UndefinedFunction`
        # with `stack_line = 186` -- the FIRST USE, thirty lines below the missing
        # preallocation the register blames (PORTING-PLAN E19; the register said :156). The
        # raise therefore belongs at first use, not here, or the stack would not correspond.
        #
        # `fixed` sets n2 = 0, which routes a short signal into the whole-signal branch that
        # ALREADY EXISTS three lines away for exactly this case. That is not an invention:
        # `if ~n2` is the author's own handling of "shorter than one block", and the bug is
        # that `< 0` does not reach it.
        if not strict_matlab() and n2 < 0:
            n2 = 0

        for i in range(1, n2 + 2):
            if not n2:
                # `:162`. One block: the 95th percentile of the whole envelope, with 100 ms
                # trimmed off each end.
                edge = int(mround(0.1 * samplerate))
                rms_Dx_base = np.full(
                    Dx.size, mquantile(Dx[edge - 1 : Dx.size - edge], 0.95), dtype=np.float64
                )
            else:
                if rms_Dx_base is None:
                    rms_Dx_base = np.zeros(Dx.size)
                edge = int(mround(0.1 * samplerate))
                if i == 1:
                    # `:165`. The first block's quantile skips the leading 100 ms.
                    value = mquantile(Dx[edge - 1 : n1], 0.95)
                    rms_Dx_base[0:n1] = value
                elif i == n2 + 1:
                    # `:167`. The last block's quantile skips the trailing 100 ms -- but the
                    # ASSIGNMENT still covers them.
                    value = mquantile(Dx[(i - 1) * n1 : Dx.size - edge], 0.95)
                    rms_Dx_base[(i - 1) * n1 : Dx.size] = value
                else:
                    value = mquantile(Dx[(i - 1) * n1 : i * n1], 0.95)
                    rms_Dx_base[(i - 1) * n1 : i * n1] = value

        for H in range(1, _N_THRESHOLDS + 1):
            if rms_Dx_base is None:
                # `:186` -- B7's actual throw site. See above.
                raise MatlabUndefinedError(
                    "MATLAB:UndefinedFunction",
                    "Unrecognized function or variable 'rms_Dx_base'.",
                )

            if H == _N_THRESHOLDS:
                # `:182-184`. No threshold settled the count, so fall back to the one that
                # produced the LARGEST DROP in regions. Note `threshold(mt)`, not
                # `threshold(mt+1)`: mt indexes the diff, and MATLAB's min returns the first
                # tie, as does argmin.
                mt = int(np.argmin(np.diff(NR_vec[: H - 1])))
                rms_Dx = threshold[mt] * rms_Dx_base
            else:
                rms_Dx = threshold[H - 1] * rms_Dx_base

            # `:192-204`. Rising and falling edges of the supra-threshold mask, forced to 0
            # at both ends so the two boundary vectors always pair up. Bound_A is the first
            # sample INSIDE a region, Bound_B the last.
            Can_Sig_Dx = (Dx > rms_Dx).astype(np.float64)
            Can_Sig_Dx[0] = 0.0
            Can_Sig_Dx[-1] = 0.0
            a, b = Can_Sig_Dx[:-1], Can_Sig_Dx[1:]
            Bound_A = (np.flatnonzero((a == 0) & (b > 0)) + 2).astype(np.float64)
            Bound_B = (np.flatnonzero((a > 0) & (b == 0)) + 1).astype(np.float64)

            # `:207-211`. Fuse regions less than 100 ms apart, repeatedly.
            #
            # MATLAB's `while min([]) < 0.1` is FALSE -- `min` of an empty vector is `[]`,
            # and `while []` does not enter. A single region therefore does not loop. NumPy
            # raises on an empty reduction, so the guard has to be explicit.
            while Bound_A.size >= 2:
                gaps = (Bound_A[1:] - Bound_B[:-1]) / samplerate
                if not gaps.min() < 0.1:
                    break
                ind = np.flatnonzero(gaps < 0.1)
                Bound_B = np.delete(Bound_B, ind)
                Bound_A = np.delete(Bound_A, ind + 1)

            # `:214-216`. Drop regions shorter than 5 ms or longer than 250 ms. The duration
            # is B - A, not B - A + 1.
            duration = (Bound_B - Bound_A) / samplerate
            drop = (duration < 5e-3) | (duration > 0.25)
            Bound_A = Bound_A[~drop]
            Bound_B = Bound_B[~drop]

            # `:221-234`. Stop at the first threshold where the region count stops growing.
            # The regions in force at the break are the CURRENT H's, not H-1's -- and if the
            # last iteration took the `continue`, they are that degenerate iteration's. The
            # loop's fall-through state is the answer; do not hoist it into something that
            # returns "the best bounds".
            NR_vec[H - 1] = Bound_A.size
            if H > 1:
                dNR = NR_vec[H - 1] - NR_vec[H - 2]
                if dNR <= 0 or H == _N_THRESHOLDS:
                    if Bound_A.size <= 1 or Bound_B.size <= 1:
                        continue
                    # `:230`. The new block length: 4x the 98th-percentile RR. This is what
                    # carries into the next repetition.
                    Tl = float(mquantile(np.diff(Bound_A) / samplerate, 0.98)) * 4
                    break

        # `:237-238`. The R peak is the region's MIDPOINT -- and (A+B)/2 lands on an exact
        # .5 whenever the region has even length, which makes this the hottest mround site
        # in the project. np.round would break ties to even and move R peaks.
        QRS_pos = 0.5 * (Bound_A + Bound_B)
        R_Cell.append(np.asarray(mround(QRS_pos), dtype=np.float64))

    # `:245-249`. PARITY(B10): `cell(length(R_Cell))` is `cell(3)`, which builds a 3x3 cell
    # array -- nine cells, six of them empty. It works only because `Sync_R_Peaks` reads
    # `length(FPT_Cell)`, which is 3 for a 3x3, and MATLAB's linear indexing then walks
    # column 1. A Python list of three IS the corrected version, and there is no
    # behavioural difference to replicate -- but the deep golden's `@synced` checkpoint
    # dumps the real 3x3, so its three real tables sit at FPT_Cell__000/003/006.
    FPT_Cell: list[F64] = []
    for cell in R_Cell:
        table = np.zeros((cell.size, _N_COLUMNS))
        table[:, 5] = cell
        FPT_Cell.append(table)

    # `:251-252`. The 2-of-3 consensus vote. Can throw B3 when no beat is accepted by any
    # pair -- e.g. a lead so noisy that the three repetitions never agree.
    FPT_Synced, _ = Sync_R_Peaks(FPT_Cell, samplerate)
    R_Synced: F64 = FPT_Synced[:, 5]

    # `:256-260`. Undo the decimation. Note `R_Synced * r` -- NOT `(R_Synced-1)*r + 1`,
    # which is the true inverse. The off-by-(r-1) is systematic and must be reproduced.
    if flagdownsample:
        samplerate = oldsamplerate
        sig = oldsignal
        R_Synced = R_Synced * r

    # `:264-267`.
    if R_Synced.size == 0:
        warnings.warn(
            "No QRS complexes were found. Returning an empty FPT table", UserWarning, stacklevel=2
        )
        return np.zeros((0, _N_COLUMNS))

    n = sig.size
    WB = int(mround(0.05 * samplerate))

    # PARITY(B4): `:271`. QRS_region is built from the UNTRIMMED R_Synced, and R_Synced is
    # trimmed on the very next lines. The beat loop then indexes QRS_region with TRIMMED row
    # numbers, so if the head trim drops k beats, beat i is delineated inside beat (i+k)'s
    # search window. The trailing rows of QRS_region are simply never read.
    #
    # `fixed` builds it after the trims, which is the only alignment in which QRS_region and
    # RPOS_vector are indexed by the same thing.
    QRS_region: F64 | None = None
    if strict_matlab():
        QRS_region = np.column_stack([R_Synced - WB, R_Synced + WB])

    # `:274-277`. The head trim: drop leading beats whose window starts before sample 1.
    if R_Synced[0] - WB < 1:
        ind = np.flatnonzero(R_Synced - WB >= 1)
        R_Synced = R_Synced[ind[0] :] if ind.size else R_Synced[:0]

    # PARITY(B5): `:278-280`. TWO defects, not one.
    #   (a) it tests `R_Synced(1)+WB` where `R_Synced(end)+WB` is meant -- the FIRST peak
    #       against the RIGHT edge, which would need the record to be shorter than R1+WB.
    #       So it essentially never fires;
    #   (b) even when it does, `R_Synced(ind:end)` keeps the TAIL from the last valid beat
    #       -- precisely the beats that violate the bound -- where `R_Synced(1:ind)` was
    #       meant.
    # Repairing only (a) would make things strictly worse. The comment above it says
    # "Recheck first and FINAL R peaks", and the correct first-peak version sits three lines
    # up, so `fixed` repairs both. It also retires B33's QRS_Detection instance for free:
    # the tail beats whose +-WB template window runs off the end are exactly the ones (b)
    # was supposed to remove.
    if R_Synced.size:
        overruns = (R_Synced[0] if strict_matlab() else R_Synced[-1]) + WB > n
        if overruns:
            ind = np.flatnonzero(R_Synced + WB <= n)
            if not ind.size:
                R_Synced = R_Synced[:0]
            elif strict_matlab():
                R_Synced = R_Synced[ind[-1] :]
            else:
                R_Synced = R_Synced[: ind[-1] + 1]

    if not strict_matlab():
        QRS_region = np.column_stack([R_Synced - WB, R_Synced + WB])
    assert QRS_region is not None

    # `:284-288`.
    if R_Synced.size < 3:
        warnings.warn(
            "Too little QRS complexes were detected. Returning an empty FPT table",
            UserWarning,
            stacklevel=2,
        )
        return np.zeros((0, _N_COLUMNS))

    # PARITY(B26): 25 ms here, 20 ms in Check_R_Peaks_Multi, and both comments say 20 ms.
    # The sibling file is the specification of what was meant, so `fixed` uses 20.
    donoff = int(mround((25e-3 if strict_matlab() else 20e-3) * samplerate))

    if not flag_posR:
        QRSon, QPOS, RPOS, SPOS, QRSoff = select_qrs_peaks(sig, R_Synced, QRS_region, WB, donoff)
    else:
        # `:449-465`. The 'peaksQRS' path: the plain max/min inside each region, with no
        # template and no extremum set. Nothing in ECGdeli calls it, so it has no golden
        # anywhere and after the licence expires it never can. It inherits B4 (it reads the
        # same untrimmed QRS_region) and, unlike the default path, clamps the region in
        # place and clamps on/off for EVERY beat rather than just the first and last.
        QRS_region = np.clip(QRS_region, 1.0, float(n))
        n_beats = R_Synced.size
        RPOS = np.zeros(n_beats)
        QPOS = np.zeros(n_beats)
        SPOS = np.zeros(n_beats)
        for i in range(n_beats):
            lo = int(QRS_region[i, 0])
            hi = int(QRS_region[i, 1])
            # MATLAB's max/min return the FIRST index on a tie, and so do argmax/argmin.
            rpeak = lo + int(np.argmax(sig[lo - 1 : hi]))
            speak = rpeak + int(np.argmin(sig[rpeak - 1 : hi]))
            qpeak = lo + int(np.argmin(sig[lo - 1 : rpeak]))
            RPOS[i] = rpeak
            SPOS[i] = speak
            QPOS[i] = qpeak
        QRSon = np.maximum(1.0, QPOS - donoff)
        QRSoff = np.minimum(SPOS + donoff, float(n))

    # `:468-472`.
    FPT = np.zeros((R_Synced.size, _N_COLUMNS))
    FPT[:, 3] = QRSon
    FPT[:, 4] = QPOS
    FPT[:, 5] = RPOS
    FPT[:, 6] = SPOS
    FPT[:, 7] = QRSoff

    # `:474-476`. A final RR < 250 ms prune. This is NOT Check_Small_RR: it is a cruder,
    # single-pass version with a strict `<` (Check_Small_RR uses `<=` and loops), it always
    # drops the LATER beat of a pair, and it runs at the ORIGINAL rate -- whereas
    # Check_Small_RR already ran inside Sync_R_Peaks at the decimated one.
    remove = np.flatnonzero(np.diff(FPT[:, 5]) / samplerate < 0.25)
    FPT = np.delete(FPT, remove + 1, axis=0)

    return FPT
