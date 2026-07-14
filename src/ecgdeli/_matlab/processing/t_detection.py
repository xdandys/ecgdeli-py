"""Port of ``ECG_Processing/T_Detection.m``.

The largest function in ECGdeli (535 lines) and the densest concentration of replicated
defects in the project: **B9, B11, B12, B13, B15, B19, B23** all live here, plus three
crash paths that were not in the register until Stage 7 went looking.

Reads FPT columns **4** (QRS onset), **6** (R peak), **7** (S peak) and **8** (QRS offset).
Writes **9** (L point), **10** (T onset), **11** (T peak), **12** (T offset). No other column
is touched and the row count never changes -- which is what makes the input FPT
reconstructible from the banked ``@exit`` checkpoint by zeroing 9-12.

The module is split into private stages that mirror the nine MATLAB checkpoints one for one
(``_wavelet`` / ``_tpos`` / ``_isoline`` / ``_repair_isoline`` / ``_t_type`` / ``_tpeak`` /
``_delineate`` / ``_place_l_point``). That is not decoration: the Tier-2 gate replays all
1849 corpus lead-records through each stage independently, so a failure names the stage that
broke instead of just the FPT that came out wrong.

Three things a reader will want to tidy, and must not
-----------------------------------------------------

**Do not fuse the two 7-branch cascades in ``_tpeak``.** `:310-347` (T_type > 0) and
`:349-387` (T_type <= 0) look like mirror images. They are not: ``normal``'s *meaning*
inverts between them (in the first, ``normal=1`` means "positive peak"; in the second it
means "negative peak"), and the `max`/`min` in the +-40 ms refinement swap with it. Fusing
them under a polarity parameter would also make B11's site set uniform -- and B11's entire
character is that it is *inconsistent*. A bug you have to deliberately re-introduce is a bug
that quietly stops being re-introduced.

**Do not vectorise the loops.** `:322`/`:361` read ``mean(TPEAK_vector(1:i-1) - FPT(1:i-1,6))``
-- a prefix mean over the vector currently being filled -- and `:508` reads
``nanmean(TOFF_vector - TPEAK_vector)`` where ``TOFF_vector`` is **NaN**-initialised, so
``nanmean`` silently makes it a prefix mean too, and at beat 1 the whole vector is NaN and
both ``||`` clauses go false. `_tpos` is loop-carried as well (`:132` reads
``TPOS_vector(i-1)``), and so is `_isoline` -- see B13.

**Do not parenthesise `:508`.** It parses as ``(A and B and C and D) or E or F``. ``A`` and
``B`` are bounds guards that protect ``D``'s slicing, and they protect *only* the ``and``
chain -- the branch can still be taken through ``E`` or ``F`` with no bounds check at all.
Python's ``and``/``or`` have the same precedence and short-circuit identically, so the
literal transcription is correct and any added parentheses change the semantics.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabIndexError, MatlabUndefinedError, MatlabValueError
from ecgdeli._fidelity import strict_matlab
from ecgdeli._matlab.filtering.ecg_baseline_removal import ECG_Baseline_Removal
from ecgdeli._matlab.filtering.ecg_high_low_filter import ECG_High_Low_Filter
from ecgdeli._matlab.processing._shared import poincare_score
from ecgdeli._matlab.processing.remove_pqrs import Remove_PQRS
from ecgdeli.compat import (
    F64,
    Idx,
    argsort_stable,
    mfindpeaks,
    mmedian,
    mnanmean,
    mquantile,
    mround,
    mstd,
    mswt,
    wextend_sp0,
)

#: `:395`. The cumulative-energy fraction that fixes T onset (and, mirrored, T offset).
_THRESHOLD_DISTRIBUTION = 0.3


# --------------------------------------------------------------------------------------
# One named toggle per replicated defect.
#
# Each reads the global fidelity flag, so ``fidelity("fixed")`` flips them all together --
# but they are *separate functions*, and that is the point. ``tools/matlab/sabotage_stage7.py``
# patches them **one at a time** to answer the only question that matters about a gate:
# would it have caught this bug being wrong? A single shared ``strict_matlab()`` call site
# cannot be interrogated that way, and this project has now shipped six gates that could not
# fail (E11, E14, E17, E21, E24, E29).
#
# They also make each fix greppable and, for B11, *atomic*: it is 30 sites across three
# functions, and spelling the switch inline at each one is exactly how a "fix" ends up
# applied to 27 of them.
# --------------------------------------------------------------------------------------


#: `:394`. ``TOFF_vector`` is **NaN**-initialised, and that is precisely what makes `:508`'s
#: ``nanmean(TOFF_vector - TPEAK_vector)`` a *prefix* mean over the beats already delineated.
#: Zero-initialising it -- which the PORTING-PLAN's own §7 text invites, by describing these
#: vectors as "partially-filled, zero-initialised" -- turns it into a mean over the whole
#: array and diverges on the first half of every record. Named so Gate C can flip it.
_TOFF_INIT = np.nan

#: `:71` feeds ``baseline`` back into **itself**: the second pass runs over the 750 ms
#: baseline, not over the signal. ``ECG_Baseline_Removal(signal, fs, 2, 0.75)`` is the obvious
#: misreading. ``False`` = MATLAB.
_BASELINE2_FROM_SIGNAL = False

#: B12 has **no** `fixed` arm: `:120`'s ``find`` is provably empty, so there is no MATLAB
#: behaviour to be faithful to, and "correcting" the bound would invent a computation rather
#: than repair one. This flag exists only for the sabotage matrix -- to answer whether the
#: branch is merely *dead* or genuinely *unobservable*. It substitutes `:118`'s fixed 0.4 s
#: window, the only well-defined alternative (a next-R midpoint is undefined on the last beat,
#: and the last beat is the one that always lands here).
_B12_USE_FIXED_WINDOW = False


def _b9_use_selection() -> bool:
    """B9: index MP/SP by ``Ind_QRS_normal(i)`` instead of the bare loop counter."""
    return not strict_matlab()


def _b11_off() -> int:
    """B11: the ``- 1`` that 30 window-relative-to-absolute conversions are missing.

    ``0`` replicates ECGdeli (every T fiducial lands one sample late); ``1`` applies the
    correction that `:490`/`:492` -- the only two sites in the file that get it right --
    already use.
    """
    return 0 if strict_matlab() else 1


def _b13_clear_zerocrossings() -> bool:
    """B13: re-preallocate ``zerocrossings`` per beat, as `:182` already does for ``diffiso``."""
    return not strict_matlab()


def _b15_column(lvl: int) -> int:
    """B15: `:478`'s hardcoded ``Dx(..., 5)``, where every neighbouring line uses ``lvl``."""
    return lvl if not strict_matlab() else 5


def _b19_keep_length() -> bool:
    """B19: repair ``isoPosition``'s head instead of `:199`'s ``isoPosition(1) = []``."""
    return not strict_matlab()


def _b23_test_after_trim() -> bool:
    """B23: test ``length(Ind_QRS_normal)`` **after** the `:220` trim that empties it.

    `:217` tests it before. 178 of the 1849 corpus lead-records fall through the trim into an
    empty selection and 0 through the guard -- so the guard, as written, never fires at all.
    """
    return not strict_matlab()


def T_Detection(signal: ArrayLike, samplerate: float, FPT: ArrayLike) -> F64:
    """``T_Detection.m:48``: delineate the T wave and fill FPT columns 9-12.

    Args:
        signal: One ECG lead. A row vector is transposed (`:58-59`); anything that is not a
            vector is rejected (`:56`).
        samplerate: Hz.
        FPT: The N x 13 fiducial point table, **1-based**, with columns 4-8 already filled
            by ``QRS_Detection`` (or, in the real pipeline, by ``Sync_Beats`` -- see
            ``Annotate_ECG_Multi.m:117``, which syncs *before* calling this at `:128`).

    Returns:
        The same table with columns 9-12 written.

    Raises:
        MatlabValueError: `:57`, the input is not a vector.
        MatlabIndexError: several -- a single-beat FPT (`:212`), a QRS onset inside the
            first half-second after a pause (`:151`), B19's array shift (`:308`), and B15
            below ~224 Hz (`:478`). All four are MATLAB's, all four are banked.
        MatlabUndefinedError: `:178`, two consecutive equal QRS onsets. See B13.
    """
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim > 1 and min(sig.shape) != 1:
        raise MatlabValueError("", "The input ECG signal must be a vector!")
    sig = sig.ravel()  # `:58-59`. A row vector becomes a column; the port is 1-D throughout.
    fpt = np.array(FPT, dtype=np.float64, copy=True)
    if fpt.ndim == 1:
        fpt = fpt[np.newaxis, :]
    n_beats = fpt.shape[0]

    # `:61-72`.
    sig_filt, signal_prefiltered, intervalSigmoid = _prefilter(sig, samplerate, fpt)

    # `:74-107`.
    Dx, lvl = _wavelet(sig_filt, samplerate)

    # `:109-141`.
    TPOS_vector, RR, nxt = _tpos(Dx, lvl, fpt, samplerate, sig_filt.size, n_beats)

    # `:143-193` then `:195-204`.
    isoPosition = _isoline(Dx, fpt, samplerate, nxt, n_beats)
    isoPosition = _repair_isoline(isoPosition)

    # `:206-264`.
    T_type = _t_type(Dx, sig_filt, fpt, TPOS_vector, lvl, samplerate, nxt, n_beats)

    # `:266-390`.
    TPEAK_vector = _tpeak(
        Dx,
        sig_filt,
        signal_prefiltered,
        fpt,
        TPOS_vector,
        isoPosition,
        intervalSigmoid,
        T_type,
        lvl,
        samplerate,
        RR,
        nxt,
        n_beats,
    )

    # `:392-515`.
    TON_vector, TOFF_vector = _delineate(
        Dx,
        sig_filt,
        signal_prefiltered,
        fpt,
        TPEAK_vector,
        isoPosition,
        intervalSigmoid,
        lvl,
        samplerate,
        nxt,
        n_beats,
    )

    # `:517-533`.
    return _place_l_point(fpt, TON_vector, TPEAK_vector, TOFF_vector)


# --------------------------------------------------------------------------------------
# `:61-72` -- blank the PQRS complexes, then band-pass, then subtract the baseline.
# --------------------------------------------------------------------------------------


def _prefilter(sig: F64, samplerate: float, fpt: F64) -> tuple[F64, F64, F64]:
    """`:64-72`. Returns ``(signal, signal_prefiltered, intervalSigmoid)``.

    ``signal_prefiltered`` is the *raw* input, kept for the isoline amplitude lookups at
    `:306`/`:308`/`:415`/`:417`. Everything else reads the filtered copy.

    **`:71` feeds ``baseline`` back into itself.** The second pass runs
    ``ECG_Baseline_Removal(baseline, ...)`` -- on the 750 ms baseline, *not* on the signal.
    Writing the obvious ``ECG_Baseline_Removal(signal, samplerate, 2, 0.75)`` is a one-token
    slip that no test on the final FPT would localise; the `@wavelet` checkpoint's ``signal``
    is what pins it, on all 1849 lead-records.
    """
    signal_prefiltered = sig.copy()
    signal, intervalSigmoid = Remove_PQRS(sig, samplerate, fpt)
    signal = ECG_High_Low_Filter(signal, samplerate, 0.3, 20, "B")
    _, baseline = ECG_Baseline_Removal(signal, samplerate, 750e-3, 0.75)
    src2 = signal if _BASELINE2_FROM_SIGNAL else baseline  # `:71`. NOT `signal`.
    _, baseline = ECG_Baseline_Removal(src2, samplerate, 2, 0.75)

    # `ravel` is not cosmetic. The filters hand back an ``(N, 1)`` column, and MATLAB's
    # `diff` on a column vector differs down the column while NumPy's `diff` defaults to
    # `axis=-1` -- which on an ``(N, 1)`` array is the length-1 axis, yielding an EMPTY
    # result. `:508`'s clause D is `abs(sum(diff(signal(a:a+w))))`, so it silently became
    # `0 < 0` -- permanently false -- and the whole `and` chain with it. It cost exactly one
    # beat in ten on the first record tried, which is precisely how a shape bug hides: the
    # clause is only load-bearing when it is the deciding one.
    out: F64 = np.asarray(signal - baseline, dtype=np.float64).ravel()
    return out, signal_prefiltered, intervalSigmoid


# --------------------------------------------------------------------------------------
# `:74-107` -- bidirectional rbio3.3 SWT, negated sum, all levels retained.
# --------------------------------------------------------------------------------------


def _wavelet(signal: F64, samplerate: float) -> tuple[F64, int]:
    """`:77-107`. Returns ``(Dx, lvl)``, with ``Dx`` shaped ``(len(signal), x)``.

    ``lvl`` is not a parameter -- it is the **leaked terminal value** of the `:100` loop
    counter, which equals ``x``. Every later ``Dx(:,lvl)`` / ``Dx(:,lvl-1)`` reads it, and
    `:144` then *overwrites* ``x`` with ``floor(log2(fs/2/7)) - 1`` (two lower, and with no
    ``max(...,1)`` clamp, unlike `:77`). Two different quantities, one name; the isoline
    stage reads the second and everything else reads the first.
    """
    x = max(int(np.floor(np.log2(samplerate / 2 / 7))) + 1, 1)  # `:77`

    n = signal.size
    nextpow2 = int(np.ceil(np.log2(n)))
    # `:82`. An exact power of two is extended to the NEXT one -- otherwise there is no room
    # for the edge extension at all.
    length_ext = 2 ** (nextpow2 + 1) if np.log2(n) == nextpow2 else 2**nextpow2
    l1 = (length_ext - n) // 2
    l2 = length_ext - n - l1

    ecg_w = wextend_sp0(signal, l1, "r")  # `:89`. Right first...
    ecg_w = wextend_sp0(ecg_w, l2, "l")  # `:90`. ...then left, so the layout is [l2 | n | l1].

    _, swd1_all = mswt(ecg_w, x, "rbio3.3")  # `:94`
    _, swd2_all = mswt(ecg_w[::-1], x, "rbio3.3")  # `:96`. The time-reversed pass.

    Dx1 = np.full((n, x), np.nan)
    Dx2 = np.full((n, x), np.nan)
    for lvl_i in range(1, x + 1):  # `:100`
        Dx1[:, lvl_i - 1] = swd1_all[lvl_i - 1][l2 : length_ext - l1]
        # `:104`. Un-reverse before cropping -- the detail of the reversed signal is itself
        # reversed, and summing the two is what cancels the wavelet's group delay.
        Dx2tmp = swd2_all[lvl_i - 1][::-1]
        Dx2[:, lvl_i - 1] = Dx2tmp[l2 : length_ext - l1]

    Dx: F64 = -(Dx1 + Dx2)  # `:107`

    # The interleaving argument that makes `:326`/`:365`'s unguarded `pos_neg(end)` safe
    # (see _tpeak) requires a NaN-free Dx. `:100-106` fills every column of the nan(...)
    # preallocation, so this holds -- but it holds by construction, not by contract, and a
    # NaN would turn a dead branch into a live IndexError. One O(N) check is cheap insurance.
    if not np.isfinite(Dx).all():
        raise MatlabValueError("", "Dx carries a non-finite value; the SWT did not fill it")

    return Dx, x  # `lvl == x` after the loop


# --------------------------------------------------------------------------------------
# `:109-141` -- the coarse T position.
# --------------------------------------------------------------------------------------


def _tpos(
    Dx: F64, lvl: int, fpt: F64, samplerate: float, n_signal: int, n_beats: int
) -> tuple[F64, F64, float]:
    """`:109-141`. Returns ``(TPOS_vector, RR, next)``.

    PARITY(B12): `:120`'s right search bound is ``round(0.5*(FPT(i-1,6) + FPT(i,6)))`` -- the
    midpoint to the **previous** R peak. That lies before ``FPT(i,6)``, hence before
    ``FPT(i,8) + 75 ms``, which is the *left* bound. So the interval is empty and the ``find``
    is **unconditionally** so: `:120` is dead computation and control always falls to the
    `:125` fallback cascade.

    Measured on the corpus: 2370 beats reach `:120` -- at least the last beat of every lead,
    plus 521 post-pause beats -- and the fallback resolves 1438 leads through `:132` and
    **367 through `:130`**, whose magic ``length(signal) - 3`` clamp is therefore
    load-bearing on a fifth of the corpus.

    Replicated with **no `fixed` arm**, and that is a deliberate call. Because the ``find``
    is provably empty, there is no MATLAB *behaviour* here to be faithful to -- "correcting"
    the bound would not repair a computation, it would invent one. The author cannot have
    meant ``i+1`` either: this branch is only entered when the next beat is far away or
    absent. Same call as B32 and B41: replicate, document, do not guess.
    """
    _pks_all, locs_all = mfindpeaks(np.abs(Dx[:, lvl - 1]))  # `:109`. locs are 1-based.
    pks = np.abs(Dx[:, lvl - 1])[locs_all - 1]
    locs = locs_all.astype(np.float64)

    TPOS_vector = np.zeros(n_beats)
    RR = np.diff(fpt[:, 5])  # `:112`
    nxt = float(np.min(RR) * 1.9) if RR.size else np.nan  # `:113`

    lo_pad = mround(75e-3 * samplerate)

    for i in range(1, n_beats + 1):  # MATLAB's 1-based `i`, kept for the FPT arithmetic.
        left = fpt[i - 1, 7] + lo_pad  # `FPT(i,8) + round(75 ms)`

        if i == n_beats or fpt[i, 5] - fpt[i - 1, 5] >= nxt:  # `:116`
            if i == 1 or fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:  # `:117`
                right = fpt[i - 1, 7] + mround(0.4 * samplerate)  # `:118`
            else:
                # PARITY(B12): the midpoint to the PREVIOUS R -- before `left`. Always empty.
                right = (
                    fpt[i - 1, 7] + mround(0.4 * samplerate)
                    if _B12_USE_FIXED_WINDOW
                    else mround(0.5 * (fpt[i - 2, 5] + fpt[i - 1, 5]))  # `:120`
                )
        else:
            right = mround(0.5 * (fpt[i - 1, 5] + fpt[i, 5]))  # `:123`

        I_ext = np.flatnonzero((locs > left) & (locs < right))  # 0-based into `locs`

        if I_ext.size == 0:  # `:125`
            if i == n_beats or fpt[i, 5] - fpt[i - 1, 5] >= nxt:  # `:126`
                if i == 1 or fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:  # `:127`
                    TPOS_vector[i - 1] = fpt[i - 1, 7] + lo_pad  # `:128`
                elif (
                    i == n_beats
                    and fpt[i - 1, 5] + abs(fpt[i - 2, 5] - TPOS_vector[i - 2]) > n_signal
                ):  # `:129`
                    TPOS_vector[i - 1] = n_signal - 3  # `:130`
                else:
                    # `:132`. Loop-carried: reads the PREVIOUS beat's TPOS. Do not vectorise.
                    TPOS_vector[i - 1] = fpt[i - 1, 5] + abs(fpt[i - 2, 5] - TPOS_vector[i - 2])
            else:
                TPOS_vector[i - 1] = mround(2 / 3 * fpt[i - 1, 5] + 1 / 3 * fpt[i, 5])  # `:135`
        else:
            indmax = int(np.argmax(pks[I_ext]))  # `:138`. MATLAB max -> first of any tie.
            TPOS_vector[i - 1] = locs[I_ext[indmax]]  # `:139`. `locs` is already absolute.

    return TPOS_vector, RR, nxt


# --------------------------------------------------------------------------------------
# `:143-204` -- the isoline, and the repair loop that is not one.
# --------------------------------------------------------------------------------------


def _isoline(Dx: F64, fpt: F64, samplerate: float, nxt: float, n_beats: int) -> F64:
    """`:144-193`. The **raw** isoPosition, before B19's "repair".

    PARITY(B13): ``zerocrossings`` is **never cleared between beats**. Beat ``i``'s inner
    loop overwrites only elements ``1..K`` (``K`` = the onset-window length), so if beat
    ``i-1`` left a *longer* vector behind, the tail survives -- and after `:165`/`:167`/`:178`
    that tail holds **absolute sample positions**, which are large positive integers. ``find``
    reports their indices as though they were crossings, the offset is added a second time,
    and `:186`'s ``min(diffiso)`` can select one.

    Measured: it changes ``isoPosition`` on **0 of 1849** corpus lead-records, and not by
    luck -- `:67` low-passes at 20 Hz, which caps the crossing density at ~40/s, while
    ``Check_Small_RR`` floors RR at 250 ms. Over 26,725 corpus beats the closest approach is
    **-54 samples**. It is reachable only from a *hand-built* FPT, because the door is FPT
    **column 4**, which nothing upstream polices (``Check_Small_RR`` polices column 6). The
    fixture ``stage7/synth__b13_stale_tail`` walks through it: beat 3 finds 66 crossings,
    beat 4 overwrites 16, and ``isoPosition(3)`` lands on 3517 -- one sample **past** the end
    of its own search window, which is impossible without the stale tail.

    The `fixed` arm re-preallocates per beat. That is a borrow, not an invention: `:182`
    already re-preallocates ``diffiso`` per beat, one line below.

    PARITY(B13, second face): when two consecutive QRS onsets are **equal** the inner loop is
    ``1:0`` and never runs, so on the first isoline iteration ``zerocrossings`` has never been
    assigned at all and `:178` throws ``MATLAB:UndefinedFunction``. Same defect, no stale
    value to inherit. Banked as ``stage7/crash__equal_onsets``.
    """
    x = int(np.floor(np.log2(samplerate / 2 / 7))) - 1  # `:144`. NOT the `:77` x, and unclamped.
    isoPosition = np.full(n_beats - 1, np.nan)

    #: `zerocrossings` in MATLAB: loop-carried across beats, never cleared. This IS B13.
    #: `None` models "never assigned", which is what `:178` throws on.
    zerocrossings: list[float] | None = None

    for i in range(2, n_beats + 1):  # `:148`
        zc: list[float] | None = [] if _b13_clear_zerocrossings() else zerocrossings

        if fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:  # `:149`. The post-pause branch.
            if fpt[i - 1, 3] - 1 * samplerate < 1:  # `:150`
                # PARITY(new, `:151`): the guard asks "is there a full SECOND before this
                # beat?" and the fallback then takes HALF a second without re-asking. Any
                # beat whose QRS onset is <= round(0.5*fs) indexes Dx from a non-positive
                # row. Unregistered before Stage 7; banked as `stage7/crash__half_second_window`.
                lo = int(fpt[i - 1, 3] - mround(0.5 * samplerate))
                sig_flag = 1
            else:
                lo = int(fpt[i - 1, 3] - mround(1 * samplerate))  # `:154`
                sig_flag = 2
            hi = int(fpt[i - 1, 3])
            signum = np.sign(_dx_window(Dx, lo, hi, x))
            offset = lo  # `:165`/`:167` add back exactly the window start.
            n_inner = signum.size - 1  # `:157`
        else:
            lo = int(fpt[i - 2, 3])  # `:170`
            hi = int(fpt[i - 1, 3])
            signum = np.sign(_dx_window(Dx, lo, hi, x))
            offset = lo  # `:178`
            n_inner = int(abs(fpt[i - 2, 3] - fpt[i - 1, 3]))  # `:171`. NOT len(signum)-1.
            sig_flag = 0

        del sig_flag  # `sig` only chooses which offset to add; both arms add the window start.

        # `:157-163` / `:171-177`. Element-wise assignment -- MATLAB overwrites indices
        # 1..n_inner and LEAVES EVERYTHING PAST THAT ALONE. That is the whole of B13.
        for k in range(1, n_inner + 1):
            if zc is None:
                zc = []
            hit = 1.0 if abs(signum[k - 1] + signum[k]) == 0 else 0.0
            if k <= len(zc):
                zc[k - 1] = hit
            else:
                zc.append(hit)

        if zc is None:
            # `:165`/`:167`/`:178` -- find() on a variable that was never assigned.
            raise MatlabUndefinedError(
                "MATLAB:UndefinedFunction",
                "Unrecognized function or variable 'zerocrossings'.",
            )

        # `:178`. The vector stops being a 0/1 mask and becomes ABSOLUTE POSITIONS.
        # PARITY(B11): `find(...) + window_start` -- the `- 1` is missing here too, so a
        # crossing between mask elements k and k+1 is recorded one sample right of where the
        # window says it is. `_b11_off()` is 0 in `matlab` mode and 1 in `fixed`.
        hits = np.flatnonzero(np.asarray(zc)) + 1  # 1-based, as MATLAB's `find`
        zerocrossings = [float(h + offset - _b11_off()) for h in hits]

        if zerocrossings:  # `:180`
            zc_arr = np.asarray(zerocrossings, dtype=np.float64)
            diffiso = np.abs(zc_arr - fpt[i - 1, 3])  # `:182-185`
            j = int(np.argmin(diffiso))  # `:186`
            # `:187` is DEAD: `min` over a non-empty diffiso always returns an index in
            # [1,n], `diffiso(k)` is a scalar so `isempty` is false, and the argmin is never
            # 0. It can never assign NaN. isoPosition is NaN only when `:180` is skipped --
            # i.e. only when the crossing list is EMPTY -- which is the sole door to B19.
            isoPosition[i - 2] = zc_arr[j]  # `:190`

    return isoPosition


def _dx_window(Dx: F64, lo: int, hi: int, col: int) -> F64:
    """``Dx(lo:hi, col)`` -- 1-based, inclusive, with MATLAB's bounds check.

    A bare NumPy slice would silently return a short (or empty) array and the failure would
    surface later, somewhere else, blaming the wrong line. `:151` and `:170` both index from
    an FPT column nothing validates, so this raises where MATLAB raises.
    """
    if lo < 1 or col < 1:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            "Array indices must be positive integers or logical values.",
        )
    if hi > Dx.shape[0] or col > Dx.shape[1]:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            f"Index exceeds the number of array elements. Index must not exceed {Dx.shape[0]}.",
        )
    out: F64 = Dx[lo - 1 : hi, col - 1]
    return out


def _repair_isoline(isoPosition: F64) -> F64:
    """`:195-204`. The NaN "repair" that shifts the array instead of repairing it.

    PARITY(B19): `:199` does ``isoPosition(1) = []`` -- it **deletes** the head rather than
    estimating it. The array then holds ``N-2`` entries where every consumer expects
    ``N-1``, so `:308`'s ``signal_prefiltered(isoPosition(i-1))`` runs off the end on the
    last beat and MATLAB throws ``MATLAB:badsubscript``.

    The register said "shifts the array -> out-of-bounds later". Stage 7 made MATLAB do it:
    ``stage7/synth__b19_delete_first`` banks raw ``isoPosition = [NaN, 6966, 9968, 12941]``,
    repaired ``= [6966, 9968, 12941]`` -- **four entries in, three out** -- and the
    ``MATLAB:badsubscript`` that follows at `:308`.

    This loop runs on **0 of 1849** corpus lead-records: ``dIso`` (assigned only in the
    `:201` arm) is absent from every one of the 1849 banked ``@isopos`` checkpoints, and raw
    ``isoPosition`` equals repaired ``isoPosition`` on all of them. Both doors are
    synthetic-only, and after 2026-08-03 they are unbuyable.

    Note the `for` range is evaluated **once**, at loop entry (MATLAB semantics), so the
    iteration count is the *pre*-deletion NaN count -- and ``correctionIsoPos`` was captured
    before the deletion too, so after it every index in it is stale by one. Both are
    reproduced.

    The `fixed` arm keeps the array's **length**, which is the unambiguous half of the
    defect: the shift is what breaks every downstream ``isoPosition(i-1)``. The head's
    *value* is back-filled from the next valid entry -- a judgment call, recorded as such,
    because `:201`'s interpolation has no previous element to interpolate from.
    """
    correctionIsoPos = np.flatnonzero(np.isnan(isoPosition))  # `:196`. 0-based here.
    n_nan = int(np.count_nonzero(np.isnan(isoPosition)))  # `:197`. Evaluated ONCE.

    for isoP in range(1, n_nan + 1):
        if isoPosition.size and np.isnan(isoPosition[0]) and isoP == 1:  # `:198`
            if not _b19_keep_length():
                isoPosition = isoPosition[1:]  # PARITY(B19): `:199`. The array SHRINKS.
            else:
                # `fixed`: keep the length; back-fill the head from the next valid entry.
                valid = np.flatnonzero(~np.isnan(isoPosition))
                if valid.size:
                    isoPosition = isoPosition.copy()
                    isoPosition[0] = isoPosition[valid[0]]
        else:
            # `:201-202`. `correctionIsoPos` is the PRE-deletion index set: stale on purpose.
            c = int(correctionIsoPos[isoP - 1])
            lo = max(c + 1 - 6, 1)  # 1-based `max(correctionIsoPos(isoP)-6, 1)`
            hi = min(c, isoPosition.size)  # 1-based `min(correctionIsoPos(isoP)-1, len)`
            window = isoPosition[lo - 1 : hi]
            dIso = mnanmean(np.diff(window)) if window.size > 1 else np.nan
            isoPosition = isoPosition.copy()
            isoPosition[c] = isoPosition[c - 1] + mround(dIso)

    return isoPosition


# --------------------------------------------------------------------------------------
# `:206-264` -- the global T polarity vote.
# --------------------------------------------------------------------------------------


def _t_type(
    Dx: F64,
    signal: F64,
    fpt: F64,
    TPOS_vector: F64,
    lvl: int,
    samplerate: float,
    nxt: float,
    n_beats: int,
) -> float:
    """`:207-264`. The dominant T polarity: +1, -1 -- or **NaN**.

    PARITY(B9): the `:225` loop runs ``for i = 1:length(Ind_QRS_normal)`` and then indexes
    ``TPOS_vector(i)`` and ``FPT(i,.)`` with the **loop counter** instead of
    ``Ind_QRS_normal(i)``. So the carefully-computed "rhythmically normal beats" selection is
    silently discarded and the loop just processes beats ``1..len(Ind_QRS_normal)``.
    ``Ind_QRS_normal`` survives only as a *count*. ``QRS_Detection.m:314`` does the same
    thing correctly (``R_Synced(Ind_QRS_normal(k))``), which is what proves the intent.

    The `fixed` arm repairs the three **leaf** reads (`:226`, `:239`, `:240`). It does not
    touch `:227`/`:228`/`:231`/`:234`, which reach for *neighbouring* beats (``FPT(i+1,6)``,
    ``TPOS_vector(i-1)``): ``QRS_Detection``'s loop has no RR branching, so it offers no
    evidence whether those should become ``Ind_QRS_normal(i)+-1`` or ``Ind_QRS_normal(i+-1)``.
    That residue is genuinely ambiguous and is left alone, loudly, rather than guessed. (The
    register's "B9 = :226, :239" understates the fix surface by 4x.)

    PARITY(B23): none of the four `:253` medians has an empty-guard. When ``Ind_QRS_normal``
    comes out empty, ``MP``/``SP`` are 0x2, the IQR selections are empty, ``median([])`` is
    NaN, and ``T_type = sign(NaN) = NaN``. Then ``if T_type > 0`` at `:310` is **false**, so
    every beat silently takes the negative-T arm of the cascade. Not a throw -- a wrong
    branch, which is worse.

    Measured: ``T_type`` is NaN on **178 of 1849** corpus lead-records.

    The `fixed` arm is the interesting one. The *obvious* repair -- borrow
    ``Check_T_Wave.m:143``'s ``isempty(MP_plus) || isempty(MP_minus)`` guard, which
    ``T_Detection`` conspicuously lacks -- is a **no-op**: on all 178 leads ``MP`` is 0x2, so
    the guard's own fallback ``median(MP(:,1))`` is NaN again. It is a fourth unreachable
    block, next to B14, B24 and B2. Banked, because it is the kind of fix that passes review
    and changes nothing: ``stage7/semantics__b23_guard_is_a_noop``.

    The real door is `:217`, in this file: ``if length(Ind_QRS_normal) < 2`` tests the length
    **before** the `:220` trim ``(2:end-1)`` that empties it. Resolved from the banked
    ``SCORE``/``Thl1``: **178/178** of the NaN leads reach it through the trim and **0/178**
    through the guard. Testing the *post-trim* length makes the author's own fallback (`:218`)
    fire on exactly those 178 leads. That is an in-file borrow, and it is what `fixed` does.
    """
    RR = np.diff(fpt[:, 5])  # `:209`. Recomputed, identical to `:112`.
    if RR.size < 2:
        # `:210-212`. **Fewer than three beats and MATLAB throws** -- and the mechanism is a
        # shape rule, not an empty-vector rule, which is why the guard is `< 2` and not `< 1`.
        #
        # `RR` is a *vector*, so an empty index keeps the INDEX's orientation, not `RR`'s.
        # With one RR interval, `RR(1:end-1)` is `RR(1:0)` -> a `1x0` **row**, and likewise
        # `RR(2:end)`. Concatenating two `1x0` rows gives `X` = `1x0`: one row, and **zero
        # columns**. `:211` then sets `index = 1:size(X,1)` = `1`, and `:212`'s `X(index,1)`
        # asks for a column that does not exist -> "Index in position 2 exceeds array bounds".
        #
        # With two RR intervals `RR(1:1)` is a genuine `1x1` column, `X` is `1x2`, and it
        # survives. So the boundary is exactly three beats. Banked for one, two and three
        # (`stage7/crash__one_beat`, `synth__nbeats2`, `synth__nbeats3`) -- the last of which
        # does *not* throw, which is what makes this a boundary rather than a guess.
        raise MatlabIndexError("MATLAB:badsubscript", "Index in position 2 exceeds array bounds.")
    X = np.column_stack([RR[:-1], RR[1:]])  # `:210`

    with warnings.catch_warnings():
        # MATLAB produces the NaN quietly on an empty X; NumPy warns on the empty mean.
        # Suppressed LOCALLY -- a global filter would hide a real empty-slice bug elsewhere.
        warnings.simplefilter("ignore", RuntimeWarning)
        SCORE = poincare_score(X)  # `:212`. E27: `*1/sqrt(2)*` is a DIVISION.
        D1 = np.abs(SCORE[:, 0])  # `:213`
        Thl1 = 2.5 * mstd(D1)  # `:214`. An ABSOLUTE threshold -- so `mstd` is LIVE here.

    index = (SCORE[:, 0] >= -Thl1) & (SCORE[:, 1] <= 0)  # `:215`. `index` reused as a mask.
    Ind_QRS_normal = np.flatnonzero(index) + 2  # `:216`. `find(index)+1`, 1-based.

    if not _b23_test_after_trim():
        if len(Ind_QRS_normal) < 2:  # `:217`. Tests the PRE-trim length. That is B23.
            Ind_QRS_normal = np.arange(2, X.shape[0] + 1)  # `:218`
        else:
            Ind_QRS_normal = Ind_QRS_normal[1:-1]  # `:220`. Length 2 -> EMPTY.
    else:
        # `fixed`: trim first, THEN test -- so the author's own `:218` fallback is reached on
        # exactly the leads where the trim empties the selection, and on no others.
        #
        # The `else np.empty(0)` is load-bearing and was got wrong first time. Writing
        # `else Ind_QRS_normal` keeps a *one*-element pre-trim selection alive, where MATLAB's
        # `:217` guard would have replaced it with the fallback -- so the "fix" also changed 2
        # leads on which B23 never fires. Gate C caught it: the sabotage moved 180 leads where
        # the measured NaN count is 178. A fix that changes behaviour outside the bug it
        # repairs is not a fix, it is a second bug wearing the first one's name.
        empty: Idx = np.empty(0, dtype=np.intp)
        trimmed = Ind_QRS_normal[1:-1] if len(Ind_QRS_normal) >= 2 else empty
        Ind_QRS_normal = trimmed if len(trimmed) >= 1 else np.arange(2, X.shape[0] + 1)

    n_sel = len(Ind_QRS_normal)
    MP = np.zeros((n_sel, 2))  # `:222`
    SP = np.zeros((n_sel, 2))  # `:223`

    for i in range(1, n_sel + 1):  # `:225`
        # PARITY(B9): `i`, not `Ind_QRS_normal(i)`.
        b = int(Ind_QRS_normal[i - 1]) if _b9_use_selection() else i

        L_width = max(
            1, int(mround(TPOS_vector[b - 1] - fpt[b - 1, 5] - 25e-3 * samplerate))
        )  # `:226`
        # `:227-235` keep the raw loop counter in BOTH modes: see the docstring -- the
        # neighbour reads are the ambiguous residue, and guessing them is not a fix.
        if i == n_sel or fpt[i, 5] - fpt[i - 1, 5] >= nxt:  # `:227`
            if i == 1 or fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:  # `:228`
                R_width = int(mround(0.2 * samplerate))  # `:229`
            else:
                R_width = max(1, int(mround(0.5 * (fpt[i - 1, 5] - TPOS_vector[i - 2]))))  # `:231`
        else:
            R_width = max(1, int(mround(0.5 * (fpt[i, 5] - TPOS_vector[i - 1]))))  # `:234`

        lo = int(TPOS_vector[b - 1]) - L_width
        hi = int(TPOS_vector[b - 1]) + R_width
        if lo < 1 or hi > signal.size:  # `:236`
            continue  # PARITY(B9): the skipped row stays [0,0] -- and still enters `:243`.

        w_dx = Dx[lo - 1 : hi, lvl - 1]
        w_sig = signal[lo - 1 : hi]
        MP[i - 1, :] = [w_dx.max(), w_dx.min()]  # `:239`
        SP[i - 1, :] = [w_sig.max(), w_sig.min()]  # `:240`

    Th11 = mquantile(MP[:, 0], 0.25)  # `:243-251`
    Th12 = mquantile(MP[:, 0], 0.75)
    Th21 = mquantile(MP[:, 1], 0.25)
    Th22 = mquantile(MP[:, 1], 0.75)
    ThS11 = mquantile(SP[:, 0], 0.25)
    ThS12 = mquantile(SP[:, 0], 0.75)
    ThS21 = mquantile(SP[:, 1], 0.25)
    ThS22 = mquantile(SP[:, 1], 0.75)

    # `:253`. Four unguarded medians. Empty selection -> NaN -> sign(NaN) -> NaN. B23.
    mp_plus = mmedian(MP[(MP[:, 0] >= Th11) & (MP[:, 0] <= Th12), 0])
    mp_minus = mmedian(MP[(MP[:, 1] >= Th21) & (MP[:, 1] <= Th22), 1])
    sp_plus = mmedian(SP[(SP[:, 0] >= ThS11) & (SP[:, 0] <= ThS12), 0])
    sp_minus = mmedian(SP[(SP[:, 1] >= ThS21) & (SP[:, 1] <= ThS22), 1])

    total = mp_plus + mp_minus + sp_plus + sp_minus
    T_type = float(np.sign(total))  # `:253`. sign(NaN) is NaN.

    # `:256-263`. The correction cascade -- `T_type == -1` is false when it is NaN, so a NaN
    # sails straight through and reaches `:310`'s `if T_type > 0`, which is also false.
    if T_type == -1 and abs(total) < 0.3 * Th11:  # `:256`
        # `ruff` SIM114 wants these three arms folded into one `or`. Declined: they are
        # three distinct thresholds in the MATLAB (1.0/0.9+0.6/0.8+0.7), they are diffed
        # against the source line by line, and collapsing them would hide which arm fired
        # from the branch tally that Stage 10's coverage gate consumes.
        if mp_plus >= abs(mp_minus):  # `:257`
            T_type = 1.0
        elif mp_plus >= 0.9 * abs(mp_minus) and sp_plus >= 0.6 * abs(sp_minus):
            T_type = 1.0  # `:259`
        elif mp_plus >= 0.8 * abs(mp_minus) and sp_plus >= 0.7 * abs(sp_minus):  # `:261`
            T_type = 1.0

    return T_type


# --------------------------------------------------------------------------------------
# `:266-390` -- the per-beat 7-branch cascade, twice, and the +-40 ms refinement.
# --------------------------------------------------------------------------------------


def _tpeak(
    Dx: F64,
    signal: F64,
    signal_prefiltered: F64,
    fpt: F64,
    TPOS_vector: F64,
    isoPosition: F64,
    intervalSigmoid: F64,
    T_type: float,
    lvl: int,
    samplerate: float,
    RR: F64,
    nxt: float,
    n_beats: int,
) -> F64:
    """`:267-390`. Refine each coarse T position to a real peak.

    PARITY(B11): every ``+ TPOS_vector(i) - L_width`` in this block is missing a ``- 1``.
    The window ``Dx(TPOS-L : TPOS+R)`` starts at absolute sample ``TPOS - L``, so a
    window-relative index ``j`` (1-based) is absolute ``TPOS - L + j - 1``. ECGdeli writes
    ``j + TPOS - L``, so **every T peak lands one sample late**. 30 sites in the file get it
    wrong; exactly two get it right (`:490`, `:492`) -- see :func:`_delineate`.

    PARITY(B11, the refinement sites `:343`/`:346`/`:382`/`:385`): the same defect with a
    different shape. The slice starts at ``TPEAK - w``, so the correct conversion is
    ``TPEAK - w + tpeak - 1``; ECGdeli writes ``TPEAK + tpeak - w``. **Consequence worth
    knowing:** the `:338` guard only ensures ``TPEAK + w <= len(signal)``, and ``tpeak`` can
    be ``2w+1``, so the refined value can reach ``len(signal) + 1`` -- an index one past the
    end. It does not throw (the `:419` guard catches it downstream) but it lands in
    ``FPT(:,11)``. In a **0-based** facade ``L+1`` maps to ``L``: a *valid* index that
    silently reads the last sample. That is precisely the D4 hazard PORTING-PLAN §4.1 exists
    to prevent, so ``fpt.py`` must range-check rather than launder it.

    **`:326`/`:365` dereference ``pos_neg(end)``/``pos_pos(end)`` with no emptiness check,
    and it is safe -- but only for a reason worth writing down.** Reaching `:326` with
    ``pos_neg`` empty needs ``len(pos_pos) >= 2`` (``==1`` is caught by `:312`, ``==0`` by
    `:298`). Between any two maxima ``findpeaks`` reports there is always a reported minimum
    strictly between them, so ``|I_ext_pos| >= 2`` forces ``|I_ext_neg| >= 1``. The prune at
    `:288-296` cannot break that, because it deletes from **both** lists with the **same
    bound**: if two maxima survive, the valley between them does too. So the branch is dead
    -- conditional on (a) both prunes sharing a bound, (b) ``Dx`` being NaN-free, and (c)
    ``mfindpeaks`` keeping MATLAB's plateau rule. All three are pinned by tests, because
    breaking any one of them turns dead code into a live IndexError.
    """
    TPEAK_vector = np.zeros(n_beats)  # `:207`
    w40 = int(mround(0.04 * samplerate))
    min_rr = float(np.min(RR)) if RR.size else np.nan

    for i in range(1, n_beats + 1):  # `:267`
        L_width = max(
            1, int(mround(TPOS_vector[i - 1] - fpt[i - 1, 7] - 75e-3 * samplerate))
        )  # `:268`
        if i == n_beats or fpt[i, 5] - fpt[i - 1, 5] >= nxt:  # `:269`
            if i == 1 or fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:  # `:270`
                R_width = int(mround(0.2 * samplerate))  # `:271`
            else:
                R_width = max(1, int(mround(0.5 * (fpt[i - 1, 5] - TPOS_vector[i - 2]))))  # `:273`
        else:
            R_width = max(1, int(mround(0.5 * (fpt[i, 5] - TPOS_vector[i - 1]))))  # `:276`

        tpos = int(TPOS_vector[i - 1])
        if tpos - L_width < 1 or tpos + R_width > signal.size:  # `:278`
            TPEAK_vector[i - 1] = TPOS_vector[i - 1]  # `:279`
            continue

        wt_lvl = Dx[tpos - L_width - 1 : tpos + R_width, lvl - 1]  # `:282`
        _, I_ext_pos = mfindpeaks(wt_lvl)  # `:283`. 1-based, window-relative.
        _, I_ext_neg = mfindpeaks(-1.0 * wt_lvl)  # `:284`
        wt_lvl1 = Dx[tpos - L_width - 1 : tpos + R_width, lvl - 2]  # `:285`

        # `:288-296`. THE TWO PRUNES SHARE A BOUND. That is what keeps `:326` dead; see the
        # docstring, and `test_the_two_prunes_share_a_bound`.
        if i < n_beats:  # `:288`
            if fpt[i, 5] - fpt[i - 1, 5] > nxt:  # `:289`
                bound = fpt[i - 1, 5] + mround(0.8 * min_rr)  # `:290-291`
            else:
                bound = intervalSigmoid[i, 0]  # `:293-294`
            # PARITY(B11): `+ tpos - L_width`, missing the `- 1`. Both lists, same bound.
            b11 = _b11_off()
            I_ext_pos = I_ext_pos[~(I_ext_pos + tpos - L_width - b11 > bound)]
            I_ext_neg = I_ext_neg[~(I_ext_neg + tpos - L_width - b11 > bound)]

        if I_ext_pos.size == 0 and I_ext_neg.size == 0:  # `:298`
            TPEAK_vector[i - 1] = TPOS_vector[i - 1]  # `:299`
            continue

        pos_pos = argsort_stable(wt_lvl[I_ext_pos - 1])  # `:302`. 0-based order, ascending.
        pos_neg = argsort_stable(np.abs(wt_lvl[I_ext_neg - 1]))  # `:303`

        iso = signal_prefiltered[_iso_at(isoPosition, i) - 1]  # `:305-309`

        if T_type > 0:  # `:310`. NaN > 0 is FALSE -- that is how B23 reaches the else.
            tpeak_rel, normal = _cascade_positive(
                wt_lvl,
                wt_lvl1,
                I_ext_pos,
                I_ext_neg,
                pos_pos,
                pos_neg,
                iso,
                i,
                tpos,
                L_width,
                TPEAK_vector,
                fpt,
            )
            TPEAK_vector[i - 1] = tpeak_rel + tpos - L_width - _b11_off()  # PARITY(B11)

            # `:338`. Bounds guard -- and it lets `:343` reach len(signal)+1. See docstring.
            if TPEAK_vector[i - 1] - w40 < 1 or TPEAK_vector[i - 1] + w40 > signal.size:
                continue
            tp = int(TPEAK_vector[i - 1])
            win = signal[tp - w40 - 1 : tp + w40]
            # `:341-347`. normal==1 -> MAX (a positive T under a positive T_type).
            k = int(np.argmax(win)) if normal == 1 else int(np.argmin(win))
            TPEAK_vector[i - 1] = tp + (k + 1) - w40 - _b11_off()  # PARITY(B11)
        else:  # `:349`
            tpeak_rel, normal = _cascade_negative(
                wt_lvl,
                wt_lvl1,
                I_ext_pos,
                I_ext_neg,
                pos_pos,
                pos_neg,
                iso,
                i,
                tpos,
                L_width,
                TPEAK_vector,
                fpt,
            )
            TPEAK_vector[i - 1] = tpeak_rel + tpos - L_width - _b11_off()  # PARITY(B11)

            if TPEAK_vector[i - 1] - w40 < 1 or TPEAK_vector[i - 1] + w40 > signal.size:
                continue  # `:377`
            tp = int(TPEAK_vector[i - 1])
            win = signal[tp - w40 - 1 : tp + w40]
            # `:380-386`. THE POLARITY INVERTS: here normal==1 means a NEGATIVE T -> MIN.
            # This is why the two cascades are not one function with a sign flag.
            k = int(np.argmin(win)) if normal == 1 else int(np.argmax(win))
            TPEAK_vector[i - 1] = tp + (k + 1) - w40 - _b11_off()  # PARITY(B11)

    return TPEAK_vector


def _iso_at(isoPosition: F64, i: int) -> int:
    """`:305-309` / `:414-418`. Beat 1 reads ``isoPosition(1)``; beat i reads ``isoPosition(i-1)``.

    Raises MATLAB's ``badsubscript`` when the index runs off the end -- which is what B19's
    deletion causes on the last beat (`:308`), and what a single-beat FPT causes immediately
    (``isoPosition`` is then 0x1).
    """
    j = 1 if i == 1 else i - 1
    if j < 1 or j > isoPosition.size:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            f"Index exceeds the number of array elements. Index must not exceed "
            f"{isoPosition.size}.",
        )
    v = isoPosition[j - 1]
    if np.isnan(v):
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            "Array indices must be positive integers or logical values.",
        )
    return int(v)


def _cascade_positive(
    wt_lvl: F64,
    wt_lvl1: F64,
    I_ext_pos: Idx,
    I_ext_neg: Idx,
    pos_pos: Idx,
    pos_neg: Idx,
    iso: float,
    i: int,
    tpos: int,
    L_width: int,
    TPEAK_vector: F64,
    fpt: F64,
) -> tuple[float, int]:
    """`:312-336`. The T_type > 0 cascade. Returns ``(window_relative_index, normal)``.

    Seven branches, in MATLAB's order. ``normal == 1`` means "a positive peak was chosen".
    """

    def at(idx: Idx, order: Idx, k: int) -> float:
        """The k-th-from-top peak's window-relative (1-based) index."""
        return float(idx[order[k]])

    if len(pos_pos) == 1 and len(pos_neg) == 0:  # 1. `:312`
        return at(I_ext_pos, pos_pos, 0), 1
    if len(pos_pos) == 0 and len(pos_neg) > 0:  # 2. `:315`
        return at(I_ext_neg, pos_neg, -1), 0
    if (
        len(pos_pos) > 1
        and wt_lvl[I_ext_pos[pos_pos[-1]] - 1] > 5 * wt_lvl[I_ext_pos[pos_pos[-2]] - 1]
    ):  # 3. `:318`
        return at(I_ext_pos, pos_pos, -1), 1
    # 4. `:322`. The prefix mean -- over beats already processed in THIS loop. Not vectorisable.
    if i > 1 and len(pos_pos) > 1:
        prefix = float(np.mean(TPEAK_vector[: i - 1] - fpt[: i - 1, 5]))
        top = I_ext_pos[pos_pos[-1]] + tpos - L_width - fpt[i - 1, 5]
        second = I_ext_pos[pos_pos[-2]] + tpos - L_width - fpt[i - 1, 5]
        if top > 1.4 * prefix and second < 1.4 * prefix:
            return at(I_ext_pos, pos_pos, -2), 1
    # 5. `:326`. Unguarded pos_neg(end) -- dead, see _tpeak's docstring.
    if abs(wt_lvl[I_ext_neg[pos_neg[-1]] - 1]) > 5 * wt_lvl[I_ext_pos[pos_pos[-1]] - 1]:
        return at(I_ext_neg, pos_neg, -1), 0
    if abs(wt_lvl[I_ext_neg[pos_neg[-1]] - 1] - iso) > 1.5 * abs(
        wt_lvl[I_ext_pos[pos_pos[-1]] - 1] - iso
    ) and abs(wt_lvl1[I_ext_neg[pos_neg[-1]] - 1] - iso) > 5 * abs(
        wt_lvl1[I_ext_pos[pos_pos[-1]] - 1] - iso
    ):  # 6. `:329`
        return at(I_ext_neg, pos_neg, -1), 0
    return at(I_ext_pos, pos_pos, -1), 1  # 7. `:333`. The normal positive T.


def _cascade_negative(
    wt_lvl: F64,
    wt_lvl1: F64,
    I_ext_pos: Idx,
    I_ext_neg: Idx,
    pos_pos: Idx,
    pos_neg: Idx,
    iso: float,
    i: int,
    tpos: int,
    L_width: int,
    TPEAK_vector: F64,
    fpt: F64,
) -> tuple[float, int]:
    """`:351-375`. The T_type <= 0 cascade -- **not** a mirror of the positive one.

    ``normal == 1`` here means "a NEGATIVE peak was chosen", the opposite of
    :func:`_cascade_positive`, and the caller's max/min swaps to match. Keeping the two
    apart is the only thing that keeps that inversion visible.
    """

    def at(idx: Idx, order: Idx, k: int) -> float:
        return float(idx[order[k]])

    if len(pos_neg) == 1 and len(pos_pos) == 0:  # 1. `:351`
        return at(I_ext_neg, pos_neg, 0), 1
    if len(pos_neg) == 0 and len(pos_pos) > 0:  # 2. `:354`
        return at(I_ext_pos, pos_pos, -1), 0
    if len(pos_neg) > 1 and abs(wt_lvl[I_ext_neg[pos_neg[-1]] - 1]) > 5 * abs(
        wt_lvl[I_ext_neg[pos_neg[-2]] - 1]
    ):  # 3. `:357`
        return at(I_ext_neg, pos_neg, -1), 1
    if i > 1 and len(pos_neg) > 1:  # 4. `:361`
        prefix = float(np.mean(TPEAK_vector[: i - 1] - fpt[: i - 1, 5]))
        top = I_ext_neg[pos_neg[-1]] + tpos - L_width - fpt[i - 1, 5]
        second = I_ext_neg[pos_neg[-2]] + tpos - L_width - fpt[i - 1, 5]
        if top > 1.4 * prefix and second < 1.4 * prefix:
            return at(I_ext_neg, pos_neg, -2), 1
    # 5. `:365`. Unguarded pos_pos(end) -- dead, symmetrically.
    if wt_lvl[I_ext_pos[pos_pos[-1]] - 1] > 5 * abs(wt_lvl[I_ext_neg[pos_neg[-1]] - 1]):
        return at(I_ext_pos, pos_pos, -1), 0
    if abs(wt_lvl[I_ext_pos[pos_pos[-1]] - 1] - iso) > 1.5 * abs(
        wt_lvl[I_ext_neg[pos_neg[-1]] - 1] - iso
    ) and abs(wt_lvl1[I_ext_pos[pos_pos[-1]] - 1] - iso) > 5 * abs(
        wt_lvl1[I_ext_neg[pos_neg[-1]] - 1] - iso
    ):  # 6. `:368`
        return at(I_ext_pos, pos_pos, -1), 0
    return at(I_ext_neg, pos_neg, -1), 1  # 7. `:371`. The normal negative T.


# --------------------------------------------------------------------------------------
# `:392-515` -- T onset and T offset, by cumulative wavelet energy.
# --------------------------------------------------------------------------------------


def _delineate(
    Dx: F64,
    signal: F64,
    signal_prefiltered: F64,
    fpt: F64,
    TPEAK_vector: F64,
    isoPosition: F64,
    intervalSigmoid: F64,
    lvl: int,
    samplerate: float,
    nxt: float,
    n_beats: int,
) -> tuple[F64, F64]:
    """`:393-515`. Returns ``(TON_vector, TOFF_vector)``.

    PARITY(B15): `:478` hardcodes ``Dx(loco_on_lvl(end-1), 5)`` -- a literal column **5**
    where every neighbouring line uses ``lvl``. Two consequences, and the register only knew
    about one of them:

    * *Silently the wrong wavelet level.* ``lvl`` is 5 only at 250 Hz. Across the corpus it
      is ``{5: 346, 6: 1236, 7: 267}``, so column 5 is the wrong scale on **1503 of 1849**
      leads -- and it actually flips ``TON_vector`` on **81** of them.
    * *A crash below ~224 Hz*, where the SWT has fewer than five levels. **But the register's
      "crashes for fs < 224 Hz" is an over-claim.** The read is behind a short-circuit
      chain -- ``length(loco_on_lvl) > 1 && signal(TPEAK) < iso && ...`` -- so column 5 is
      only ever *touched* when some beat has more than one WT on-peak **and** a T peak below
      the isoline. Measured at fs = 200 on the bundled record: it throws on **9 of the 12
      leads and does not throw on aVL, V2, V3**; a 12-second slice of lead I does not throw
      either. A port that raises unconditionally below 224 Hz is wrong. Both the throw and
      the negative control are banked (``stage7/crash__b15_fs200_I`` and ``..._aVL``).

    The `fixed` arm reads ``lvl``, which every adjacent line already does.

    PARITY(B11): `:458` computes ``TON(i) = TPEAK - L_width + find(...)`` with **no** ``- 1``,
    while `:490` computes ``TOFF(i) = TPEAK - 1 + find(...)`` **with** it. These are adjacent
    blocks doing the *identical* cumulative-energy lookup, and one is right. That asymmetry is
    the strongest evidence in the file that the ``+1`` is an error rather than a convention --
    and it is why the `fixed` arm corrects all 30 sites **atomically**. The correction is a
    *cascade*, not a shift: moving `:428`/`:442` by one flips membership in `:431`/`:445`'s
    **inclusive** ``<=`` prunes, so the result is a different *peak*, not a neighbouring
    sample. (E27's lesson, one function over.) Per-site modes would be a combinatorial
    explosion of behaviours nobody can validate.
    """
    TON_vector = np.full(n_beats, np.nan)  # `:393`
    TOFF_vector = np.full(n_beats, _TOFF_INIT)  # `:394`. NaN-init: see _TOFF_INIT.
    # `:458`/`:490` grow TON/TOFF implicitly; a beat that takes the `:419` branch never
    # assigns, and MATLAB back-fills with 0. Zeros-init reproduces that exactly -- a
    # `list.append` port would silently renumber every later beat.
    TON = np.zeros(n_beats)
    TOFF = np.zeros(n_beats)

    off = _b11_off()  # PARITY(B11): the `- 1` that 30 sites are missing.
    b15_col = _b15_column(lvl)  # PARITY(B15): the literal column 5.

    for i in range(1, n_beats + 1):  # `:397`
        L_width = max(
            1, int(mround(TPEAK_vector[i - 1] - fpt[i - 1, 5] - 25e-3 * samplerate))
        )  # `:398`
        if i == n_beats or fpt[i, 5] - fpt[i - 1, 5] >= nxt:  # `:399`
            if i == 1 or fpt[i - 1, 5] - fpt[i - 2, 5] >= nxt:  # `:400`
                R_width = int(mround(0.2 * samplerate))  # `:401`
            else:
                R_width = max(1, int(mround(0.5 * (fpt[i - 1, 5] - TPEAK_vector[i - 2]))))  # `:403`
        else:
            R_width = max(1, int(mround(0.5 * (fpt[i, 5] - TPEAK_vector[i - 1]))))  # `:406`

        tp = int(TPEAK_vector[i - 1])
        if tp - L_width < fpt[i - 1, 7]:  # `:408`
            L_width = int(tp - fpt[i - 1, 7])  # `:409`
        if i < n_beats and tp + R_width > intervalSigmoid[i, 0]:  # `:411`
            R_width = int(intervalSigmoid[i, 0] - tp)  # `:412`

        iso = signal_prefiltered[_iso_at(isoPosition, i) - 1]  # `:414-418`

        # `:419`. `length(Dx)` on a MATRIX is max(size) -- the row count, since rows >> cols.
        if L_width < 2 or R_width < 2 or tp + R_width > Dx.shape[0]:
            TON_vector[i - 1] = fpt[i - 1, 7] + mround(75e-3 * samplerate)  # `:420`
            TOFF_vector[i - 1] = tp + mround(75e-3 * samplerate)  # `:421`
            continue

        # `:424-435`. Candidate T-onset WT peaks at lvl and lvl-1.
        loco_on_lvl = _peaks_both_signs(Dx[tp - L_width - 1 : tp, lvl - 1])
        loco_on_lvl1 = _peaks_both_signs(Dx[tp - L_width - 1 : tp, lvl - 2])
        loco_on_lvl = loco_on_lvl + tp - L_width - off  # `:428`. PARITY(B11).
        loco_on_lvl1 = loco_on_lvl1 + tp - L_width - off  # `:429`
        # `:431-432`. INCLUSIVE `<=` -- which is why B11's fix is a cascade, not a shift.
        loco_on_lvl = loco_on_lvl[~(tp - loco_on_lvl <= mround(0.06 * samplerate))]
        loco_on_lvl1 = loco_on_lvl1[~(tp - loco_on_lvl1 <= mround(0.04 * samplerate))]
        loco_on_lvl = np.sort(loco_on_lvl)  # `:434`
        loco_on_lvl1 = np.sort(loco_on_lvl1)  # `:435`

        # `:438-449`. Candidate T-offset WT peaks.
        loco_off_lvl = _peaks_both_signs(Dx[tp - 1 : tp + R_width, lvl - 1])
        loco_off_lvl1 = _peaks_both_signs(Dx[tp - 1 : tp + R_width, lvl - 2])
        loco_off_lvl = loco_off_lvl + tp - off  # `:442`. PARITY(B11).
        loco_off_lvl1 = loco_off_lvl1 + tp - off  # `:443`
        loco_off_lvl = loco_off_lvl[~(loco_off_lvl - tp <= mround(0.08 * samplerate))]
        loco_off_lvl1 = loco_off_lvl1[~(loco_off_lvl1 - tp <= mround(0.04 * samplerate))]
        loco_off_lvl = np.sort(loco_off_lvl)  # `:448`
        loco_off_lvl1 = np.sort(loco_off_lvl1)  # `:449`

        # `:452-454`. The cumulative |WT| energy at lvl-1, split at the peak.
        Dy_density = np.abs(Dx[tp - L_width - 1 : tp + R_width, lvl - 2])
        Dy_distribution_L = np.cumsum(Dy_density[:L_width] / np.sum(Dy_density[:L_width]))
        Dy_distribution_R = np.cumsum(Dy_density[L_width:] / np.sum(Dy_density[L_width:]))

        # ---- T onset ----
        hit_l = np.flatnonzero(Dy_distribution_L >= _THRESHOLD_DISTRIBUTION)  # `:457`
        if hit_l.size:
            # `:458`. PARITY(B11): NO `- 1` here -- while `:490` below HAS one.
            TON[i - 1] = tp - L_width + (hit_l[0] + 1) - off
        else:
            TON[i - 1] = tp - 80 * (samplerate / 1000)  # `:460`. Not rounded; a float.

        if loco_on_lvl.size == 0:  # `:463`
            if loco_on_lvl1.size > 0:  # `:464`
                if len(loco_on_lvl1) > 1 and (
                    abs(loco_on_lvl1[-2] - TON[i - 1]) < abs(loco_on_lvl1[-1] - TON[i - 1])
                    or abs(signal[int(loco_on_lvl1[-1]) - 1]) > 0.5 * abs(signal[tp - 1])
                ):  # `:465`
                    TON_vector[i - 1] = loco_on_lvl1[-2]  # `:466`
                else:
                    TON_vector[i - 1] = loco_on_lvl1[-1]  # `:468`
            elif fpt[i - 1, 7] + mround(75e-3 * samplerate) - tp < 50e-3 * samplerate:  # `:471`
                TON_vector[i - 1] = tp - L_width  # `:472`
            else:
                TON_vector[i - 1] = fpt[i - 1, 7] + mround(75e-3 * samplerate)  # `:474`
        elif (
            len(loco_on_lvl) > 1
            and signal[tp - 1] < iso
            and (
                # PARITY(B15): the literal column 5. Short-circuited, so it is only READ when
                # the two conditions above hold -- which is why it does not throw on aVL.
                _dx_at(Dx, int(loco_on_lvl[-2]), b15_col) > iso
                or abs(_dx_at(Dx, int(loco_on_lvl[-2]), b15_col)) < abs(10 * iso)
            )
        ):  # `:478`
            TON_vector[i - 1] = loco_on_lvl[-2]  # `:479`
        elif (
            len(loco_on_lvl1) > 1
            and len(loco_on_lvl1) < 4
            and abs(loco_on_lvl1[-1] - TON[i - 1]) < abs(loco_on_lvl[-1] - TON[i - 1])
            and len(loco_on_lvl) == 1
            and loco_on_lvl[-1] - fpt[i - 1, 7] < mround(0.06 * samplerate)
        ):  # `:481`
            TON_vector[i - 1] = loco_on_lvl1[-1]  # `:482`
        else:
            TON_vector[i - 1] = loco_on_lvl[-1]  # `:485`

        # ---- T offset ----
        hit_r = np.flatnonzero(Dy_distribution_R >= 1 - _THRESHOLD_DISTRIBUTION)  # `:489`
        if hit_r.size:
            TOFF[i - 1] = tp - 1 + (hit_r[0] + 1)  # `:490`. THE `- 1` IS HERE. See B11.
        else:
            TOFF[i - 1] = tp - 1 + 80 * (samplerate / 1000)  # `:492`. And here.

        if loco_off_lvl.size == 0:  # `:495`
            if loco_off_lvl1.size > 0:  # `:496`
                if len(loco_off_lvl1) > 1 and (
                    abs(loco_off_lvl1[1] - TOFF[i - 1]) < abs(loco_off_lvl1[0] - TOFF[i - 1])
                    or abs(signal[int(loco_off_lvl1[0]) - 1]) > 0.5 * abs(signal[tp - 1])
                ):  # `:497`
                    TOFF_vector[i - 1] = loco_off_lvl1[1]  # `:498`
                else:
                    TOFF_vector[i - 1] = loco_off_lvl1[0]  # `:500`
            else:
                TOFF_vector[i - 1] = tp + mround(75e-3 * samplerate)  # `:503`
        elif loco_off_lvl1.size == 0:  # `:506`
            TOFF_vector[i - 1] = loco_off_lvl[0]  # `:507`
        elif _toff_precedence(
            loco_off_lvl,
            loco_off_lvl1,
            TOFF[i - 1],
            TOFF_vector,
            TPEAK_vector,
            signal,
            tp,
            i,
            samplerate,
        ):  # `:508`
            TOFF_vector[i - 1] = loco_off_lvl[0]  # `:509`
        else:
            TOFF_vector[i - 1] = loco_off_lvl1[0]  # `:512`

    return TON_vector, TOFF_vector


def _peaks_both_signs(w: F64) -> F64:
    """`:424-427` / `:438-441`: ``[findpeaks(w); findpeaks(-w)]`` -- concatenated, NOT sorted.

    The concatenation order is irrelevant (both callers sort immediately) but the *duplication*
    is not: a sample that is a peak of neither survives in neither list, and the two lists are
    later pruned with an **inclusive** ``<=``.
    """
    _, up = mfindpeaks(w)
    _, down = mfindpeaks(-1.0 * w)
    return np.concatenate([up, down]).astype(np.float64)


def _dx_at(Dx: F64, row: int, col: int) -> float:
    """``Dx(row, col)`` with MATLAB's bounds check -- this is where B15 throws."""
    if row < 1 or col < 1 or row > Dx.shape[0] or col > Dx.shape[1]:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            f"Index in position 2 exceeds array bounds. Index must not exceed {Dx.shape[1]}.",
        )
    return float(Dx[row - 1, col - 1])


def _toff_precedence(
    loco_off_lvl: F64,
    loco_off_lvl1: F64,
    toff_i: float,
    TOFF_vector: F64,
    TPEAK_vector: F64,
    signal: F64,
    tp: int,
    i: int,
    samplerate: float,
) -> bool:
    """`:508`, transcribed literally: ``(A and B and C and D) or E or F``.

    **The grouping is load-bearing.** MATLAB's ``&&`` binds tighter than ``||``, and so does
    Python's ``and`` over ``or``, so the parse is ``(A and B and C and D) or E or F``. The
    parentheses below spell that out; what must never appear is a *different* grouping.
    ``A`` and ``B`` are
    bounds guards for ``D``'s slicing -- and they guard only the ``and`` chain: the branch is
    still reachable through ``E`` or ``F`` with no bounds check at all. Anyone "cleaning this
    up" into ``(A and B) and (C and D or E or F)`` changes the semantics.

    Short-circuiting is load-bearing too: ``D`` slices ``signal`` from ``loco_off_lvl(1)`` and
    is never evaluated when ``A``/``B``/``C`` are false. Python's ``and`` short-circuits
    identically -- but only if the operands stay inline, which is why this is one expression
    and not four locals.

    ``E``/``F`` read ``nanmean(TOFF_vector - TPEAK_vector)`` over a **NaN-initialised**
    vector, so it is a prefix mean over the beats already delineated. At beat 1 the whole
    thing is NaN and both comparisons are false, collapsing the test to the ``and`` chain.
    A port that zero-initialises ``TOFF_vector`` gets a mean over the whole array and
    diverges on the first half of every record.
    """
    w4 = int(mround(0.04 * samplerate))
    w2 = int(mround(0.02 * samplerate))
    a0 = int(loco_off_lvl[0])
    b0 = int(loco_off_lvl1[0])
    mean_span = mnanmean(TOFF_vector - TPEAK_vector)

    # The parentheses below are EXACTLY MATLAB's parse -- `&&` binds tighter than `||`, so
    # the four guards form one conjunction and E/F are independent escapes. They are written
    # out rather than left implicit because the whole hazard here is a reader mis-reading the
    # precedence; what must never appear is a DIFFERENT grouping, e.g.
    # `(A and B) and (C and D or E or F)`, which would make the bounds guards protect E and F
    # as well. They do not, and that asymmetry is the bug.
    return bool(
        (
            a0 + w4 < signal.size  # A
            and b0 + w4 < signal.size  # B
            and abs(a0 - toff_i) < w2  # C
            and abs(np.sum(np.diff(signal[a0 - 1 : a0 + w4])))  # D -- lazily evaluated
            < 3 * abs(np.sum(np.diff(signal[b0 - 1 : b0 + w4])))
        )
        or abs(TPEAK_vector[i - 1] - b0) < 0.6 * mean_span  # E -- no bounds check
        or abs(TPEAK_vector[i - 1] - b0) > 1.4 * mean_span  # F -- no bounds check
    )


# --------------------------------------------------------------------------------------
# `:517-533` -- write the columns and place the L point.
# --------------------------------------------------------------------------------------


def _place_l_point(fpt: F64, TON_vector: F64, TPEAK_vector: F64, TOFF_vector: F64) -> F64:
    """`:518-533`. Columns 10/11/12, then the L point in column 9.

    The three-way cascade picks its second anchor by what is available -- QRS offset (k=0.5),
    else the S peak (k=0.55), else the R peak (k=0.6).

    E16 lives here: the guard is ``all(FPT(:,10) ~= 0)``, and **NaN ~= 0 is true** in MATLAB
    *and* in NumPy. So a NaN T onset passes the guard and ``round(NaN)`` propagates the NaN
    straight into column 9. Any validation keyed to "NaN is legal only in columns 10 and 12"
    would reject genuine MATLAB output.
    """
    fpt[:, 9] = TON_vector  # `:518`
    fpt[:, 10] = TPEAK_vector  # `:519`
    fpt[:, 11] = TOFF_vector  # `:520`

    if np.all(fpt[:, 9] != 0) and np.all(fpt[:, 7] != 0):  # `:524`
        k = 0.5
        fpt[:, 8] = mround(k * fpt[:, 9] + (1 - k) * fpt[:, 7])  # `:526`
    elif np.all(fpt[:, 9] != 0) and np.all(fpt[:, 6] != 0):  # `:527`
        k = 0.55
        fpt[:, 8] = mround(k * fpt[:, 9] + (1 - k) * fpt[:, 6])  # `:529`
    else:  # `:531`
        k = 0.6
        fpt[:, 8] = mround(k * fpt[:, 9] + (1 - k) * fpt[:, 5])  # `:532`

    return fpt
