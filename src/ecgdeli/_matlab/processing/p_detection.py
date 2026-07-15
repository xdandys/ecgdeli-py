"""Port of ``ECG_Processing/P_Detection.m``.

The last detection function, and the one that finally lets ``Annotate_ECG_Multi`` run its
**default** flag (``'all'``). Registered defects living here: **B16, B17, B18**, plus **B40**
and **B41** inherited through the unguarded ``Remove_QRST`` call at `:98`. Stage 8 added
**B45**, **B46** and **B47**, and downgraded B18 to *inert* -- see below.

Reads FPT columns **5** (Q) and **6** (R), plus column **7** (S) for the edge extrapolation
at `:404-419`. Writes **1** (P onset), **2** (P peak), **3** (P offset). No other column is
touched and the row count never changes.

The module is split into private stages that mirror the ten MATLAB checkpoints one for one
(``_gauss_bandpass`` / ``_wavelet`` / ``_intervals`` / ``_search_intervals`` / ``_search_p`` /
``_templates`` / ``_extrapolate_ends``). The Tier-2 gate replays all 1849 corpus lead-records
through each stage independently, so a failure names the stage that broke rather than just
the FPT that came out wrong.

Six things a reader will want to tidy, and must not
---------------------------------------------------

**Do not build ``p`` with a list append.** `:179` allocates ``cell(length(off), 3)`` -- that
is ``N-1`` rows -- but the search loop at `:182` runs to ``length(off)-1``, so the last cell
is **never assigned**, and `:256`'s ``cell2mat`` **silently drops** the trailing ``0x0``.
``p`` therefore has exactly ``N-2`` rows, which is exactly ``size(FPT(2:end-1,:), 1)``. The
design is coherent, and an ``append`` per interval reproduces it by luck. What does *not*
reproduce it is appending a row for the unsearched last interval "for symmetry": every
downstream block index then shifts by one and the failure surfaces 200 lines away, in the
template loop. Pinned by ``stage8/matlab_semantics.npz::cell2mat_rows``.

**Do not pass ``filteredsignal`` to ``_search_p``.** The MATLAB subfunction's parameter is
*named* ``filteredsignal`` (`:424`), but both call sites -- `:217` and `:239` -- pass
``replaced_signal``, the **QRST-blanked** signal. Reading the name and wiring up the
band-passed signal is the single easiest mis-port in this file, and under the default
``take_wt_max=1`` it is *invisible*: `:438` writes the amplitude into ``p(1,2)`` and nothing
downstream ever reads it. Only the ``take_wt_max=0`` goldens can see it. (Erratum E36.)

**Do not use ``axis=0`` for `:308`'s ``mean``.** See :func:`~ecgdeli.compat.mmean_rows`.
MATLAB reduces along the first *non-singleton* dimension, so a one-row ``segments_fil``
collapses to a **scalar** and `:328` then throws. ``axis=0`` is immune to that crash and
would silently return an FPT where MATLAB dies. That is B47's second face.

**Do not "repair" the empty-template guards at `:316`/`:319`.** When the template is
degenerate, ``pon_template`` and ``poff_template`` come back **empty** from `:311`/`:312`,
and ``if isempty >= scalar`` is ``if []``, which MATLAB evaluates as **false**. So the
guards cannot fire on precisely the inputs they were written for. Replicated exactly; see
B47 and the dead-lead fixture.

**Do not fuse the two arms of ``_search_p``.** `:441-454` (max) and `:457-470` (min) look
like mirror images, and they are -- which is exactly why B46 must be re-introduced in both,
and why the corpus can only prove one of them (the ``min`` crash door is unreachable; 225,090
configurations tried).

**Do not vectorise the template blocks.** `:394` fills ``FPTp`` by matching the P-peak
**value** (``find(FPTp(:,2) == p_pos(i,1))``), not the beat index, against the *global*
``FPTp`` column. Two beats anywhere in the record that share a P-peak sample cross-clobber
each other, across template blocks. Same class as B31; transcribed literally.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabIndexError, MatlabValueError
from ecgdeli._fidelity import strict_matlab
from ecgdeli._matlab.processing.remove_qrst import Remove_QRST
from ecgdeli.compat import (
    F64,
    Idx,
    dsearchn,
    fspecial_gaussian,
    mconv_same,
    mmean_rows,
    mmedian,
    mpca_mahal,
    mround,
    msortrows,
    mstd,
    mswt,
    wextend_sp0,
)

#: `:61-62`. The Gaussian band-pass corners, in Hz. Not parameters -- hardcoded.
_HIGHPASS_HZ = 1.0
_LOWPASS_HZ = 15.0

#: `:266`. Beats per delineation template block.
_NUMBEROFWAVES = 50

#: `:311`/`:312`. The cumulative-energy fractions that fix the template's P onset and offset.
_PON_FRACTION = 0.05
_POFF_FRACTION = 0.85

#: `:128-129`. The quadratic-spline wavelet, **unnormalized**. ``mswt`` takes the raw
#: decomposition bank, so these go through verbatim -- normalising them (which is what
#: PyWavelets does by default) changes ``Dx`` by a factor of 2**(lvl/2) and moves every peak.
_SPLINE_LOWPASS = [1 / 8, 3 / 8, 3 / 8, 1 / 8]
_SPLINE_HIGHPASS = [0.0, -2.0, 2.0, 0.0]

# --------------------------------------------------------------------------------------
# Gate-C-only switches. These have **no ``fixed`` arm and are never flipped in production**:
# they exist so ``tools/matlab/sabotage_stage8.py`` can introduce the exact structural slips
# a "tidy" port would make, and measure which gate notices. Stage 7 established the pattern
# (``_TOFF_INIT``, ``_BASELINE2_FROM_SIGNAL``); a sabotage you cannot express is a sabotage
# you never run, and a gate you never attack is a gate you have not tested.
# --------------------------------------------------------------------------------------

#: `:217`/`:239` pass ``replaced_signal`` to a parameter *named* ``filteredsignal``. Flip this
#: to hand ``search_p`` the band-passed signal instead -- the single easiest mis-port here,
#: and INVISIBLE under the default ``take_wt_max = 1``, because `:438`'s amplitude is never
#: read again. Only the ``p`` gate (all five columns) can see it.
_SEARCH_P_USES_REPLACED = True

#: `:135`. ``swd(x, :)`` -- the SWT computes ``x+1`` levels and uses level ``x``. Off-by-one
#: here is the obvious slip, and it is what an "obviously the last level" reading produces.
_WAVELET_LEVEL_OFFSET = 0

#: `:78`. ``h((length_Gauss+1)/2) = 1 + h(...)`` turns the Gaussian into its own complement --
#: an identity-minus-Gaussian high-pass. Drop the spike and you have a *low*-pass where a
#: high-pass belongs, which is exactly what reading `:77` without `:78` gives you.
_HP_IDENTITY_SPIKE = True


# --------------------------------------------------------------------------------------
# One named toggle per replicated defect.
#
# Each reads the global fidelity flag, so ``fidelity("fixed")`` flips them all together --
# but they are *separate functions*, and that is the point. ``tools/matlab/sabotage_stage8.py``
# patches them **one at a time** to answer the only question that matters about a gate: would
# it have caught this bug being wrong? A single shared ``strict_matlab()`` call site cannot be
# interrogated that way. Stage 7 established this pattern and Stage 8 keeps it.
# --------------------------------------------------------------------------------------


def _b16_clamp_column() -> int:
    """B16: `:383` writes ``p_pos(i,6)`` -- P **onset** -- where ``(i,7)`` was meant.

    `:382` tests ``p_pos(i,7) > length(signal)``, so the clamp target must be 7. As written,
    a P offset running past the end of the record sets P **onset** to ``length(signal)`` and
    leaves the offset unclamped; `:386` may then still pull the offset back to ``Q - 30 ms``,
    leaving ``Pon >> Poff``, an inverted P wave. Returns the 1-based column to clamp.
    """
    return 6 if strict_matlab() else 7


def _b17_continue_matches_entry() -> bool:
    """B17: `:227`'s retry loop had a ``fixed`` arm; **Stage 10 retracted it.**

    The defect: `:224`'s entry test and `:227`'s continue test are **contradictory**. With
    ``A = not(is a valid minimum)`` and ``B = not(is a valid maximum)`` -- and at most one of
    those can be false at a time -- the two predicates are::

        candidate    A      B     :224 `and(A,B)`    :227 `xor(A,B)`
        valid min    F      T         false              true
        valid max    T      F         false              true
        neither      T      T         TRUE               false

    So the loop is entered exactly when the candidate is **not** an extremum, and continues
    only while it **is** one. The retry mechanism is therefore **dead on the main path**:
    measured over 3230 corpus beats, `:224` fires on **1928 (60 %)** and `:227`'s body runs
    on **0**. Its real consequence is that P peaks landing outside the declared search window
    ``[on, off]`` are never rejected -- 92 beats across 51 of 300 leads. The interval is
    decorative.

    The ``fixed`` arm (Stage 8) reused `:224`'s predicate as the ``while`` test -- the only
    reading under which the author's own comment ("while we have not found a correct maximum
    or minimum continue search") is true -- and shipped it while flagging the result as
    **unvalidatable**: "a fix that cannot be checked against MATLAB is a hypothesis wearing a
    fix's clothes." Stage 10's clinical run against the LUDB experts supplied the missing
    ground truth and the hypothesis **failed**. Under ``take_wt_max = 1`` (the live pipeline's
    default), the resurrected loop fires ~103k iterations and drives P-onset error from
    **-27 to -80 ms** and P-peak from **+5 to -45 ms** vs the cardiologist marks -- dragging
    P onset/offset with the peak, because the template block centres on it (`:334`). The cause
    is a signal mismatch the corpus could never expose: under ``take_wt_max = 1``, ``search_p``
    returns the *wavelet* maximum verbatim (`:436-438`) and never refines it, so the loop's
    accept-test -- ``_b17_predicates`` on ``d_filteredsignal`` -- judges each candidate against
    a **different signal** than the one it was ranked on (``sum_sig``). Wavelet maxima seldom
    coincide with clean filtered-signal extrema, so the loop rejects the strongest P candidate
    on most beats and walks the list (`:239`) or collapses to the window midpoint (`:230-237`).

    So B17 joins B48/B12/B32/B41: **replicated, documented, no ``fixed`` arm.** This returns
    ``False`` in *both* production modes -- ``matlab`` is byte-identical (it was already
    ``False`` there, so parity is untouched), and ``fixed`` no longer engages the loop, which
    recovers P to ``matlab`` levels while keeping every QRS/T ``fixed`` gain. The
    resurrected-loop code path stays live in :func:`_b17_continue` so Gate C's sabotage row
    can still flip it and prove the gate notices. Localisation: `porting/CLINICAL.md` and the
    Stage 10 findings in PARITY (the B47-family was the wrongly-accused prime suspect).
    """
    return False


def _b18_block_local() -> bool:
    """B18: `:294`/`:295` read the global ``p`` where the block-local ``p_pos`` was meant.

    **B18 IS NUMERICALLY INERT. IT CANNOT CHANGE AN FPT.** Only the exception's name.

    Measured, with a fixture that exists for no other purpose
    (``stage8/seg__b18_numberit2.npz``):

    * In block ``a > 1`` the global ``p(i,1)`` is an *early* beat, so the condition is false
      where it should be true, control falls to `:299`'s ``else``, and that indexes
      ``sum_sig`` past its end: **MATLAB:badsubscript at `:299`**.
    * Under the ``fixed`` arm the condition is true, `:296` runs, and its right-hand side is
      strictly shorter than the ``2*segmint+1`` left-hand side: **MATLAB:subsassigndimmismatch
      at `:296`** (the block-1 control, ``stage8/seg__rightpad_block1.npz``, throws exactly
      this).

    Same beat, same signal, different exception, never a different number. The register's
    "the wrong beat for every block after the first" was true but misleading: the wrong beat
    is always an early one, and an early beat never satisfies ``p + segmint > length(sum_sig)``.
    Reachable only with ``numberit > 1``, i.e. **17 of the 1849** corpus lead-records.
    """
    return not strict_matlab()


def _b45_align_index_spaces() -> bool:
    """B45 (**new, Stage 8**): `:351-373` conflate two different index spaces.

    ``segments_pos(i, :)`` column ``j`` is absolute sample ``p_pos - segmint + j - 1``. But:

    * ``area_*`` is a ``cumsum`` index, so it is a **column** index: ``m`` -> ``base + m - 1``.
    * ``inflpoint_*`` is a ``find`` over a ``diff``, so index ``k`` means the peak sits at
      column ``k + 1``: ``k`` -> ``base + k``.

    They differ by one, and the code applies **one** formula to both. So exactly one of each
    pair is right, and they land *diagonally*::

        :353  Pon  via inflection   base + k        CORRECT
        :356  Pon  via area         base + m        ONE LATE
        :370  Poff via inflection   p_pos + k       ONE EARLY
        :373  Poff via area         p_pos + m       CORRECT

    plus `:351`/`:368`, where ``dsearchn`` compares a diff-space index directly against a
    column-space one, so the nearest-inflection search is itself biased by a sample.

    Measured on 708 banked beats: the **dominant** defect is **Poff one sample EARLY on
    696/708**; the late Pon fires on **1**. The obvious repair -- "add the missing ``-1`` to
    Pon", which is what B11's shape suggests -- would have made the dominant site *worse* and
    left the real one untouched. One defect, six sites, **one atomic toggle**: a partial fix
    produces a behaviour that no golden can validate.
    """
    return not strict_matlab()


def _b46_search_p_clip() -> bool:
    """B46 (**new, Stage 8**): ``search_p``'s left-clip reconstruction is wrong, and crashes.

    `:443` guards ``wt_max(1) - p_width < 0`` and `:445` then reconstructs::

        p(1,1) = wt_max(1) - abs(wt_max(1) - p_width) + p(1,1) - 1
               = 2*wt_max(1) - p_width + idx - 1

    But `:444` took its extremum over ``filteredsignal(1 : wt_max(1)+p_width)`` -- a window
    that **starts at sample 1** -- so the absolute position is simply ``idx``. The other two
    branches get this right (``window_start + idx - 1`` with ``window_start = wt_max-p_width``);
    only the clipped one invents an offset. Two consequences, both banked:

    * a **wrong position** (``clip__left_max``: ``wt_max=17`` -> reports sample 9, not 1); and
    * for a small enough ``wt_max`` the expression goes **non-positive** and `:454`'s
      ``filteredsignal(p(1,1))`` throws **MATLAB:badsubscript** (``clip__left_crash_max``,
      fs=500, ``wt_max=4`` -> ``p(1,1) = -5``). An unregistered live crash.

    The ``fixed`` arm reconstructs ``p(1,1) = idx``, which removes both faces at once --
    they are the same bug and must not be split (fixing the guard without the reconstruction
    still crashes). Reachable **only** with ``take_wt_max = 0``; see B47 for the boundary.
    """
    return not strict_matlab()


def _b47_clip_guard_inclusive() -> bool:
    """B47 (**new, Stage 8**): `:443`/`:459` guard with ``< 0``, and `:316`/`:319` are dead.

    Two faces of one habit -- a guard written for a 0-based world in a 1-based language.

    * **`:443`/`:459`.** ``wt_max(1) - p_width == 0`` makes the strict ``< 0`` **false**, so
      control falls to the ``else`` at `:449`, which slices
      ``filteredsignal(0 : 2*p_width)`` -- **index zero**. MATLAB:badsubscript at `:450`.
      A one-sample boundary between "wrong answer" (B46) and "crash". Banked:
      ``stage8/clip__boundary.npz``.
    * **`:316`/`:319`.** When the template is degenerate, `:311`/`:312`'s
      ``find(..., 1, 'first')`` returns **empty**, and ``if [] >= segmint-1`` is ``if []``,
      which MATLAB evaluates as **false**. So the two guards written to catch a degenerate
      template cannot fire on a degenerate template. `:327` then builds an empty ``cumsum``
      and `:329`'s ``area_pwavetemp_minus(end)`` throws. That is what actually kills a dead
      lead -- **not** ``mahal``, which returns all-NaN without complaint (measured;
      ``matlab_semantics.npz::mahal_zero_var``). Banked: ``stage8/synth__flat_lead.npz``.

    The ``fixed`` arm makes `:443`/`:459` test ``< 1`` (so the boundary clips instead of
    crashing) and gives `:316`/`:319` an ``isempty`` fallback. Both are in-file borrows: the
    50 ms fallbacks at `:317`/`:320` are already written and simply unreachable.
    """
    return not strict_matlab()


def _b48_phantom_rows(n_d: int) -> int:
    """B48 (**new, Stage 8**): `:190-192` fabricate P waves out of an *empty* search.

    **A shape rule, not an empty-vector rule** -- the same species as B43, one function over.

    `:190` concatenates the two (empty) ``find`` results and `:192` then assigns
    ``all_wt_max(:,3) = -1``. In MATLAB, **assigning a column to an Nx0 matrix GROWS it to
    Nx3** -- so an empty search does not stay empty, and ``~isempty(all_wt_max)`` at `:196` is
    *true*. How many rows it grows to depends on the **orientation** of the empties, which
    depends on the length of ``d_sum_sig_i = d_sum_sig(rpeak(i) : rpeak(i+1))``. Measured
    against MATLAB (``stage8/semantics__empty_shapes.npz``), all three regimes:

    ======================  ============  =============  ==================  ================
    ``numel(d_sum_sig_i)``  ``find`` is   ``[pos;neg]``  after ``(:,3)=-1``  result
    ======================  ============  =============  ==================  ================
    1  (equal R peaks)      ``1x0``       ``2x0``        ``2x3``  NOT empty  **2 phantom rows**
    2  (adjacent R peaks)   ``0x0``       ``0x0``        ``1x3``  NOT empty  **1 phantom row**
    >= 3 (normal)           ``0x1``       ``0x1``        ``0x3``  empty      correct fallback
    ======================  ============  =============  ==================  ================

    The phantom rows carry position ``0``, so `:197`'s ``+ rpeak(i)`` puts them **exactly on
    the R peak**, `:198` gives them that sample's ``sum_sig`` value, and `:214`'s
    ``all_wt_max(1,1) ~= 0`` then passes. The result: on a degenerate RR interval, ECGdeli
    does not report "no P wave" -- it reports a **P wave on top of the QRS complex**. The
    `:205`/`:247` "not found" fallback that the author wrote for exactly this case is
    **unreachable** whenever the interval is 1 or 2 samples long.

    Reachable from the public API: ``Annotate_ECG_Multi(..., 'P', FPT)`` takes a caller's FPT
    and nothing polices column 6 for duplicate or adjacent R peaks. 0 of 1849 corpus leads
    (``Check_Small_RR`` keeps real R peaks apart); banked at ``stage8/synth__equal_rpeaks.npz``.

    **No ``fixed`` arm.** The honest repair is the author's own `:205` fallback -- but that is
    a *guess* about intent, and the fallback it would restore (the midpoint of a 10-sample
    window) is no more meaningful than a P wave on the R peak. Same call as B12/B32/B41:
    replicate, document, do not guess. The flag exists so Gate C can prove the gate sees it.
    """
    if n_d == 1:
        return 2
    if n_d == 2:
        return 1
    return 0


# --------------------------------------------------------------------------------------
# Bounds-checked reads. A bare NumPy slice would silently return a SHORT array and the
# failure would surface later, somewhere else, blaming the wrong line. MATLAB throws at the
# read; so do we, at the same line.
# --------------------------------------------------------------------------------------


def _at(v: F64, i: int) -> float:
    """``v(i)`` -- 1-based scalar read, with MATLAB's bounds check."""
    if i < 1:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            "Array indices must be positive integers or logical values.",
        )
    if i > v.size:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            f"Index exceeds the number of array elements. Index must not exceed {v.size}.",
        )
    return float(v[i - 1])


def _window(v: F64, lo: int, hi: int) -> F64:
    """``v(lo:hi)`` -- 1-based, inclusive, with MATLAB's bounds check.

    ``lo < 1`` is where B47's boundary door throws (`:450`: ``filteredsignal(0 : 2*p_width)``),
    and ``hi > numel`` is where the `:299` segmentation ``else`` throws once B18 has steered
    control into it. Both are real, both are banked, and a NumPy slice would silently swallow
    each one -- ``v[-1:5]`` and ``v[3:9999]`` are both perfectly legal and both wrong.
    """
    if lo < 1:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            "Array indices must be positive integers or logical values.",
        )
    if hi > v.size:
        raise MatlabIndexError(
            "MATLAB:badsubscript",
            f"Index exceeds the number of array elements. Index must not exceed {v.size}.",
        )
    out: F64 = v[lo - 1 : hi]
    return out


def _find_first(mask: ArrayLike) -> int | None:
    """``find(mask, 1, 'first')`` -- the **1-based** index, or ``None`` for MATLAB's ``[]``.

    ``None`` is not a convenience: `:316`'s ``if pon_template >= segmint-1`` is ``if []`` when
    the find came back empty, and MATLAB evaluates ``if []`` as **false**. Modelling the empty
    as ``0`` or ``-1`` would make that guard fire, which is precisely the bug (B47) this file
    has to reproduce.
    """
    hit: Idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    return int(hit[0]) + 1 if hit.size else None


def _mrange(lo: int, hi: int | None) -> slice:
    """MATLAB's ``lo:hi`` as a 0-based slice, where ``hi = []`` yields the **empty** range.

    `:325` reads ``meansegments_pos(1, segmint+2 : poff_template)`` and `:327` reads
    ``(1, pon_template : segmint-1)``. When the template is degenerate those bounds are ``[]``,
    MATLAB's ``a:[]`` is ``1x0``, and the ``cumsum`` of an empty is empty -- so `:329`'s
    ``(end)`` throws. The empty range is load-bearing, not an edge case to be tidied away.
    """
    if hi is None or hi < lo:
        return slice(0, 0)
    return slice(lo - 1, hi)


# --------------------------------------------------------------------------------------
# `:44-55` -- argument handling.
# --------------------------------------------------------------------------------------


def P_Detection(signal: ArrayLike, samplerate: float, FPT: ArrayLike, *varargin: object) -> F64:
    """``P_Detection.m:44``: find the P wave and its boundaries.

    Args:
        signal: One lead, as a **column vector**. Unlike ``T_Detection`` (`:56-59`), this
            function neither validates nor transposes -- a row vector makes `:79`'s
            ``size(filteredsignal, 2)`` equal to ``N``, so the convolution loop runs once per
            *sample* over 1x1 scalars and degenerates to a multiply by the kernel's centre
            tap. Silent garbage, no throw. A hard precondition that the source does not state
            and does not check. Banked (``stage8/synth__row_vector.npz``).
        samplerate: In Hz.
        FPT: The N x 13 fiducial point table with QRS already filled. Reads columns **5**
            (Q), **6** (R) and **7** (S).
        *varargin: ``take_wt_max``. ``1`` (the default) takes the P peak straight from the
            wavelet-transform maximum; ``0`` refines it to the extremum of the *blanked*
            signal. **The ``0`` path had zero ground truth before Stage 8** -- ``gen_goldens.m``
            calls this function with three arguments, so all 4112 banked ``search_p`` hits
            have ``take_wt_max = 1``.

    Returns:
        The FPT with columns **1-3** (P onset, peak, offset) written. With more than four
        arguments, `:52-55` prints and **returns the input table unchanged** -- ``FPT`` is
        both the input's name and the output's, so the bare ``return`` is not an error path,
        it is a silent no-op that a caller cannot trap.

    Raises:
        MatlabIndexError: Through `:98`'s **unguarded** ``Remove_QRST`` call on an FPT with
            fewer than 3 beats (**B41**); through ``search_p`` on the clip doors (**B46**,
            **B47**); and through the segmentation branches at `:296`/`:299` (**B18**).
        MatlabValueError: On the `:173` non-terminating loop -- the project's only deliberate
            deviation. See :func:`_intervals`.
    """
    # `:46`. The source prints; so do we, and for the same reason -- a user reading a log
    # should see the same trace from either implementation.
    print("Detecting P Waves...")

    if len(varargin) == 0:  # `:48-49`
        take_wt_max = 1.0
    elif len(varargin) == 1:  # `:50-51`
        take_wt_max = float(varargin[0])  # type: ignore[arg-type]
    else:
        # `:52-55`. Not an error: `FPT` is the input's name AND the output's, so the bare
        # `return` hands the caller's own table back, untouched, with no P wave in it.
        print("Too many input arguments.")
        out: F64 = np.array(FPT, dtype=np.float64, copy=True)
        return out

    fpt: F64 = np.array(FPT, dtype=np.float64, copy=True)
    sig = np.asarray(signal)
    n_signal = int(np.asarray(sig).size)

    # `:57-95`.
    filteredsignal = _gauss_bandpass(sig, samplerate)

    # `:98`. UNGUARDED -- B41 propagates, and B40 rides along: `Remove_QRST` has no
    # `isa(...,'double')` cast, so a single-precision `filteredsignal` is blanked in single.
    replaced_signal, ant = Remove_QRST(filteredsignal, samplerate, fpt)
    replaced = np.asarray(replaced_signal, dtype=np.float64).ravel(order="F")

    # `:100-149`.
    sum_sig = _wavelet(replaced_signal, n_signal, samplerate)

    # `:151-179`.
    on, off, rpeak, d_sum_sig, d_filteredsignal = _intervals(
        sum_sig, filteredsignal, fpt, ant, samplerate
    )

    # `:181-260`.
    p = _search_intervals(
        replaced,
        sum_sig,
        d_sum_sig,
        d_filteredsignal,
        rpeak,
        on,
        off,
        samplerate,
        take_wt_max,
    )
    fptp = np.zeros((p.shape[0], 3), dtype=np.float64)  # `:259`
    fptp[:, 1] = p[:, 0]  # `:260`

    # `:263-400`.
    fptp = _templates(p, fptp, fpt, sum_sig, samplerate, n_signal)

    # `:402-419`.
    return _extrapolate_ends(fpt, fptp)


# --------------------------------------------------------------------------------------
# `:57-95` -- the Gaussian band-pass.  ->  @gauss_bp
# --------------------------------------------------------------------------------------


def _gauss_bandpass(signal: ArrayLike, samplerate: float) -> F64:
    """`:57-95`: an identity-minus-Gaussian high-pass, then a Gaussian low-pass.

    The high-pass kernel (`:77-78`) is ``-fspecial('gaussian')`` with ``1`` added to its
    centre tap -- a spectral inversion, not a filter design. **It is banked in no checkpoint
    on any of the 1849 corpus lead-records**: ``h`` is rebound three times (`:77`, `:87`,
    `:129`) and ``@gauss_bp`` fires at `:90`, *after* the second. Gated only by composition
    through ``filteredsignal``, until Stage 8 bought it directly (``stage8/gauss_kernels.npz``).
    That is the E29 shape exactly, and it is why the audit is per-variable, not per-function.

    The low-pass length is ``round(8*sigma)``, which is **even at fs=257 (22) and fs=500 (42)**
    -- precisely where MATLAB's ``conv(...,'same')`` centre slice and NumPy's disagree by a
    sample. See :func:`~ecgdeli.compat.mconv_same`; erratum E8.

    The single-precision round-trip at `:65-71`/`:93-95` is B40's only door, and
    ``gen_goldens.m`` closes it by casting to double, so ``flagsingle`` is 0 on every corpus
    lead. Banked separately (``stage8/synth__single.npz``).
    """
    arr = np.asarray(signal)
    flagsingle = not np.issubdtype(arr.dtype, np.floating) or arr.dtype != np.float64  # `:65`
    filtered: F64 = np.array(arr, dtype=np.float64, copy=True)  # `:66`/`:69`

    # `:79`/`:88` iterate over `size(filteredsignal, 2)`. For the documented column vector
    # that is 1. For a ROW vector it is N, and each "column" is a scalar -- which is how a
    # transposed input becomes silent garbage rather than an error. Keep the 2-D shape so
    # both behaviours fall out of the transcription instead of being special-cased.
    was_1d = filtered.ndim == 1
    if was_1d:
        filtered = filtered.reshape(-1, 1)

    # `:74-78`. The high-pass: negate the Gaussian, then add 1 to its centre tap.
    sigma = samplerate / (2 * np.pi * _HIGHPASS_HZ)
    length_gauss = int(2 * mround(4 * sigma) + 1)  # ODD by construction
    h: F64 = -fspecial_gaussian((length_gauss, 1), sigma).ravel()
    if _HP_IDENTITY_SPIKE:
        h[(length_gauss + 1) // 2 - 1] += 1.0  # `:78`
    for i in range(filtered.shape[1]):  # `:79-81`
        filtered[:, i] = mconv_same(filtered[:, i], h)

    # `:84-89`. The low-pass. EVEN kernel at fs=257 and fs=500 -- see mconv_same.
    sigma = samplerate / (2 * np.pi * _LOWPASS_HZ)
    length_gauss = int(mround(8 * sigma))
    h = fspecial_gaussian((length_gauss, 1), sigma).ravel()
    for i in range(filtered.shape[1]):  # `:88-90`
        filtered[:, i] = mconv_same(filtered[:, i], h)

    if flagsingle:  # `:93-95`
        filtered = filtered.astype(np.float32).astype(np.float64)

    if was_1d:
        out: F64 = filtered.reshape(-1, 1)
        return out
    return filtered


# --------------------------------------------------------------------------------------
# `:100-149` -- the bidirectional quadratic-spline SWT.  ->  @wavelet
# --------------------------------------------------------------------------------------


def _wavelet(replaced_signal: ArrayLike, n_signal: int, samplerate: float) -> F64:
    """`:100-149`: forward + reversed SWT at level ``x``, summed.

    ``sum_sig = Dx + Dx2`` -- the detail coefficients of the QRST-blanked signal, transformed
    forwards and then again on the time-reversed signal. The bank (`:128-129`) is the
    unnormalized quadratic spline; ``mswt`` takes it raw. This is the project's **first and
    only** exercise of ``mswt`` with a custom filter pair, a compat surface written
    speculatively in Stage 1 and uncalled until now.

    ``x + 1`` levels are computed and only level ``x`` is used -- transcribed, not tidied: the
    extra level changes the required padding, and PyWavelets rejects a length that is not
    divisible by ``2**level``.
    """
    replaced: F64 = np.asarray(replaced_signal, dtype=np.float64).ravel(order="F")

    x = int(np.floor(np.log2(samplerate / 2 / 7)))  # `:103`
    if x < 1:  # `:104-107`
        print("Very low sampling frequency")
        x = 1

    n = replaced.size
    nextpow2 = int(np.ceil(np.log2(n)))
    # `:111-115`. When n is an exact power of two, log2(n) == nextpow2(n) and the padded
    # length DOUBLES rather than staying put -- so an exactly-2^k record is padded to 2^(k+1),
    # not left alone. Transcribed; it looks like a mistake and is load-bearing for the padding
    # arithmetic below (l1 == l2 == 0 would otherwise strip nothing).
    l_pad = 2 ** (nextpow2 + 1) if np.log2(n) == nextpow2 else 2**nextpow2  # `l` at `:112`/`:114`

    l1 = int(np.floor((l_pad - n) / 2))  # `:118` -- padding on the RIGHT
    # `:121`. `l - length(SIGNAL) - l1`, where every neighbouring line uses
    # `length(replaced_signal)`. Equal by construction (Remove_QRST preserves length), so this
    # is inert -- but it is the same wrong-variable slip as B18, and it is transcribed rather
    # than silently corrected. No toggle: there is nothing to switch between.
    l2 = l_pad - n_signal - l1

    ecg_w = wextend_sp0(replaced, l1, "r")  # `:124`
    ecg_w = wextend_sp0(ecg_w, l2, "l")  # `:125`

    bank = (_SPLINE_LOWPASS, _SPLINE_HIGHPASS)
    lvl = x + _WAVELET_LEVEL_OFFSET  # `:135` reads level x, NOT the x+1 it computed
    _, swd = mswt(ecg_w, x + 1, bank)  # `:133`
    dx: F64 = swd[lvl - 1, :]  # `swd(x,:)`; mswt is finest-first, so level x is row x-1
    dx = dx[l2 : dx.size - l1]  # `:136`

    _, swd2 = mswt(ecg_w[::-1], x + 1, bank)  # `:140-141`
    dx2: F64 = swd2[lvl - 1, :][::-1]  # `:143-144` -- transform reversed, then un-reverse
    dx2 = dx2[l2 : dx2.size - l1]  # `:145`

    sum_sig: F64 = dx + dx2  # `:149`
    return sum_sig


# --------------------------------------------------------------------------------------
# `:151-179` -- the per-beat search windows.  ->  @intervals
# --------------------------------------------------------------------------------------


def _intervals(
    sum_sig: F64, filteredsignal: F64, fpt: F64, ant: float, samplerate: float
) -> tuple[F64, F64, F64, F64, F64]:
    """`:151-179`: the ``[on, off]`` window per RR interval, and the derivative signals.

    ``on(i) = R(i) + round(RR(i) * ant) - 35 ms`` and ``off(i) = Q(i+1) - 35 ms``, where
    ``ant`` is ``Remove_QRST``'s blanking fraction -- so the P search starts where the QRST
    blanking ends. Only ``off(1)`` is clamped to be positive (`:165-167`); ``off(k>1)`` and
    all of ``on`` are not.
    """
    d_sum_sig: F64 = np.diff(sum_sig)  # `:152`
    # `:153`. `diff` of the (N,1) column gives (N-1,1). Ravel in MATLAB's column-major order
    # so `:224`'s scalar reads are linear-indexed exactly as MATLAB linear-indexes them.
    d_filteredsignal: F64 = np.diff(np.asarray(filteredsignal, dtype=np.float64), axis=0).ravel(
        order="F"
    )

    rpeak: F64 = fpt[:, 5].copy()  # `:156`
    r_before: F64 = np.roll(rpeak, 1)  # `:157`
    rrint: F64 = (rpeak - r_before)[1:]  # `:158-159`

    off35 = mround(35e-3 * samplerate)
    on: F64 = rpeak[:-1] + mround(rrint * ant) - off35  # `:162`
    off: F64 = (fpt[:, 4] - off35)[1:].copy()  # `:163-164`
    if off[0] <= 0:  # `:165-167`. The FIRST element only.
        off[0] = 1

    # `:170-175`. Widen `off` until it clears `on`, for any interval where a corrupt FPT put
    # them the wrong way round. `x` here CLOBBERS the wavelet level from `:103` -- which is why
    # `@exit.x` is the empty find() result on every corpus record and NOT the level, and why
    # `@wavelet.x` is the only checkpoint that holds the real one (E28).
    #
    # DEVIATION (the project's only one). `round(10e-3 * fs)` is **0 for fs < 50**, so the
    # `while` adds nothing and MATLAB **hangs forever**. An unbounded loop cannot be
    # replicated in a test suite and no golden can ever pin it, so the port raises here
    # instead of hanging. Documented in PARITY's deviation table.
    step = mround(10e-3 * samplerate)  # `:173`
    bad: Idx = np.flatnonzero(on > off)  # `:170`
    if bad.size and step == 0:
        raise MatlabValueError(
            "",
            f"P_Detection.m:173 would not terminate: round(10e-3 * {samplerate}) is 0 and "
            f"{bad.size} interval(s) have on >= off. MATLAB hangs here; see PARITY (deviation).",
        )
    for i in bad:  # `:171-175`
        while on[i] >= off[i]:  # note `>=` here, but `>` in the find at `:170`
            off[i] = off[i] + step

    return on, off, rpeak, d_sum_sig, d_filteredsignal


# --------------------------------------------------------------------------------------
# `:181-260` -- the per-interval P-peak search.  ->  @allwtmax
# --------------------------------------------------------------------------------------


def _search_intervals(
    replaced: F64,
    sum_sig: F64,
    d_sum_sig: F64,
    d_filteredsignal: F64,
    rpeak: F64,
    on: F64,
    off: F64,
    samplerate: float,
    take_wt_max: float,
) -> F64:
    """`:181-260`: the winning wavelet extremum per RR interval, refined by ``search_p``.

    The loop runs ``i = 1 .. length(off)-1``, i.e. ``N-2`` of the ``N-1`` intervals: the last
    RR interval is **never searched**, which is why `:417-419` extrapolates the final beat's P
    wave from a median instead of measuring it. ``cell2mat`` at `:256` silently drops the
    unassigned trailing cell, so ``p`` comes out with exactly ``N-2`` rows -- matching
    ``FPT(2:end-1,:)``. See the module docstring: this is the file's most dangerous line.

    ``all_wt_max`` columns: 1 = absolute sample, 2 = ``sum_sig`` value, 3 = +-1 (max/min),
    4 = ``on(i)``, 5 = ``off(i)``, 6 = ``|value|``.
    """
    rows: list[F64] = []
    n_int = int(off.size) - 1  # `:182`

    for i in range(1, n_int + 1):
        r_lo = int(rpeak[i - 1])
        r_hi = int(rpeak[i])
        # `:184`. The FULL RR interval, not the [on, off] window -- which is what lets a P
        # peak land outside its own declared search window (B17's real consequence).
        d_i = _window(d_sum_sig, r_lo, r_hi)

        # `:187-189`. Sign changes of the derivative: a maximum where it crosses down, a
        # minimum where it crosses up. `t = 1:len-1`, so both are 1-based.
        head, tail = d_i[:-1], d_i[1:]
        pos_wt_max: Idx = np.flatnonzero((head >= 0) & (tail < 0)) + 1
        neg_wt_max: Idx = np.flatnonzero((head < 0) & (tail >= 0)) + 1

        n_pos = int(pos_wt_max.size)
        n_all = n_pos + int(neg_wt_max.size)
        n_rows = n_all if n_all else _b48_phantom_rows(int(d_i.size))

        if n_rows:  # `:196`
            all_wt_max: F64 = np.zeros((n_rows, 6), dtype=np.float64)
            if n_all:
                all_wt_max[:, 0] = np.concatenate([pos_wt_max, neg_wt_max])  # `:190`
            all_wt_max[:, 2] = -1.0  # `:192`
            all_wt_max[:n_pos, 2] = 1.0  # `:194` -- `(1:0, 3)` is a no-op on a phantom row
            all_wt_max[:, 0] += rpeak[i - 1]  # `:197` -> absolute sample
            idx = all_wt_max[:, 0].astype(np.intp) - 1
            all_wt_max[:, 1] = sum_sig[idx]  # `:198`
            all_wt_max[:, 3] = on[i - 1]  # `:199`
            all_wt_max[:, 4] = off[i - 1]  # `:200`
            all_wt_max[:, 5] = np.abs(all_wt_max[:, 1])  # `:201`
            all_wt_max = msortrows(all_wt_max, [-6, -1])  # `:203` -- desc |amp|, desc position
        else:
            # `:205-207`. No extremum in the whole interval, AND the empty carried the shape
            # that keeps it empty. Reached by 0 of the 1849 corpus lead-records; a dead lead
            # reaches it on every interval at once (`stage8/synth__flat_lead.npz`).
            all_wt_max = np.zeros((1, 6), dtype=np.float64)
            all_wt_max[0, 3] = on[i - 1]
            all_wt_max[0, 4] = off[i - 1]

        # `:214`. `~isempty(all_wt_max)` is tested AFTER `:192` grew it -- so a phantom row
        # (B48) makes this TRUE even though the search found nothing. Testing `n_all` here
        # instead of `n_rows` sends a degenerate interval to the `:246` midpoint fallback,
        # which is what MATLAB would do if `:192` did not resurrect the matrix. It does.
        if n_rows and all_wt_max[0, 0] != 0:  # `:214`
            # `:217`. NOTE: `replaced`, not the band-passed signal -- the subfunction's
            # parameter is *named* `filteredsignal` and both call sites pass `replaced_signal`.
            row = _search_p(replaced, all_wt_max[0, :], samplerate, take_wt_max)
            n = 1  # `:218`
            j = int(all_wt_max.shape[0])  # `:219`

            # ruff SIM102 wants these two `if`s fused with `and`. They are separate MATLAB
            # lines with separate jobs, and `:222` is the GUARD that keeps `:224`'s
            # bounds-unchecked `d_filteredsignal(p-1)` read from firing on a zero p. Fusing
            # them is behaviour-preserving today only because Python short-circuits `and`
            # exactly as MATLAB nests these -- which is a fact about Python, not about the
            # source. Keep the shape of the source; the diff against `:222-241` is the point.
            if row[0] != 0:  # noqa: SIM102  -- `:222`
                if _b17_entry(row, d_filteredsignal, on[i - 1]):  # `:224`
                    while _b17_continue(row, d_filteredsignal, on[i - 1]):  # `:227`
                        n += 1
                        if j < n:  # `:230-237` -- the anti-infinite-loop fallback
                            row = np.zeros(5, dtype=np.float64)
                            row[0] = mround((off[i - 1] - on[i - 1]) / 2) + on[i - 1]
                            row[3] = all_wt_max[0, 3]
                            row[4] = all_wt_max[0, 4]
                            break
                        row = _search_p(  # `:239`
                            replaced, all_wt_max[n - 1, :], samplerate, take_wt_max
                        )
        else:
            # `:246-252`. No wavelet maximum => no P wave: take the middle of the window.
            row = np.zeros(5, dtype=np.float64)
            row[0] = mround((off[i - 1] - on[i - 1]) / 2) + on[i - 1]
            row[3] = all_wt_max[0, 3]
            row[4] = all_wt_max[0, 4]

        rows.append(row)

    # `:256`. cell2mat over p(:,1). The (N-1)-th cell was never assigned and MATLAB drops it;
    # here it was simply never appended. Same result, and the row count is asserted by the gate.
    if not rows:
        return np.zeros((0, 5), dtype=np.float64)
    p: F64 = np.vstack(rows)
    return p


def _b17_predicates(row: F64, d_filteredsignal: F64) -> tuple[bool, bool]:
    """The two negations `:224` and `:227` are both built from. See B17.

    ``a = not(p is a valid local minimum of the filtered signal)``,
    ``b = not(p is a valid local maximum)``. At most one of the two underlying tests can hold,
    so ``a`` and ``b`` are never both false -- which is what makes ``and`` and ``xor``
    complementary rather than merely different.

    ``d_filteredsignal(p-1)`` and ``(p+1)`` are **not bounds-checked** in MATLAB: a P peak at
    sample 1, or within one sample of the end, indexes off either edge. Transcribed through
    :func:`_at`, so the port throws where MATLAB throws.
    """
    p = int(row[0])
    before = _at(d_filteredsignal, p - 1)
    after = _at(d_filteredsignal, p + 1)
    a = not (before < 0 and after >= 0)
    b = not (before > 0 and after <= 0)
    return a, b


def _b17_entry(row: F64, d_filteredsignal: F64, on_i: float) -> bool:
    """`:224`: ``and(A, B) || p <= on(i)`` -- true when the candidate is **not** an extremum."""
    a, b = _b17_predicates(row, d_filteredsignal)
    return (a and b) or bool(row[0] <= on_i)


def _b17_continue(row: F64, d_filteredsignal: F64, on_i: float) -> bool:
    """`:227`: ``xor(A, B) && p >= on(i)`` -- true only while the candidate **is** an extremum.

    Which is the exact opposite of the entry test, and why the loop body runs on 0 of 3230
    corpus beats. The ``fixed`` arm that reused the entry predicate was **retracted in Stage
    10** (see :func:`_b17_continue_matches_entry`); the ``xor`` branch below is now the
    behaviour in *both* production modes, and the ``and`` branch is reachable only through
    Gate C's sabotage.
    """
    a, b = _b17_predicates(row, d_filteredsignal)
    if _b17_continue_matches_entry():
        return (a and b) or bool(row[0] <= on_i)
    return (a != b) and bool(row[0] >= on_i)  # `xor(a, b) && p >= on`


# --------------------------------------------------------------------------------------
# `:424-476` -- search_p.  ->  search_p@exit
# --------------------------------------------------------------------------------------


def _search_p(filteredsignal: F64, wt_max: F64, samplerate: float, take_wt_max: float) -> F64:
    """``P_Detection.m:424``: place the P peak, given the winning wavelet extremum.

    The parameter keeps its MATLAB name, and the name is a **lie**: both call sites pass
    ``replaced_signal``. Renaming it here would be kinder to the reader and would break the
    1:1 diff against the source, so it stays -- and the module docstring says so out loud.

    ``take_wt_max = 1`` (the default) returns the wavelet maximum verbatim. ``0`` refines it
    to the extremum of the blanked signal within +-``p_width``, and that entire ``else`` half
    -- 35 lines, six sub-branches -- had **no ground truth at all** before Stage 8.

    Returns a 5-vector: 1 = P-peak sample, 2 = signal value, 3 = +-1 identifier, 4 = on, 5 = off.
    """
    p_width = int(mround(0.1 * samplerate / 4))  # `:429`
    p: F64 = np.zeros(5, dtype=np.float64)  # `:430`
    p[2] = wt_max[2]  # `:431`
    p[3] = wt_max[3]  # `:432`
    p[4] = wt_max[4]  # `:433`

    if take_wt_max == 1:  # `:436-438`
        p[0] = wt_max[0]
        p[1] = _at(filteredsignal, int(p[0]))
        return p

    w = int(wt_max[0])
    n = int(filteredsignal.size)
    sgn = np.sign(wt_max[2])

    if w != 0 and sgn == 1:  # `:441` -- maximum
        p[0] = _clip_extremum(filteredsignal, w, p_width, n, take_max=True)
        p[1] = _at(filteredsignal, int(p[0]))  # `:454` -- throws when B46 went non-positive
    elif w != 0 and sgn == -1:  # `:457` -- minimum
        p[0] = _clip_extremum(filteredsignal, w, p_width, n, take_max=False)
        p[1] = _at(filteredsignal, int(p[0]))  # `:470`
    elif w == 0:  # `:472-473`
        # Provably dead: `:214` guards `all_wt_max(1,1) ~= 0` before the only reachable call
        # site, and `:239`'s site sits inside B17's dead retry loop. Two independent reasons.
        p[0] = mround((p[4] - p[3]) / 2) + p[3]

    return p


def _clip_extremum(filteredsignal: F64, w: int, p_width: int, n: int, *, take_max: bool) -> float:
    """`:443-452` / `:459-468`: the +-``p_width`` search, and its three-way clip.

    The two arms are mirror images (``max`` vs ``min``) and are deliberately **not** fused --
    B46 and B47 must be re-introduced in both, and the ``min`` crash door turns out to be
    unreachable (225,090 configurations tried), so only the ``max`` one is ever proved. A
    fused implementation would hide that asymmetry behind a parameter.
    """
    pick = np.argmax if take_max else np.argmin

    left_clips = (w - p_width < 1) if _b47_clip_guard_inclusive() else (w - p_width < 0)

    if left_clips:  # `:443` / `:459`
        # The window starts at sample 1, so the extremum's absolute position IS `idx`.
        seg = _window(filteredsignal, 1, w + p_width)  # `:444` / `:460`
        idx = int(pick(seg)) + 1
        if _b46_search_p_clip():
            return float(idx)  # `fixed`: the window began at 1
        # `:445` / `:461`, verbatim: 2*w - p_width + idx - 1. Wrong, and for a small enough
        # `w` it is non-positive, which makes `:454`'s read throw.
        return float(w - abs(w - p_width) + idx - 1)

    if w + p_width > n:  # `:446` / `:462` -- the RIGHT clip. Reconstruction is CORRECT here.
        seg = _window(filteredsignal, w - p_width, n)
        idx = int(pick(seg)) + 1
        return float(w - p_width + idx - 1)

    # `:450` / `:466`. The interior case -- and the door B47 opens: when `w - p_width == 0`
    # the strict `< 0` above is FALSE, so control lands HERE and `_window(.., 0, ..)` throws,
    # exactly as MATLAB's `filteredsignal(0 : 2*p_width)` does.
    seg = _window(filteredsignal, w - p_width, w + p_width)
    idx = int(pick(seg)) + 1
    return float(w - p_width + idx - 1)


# --------------------------------------------------------------------------------------
# `:263-400` -- the rolling 50-beat template.  ->  @p_peaks / @template / @ppos
# --------------------------------------------------------------------------------------


def _templates(p: F64, fptp: F64, fpt: F64, sum_sig: F64, samplerate: float, n_signal: int) -> F64:
    """`:263-400`: delineate P onset/offset against a rolling 50-beat template.

    ``numberit = ceil(length(p)/50)``, and ``length`` on a **matrix** is ``max(size)``, not the
    row count -- so for fewer than 7 beats it is 5, not the number of rows. Benign
    (``ceil(5/50) == ceil(k/50) == 1`` for every ``k <= 50``) but not a 1:1 transliteration,
    and a port writing ``p.shape[0]`` is right for the wrong reason. Transcribed literally.
    """
    segmint = int(mround(0.1 * samplerate / 2 * 3))  # `:270` -- 150 ms
    length_p = max(p.shape) if p.size else 0  # `:267` -- MATLAB `length`, i.e. max(size)
    numberit = int(np.ceil(length_p / _NUMBEROFWAVES)) if length_p else 0

    for a in range(1, numberit + 1):
        local_fpt = fpt[1:-1, :]  # `:275`
        lo = (numberit - 1) * _NUMBEROFWAVES if a == numberit else (a - 1) * _NUMBEROFWAVES
        hi = p.shape[0] if a == numberit else a * _NUMBEROFWAVES  # `:277-282`
        p_pos: F64 = p[lo:hi, :].copy()
        local_fpt = local_fpt[lo:hi, :]

        sp = int(p_pos.shape[0])  # `:284`
        if sp <= 1:
            # `:285`. A block holding exactly ONE beat is SILENTLY SKIPPED -- no template, no
            # delineation, and that beat keeps Pon = Poff = 0. Those zeros then poison
            # `:404-406`'s medians (S - 0 is an enormous outlier), which set the FIRST and LAST
            # beats' P waves for the whole record: one skipped block corrupts two beats at the
            # other end of the recording.
            #
            # NO `fixed` ARM. The block body *needs* sp > 1 -- `mahal` on a one-row score has
            # no covariance -- so "correcting" the guard would invent an algorithm rather than
            # repair one. Same call as B12/B32/B41: replicate, document, do not guess.
            # Reached by 0 of 1849 corpus leads (min sp observed: 4); banked at nbeats = 3 and
            # 53 (`stage8/synth__nbeats3.npz`, `synth__nbeats53.npz`).
            continue

        segments_pos = _segment_block(p, p_pos, sum_sig, sp, segmint)  # `:286-301`
        thresh_minus, thresh_plus, _ = _template_block(segments_pos, segmint, samplerate)
        p_pos = _delineate_block(  # `:332-389`
            p_pos,
            local_fpt,
            segments_pos,
            segmint,
            thresh_minus,
            thresh_plus,
            samplerate,
            n_signal,
        )
        fptp = _fill_fptp(fptp, p_pos)  # `:392-398`

    return fptp


def _segment_block(p: F64, p_pos: F64, sum_sig: F64, sp: int, segmint: int) -> F64:
    """`:286-301`: cut a +-``segmint`` window of ``sum_sig`` around each P peak."""
    n = int(sum_sig.size)
    segments_pos: F64 = np.zeros((sp, 2 * segmint + 1), dtype=np.float64)  # `:286`

    for i in range(1, sp + 1):
        centre = int(p_pos[i - 1, 0])
        if centre - segmint <= 0:  # `:290` -- the LEFT pad. Live; 0 of 1849 leads reach it.
            d = int(abs(centre - segmint))  # `:291`
            segments_pos[i - 1, : d + 1] = _at(sum_sig, d + 1)  # `:292`
            segments_pos[i - 1, d + 1 :] = _window(sum_sig, 1, centre + segmint)  # `:293`
            continue

        # `:294`. B18: the CONDITION reads the global `p`, the BODY reads the block-local
        # `p_pos`. In block a>1 the global p(i,1) is an EARLY beat, so this is false where it
        # should be true -- and control falls to `:299`, which throws badsubscript instead of
        # `:296`'s subsassigndimmismatch. It cannot change a number; see _b18_block_local.
        probe = p_pos if _b18_block_local() else p
        if int(probe[i - 1, 0]) + segmint > n:  # `:294`
            d = int(probe[i - 1, 0]) + segmint - n  # `:295`
            # `:296`. The RHS is `sum_sig(centre-segmint : end)`, which is STRICTLY SHORTER
            # than the 2*segmint+1 LHS whenever this branch is genuinely taken -- so it
            # ALWAYS throws MATLAB:subsassigndimmismatch, and `:297` is dead code behind it.
            #
            # NO `fixed` ARM. `:297`'s `segments_pos(i, d+1:end) = sum_sig(d)` is not a
            # near-miss to be nudged; it is incoherent on both sides (it should be sum_sig's
            # LAST value, and the ranges are wrong either way). Replicate the throw.
            rhs = _window(sum_sig, centre - segmint, n)
            width = segments_pos.shape[1]
            if rhs.size != width:
                raise MatlabValueError(
                    "MATLAB:subsassigndimmismatch",
                    f"Unable to perform assignment because the size of the left side is "
                    f"1-by-{width} and the size of the right side is 1-by-{rhs.size}.",
                )
            segments_pos[i - 1, :] = rhs
            segments_pos[i - 1, d:] = _at(sum_sig, d)  # `:297` -- unreachable; d==0 also throws
            continue

        # `:299`. The interior case -- and where B18 sends the beat that should have gone to
        # `:294`. `_window` throws MATLAB:badsubscript, which is the whole of B18's effect.
        segments_pos[i - 1, :] = _window(sum_sig, centre - segmint, centre + segmint)

    return segments_pos


def _template_block(segments_pos: F64, segmint: int, samplerate: float) -> tuple[float, float, F64]:
    """`:303-330`: build the template, drop outliers by PCA + Mahalanobis, set the thresholds.

    ``mahal`` on a **zero-variance** score does not throw -- it returns all-NaN, and
    :func:`~ecgdeli.compat.mpca_mahal`'s ``0/0`` already reproduces that (measured;
    ``matlab_semantics.npz::mahal_zero_var``). The plan expected a crash here and there is
    none. The dead lead dies four lines later, at `:329`, on an empty ``cumsum`` -- see B47.
    """
    tsqreduced = mpca_mahal(np.abs(segments_pos))  # `:304-305`
    with np.errstate(invalid="ignore"):
        acc = tsqreduced <= (np.mean(tsqreduced) + mstd(tsqreduced))  # `:306`
    segments_fil: F64 = np.abs(segments_pos[acc, :])  # `:307`
    # `:308`. MATLAB's `mean` reduces along the first NON-SINGLETON dimension, so a one-row
    # `segments_fil` collapses to a SCALAR -- and `:328` then throws. `axis=0` is immune to
    # that crash and would silently return an FPT where MATLAB dies. See compat.mmean_rows.
    mean_seg: F64 = mmean_rows(segments_fil)

    with np.errstate(invalid="ignore", divide="ignore"):
        total = np.sum(np.abs(mean_seg))
        template_distribution: F64 = np.cumsum(np.abs(mean_seg).ravel()) / total  # `:310`

    pon_template = _find_first(template_distribution >= _PON_FRACTION)  # `:311`
    poff_template = _find_first(template_distribution >= _POFF_FRACTION)  # `:312`

    # `:316-321`. THE GUARDS THAT CANNOT FIRE (B47). When the template is degenerate the two
    # finds above return EMPTY, and `if [] >= segmint-1` is `if []`, which MATLAB evaluates as
    # FALSE. So the guards written to catch a degenerate template are unreachable on precisely
    # a degenerate template, and the 50 ms fallbacks below them are dead code.
    fifty = int(mround(50e-3 * samplerate))
    if _b47_clip_guard_inclusive():
        if pon_template is None or pon_template >= segmint - 1:
            pon_template = segmint - fifty  # `:317`
        if poff_template is None or poff_template <= segmint + 1:
            poff_template = segmint + fifty  # `:320`
    else:
        if pon_template is not None and pon_template >= segmint - 1:  # `:316`
            pon_template = segmint - fifty
        if poff_template is not None and poff_template <= segmint + 1:  # `:319`
            poff_template = segmint + fifty

    flat: F64 = np.abs(mean_seg).ravel()
    # `:325-328`. When pon/poff are still empty these are 1x0, and `:329`'s `(end)` throws --
    # which is what actually kills a dead lead. `_mrange` models MATLAB's `a:[]` -> `1x0`.
    area_pwavetemp_plus = np.cumsum(flat[_mrange(segmint + 2, poff_template)])  # `:325`
    area_plus = np.cumsum(flat[segmint + 1 :])  # `:326`
    area_pwavetemp_minus = np.cumsum(flat[_mrange(pon_template or 1, segmint - 1)])  # `:327`
    if pon_template is None:
        area_pwavetemp_minus = np.zeros(0, dtype=np.float64)  # MATLAB's `[]:segmint-1` is 1x0
    area_minus = np.cumsum(flat[: segmint - 1])  # `:328`

    thresh_minus = _at(area_pwavetemp_minus, area_pwavetemp_minus.size) / _at(
        area_minus, area_minus.size
    )  # `:329` -- `(end)` on an empty cumsum throws MATLAB:badsubscript
    thresh_plus = _at(area_pwavetemp_plus, area_pwavetemp_plus.size) / _at(
        area_plus, area_plus.size
    )  # `:330`
    return thresh_minus, thresh_plus, mean_seg


def _delineate_block(
    p_pos: F64,
    local_fpt: F64,
    segments_pos: F64,
    segmint: int,
    thresh_minus: float,
    thresh_plus: float,
    samplerate: float,
    n_signal: int,
) -> F64:
    """`:332-389`: place P onset and offset for every beat in the block.

    Onset comes from the "minus" half of the window (before the peak), offset from the "plus"
    half. Each is estimated by a cumulative-energy fraction and then snapped to the nearest
    inflection point -- and the snapping is where **B45** lives: the energy index and the
    inflection index are in **different coordinate systems**, and one formula is applied to
    both. See :func:`_b45_align_index_spaces`.
    """
    out: F64 = np.zeros((p_pos.shape[0], 7), dtype=np.float64)
    out[:, :5] = p_pos
    fix45 = _b45_align_index_spaces()

    for i in range(1, out.shape[0] + 1):
        seg = segments_pos[i - 1, :]
        centre = int(out[i - 1, 0])

        minus = np.abs(seg[:segmint])  # columns 1 .. segmint
        plus = np.abs(seg[segmint + 1 :])  # columns segmint+2 .. end
        area_wave_minus = np.cumsum(minus)  # `:335`
        area_wave_plus = np.cumsum(plus)  # `:336`
        d_minus = np.diff(minus)  # `:339`
        d_plus = np.diff(plus)  # `:340`

        # ---- P onset. `:344-357`.
        target = area_wave_minus[-1] - thresh_minus * area_wave_minus[-1]  # `:344`
        area_pon = _find_first(area_wave_minus >= target)
        infl_minus: Idx = np.flatnonzero((d_minus[:-1] >= 0) & (d_minus[1:] < 0)) + 1  # `:346`

        base = centre - segmint
        if infl_minus.size:  # `:349`
            if fix45:
                # `fixed`: compare like with like. An inflection index k is the absolute
                # sample base + k; an area index m is base + m - 1.
                k = int(dsearchn(infl_minus, np.array([float((area_pon or 1) - 1)]))[0])
                out[i - 1, 5] = base + infl_minus[k - 1]
            else:
                k = int(dsearchn(infl_minus, np.array([float(area_pon or 0)]))[0])  # `:351`
                out[i - 1, 5] = base + infl_minus[k - 1]  # `:353` -- CORRECT, by accident
        else:
            m = area_pon or 0
            out[i - 1, 5] = base + m - 1 if fix45 else base + m  # `:356` -- ONE LATE

        # ---- P offset. `:361-374`.
        area_poff = _find_first(area_wave_plus >= thresh_plus * area_wave_plus[-1])  # `:361`
        infl_plus: Idx = np.flatnonzero((d_plus[:-1] >= 0) & (d_plus[1:] < 0)) + 1  # `:363`

        if infl_plus.size:  # `:366`
            if fix45:
                # An inflection index k is the absolute sample centre + k + 1; an area index m
                # is centre + m. Compare in the shared space, then convert back.
                k = int(dsearchn(infl_plus + 1, np.array([float(area_poff or 1)]))[0])
                out[i - 1, 6] = centre + infl_plus[k - 1] + 1
            else:
                k = int(dsearchn(infl_plus, np.array([float(area_poff or 0)]))[0])  # `:368`
                out[i - 1, 6] = centre + infl_plus[k - 1]  # `:370` -- ONE EARLY (696/708 beats)
        else:
            out[i - 1, 6] = centre + (area_poff or 0)  # `:373` -- CORRECT

        # ---- clamps. `:378-388`.
        if out[i - 1, 5] < 1:  # `:378`
            out[i - 1, 5] = 1
        if out[i - 1, 6] > n_signal:  # `:382`
            # B16: `:383` writes column 6 (P ONSET) where column 7 (P offset) was meant.
            out[i - 1, _b16_clamp_column() - 1] = n_signal
        if out[i - 1, 6] > local_fpt[i - 1, 4]:  # `:386` -- P offset must precede Q
            out[i - 1, 6] = local_fpt[i - 1, 4] - mround(30e-3 * samplerate)  # `:387`

    return out


def _fill_fptp(fptp: F64, p_pos: F64) -> F64:
    """`:392-398`: write this block's onsets and offsets back into ``FPTp``.

    `:394` matches by **P-peak VALUE** -- ``find(FPTp(:,2) == p_pos(i,1))`` -- against the
    *global* ``FPTp`` column, not by row index. Two beats anywhere in the record that share a
    P-peak sample therefore cross-clobber each other's onset and offset, across template
    blocks. Same class as B31 (``Check_Small_RR`` computes ``removed_index`` by value too).
    Transcribed literally; on real data the peaks are distinct, so the corpus cannot see it.

    ``FPTp`` grows a **4th** column here (`:397`, ``chkvar = 3``) which `:403` then slices
    away. Dead -- but ``@exit`` banks the 4-column array while ``@ppos`` banks the 3-column
    one, so reproducing the growth is what makes both checkpoints comparable (E28).
    """
    if fptp.shape[1] == 3:  # `:397` grows it on first assignment
        fptp = np.hstack([fptp, np.zeros((fptp.shape[0], 1), dtype=np.float64)])
    for i in range(1, p_pos.shape[0] + 1):
        indpos: Idx = np.flatnonzero(fptp[:, 1] == p_pos[i - 1, 0])  # `:394` -- BY VALUE
        fptp[indpos, 0] = p_pos[i - 1, 5]  # `:395`
        fptp[indpos, 2] = p_pos[i - 1, 6]  # `:396`
        fptp[indpos, 3] = 3.0  # `:397` -- chkvar, written and never read
    return fptp


# --------------------------------------------------------------------------------------
# `:402-419` -- the first and last beats.  ->  @exit
# --------------------------------------------------------------------------------------


def _extrapolate_ends(fpt: F64, fptp: F64) -> F64:
    """`:402-419`: the first and last beats' P waves, from the median of all the others.

    The search loop never touches the first or last beat (`:182` runs over ``N-2`` of the
    ``N-1`` intervals), so both are *inferred* from the median P-to-S offsets of the middle
    beats. The anchor is column **7** (S), not the R peak.

    When a template block was skipped (`:285`, ``sp <= 1``) its beats keep ``Pon = Poff = 0``,
    and those zeros enter these medians as enormous outliers -- so one skipped block in the
    middle of a record corrupts the P waves at both **ends** of it. And when *every* block is
    skipped, the medians are NaN, ``round(NaN)`` is NaN, and `:407`'s ``NaN < 0`` is **false**
    -- so the ``else`` arm runs and writes NaN into ``FPT(1, 1:3)``. Not a throw. Measured:
    ``matlab_semantics.npz::nan_lt_zero``.
    """
    fpt[1:-1, 0:3] = fptp[:, 0:3]  # `:403`

    s_mid = fpt[1:-1, 6]
    medpr = mround(mmedian(s_mid - fpt[1:-1, 1]))  # `:404` -- S - Ppeak
    medpron = mround(mmedian(s_mid - fpt[1:-1, 0]))  # `:405` -- S - Pon
    medproff = mround(mmedian(s_mid - fpt[1:-1, 2]))  # `:406` -- S - Poff

    if fpt[0, 6] - medpron < 0:  # `:407`. NaN < 0 is FALSE -> the else arm.
        fpt[0, 0] = 1  # `:408-410`
        fpt[0, 1] = 2
        fpt[0, 2] = 3
    else:
        fpt[0, 0] = fpt[0, 6] - medpron  # `:412-414`
        fpt[0, 1] = fpt[0, 6] - medpr
        fpt[0, 2] = fpt[0, 6] - medproff

    # `:417-419`. The last beat gets NO `< 0` guard -- the asymmetry is in the source.
    fpt[-1, 0] = fpt[-1, 6] - medpron
    fpt[-1, 1] = fpt[-1, 6] - medpr
    fpt[-1, 2] = fpt[-1, 6] - medproff

    print("Done")
    return fpt
