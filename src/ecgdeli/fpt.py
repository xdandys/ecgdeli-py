"""The FPT model and the single 1-based <-> 0-based adapter (PORTING-PLAN.md D4, §4.1).

MATLAB's fiducial point table is an N x 13 ``float64`` matrix, **1-based**, whose columns
are P on/peak/off, QRS on, Q, R, S, QRS off, J, T on/peak/off, class. Every cell carries
one of *three* states, not one:

======================  ======================================================
positive number         a valid 1-based sample index
``0``                   not detected / stage not run
                        (``Check_Position_ECG_Waves.m:51`` tests ``sum(FPT,1)>0``;
                        ``ExtractAmplitudeFeaturesFromFPT.m:50`` clamps ``<=0 -> 1``)
``NaN``                 detection failed for this beat
                        (``T_Detection.m:393-394`` initialises TON/TOFF to ``nan(...)``)
======================  ======================================================

**``0`` works as a sentinel only because 1-based indexing makes 0 an impossible index.**
Subtract one to reach Python and it becomes ``-1`` -- which NumPy reads as *the last
sample of the recording*. ``signal[fpt.p_peak]`` on an undetected P wave would then return
a plausible voltage instead of raising. That is the failure this module exists to prevent,
and it is not an edge case: run ``annotate(..., "QRS")`` and columns 1-3 and 9-12 are *all*
zero.

So the conversion is **not a shift**. It is a decode into three explicit states, and the
encode back. Both directions live here and nowhere else. ``_matlab/`` stays 1-based with
the sentinels intact -- that is what every golden compares against -- and is forbidden by
``tests/test_architecture.py`` from importing this module.

Two things worth knowing before you read the code:

* **The class column is not a sample index.** Column 13 is a beat *label*. It is kept in a
  separate field of a different shape, so there is no code path that could shift it -- the
  shift operates on a 12-wide array that does not contain it. An invariant maintained by a
  comment is how off-by-ones get in.
* **Out-of-range indices are routine, not corruption.** ``ExtractAmplitudeFeaturesFromFPT``
  ``.m:49`` clamps indices past the end of the signal, because the last beat's T wave
  regularly runs off the end of the record (measured: 4 of the 12 committed snippets; INCART
  beat 7 has T-off at 1304 against 1285 samples). So :meth:`FPT.amplitudes` cannot *raise*
  by default -- and must not *clamp* by default either, because clamping to the last sample
  is precisely the silent-plausible-number failure described above. It returns ``NaN``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from ecgdeli.compat import F64

__all__ = [
    "FPT",
    "FPT_COLUMNS",
    "MISSING",
    "N_COLUMNS",
    "N_WAVES",
    "CellState",
    "Intervals",
    "Wave",
]

I64 = npt.NDArray[np.int64]
I8 = npt.NDArray[np.int8]
Bool = npt.NDArray[np.bool_]

#: The raw MATLAB table width.
N_COLUMNS: Final[int] = 13

#: The number of *index* columns. Column 13 is a class label and is not one of them.
N_WAVES: Final[int] = 12

#: Column names, 1-based as MATLAB writes them. Thirteen: the twelve waves plus the class.
FPT_COLUMNS: Final[tuple[str, ...]] = (
    "P_on",
    "P_peak",
    "P_off",
    "QRS_on",
    "Q",
    "R",
    "S",
    "QRS_off",
    "J",
    "T_on",
    "T_peak",
    "T_off",
    "class",
)

#: The value stored in :attr:`FPT.positions` wherever there is no detection.
#:
#: It must be impossible to *use* as an index -- that is the entire requirement, and it
#: rules out the two obvious candidates immediately: ``-1`` is the bug (it silently reads
#: the last sample) and ``0`` is barely better (it silently reads the first). A masked
#: array is worse than both and looks safer: ``signal[np.ma.masked_array([3, -1],
#: mask=[False, True])]`` *ignores the mask* and gathers the underlying data.
#:
#: ``iinfo(int64).max`` raises ``IndexError`` for **every array that can exist**, not
#: merely for realistic ones: indexing it validly would need ``len(signal) >= 2**63``.
#: That is a proof, not a bet on typical sizes -- which is why it is this and not ``2**40``.
MISSING: Final[int] = int(np.iinfo(np.int64).max)


class Wave(IntEnum):
    """0-based column offsets into :attr:`FPT.positions`.

    Exactly twelve members. There is deliberately **no** ``CLASS`` member: column 13 is a
    label, not a position, so :meth:`FPT.column` cannot reach it and no accessor can shift
    it by accident.
    """

    P_ON = 0
    P_PEAK = 1
    P_OFF = 2
    QRS_ON = 3
    Q_PEAK = 4
    R_PEAK = 5
    S_PEAK = 6
    QRS_OFF = 7
    J_POINT = 8
    T_ON = 9
    T_PEAK = 10
    T_OFF = 11


class CellState(IntEnum):
    """What a single FPT cell means. Mutually exclusive and exhaustive.

    A lone boolean ``valid`` mask cannot tell ``0`` from ``NaN``, and two parallel boolean
    masks can encode the impossible state "both". One code cannot.
    """

    #: A real 0-based sample position.
    VALID = 0
    #: MATLAB ``0`` -- the stage did not run, or it found nothing.
    NOT_DETECTED = 1
    #: MATLAB ``NaN`` -- delineation was attempted for this beat and failed.
    #:
    #: PORTING-PLAN §4.1 says these are "beats whose refinement window overran". They are
    #: not: reading ``T_Detection.m:397-515``, the assignment is **total** -- the ``:419``
    #: guard (``L_width < 2 || R_width < 2 || overrun``) writes a 75 ms fallback into
    #: *both* vectors, and the TON (``:463-486``) and TOFF (``:495-513``) cascades each end
    #: in an unconditional ``else``. So the ``nan(...)`` initialisation never survives, and
    #: a corpus sweep of every record confirms it (PORTING-PLAN E18).
    #:
    #: The state is modelled anyway. It costs nothing, ECGdeli's own source clearly intends
    #: it, and an FPT can also arrive from a user or another toolbox. But be honest about
    #: what validates it: synthetic tables, not a golden -- because no golden can contain
    #: what the pipeline cannot produce.
    FAILED = 2


@dataclass(frozen=True, slots=True)
class Intervals:
    """Beat interval features in **milliseconds**, ``NaN`` wherever an endpoint is missing.

    Shift-invariant by construction: every field is a *difference*, so 0-based and 1-based
    coordinates give the same answer. That is why D4's blast radius is narrow -- only
    absolute positions move.

    This is the **facade**'s version and it is not ``ExtractIntervalFeaturesFromFPT.m``.
    That function hardcodes a ``2.*`` samples-to-ms factor -- i.e. it silently assumes
    fs = 500 Hz and is wrong by 2x on the bundled 1000 Hz example (B25). Its faithful port
    belongs in ``_matlab/processing/`` at Stage 10, golden-tested, bug intact. This one
    takes the real ``fs``. The two have the same job and different contracts; do not
    unify them.
    """

    p_duration: F64
    qrs_duration: F64
    t_duration: F64
    pq: F64
    pr: F64
    qt: F64
    rr: F64


@dataclass(frozen=True, slots=True, eq=False)
class FPT:
    """A fiducial point table, 0-based, with the missing states made unusable as indices.

    ``eq=False`` is not a style choice: a generated ``__eq__`` compares the array fields
    with ``==``, which returns an *array*, and the dataclass then calls ``bool()`` on it
    and raises "truth value of an array is ambiguous". :meth:`__eq__` below does it
    properly, sentinels and all.

    The 0-based encoding is the **source of truth**, not a view derived from a stored raw
    table. That is deliberate. If the raw 1-based table were kept and ``to_matlab()`` just
    returned it, the round-trip property test would be ``assert x == x`` -- a gate that
    cannot fail, which this project has already been bitten by twice (E11, and the reason
    ``test_the_guard_bites`` exists). Storing the decoded form forces :meth:`to_matlab` to
    genuinely *re-encode*, which is the only way the round-trip exercises anything.
    """

    #: (N, 12) 0-based sample positions. :data:`MISSING` wherever ``state != VALID``.
    #:
    #: **Indexing only.** Never do arithmetic on this array: ``MISSING - MISSING == 0``,
    #: a perfectly plausible-looking interval. Use :attr:`samples` for anything numeric.
    positions: I64
    #: (N, 12) :class:`CellState` per cell.
    state: I8
    #: (N,) column 13, verbatim. Not an index, never shifted, never sentinel-decoded.
    beat_class: F64

    def __post_init__(self) -> None:
        n = self.positions.shape[0]
        if self.positions.shape != (n, N_WAVES) or self.state.shape != (n, N_WAVES):
            raise ValueError(
                f"positions and state must both be (N, {N_WAVES}); got "
                f"{self.positions.shape} and {self.state.shape}"
            )
        if self.beat_class.shape != (n,):
            raise ValueError(f"beat_class must be (N,) = ({n},); got {self.beat_class.shape}")

        # The class invariant, in one line. If this ever fails, a caller has built an FPT
        # by hand and put a real position in a cell it also marked missing (or the reverse)
        # -- and every safe accessor below is built on the two agreeing.
        is_valid = self.state == CellState.VALID
        if not np.array_equal(is_valid, self.positions != MISSING):
            raise ValueError("state and positions disagree: every non-VALID cell must be MISSING")

        # Frozen protects the *bindings*, not the buffers. Without this, `fpt.positions[0,5]
        # = -1` is legal and silently reintroduces the bug the class exists to prevent.
        self.positions.flags.writeable = False
        self.state.flags.writeable = False
        self.beat_class.flags.writeable = False

    # ------------------------------------------------------------------ the adapter

    @classmethod
    def from_matlab(cls, table: npt.ArrayLike) -> FPT:
        """Decode MATLAB's raw 1-based N x 13 table.

        This and :meth:`to_matlab` are the *only* places the coordinate systems meet.

        Rejects, loudly, what MATLAB itself would never produce: a wrong width
        (``Annotate_ECG_Multi.m:80`` errors on the same condition), a negative value, a
        non-integral position (every FPT write in ECGdeli passes through ``round()``), or
        an infinity. A ``-1`` gets its own message, because a table full of ``-1`` is the
        signature of someone who already applied the naive shift -- and the cheapest place
        to catch that is the moment it arrives.

        Deliberately *accepts*: a ``0`` in the R column (a lead-wise table with an
        undetected R is legal, and ``Annotate_ECG_Multi.m:82`` rejects it only on its
        supplied-FPT path); indices past the end of the signal (this function does not know
        the signal -- see :meth:`amplitudes`); ``NaN`` in any of the twelve index columns;
        and an empty table (``Sync_Beats.m:160`` returns ``[]``).
        """
        raw = np.asarray(table, dtype=np.float64)
        if raw.size == 0:
            # MATLAB's empty FPT is `[]` -- 0x0, not 0x13.
            raw = raw.reshape(0, N_COLUMNS)
        _validate(raw)

        idx = raw[:, :N_WAVES]
        failed = np.isnan(idx)
        not_detected = ~failed & (idx == 0.0)

        state: I8 = np.where(
            failed,
            CellState.FAILED,
            np.where(not_detected, CellState.NOT_DETECTED, CellState.VALID),
        ).astype(np.int8)

        # Never cast a NaN to int64 -- it is undefined behaviour and yields INT64_MIN,
        # which is *negative*, which is a usable index. Zero the missing cells first.
        valid = state == CellState.VALID
        positions: I64 = np.where(valid, idx - 1.0, 0.0).astype(np.int64)
        positions[~valid] = MISSING

        return cls(positions, state, raw[:, N_WAVES].copy())

    def to_matlab(self) -> F64:
        """Re-encode the raw 1-based N x 13 ``float64`` table, sentinels restored.

        The escape hatch (D4): anyone cross-checking against the original toolbox or a
        published FPT needs the table in the coordinates those speak.
        """
        out: F64 = np.zeros((len(self), N_COLUMNS), dtype=np.float64)
        valid = self.state == CellState.VALID
        # Mask before the +1 so the poison never enters the arithmetic.
        pos = np.where(valid, self.positions, 0).astype(np.float64)
        out[:, :N_WAVES] = np.where(
            valid,
            pos + 1.0,
            np.where(self.state == CellState.FAILED, np.nan, 0.0),
        )
        out[:, N_WAVES] = self.beat_class
        return out

    # ------------------------------------------------------------------ shape

    @property
    def n_beats(self) -> int:
        """The number of beats (rows)."""
        return int(self.positions.shape[0])

    def __len__(self) -> int:
        return self.n_beats

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FPT):
            return NotImplemented
        return (
            np.array_equal(self.positions, other.positions)
            and np.array_equal(self.state, other.state)
            and np.array_equal(self.beat_class, other.beat_class, equal_nan=True)
        )

    def __repr__(self) -> str:
        return (
            f"FPT({self.n_beats} beats, {int(self.not_detected.sum())} not detected, "
            f"{int(self.failed.sum())} failed)"
        )

    # ------------------------------------------------------------------ masks

    @property
    def valid(self) -> Bool:
        """(N, 12) -- True where the cell holds a real position."""
        return np.asarray(self.state == CellState.VALID)

    @property
    def missing(self) -> Bool:
        """(N, 12) -- True where the cell holds no position, for either reason."""
        return np.asarray(self.state != CellState.VALID)

    @property
    def not_detected(self) -> Bool:
        """(N, 12) -- True where MATLAB wrote its ``0`` sentinel."""
        return np.asarray(self.state == CellState.NOT_DETECTED)

    @property
    def failed(self) -> Bool:
        """(N, 12) -- True where MATLAB wrote its ``NaN`` sentinel."""
        return np.asarray(self.state == CellState.FAILED)

    # ------------------------------------------------------------------ views

    @property
    def samples(self) -> F64:
        """(N, 12) 0-based positions as ``float64``, ``NaN`` at every missing cell.

        **The arithmetic view.** :attr:`positions` is for indexing and nothing else, because
        ``MISSING`` is a real integer and arithmetic on it silently produces real-looking
        integers. Everything numeric in this module starts here.
        """
        return np.where(self.valid, self.positions.astype(np.float64), np.nan)

    def column(self, wave: Wave) -> I64:
        """The 0-based positions of one wave, ``MISSING`` where absent."""
        return np.asarray(self.positions[:, wave])

    @property
    def p_on(self) -> I64:
        """P onset positions."""
        return self.column(Wave.P_ON)

    @property
    def p_peak(self) -> I64:
        """P peak positions."""
        return self.column(Wave.P_PEAK)

    @property
    def p_off(self) -> I64:
        """P offset positions."""
        return self.column(Wave.P_OFF)

    @property
    def qrs_on(self) -> I64:
        """QRS onset positions."""
        return self.column(Wave.QRS_ON)

    @property
    def q_peak(self) -> I64:
        """Q peak positions."""
        return self.column(Wave.Q_PEAK)

    @property
    def r_peak(self) -> I64:
        """R peak positions -- the anchor every other stage is measured from."""
        return self.column(Wave.R_PEAK)

    @property
    def s_peak(self) -> I64:
        """S peak positions."""
        return self.column(Wave.S_PEAK)

    @property
    def qrs_off(self) -> I64:
        """QRS offset positions."""
        return self.column(Wave.QRS_OFF)

    @property
    def j_point(self) -> I64:
        """J (a.k.a. L) point positions."""
        return self.column(Wave.J_POINT)

    @property
    def t_on(self) -> I64:
        """T onset positions."""
        return self.column(Wave.T_ON)

    @property
    def t_peak(self) -> I64:
        """T peak positions."""
        return self.column(Wave.T_PEAK)

    @property
    def t_off(self) -> I64:
        """T offset positions."""
        return self.column(Wave.T_OFF)

    # ------------------------------------------------------------------ accessors

    def amplitudes(
        self,
        signal: npt.ArrayLike,
        *,
        out_of_range: Literal["nan", "clamp", "raise"] = "nan",
    ) -> F64:
        """(N, 12) signal values at each fiducial point; ``NaN`` where there is none.

        Args:
            signal: one lead, 1-D. An FPT is per-lead; pass ``signal[:, lead]``.
            out_of_range: what to do about positions past the end of the signal, which are
                **routine** -- the last beat's T wave regularly runs off the end of the
                record. ``"nan"`` (default) reports them as missing. ``"clamp"`` reproduces
                ``ExtractAmplitudeFeaturesFromFPT.m:49``, for anyone recomputing MATLAB's
                features by hand. ``"raise"`` is for callers who would rather know.

        ``"clamp"`` is not the default *because* MATLAB clamps. Clamping an out-of-range
        index to the last sample is exactly the "silently returns a plausible number"
        failure this module exists to prevent; that behaviour is faithful and it belongs in
        the golden-tested ``_matlab/`` core, not in the facade people reach for.
        """
        sig = np.asarray(signal, dtype=np.float64)
        if sig.ndim != 1:
            raise ValueError(
                f"an FPT is per-lead: pass a 1-D signal (e.g. signal[:, lead]), got {sig.shape}"
            )
        n = sig.size
        if n == 0:
            return np.full((len(self), N_WAVES), np.nan)

        # MISSING fails `< n` too, so it can never reach the gather.
        in_range = self.valid & (self.positions < n)

        if out_of_range == "raise" and bool(np.any(self.valid & ~in_range)):
            bad = np.argwhere(self.valid & ~in_range)
            beat, col = int(bad[0][0]), int(bad[0][1])
            raise IndexError(
                f"FPT position {int(self.positions[beat, col])} at beat {beat}, column "
                f"{FPT_COLUMNS[col]} is past the end of a {n}-sample signal"
            )

        if out_of_range == "clamp":
            gather = np.where(self.valid, np.minimum(self.positions, n - 1), 0)
            usable = self.valid
        else:
            gather = np.where(in_range, self.positions, 0)
            usable = in_range

        return np.where(usable, sig[gather], np.nan)

    def intervals(self, fs: float) -> Intervals:
        """Interval features in milliseconds, ``NaN`` where an endpoint is missing.

        Args:
            fs: sampling rate in Hz. The real one -- see :class:`Intervals` on B25.
        """
        s = self.samples  # float, NaN at missing: the poison cannot enter the arithmetic
        ms = 1000.0 / float(fs)

        rr: F64 = np.full(len(self), np.nan)
        if len(self) > 1:
            # The last beat has no successor, so its RR is unknown. MATLAB's feature
            # extractor duplicates the previous value instead; that fiction belongs in the
            # parity port, not here.
            rr[:-1] = np.diff(s[:, Wave.R_PEAK]) * ms

        return Intervals(
            p_duration=(s[:, Wave.P_OFF] - s[:, Wave.P_ON]) * ms,
            qrs_duration=(s[:, Wave.QRS_OFF] - s[:, Wave.QRS_ON]) * ms,
            t_duration=(s[:, Wave.T_OFF] - s[:, Wave.T_ON]) * ms,
            pq=(s[:, Wave.QRS_ON] - s[:, Wave.P_ON]) * ms,
            pr=(s[:, Wave.R_PEAK] - s[:, Wave.P_ON]) * ms,
            qt=(s[:, Wave.T_OFF] - s[:, Wave.QRS_ON]) * ms,
            rr=rr,
        )


def _validate(raw: F64) -> None:
    """Reject anything the encoding cannot represent, or that MATLAB would never emit."""
    if raw.ndim != 2 or raw.shape[1] != N_COLUMNS:
        raise ValueError(
            f"an FPT is N x {N_COLUMNS} (twelve waves plus the class column); got "
            f"{raw.shape}. A {N_WAVES}-wide table has already had its class column dropped."
        )

    idx = raw[:, :N_WAVES]
    finite = np.isfinite(idx)

    negative = finite & (idx < 0)
    if bool(np.any(negative)):
        beat, col = (int(v) for v in np.argwhere(negative)[0])
        value = float(idx[beat, col])
        if value == -1.0:
            raise ValueError(
                f"beat {beat}, column {FPT_COLUMNS[col]} is -1. This table looks like it "
                "has already been shifted to 0-based: MATLAB's 'not detected' sentinel is "
                "0, and 0 - 1 is -1. from_matlab() takes the RAW 1-based table -- pass "
                "fpt.to_matlab() output, or the table straight from the .mat file."
            )
        raise ValueError(
            f"beat {beat}, column {FPT_COLUMNS[col]} is {value}: an FPT position cannot be "
            "negative (MATLAB's sentinels are 0 and NaN)"
        )

    nonintegral = finite & (idx != np.trunc(idx))
    if bool(np.any(nonintegral)):
        beat, col = (int(v) for v in np.argwhere(nonintegral)[0])
        raise ValueError(
            f"beat {beat}, column {FPT_COLUMNS[col]} is {float(idx[beat, col])}: FPT "
            "positions are whole samples. Every write in ECGdeli passes through round(), "
            "so a fractional index means the table was built wrong -- and truncating it "
            "here would be a silent one-sample error."
        )

    infinite = ~finite & ~np.isnan(idx)
    if bool(np.any(infinite)):
        beat, col = (int(v) for v in np.argwhere(infinite)[0])
        raise ValueError(f"beat {beat}, column {FPT_COLUMNS[col]} is infinite")
