"""Stage 5: ``Sync_Beats`` -- the cross-channel vote.

End-to-end parity (``Sync_Beats`` runs inside every ``Annotate_ECG_Multi`` call) is covered by
``test_regression.py`` -- eight oracle records, 2/12/15-lead, 250-1000 Hz, both fidelity modes.
What is left here is the branch behaviour those records do not isolate, each on a **hand-built
FPT** whose geometry triggers exactly the path under test.

The vote reads nothing but column 6 and the sample rate, so these need no signal at all: a
table of round-number R peaks is the whole input, and every expected value is derivable by
hand (``mround(median(1000, 1005)) == 1003``). The two claims that genuinely need real
morphology -- B35's fabrication count (E24) and the second pass's idempotence (D2) -- run on
``real_ecg`` oracle records instead.

Assertions are relational: a beat present or absent from a table, a row count, a delta between
the strict and repaired arms. No frozen consensus tables.
"""

from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import numpy.typing as npt
import pytest

import ecgdeli
from ecgdeli._matlab.processing import Annotate_ECG_Multi, QRS_Detection, Sync_Beats
from ecgdeli.compat import F64
from tests._synth import real_ecg

SB = "ecgdeli._matlab.processing.sync_beats"

# FPT columns are 1-based in MATLAB; 0-based here: P peak = 1, Q = 4, R peak = 5, S = 6,
# T peak = 10.
_R_PEAK = 5

#: Every oracle record, so the real-data claims below are measured on the whole net rather than
#: on whichever record happened to be convenient.
ORACLE_RECORDS = [
    "edb__e0103",
    "incartdb__I01",
    "ludb__data_1",
    "mitdb__106",
    "nstdb__118e06",
    "ptbdb__patient104_s0306lre",
    "ptbxl__records500_00000_00001_hr",
    "qtdb__sel100",
]


# --------------------------------------------------------------------------- helpers


def _fpt(**cols: list[float]) -> F64:
    """An FPT with the named 0-based columns set (e.g. ``_fpt(_5=[1000, 1800])`` for R peaks)."""
    n = len(next(iter(cols.values())))
    fpt: F64 = np.zeros((n, 13), dtype=np.float64)
    for key, vals in cols.items():
        fpt[:, int(key.lstrip("_"))] = vals
    return fpt


def _r(*peaks: float) -> F64:
    """One channel's QRS-only table: R peaks in column 6, everything else the 0 sentinel."""
    return _fpt(_5=list(peaks))


def _empty() -> F64:
    """MATLAB's ``[]`` for a channel -- what ``QRS_Detection`` returns on a flat lead."""
    return np.zeros((0, 13), dtype=np.float64)


def _per_lead_fpts(record: str) -> tuple[F64, float, list[F64]]:
    """A real record filtered, plus the per-lead FPTs ``Annotate_ECG_Multi`` would feed the vote.

    Mirrors ``annotate_ecg_multi.py:107`` exactly -- ``QRS_Detection`` on each column of the
    frequency-filtered, isoline-corrected signal, which is what the oracle pipeline does.
    """
    raw, fs = real_ecg(record)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore", UserWarning)
        x: F64 = ecgdeli.filter_ecg(raw, fs)
        cells = [QRS_Detection(x[:, k], fs) for k in range(x.shape[1])]
    return x, fs, cells


#: The hand-built cases, one per branch no real record reaches. Each replaces a
#: ``goldens/stage5/sync_beats__*.npz`` fixture whose input was already synthetic; only the
#: expected-output table came from MATLAB, and every branch claim below is asserted
#: relationally instead.
ALL_CASES: dict[str, tuple[list[F64], float]] = {
    "single_channel": (
        [
            _fpt(
                _1=[900, 1000, 1800, 2600, 3400],
                _5=[1000, 1100, 1900, 2700, 3500],
                _10=[1200, 1000, 2100, 2900, 3700],
            )
        ],
        1000.0,
    ),
    "two_channel_vacuous_vote": ([_r(1000, 1800, 2600, 5000), _r(1005, 1805, 2605)], 1000.0),
    "matched_but_rejected": (
        [
            _r(1000, 1800, 2600, 3400, 5000),
            _r(1005, 1805, 2605, 3405, 5005),
            _r(1010, 1810, 2610, 3410),
            _r(1015, 1815, 2615, 3415),
            _r(1020, 1820, 2620, 3420),
        ],
        1000.0,
    ),
    "b30_repair_visible": (
        [
            _r(1000, 1800, 2600, 3400, 5000),
            _r(1005, 1805, 2605, 3405, 5100),
            _r(1010, 1810, 2610, 3410, 5190),
            _r(1015, 1815, 2615, 3415),
            _r(1020, 1820, 2620, 3420),
        ],
        1000.0,
    ),
    "check_position_noop": ([_r(1000, 1800, 2600, 3400), _r(1005, 1805, 2605, 3405)], 1000.0),
    "check_position_removes": (
        [
            _fpt(
                _1=[800, 1600, 2400, 3200],
                _5=[1000, 1800, 2600, 3400],
                _10=[1250, 2050, 2550, 3650],
            ),
            _fpt(
                _1=[805, 1605, 2405, 3205],
                _5=[1005, 1805, 2605, 3405],
                _10=[1255, 2055, 2555, 3655],
            ),
        ],
        1000.0,
    ),
    "duplicate_consensus_r": (
        [
            _fpt(
                _4=[r - 10 for r in range(1000, 20001, 1000)],
                _5=list(range(1000, 20001, 1000)),
                _6=[r + 10 for r in range(1000, 20001, 1000)],
            ),
            _fpt(
                _4=[985, *[r - 15 for r in range(1000, 20001, 1000)]],
                _5=[1000, *range(1000, 20001, 1000)],
                _6=[1015, *[r + 15 for r in range(1000, 20001, 1000)]],
            ),
        ],
        1000.0,
    ),
    "empty_channel": ([_r(1000, 1800, 2600, 3400), _r(1005, 1805, 2605, 3405), _empty()], 1000.0),
    "fabricated_row": (
        [_r(1000, 1800, 2600, 3400), _r(1005, 1805, 2605, 3405), _r(1010, 1810, 2610)],
        1000.0,
    ),
    "no_beat_accepted": ([_r(1000), _empty(), _empty(), _empty(), _empty()], 1000.0),
    "posmat_first_row": ([_r(500, 5000, 5800, 6600, 7400), _r(4996, 5804, 6604, 7404)], 1000.0),
    "small_rr_propagation": (
        [
            _r(1000, 1150, 1800, 2600, 3400),
            _r(1005, 1155, 1805, 2605, 3405),
            _r(1010, 1160, 1810, 2610, 3410),
        ],
        1000.0,
    ),
    "time_limit_boundary": (
        [_r(1000, 1800, 2600, 3400), _r(1100, 1900, 2700, 3500), _r(1050, 1850, 2650, 3450)],
        1000.0,
    ),
    "too_few_beats": ([_r(1000, 1800), _r(1005, 1805)], 1000.0),
}


# ============================================================ the consensus arithmetic


def test_the_consensus_is_a_rounded_median_of_the_voting_channels() -> None:
    """``:121``'s ``mround(mmedian(...))``, from first principles -- and why it is not ``np.round``.

    Two channels at 1000 and 1005 make the median exactly 1002.5. MATLAB rounds half **away
    from zero** and gets 1003; NumPy's banker's rounding would give 1002. An even number of
    voting channels puts a ``.5`` on the median constantly, so this is the common case, not a
    corner -- which is why ``mround`` is load-bearing here rather than decorative.
    """
    got, _ = Sync_Beats([_r(1000, 1800, 2600, 3400), _r(1005, 1805, 2605, 3405)], 1000.0)
    np.testing.assert_array_equal(got[:, _R_PEAK], [1003, 1803, 2603, 3403])
    assert np.round(1002.5) == 1002.0, "np.round would have given 1002 -- mround is what earns 1003"


def test_the_time_limit_is_inclusive_at_100_ms() -> None:
    """``:93`` is ``dt <= 100``: exactly 100 ms matches, 101 ms does not -- one sample either side.

    At the boundary the two leads' beats are one beat, and the consensus is their rounded
    median: ``mround(median(1000, 1100)) == 1050``. One sample further apart they are two
    beats, each accepted separately by the vacuous 2-channel self-vote (D7) -- and the pairs of
    rows 101 ms apart that this creates are then pruned by ``Check_Small_RR`` at ``:182``,
    which is why the row count alone cannot tell the two cases apart. The averaged value can.
    """
    fused, _ = Sync_Beats([_r(1000, 1800, 2600, 3400), _r(1100, 1900, 2700, 3500)], 1000.0)
    np.testing.assert_array_equal(fused[:, _R_PEAK], [1050, 1850, 2650, 3450])

    apart, _ = Sync_Beats([_r(1000, 1800, 2600, 3400), _r(1101, 1901, 2701, 3501)], 1000.0)
    assert 1050.0 not in set(apart[:, _R_PEAK]), (
        "101 ms apart still fused into a consensus median -- the Time_Limit test is no longer "
        "exclusive above 100 ms"
    )


# ================================================================== the vote's shape


def test_the_single_channel_return_skips_every_check() -> None:
    """D10. ``:69-70`` returns ``FPT_Cell{1}`` verbatim -- and skips *all three* cleanings.

    Not just the vote: no ``Check_Small_RR``, no ``Check_Position_ECG_Waves``, no ``< 3``
    check. The input carries a **100 ms RR interval** (which every other path prunes) *and* a
    beat whose T peak precedes its own R (which ``Check_Position`` removes). Both survive. A
    one-lead signal is therefore systematically *less* cleaned than a two-lead one, which is
    almost certainly not what anyone intended -- and is exactly what MATLAB does.
    """
    from ecgdeli._matlab.processing import Check_Position_ECG_Waves, Check_Small_RR

    cells, fs = ALL_CASES["single_channel"]
    got, got_cells = Sync_Beats(cells, fs)

    np.testing.assert_array_equal(got, cells[0])  # verbatim
    np.testing.assert_array_equal(got_cells[0], cells[0])

    # ...and the teeth: every other path would have pruned this table twice over.
    rr = np.diff(cells[0][:, _R_PEAK]) / fs * 1000.0
    assert rr.min() <= 250.0, "the input no longer carries a sub-250 ms RR"
    assert Check_Small_RR(cells[0].copy(), fs)[1].size >= 1, "Check_Small_RR would have pruned"
    assert Check_Position_ECG_Waves(cells[0].copy())[1].size >= 1, "Check_Position would have"


def test_the_two_channel_vote_is_vacuous() -> None:
    """D7. With two channels a beat **only one lead ever saw** is still accepted.

    ``comp_mat[i, n]`` is always 1 -- a beat always matches itself -- so with
    ``N_Channels == 2`` the self-vote alone gives ``V = 0.5``, and ``:108``'s ``>=`` lets it
    through. The vote does no work at all. Most of the corpus is 2-lead, so this is the common
    case, not a corner.
    """
    cells, fs = ALL_CASES["two_channel_vacuous_vote"]
    got, _ = Sync_Beats(cells, fs)

    assert 5000.0 in set(cells[0][:, _R_PEAK]) and 5000.0 not in set(cells[1][:, _R_PEAK])
    assert 5000.0 in set(got[:, _R_PEAK]), (
        "the beat only lead 1 saw was rejected -- then the 2-channel vote is not vacuous "
        "and D7 is wrong"
    )


def test_b30_destroys_the_beats_the_vote_rejected() -> None:
    """B30. A beat that *matched* but was *rejected* is deleted anyway, from every channel.

    ``:140``'s comment says "Remove beats that were accepted". But ``pos_mat`` is written at
    ``:99`` for every beat that **matched** within ``Time_Limit``, whether or not it went on to
    clear the vote at ``:108``. So a rejected beat is not merely left out of the consensus --
    it is **destroyed**, surviving in neither output.

    Five channels, a beat at 5000 present in only two of them, ``V = 0.4``.
    """
    cells, fs = ALL_CASES["matched_but_rejected"]
    got, got_cells = Sync_Beats(cells, fs)

    assert 5000.0 in set(cells[0][:, _R_PEAK]), "input drift: channel 1 no longer has the beat"
    assert 5000.0 not in set(got[:, _R_PEAK]), "the rejected beat reached the consensus"
    for i, c in enumerate(got_cells, start=1):
        assert 5000.0 not in set(c[:, _R_PEAK]), (
            f"channel {i} kept the rejected beat. Then B30 does not destroy it, and the "
            "register is wrong."
        )


def test_the_b30_case_built_for_the_bug_cannot_see_the_b30_fix() -> None:
    """...and the case written to *demonstrate* B30 is blind to *repairing* it.

    ``matched_but_rejected`` shows the destruction plainly: the beat at 5000 is deleted from
    both channels that had it. But ``fixed`` mode produces a **bit-identical table** on it.
    The reason is worth writing down, because it is not obvious: not deleting the beat only
    means it survives to be *reconsidered* on the next outer pass -- where it is still present
    in the same two channels of five, still scores ``V = 0.4``, and is rejected again.
    Repairing the deletion changes nothing that reaches an output.

    So B30's repair is invisible here and visible only on ragged multi-lead data. It is
    embarrassing to find that blindness in a case one wrote *for the bug*, which is exactly why
    it is asserted in both directions rather than assumed.
    """
    cells, fs = ALL_CASES["matched_but_rejected"]

    strict, _ = Sync_Beats(cells, fs)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(f"{SB}.strict_matlab", lambda: False)
        fixed, _ = Sync_Beats(cells, fs)

    assert np.array_equal(strict, fixed), (
        "the B30 repair now differs on this case -- good news, but it is recorded as blind "
        "(ARCHIVE/PARITY-stages.md), and that must be corrected"
    )
    assert 5000.0 not in set(strict[:, _R_PEAK])  # the destruction is still visible


def test_b30_repair_recovers_the_beat_the_chain_destroys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``fixed`` branch (``:147-149``), on the one geometry where the repair is observable.

    ``fixed`` deletes only the beats that actually cleared the vote. Not an invention: the
    line's own comment ("Remove beats that were accepted") **is** the specification.

    The shape of the geometry is the point. Deleting a rejected beat *looks* harmless -- leave
    it in place and it is simply rejected again on the next pass, by the same channels, with
    the same ``V`` (the test above). What reaches the branch is a **chain**: the beat sits at
    5000 / 5100 / 5190 in channels 1/2/3. Each is within 100 ms of its neighbour, but channels
    1 and 3 are 190 ms apart and cannot see each other. Reference channel 1 therefore scores it
    ``V = 0.4`` and B30 deletes it from channels 1 *and 2* -- destroying the middle lead's
    copy, which is the only one that can see both others. Had it survived to be the reference
    it would have scored ``V = 0.6`` and been accepted.

    MATLAB: 4 beats. Repaired: 5, the recovered beat landing at 5100.

    ``strict_matlab`` is patched **in ``sync_beats``' own namespace**, not globally: a global
    ``fidelity("fixed")`` would also flip B6 inside ``Check_Small_RR``, and measuring one bug's
    repair through another's is how a confounded number gets into a register.
    """
    cells, fs = ALL_CASES["b30_repair_visible"]

    strict, _ = Sync_Beats(cells, fs)
    assert strict.shape[0] == 4
    assert 5100.0 not in set(strict[:, _R_PEAK])

    monkeypatch.setattr(f"{SB}.strict_matlab", lambda: False)
    fixed, _ = Sync_Beats(cells, fs)

    assert fixed.shape[0] == 5, (
        "the B30 repair no longer recovers the chained beat -- the fixed branch is dead and "
        "the flag is decoration"
    )
    assert 5100.0 in set(fixed[:, _R_PEAK])


def test_b35_fabricates_a_row_for_a_beat_the_channel_never_detected() -> None:
    """B35, asserted directly. ``:132-138``, the branch ``FPT_Synced`` cannot see.

    A channel that VOTED contributes its own twelve fiducials; a channel that did **not** gets
    the cross-channel **median row** written into its table for a beat it never detected. So
    ``FPT_Cell_Synced{i}``, documented as "the FPT table of every channel", carries values that
    channel never produced.

    Channel 3 misses the beat at ~3400. It gets the consensus row (3403) anyway.
    """
    cells, fs = ALL_CASES["fabricated_row"]
    got, got_cells = Sync_Beats(cells, fs)

    assert 3403.0 not in set(cells[2][:, _R_PEAK]), "channel 3 must not detect the beat"
    assert 3403.0 in set(got_cells[2][:, _R_PEAK]), (
        "channel 3's synced table lacks the fabricated row -- B35 does not fire and the "
        "second output is a subset of the input after all"
    )
    assert 3403.0 in set(got[:, _R_PEAK])  # ...and the consensus carries it too


def test_the_second_output_is_row_aligned_with_the_consensus() -> None:
    """Every channel's synced table has one row per consensus beat -- the contract B35 exists to
    keep. ``Check_Small_RR``'s and ``Check_Position``'s removals (``:182-191``) must propagate
    into the cells, or the alignment silently breaks.
    """
    for name, (cells, fs) in ALL_CASES.items():
        got, got_cells = Sync_Beats(cells, fs)
        for i, c in enumerate(got_cells, start=1):
            assert c.shape[0] == got.shape[0], (
                f"{name}: channel {i}'s table has {c.shape[0]} rows against {got.shape[0]} "
                "consensus beats -- the second output is no longer row-aligned"
            )


def test_check_small_rr_removals_propagate_into_every_channel() -> None:
    """``:182-184``. A 150 ms RR is pruned from the consensus *and* from all three cells."""
    cells, fs = ALL_CASES["small_rr_propagation"]
    got, got_cells = Sync_Beats(cells, fs)

    assert got.shape[0] == 4, "the 150 ms interval should have cost one beat"
    assert 1155.0 not in set(got[:, _R_PEAK])
    for c in got_cells:
        assert c.shape[0] == 4


def test_check_position_removals_propagate_into_every_channel() -> None:
    """``:189-191``, and its no-op twin.

    ``Check_Position_ECG_Waves`` needs two of columns 2/6/11 non-degenerate. On a QRS-only
    table only column 6 is, so the entire body is skipped and **nothing** is removed -- a port
    that "helpfully" ran the check anyway would prune beats MATLAB keeps. Give it P and T
    columns and it bites: beat 3's T peak (2555) precedes its own R (2603).
    """
    cells, fs = ALL_CASES["check_position_noop"]
    assert Sync_Beats(cells, fs)[0].shape[0] == 4, "a QRS-only table must lose nothing"

    cells, fs = ALL_CASES["check_position_removes"]
    got, got_cells = Sync_Beats(cells, fs)
    assert got.shape[0] == 3, "the out-of-order beat should have been removed"
    assert 2603.0 not in set(got[:, _R_PEAK])
    for c in got_cells:
        assert c.shape[0] == 3


# =========================================================== the emptying guards


def test_no_accepted_beat_returns_the_empty_guard_sync_r_peaks_lacks() -> None:
    """``:155-156``, the guard B3 says ``Sync_R_Peaks`` does not have.

    One beat in channel 1 and four empty channels: ``V = 0.2``, nothing clears the vote, ``M``
    stays empty. ``Sync_Beats`` returns ``(0, 13)`` and one empty table per channel;
    ``Sync_R_Peaks`` indexes the empty array and raises (see
    ``test_processing_helpers.py::test_b3_sync_r_peaks_has_no_empty_guard``).
    """
    cells, fs = ALL_CASES["no_beat_accepted"]
    got, got_cells = Sync_Beats(cells, fs)

    assert got.shape == (0, 13)
    assert len(got_cells) == 5
    assert all(c.shape == (0, 13) for c in got_cells)


def test_fewer_than_three_beats_empties_every_output_not_just_the_consensus() -> None:
    """``:195-196``. There is no ``return`` in MATLAB here -- it falls through to
    ``disp('Done')`` -- so **every** output is emptied, the per-lead tables included. A port
    that emptied only ``FPT_Synced`` would leave the cells populated and misaligned.
    """
    cells, fs = ALL_CASES["too_few_beats"]
    got, got_cells = Sync_Beats(cells, fs)

    assert got.shape == (0, 13)
    assert all(c.shape == (0, 13) for c in got_cells), (
        "a channel's table survived the < 3 guard -- only FPT_Synced was emptied"
    )


def test_an_empty_channel_is_skipped_not_matched() -> None:
    """``:86-87`` ``continue``s past a channel that detected nothing (``QRS_Detection`` returns
    ``[]`` on a flat lead), and ``_as_table`` turns MATLAB's ``[]`` into ``(0, 13)`` rather than
    ``(0, 0)``. The remaining two channels still vote 2 of 3 and every beat is accepted.
    """
    cells, fs = ALL_CASES["empty_channel"]
    got, got_cells = Sync_Beats(cells, fs)

    assert got.shape[0] == 4
    assert len(got_cells) == 3
    assert got_cells[2].shape[0] == 4, "the dead channel's table must stay row-aligned (B35)"


def test_a_one_dimensional_channel_is_stood_up() -> None:
    """``_as_table`` ``:206-207``. A single beat handed in as a bare 13-vector -- which is what
    a caller who indexed one row out of a table has -- is promoted to ``(1, 13)`` rather than
    read as thirteen channels of one column.
    """
    row: npt.NDArray[np.float64] = np.zeros(13)
    row[_R_PEAK] = 1000.0
    got, got_cells = Sync_Beats([row, row.copy(), row.copy()], 1000.0)

    # Three channels of one beat: accepted 3/3, then emptied by the < 3 guard. The point is
    # that it neither raises nor mis-reads the shape.
    assert got.shape == (0, 13)
    assert len(got_cells) == 3


def test_sync_beats_does_not_mutate_its_input() -> None:
    """``:152`` deletes rows from ``FPT_Cell``. MATLAB is pass-by-value; Python is not, so the
    port must copy before pruning or it silently prunes the caller's tables.
    """
    for name, (cells, fs) in ALL_CASES.items():
        before = [c.copy() for c in cells]
        Sync_Beats(cells, fs)
        for i, (a, b) in enumerate(zip(cells, before, strict=True), start=1):
            np.testing.assert_array_equal(a, b, err_msg=f"{name}: channel {i} was pruned in place")


# ================================================== the two lines real data never reaches


def test_unique_collapses_a_duplicate_consensus_r() -> None:
    """``:177``'s ``unique`` and ``:169``'s stable sort -- **0 of the corpus records reach them**.

    Both matter only when two accepted beats carry the same consensus R. Channel 2 carries its
    first beat twice; the second copy survives the deletion pass and is re-matched into a second
    ``M`` row with an identical R. 21 ``M`` rows go in, 20 beats come out.

    **``argsort_stable`` is still not pinned, and that is worth being honest about.** NumPy's
    default ``argsort`` is unstable *in general* -- but ``M``'s R column arrives nearly sorted
    (beats are appended in time order), and NumPy's introsort coincides with a stable sort on
    nearly-sorted input. So no input this algorithm can actually produce separates them.
    ``argsort_stable`` stays because MATLAB guarantees stability and it costs nothing, **not**
    because a test proves it necessary. Nobody should later "simplify" it away believing the
    suite covers it.
    """
    cells, fs = ALL_CASES["duplicate_consensus_r"]

    # The input really does carry the duplicate -- otherwise `unique` has nothing to collapse
    # and this passes vacuously.
    r2 = cells[1][:, _R_PEAK]
    assert len(np.unique(r2)) < len(r2), "channel 2 no longer repeats a beat"

    got, _ = Sync_Beats(cells, fs)
    assert got.shape[0] == 20, "the duplicate consensus row was not collapsed by unique"


def test_b31_is_unreachable_from_sync_beats() -> None:
    """E25. ``Check_Small_RR``'s value-based ``removed_index`` (B31) **cannot** misfire here.

    B31 is reachable because ``round(median(...))`` can make two channels' R peaks collide. It
    can -- but ``:177``'s ``unique`` runs on column 6 **immediately before** ``Check_Small_RR``
    is called, so by then column 6 is distinct and the lookup by value is exact. All three
    callers do this (``Sync_R_Peaks.m:129``, ``Sync_Beats.m:173``, ``Sync_Channels.m:175``).

    So B31 is reachable only by calling ``Check_Small_RR`` **directly** with a table carrying
    duplicate R peaks. Assert the precondition that makes it unreachable here, on every case --
    if a future change reorders ``unique`` and ``Check_Small_RR``, this fails.
    """
    for name, (cells, fs) in ALL_CASES.items():
        got, _ = Sync_Beats(cells, fs)
        if got.size == 0:
            continue
        r = got[:, _R_PEAK]
        assert len(np.unique(r)) == len(r), (
            f"{name}: FPT_Synced carries duplicate R peaks, so Check_Small_RR's value-based "
            "removed_index (B31) CAN misfire from Sync_Beats after all. E25 is wrong."
        )


def test_column_13_is_always_zero() -> None:
    """B37 is latent, and this is why: ``:120`` hard-codes the class column to 0.

    MATLAB permutes only columns 1-12, leaving column 13 in ``M``'s original order -- a real
    defect of the same copy-paste lineage as B2, which **cannot bite in Sync_Beats** because a
    permutation of a column of zeros is the identity. Only ``Sync_Channels`` ever writes a
    class, and it cannot run (B1). R4a therefore permutes the full row (identical output); this
    test guards the column-13-is-0 premise that makes that safe. Pin the reason, not the bug.
    """
    for name, (cells, fs) in ALL_CASES.items():
        got, got_cells = Sync_Beats(cells, fs)
        for table in [got, *got_cells]:
            if table.size == 0:
                continue
            assert np.all(table[:, 12] == 0), (
                f"{name}: column 13 is not all-zero, so B37's unpermuted class column is "
                "now observable and needs a golden"
            )


# ==================================================================== E23, the shipped bug


def test_the_pos_mat_deletion_test_needs_one_based_rows() -> None:
    """★ E23. The bug the Stage-3 port actually shipped, pinned as positive behaviour.

    ``:152`` reads ``FPT_Cell{j}(pos_mat(pos_mat(:,j) > 0, j), :) = []`` and ``pos_mat`` holds
    MATLAB's **1-based** row numbers, so ``> 0`` means "this beat was matched". Store 0-based
    positions and keep the ``> 0`` test, and the beat that matched at **row 1** is silently
    exempted from the deletion. ``Sync_R_Peaks`` (Stage 3) did exactly that.

    On real data ``unique`` launders it: the undeleted beat is re-matched on the next outer
    pass and emits a *duplicate* consensus row, which ``unique`` then collapses -- which is why
    nothing caught it for a whole stage.

    This geometry defeats the laundering. Channel 2's *first* beat is a late one (4996 against
    channel 1's 5000), so a 0-based ``pos_mat`` leaves it undeleted, it re-votes with only
    itself, and emits **4996** -- two samples off the consensus, where ``unique`` has nothing
    to collapse. The correct 1-based deletion emits ``mround(median(5000, 4996)) == 4998``.

    Asserting the *right* number is what pins the bug: 4998 present and 4996 absent is exactly
    the claim, and it needs no reimplementation of the algorithm to say so.
    """
    cells, fs = ALL_CASES["posmat_first_row"]
    got, _ = Sync_Beats(cells, fs)

    np.testing.assert_array_equal(got[:, _R_PEAK], [500, 4998, 5802, 6602, 7402])
    assert 4996.0 not in set(got[:, _R_PEAK]), (
        "the tell-tale 4996 is back: pos_mat's 1-based rows are no longer deleting the "
        "matched beat, and E23 has regressed"
    )


# ================================================ Annotate_ECG_Multi, the 'QRS' path


@pytest.mark.parametrize("record", ORACLE_RECORDS)
def test_the_second_sync_beats_is_idempotent(record: str) -> None:
    """D2. ``'QRS'`` runs ``Sync_Beats`` **twice**, and the second pass is a no-op -- measured.

    The per-lead loop at ``annotate_ecg_multi.py:124-135`` calls neither detector for ``'QRS'``,
    so ``:156`` re-syncs tables ``:126`` already synced. It is tempting to call that redundant
    and optimise it away. It is **not obviously** redundant: the fabricated rows (B35) feed the
    second pass's medians, so a second pass *could* move the table -- and on INCART, where 15
    rows are fabricated, it has every opportunity to.

    Measured across all eight oracle records (2/12/15-lead, 250-1000 Hz) it does not. If a
    future record breaks the idempotence, that is a finding -- not a bug, and not a reason to
    skip the call.
    """
    x, fs, cells = _per_lead_fpts(record)
    single, single_cells = Sync_Beats(cells, fs)

    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore", UserWarning)
        double, double_cells = Annotate_ECG_Multi(x, fs, "QRS")

    np.testing.assert_array_equal(double, single, err_msg=f"{record}: the second pass moved it")
    for k, (got, want) in enumerate(zip(double_cells, single_cells, strict=True), start=1):
        np.testing.assert_array_equal(got, want, err_msg=f"{record}: lead {k}")


def test_b35_fires_on_real_records_but_not_on_a_clean_twelve_lead() -> None:
    """★ E24. The record the original gate named is the one that cannot see B35.

    PORTING-PLAN §7 asked for parity "on the 12-lead record". Measured on the oracle records,
    counting rows in a lead's synced table whose R peak that lead never detected:

    ==================================  =========================
    record                               fabricated rows (B35)
    ==================================  =========================
    ``ludb__data_1`` (12-lead)           **0**
    ``ptbxl__..._00001_hr`` (12-lead)    **0**
    ``mitdb__106``                       2
    ``incartdb__I01``                    15
    ==================================  =========================

    On a clean 12-lead record every lead sees every beat, so the fabrication branch never runs.
    The gate as written was satisfiable by a port that omitted B35 entirely. That is E17's
    lesson -- *"we have goldens for f" and "our goldens exercise f's interesting branch" are
    different claims* -- and it is why the net is eight records wide rather than one.
    """
    fabricated: dict[str, int] = {}
    for record in [
        "ludb__data_1",
        "ptbxl__records500_00000_00001_hr",
        "mitdb__106",
        "incartdb__I01",
    ]:
        _x, fs, cells = _per_lead_fpts(record)
        _synced, synced_cells = Sync_Beats(cells, fs)
        fabricated[record] = sum(
            int(np.sum([r not in set(c_in[:, _R_PEAK]) for r in c_out[:, _R_PEAK]]))
            for c_in, c_out in zip(cells, synced_cells, strict=True)
        )

    assert fabricated["ludb__data_1"] == 0, (
        "the clean 12-lead record now exercises B35 -- good, but E24 says it does not, and "
        "the erratum must be corrected"
    )
    assert fabricated["incartdb__I01"] > 0, (
        f"B35 no longer fires on the ragged 12-lead record: {fabricated}. The net was widened "
        "past the clean 12-lead record precisely to catch it; if it no longer does, the "
        "widening was futile."
    )
