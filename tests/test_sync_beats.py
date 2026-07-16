"""Stage 5: ``Sync_Beats`` -- the cross-channel vote.

The gate has three layers, and the third is where the work went:

* **Gate A**, Tier 2 -- all 218 corpus records. ``Sync_Beats`` is fed the per-lead FPTs
  *MATLAB itself* produced and must reproduce ``crpm.npz::FPT_MC_qrs`` exactly.
* **Gate B**, Tier 1 -- the unit goldens, one per branch no real record reaches.
* **Gate C** -- the negative controls. Stage 4's headline (E21) was that its gate was
  structurally blind to two of the primitives it depended on, and the lesson it wrote down
  was: *"the gate is exact on the final output" does not imply "the gate constrains the
  code that produced it."* So every defect this stage carries is **sabotaged in-tree** and
  the gates are measured. Three of them turn out to be invisible to the 218-record net, and
  the tests below say so out loud rather than letting a green suite imply otherwise.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from ecgdeli._matlab.processing import Annotate_ECG_Multi, Sync_Beats
from ecgdeli.compat import F64, argsort_stable, mround
from tests.conftest import GOLDEN_DIR, GOLDEN_FULL_DIR, assert_fpt_equal

SB = "ecgdeli._matlab.processing.sync_beats"
STAGE5 = GOLDEN_DIR / "stage5"
DEEP = GOLDEN_FULL_DIR / "deep"

UNIT_CASES = sorted(p.stem.removeprefix("sync_beats__") for p in STAGE5.glob("sync_beats__*.npz"))
ANNOTATE_RECORDS = sorted(
    p.stem.removeprefix("annotate_qrs__") for p in STAGE5.glob("annotate_qrs__*.npz")
)
DEEP_RECORDS = sorted(p.name for p in DEEP.iterdir() if p.is_dir()) if DEEP.exists() else []

Golden = dict[str, npt.NDArray[Any]]


# --------------------------------------------------------------------------- helpers


def _table(g: Golden, key: str) -> F64:
    """An FPT out of a golden. MATLAB's `[]` comes back (0, 0), not (0, 13)."""
    arr = np.asarray(g[key], dtype=np.float64)
    return arr.reshape(0, 13) if arr.size == 0 else arr


def _cells(g: Golden, prefix: str, n: int) -> list[F64]:
    return [_table(g, f"{prefix}_{k:02d}") for k in range(1, n + 1)]


def _scalar(g: Golden, key: str) -> float:
    return float(np.asarray(g[key]).ravel()[0])


def _load(path: Path) -> Golden:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _unit(name: str) -> tuple[list[F64], float, F64, list[F64]]:
    g = _load(STAGE5 / f"sync_beats__{name}.npz")
    n = int(_scalar(g, "nch"))
    return (
        _cells(g, "in_FPT_Cell", n),
        _scalar(g, "fs"),
        _table(g, "out_FPT_Synced"),
        _cells(g, "out_FPT_Cell", n),
    )


def _deep_inputs(record: str) -> tuple[list[F64], float, F64] | None:
    """The per-lead FPTs MATLAB fed to Sync_Beats, and what it got back. None if absent."""
    rec = DEEP / record
    if (rec / "ERROR.npz").exists() or not (rec / "crpm.npz").exists():
        return None
    with np.load(rec / "crpm.npz", allow_pickle=False) as z:
        want = _table({"FPT_MC_qrs": z["FPT_MC_qrs"]}, "FPT_MC_qrs")
    with np.load(rec / "filtered.npz", allow_pickle=False) as z:
        n_leads = int(np.asarray(z["isoline"]).shape[1])
        fs = float(np.asarray(z["fs"]).ravel()[0])

    cells: list[F64] = []
    for lead in range(1, n_leads + 1):
        ck = rec / f"lead{lead:02d}" / "QRS_Detection" / "QRS_Detection__exit.npz"
        if not ck.exists():
            # QRS_Detection returned [] for this lead -- the flat-lead exit.
            cells.append(np.zeros((0, 13)))
            continue
        with np.load(ck, allow_pickle=False) as z:
            cells.append(_table({"FPT": z["FPT"]}, "FPT"))
    return cells, fs, want


# ============================================================== Gate A -- the corpus


@pytest.mark.slow
@pytest.mark.parametrize("record", DEEP_RECORDS)
def test_sync_beats_matches_the_deep_sweep(record: str) -> None:
    """★ **Gate A. All 218 corpus records. This is the real validation.**

    The inputs are the per-lead FPTs MATLAB's own ``QRS_Detection`` produced
    (``QRS_Detection__exit``), and the expected output is the ``Sync_Beats`` call the deep
    driver made with them (``crpm.npz::FPT_MC_qrs`` = ``Annotate_ECG_Multi.m:117``). So this
    gates ``Sync_Beats`` against MATLAB with **MATLAB's own inputs**, decoupled from
    ``QRS_Detection`` -- 2-lead, 12-lead and 15-lead records, at every sample rate.

    Parity on one record is a demo; parity on the corpus is a port.
    """
    got = _deep_inputs(record)
    if got is None:
        pytest.skip(f"{record}: no crpm.npz (predates the Check_R_Peaks_Multi block)")
    cells, fs, want = got
    assert_fpt_equal(Sync_Beats(cells, fs)[0], want)


# ========================================================= Gate B -- the unit goldens


@pytest.mark.parametrize("name", UNIT_CASES)
def test_sync_beats_unit_goldens(name: str) -> None:
    """Both outputs, for every branch no real record reaches.

    Each fixture was written for one branch and the generator **asserts it fired** -- a
    hypothesised path is not a path until MATLAB has been made to take it (Stage 4).
    """
    cells, fs, want_synced, want_cells = _unit(name)
    got_synced, got_cells = Sync_Beats(cells, fs)

    assert_fpt_equal(got_synced, want_synced)
    assert len(got_cells) == len(want_cells)
    for got, want in zip(got_cells, want_cells, strict=True):
        assert_fpt_equal(got, want)


def test_the_single_channel_return_skips_every_check() -> None:
    """D10. ``:50-55`` returns ``FPT_Cell{1}`` verbatim -- and skips *all three* cleanings.

    Not just the vote: no ``Check_Small_RR``, no ``Check_Position_ECG_Waves``, no ``< 3``
    check. The fixture's input carries a **100 ms RR interval** (which every other path
    prunes) *and* a beat whose T peak precedes its own R (which ``Check_Position`` removes).
    Both survive. A one-lead signal is therefore systematically *less* cleaned than a
    two-lead one, which is almost certainly not what anyone intended -- and is exactly what
    MATLAB does.
    """
    cells, fs, want, _ = _unit("single_channel")
    got, got_cells = Sync_Beats(cells, fs)

    assert_fpt_equal(got, cells[0])  # verbatim, not merely equal to the golden
    assert_fpt_equal(got, want)
    assert_fpt_equal(got_cells[0], cells[0])

    rr = np.diff(got[:, 5]) / fs * 1000.0
    assert rr.min() <= 250.0, (
        "the fixture no longer carries a sub-250 ms RR, so it cannot show that "
        "Check_Small_RR was skipped -- and this test would pass vacuously"
    )


def test_the_two_channel_vote_is_vacuous() -> None:
    """D7. With two channels a beat **only one lead ever saw** is still accepted.

    ``comp_mat[i, n]`` is always 1 -- a beat always matches itself -- so with
    ``N_Channels == 2`` the self-vote alone gives ``V = 0.5``, and ``:128``'s ``>=`` lets it
    through. The vote does no work at all.

    **83 of the 218 corpus records are 2-lead.** This is the common case, not a corner.
    """
    cells, fs, want, _ = _unit("two_channel_vacuous_vote")
    got, _ = Sync_Beats(cells, fs)
    assert_fpt_equal(got, want)

    # The beat at 5000 exists only in channel 1. It is accepted anyway.
    assert 5000.0 in set(cells[0][:, 5]) and 5000.0 not in set(cells[1][:, 5])
    assert 5000.0 in set(got[:, 5]), (
        "the beat only lead 1 saw was rejected -- then the 2-channel vote is not vacuous "
        "and D7 is wrong"
    )


def test_b30_destroys_the_beats_the_vote_rejected() -> None:
    """B30. A beat that *matched* but was *rejected* is deleted anyway, from every channel.

    ``:153``'s comment says "Remove beats that were accepted". But ``pos_mat`` is written at
    ``:109`` for every beat that **matched** within ``Time_Limit``, whether or not it went
    on to clear the vote at ``:128``. So a rejected beat is not merely left out of the
    consensus -- it is **destroyed**, surviving in neither output.

    Fixture: five channels, a beat at 5000 present in only two of them, ``V = 0.4``.
    """
    cells, fs, want, want_cells = _unit("matched_but_rejected")
    got, got_cells = Sync_Beats(cells, fs)
    assert_fpt_equal(got, want)

    assert 5000.0 in set(cells[0][:, 5]), "fixture drift: channel 1 no longer has the beat"
    assert 5000.0 not in set(got[:, 5]), "the rejected beat reached the consensus"
    for i, c in enumerate(got_cells, start=1):
        assert 5000.0 not in set(c[:, 5]), (
            f"channel {i} kept the rejected beat. Then B30 does not destroy it, and the "
            "register is wrong."
        )
    for got_c, want_c in zip(got_cells, want_cells, strict=True):
        assert_fpt_equal(got_c, want_c)


def test_the_b30_fixture_cannot_see_the_b30_fix() -> None:
    """...and the fixture written to *demonstrate* B30 is blind to *repairing* it.

    ``matched_but_rejected`` shows the destruction plainly: the beat at 5000 is deleted from
    both channels that had it. But ``fixed`` mode produces a **bit-identical table** on it.
    The reason is worth writing down, because it is not obvious: not deleting the beat only
    means it survives to be *reconsidered* on the next outer pass -- where it is still
    present in the same two channels of five, still scores ``V = 0.4``, and is rejected
    again. Repairing the deletion changes nothing that reaches an output.

    So B30's repair is invisible here and visible only on real, ragged multi-lead data
    (measured: 6 of 218 corpus records, 5 of 5 Tier-1 records). Asserted in both directions
    below -- this is the same shape of blindness the whole Gate C matrix exists to surface,
    and it is embarrassing to find it in a fixture one wrote *for the bug*.
    """
    cells, fs, _, _ = _unit("matched_but_rejected")

    strict, _ = Sync_Beats(cells, fs)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(f"{SB}.strict_matlab", lambda: False)
        fixed, _ = Sync_Beats(cells, fs)

    assert np.array_equal(strict, fixed), (
        "the B30 repair now differs on this fixture -- good news, but the Gate-C matrix "
        "(ARCHIVE/PARITY-stages.md) records it as blind, and must be corrected"
    )
    # The destruction itself is still visible here; only the repair is not.
    assert 5000.0 not in set(strict[:, 5])


def test_b30_repair_recovers_the_beat_the_chain_destroys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The `fixed` branch, on the one fixture where the repair is observable -- D1's rule.

    ``fixed`` deletes only the beats that actually cleared the vote. Not an invention: the
    line's own comment ("Remove beats that were accepted") **is** the specification.

    Finding this fixture took work, and the shape of it is the point. Deleting a rejected
    beat *looks* harmless -- leave it in place and it is simply rejected again on the next
    pass, by the same channels, with the same ``V``. Measured, repairing B30 changes exactly
    **1 of the 218 corpus records**, and none of the five Tier-1 ones. So until this fixture
    existed the branch had **no gate at all**.

    What reaches it is a **chain**: the beat sits at 5000 / 5100 / 5190 in channels 1/2/3.
    Each is within 100 ms of its neighbour, but channels 1 and 3 are 190 ms apart and cannot
    see each other. Reference channel 1 therefore scores it ``V = 0.4`` and B30 deletes it
    from channels 1 *and 2* -- destroying the middle lead's copy, which is the only one that
    can see both others. Had it survived to be the reference it would have scored ``V = 0.6``
    and been accepted.

    MATLAB: 4 beats. Repaired: 5, the recovered beat landing at 5100.

    ``strict_matlab`` is patched **in ``sync_beats``' own namespace**, not globally: a global
    ``fidelity("fixed")`` would also flip B6 inside ``Check_Small_RR``, and measuring one
    bug's repair through another's is how a confounded number gets into a register. (It very
    nearly got into this one.)
    """
    cells, fs, want, _ = _unit("b30_repair_visible")

    strict, _ = Sync_Beats(cells, fs)
    assert_fpt_equal(strict, want)
    assert strict.shape[0] == 4
    assert 5100.0 not in set(strict[:, 5])

    monkeypatch.setattr(f"{SB}.strict_matlab", lambda: False)
    fixed, _ = Sync_Beats(cells, fs)

    assert fixed.shape[0] == 5, (
        "the B30 repair no longer recovers the chained beat -- the fixed branch is dead and "
        "the flag is decoration"
    )
    assert 5100.0 in set(fixed[:, 5])


def test_b30_repair_is_almost_invisible_on_real_data() -> None:
    """...and the honest number beside it: **0 of the 5 Tier-1 records** see the repair.

    A ``fixed`` branch whose only evidence is a synthetic fixture is worth exactly that much,
    and Stage 10 (§6.5) is what decides whether the repair is an improvement. Record the
    measurement here so nobody later infers real-world impact from a green test.
    """
    for record in ANNOTATE_RECORDS:
        g = _load(STAGE5 / f"annotate_qrs__{record}.npz")
        cells = _cells(g, "in_FPT_Cell", int(_scalar(g, "nleads")))
        fs = _scalar(g, "fs")

        strict, _ = Sync_Beats(cells, fs)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(f"{SB}.strict_matlab", lambda: False)
            fixed, _ = Sync_Beats(cells, fs)

        assert np.array_equal(strict, fixed), (
            f"{record}: the B30 repair now changes a Tier-1 record. Good news -- but "
            "the Gate-C matrix (ARCHIVE/PARITY-stages.md) records 0 of 5, and it must be corrected."
        )


def test_check_position_is_a_noop_on_a_qrs_only_table() -> None:
    """``Check_Position_ECG_Waves`` removes **nothing** when only column 6 is populated.

    ``:51`` needs at least two of columns 2/6/11 to be non-degenerate. On a QRS-only table
    only column 6 is, ``sum(ind_waves) > 1`` is false, and the entire body is skipped.

    Worth its own test because a port that "helpfully" ran the check anyway would prune
    beats MATLAB keeps -- and **no real record can see the difference** (see the Gate C
    matrix: sabotaging this to a no-op leaves all 218 deep records and all 5 Tier-1 records
    green). Only this fixture and its sibling catch it.
    """
    cells, fs, want, _ = _unit("check_position_noop")
    got, _ = Sync_Beats(cells, fs)
    assert_fpt_equal(got, want)
    assert got.shape[0] == 4, "nothing should have been removed"

    # ...and the sibling, where the check does bite: beat 3's T peak precedes its own R.
    cells, fs, want, _ = _unit("check_position_removes")
    got, _ = Sync_Beats(cells, fs)
    assert_fpt_equal(got, want)
    assert got.shape[0] == 3, "the out-of-order beat should have been removed"


def test_b31_is_unreachable_from_sync_beats() -> None:
    """E25. ``Check_Small_RR``'s value-based ``removed_index`` (B31) **cannot** misfire here.

    The register says B31 is reachable because ``round(median(...))`` can make two channels'
    R peaks collide. It can -- but ``:173``'s ``unique`` runs on column 6 **immediately
    before** ``Check_Small_RR`` is called, so by then column 6 is distinct and the lookup by
    value is exact. All three callers do this (``Sync_R_Peaks.m:129``,
    ``Sync_Beats.m:173``, ``Sync_Channels.m:175``).

    So B31 is reachable only by calling ``Check_Small_RR`` **directly** with a table that
    carries duplicate R peaks. Assert the precondition that makes it unreachable here, on
    every fixture -- if a future change reorders `unique` and `Check_Small_RR`, this fails.
    """
    for name in UNIT_CASES:
        cells, fs, _, _ = _unit(name)
        got, _ = Sync_Beats(cells, fs)
        if got.size == 0:
            continue
        r = got[:, 5]
        assert len(np.unique(r)) == len(r), (
            f"{name}: FPT_Synced carries duplicate R peaks, so Check_Small_RR's value-based "
            "removed_index (B31) CAN misfire from Sync_Beats after all. E25 is wrong."
        )


def test_column_13_is_always_zero() -> None:
    """B37 is latent, and this is why: ``:142`` hard-codes the class column to 0.

    MATLAB permutes only columns 1-12, leaving column 13 in ``M``'s original order -- a real
    defect of the same copy-paste lineage as B2, which **cannot bite in Sync_Beats** because a
    permutation of a column of zeros is the identity. Only ``Sync_Channels`` ever writes a class,
    and it cannot run (B1). R4a therefore permutes the full row (identical output); this test
    guards the column-13-is-0 premise that makes that safe. Pin the reason, not the bug.
    """
    for name in UNIT_CASES:
        cells, fs, _, _ = _unit(name)
        got, got_cells = Sync_Beats(cells, fs)
        for table in [got, *got_cells]:
            if table.size == 0:
                continue
            assert np.all(table[:, 12] == 0), (
                f"{name}: column 13 is not all-zero, so B37's unpermuted class column is "
                "now observable and needs a golden"
            )


# ================================================== Gate C -- the negative controls
#
# Every number below is measured, and the matrix is committed in ARCHIVE/PARITY-stages.md. The
# point is not that the gate is green; it is *which* gate goes red for each defect, because three of
# them are invisible to the 218-record corpus net.


def _naive_sync_beats(
    cells_in: list[F64],
    fs: float,
    *,
    pos_base: int = 1,
    fabricate: bool = True,
) -> tuple[F64, list[F64]]:
    """A deliberately-wrong ``Sync_Beats``, for the negative controls only.

    Stage 3 set this precedent with ``test_the_round_trip_alone_cannot_prove_the_shift_is_
    right``: to claim a gate is blind to a defect you must **run the defect through the
    gate**, not argue that it would pass. Two switches, one per defect that no monkeypatch
    can express:

    * ``pos_base=0`` -- store ``pos_mat`` 0-based while keeping MATLAB's ``> 0`` "was
      matched" test (E23);
    * ``fabricate=False`` -- give an unmatched channel its own (absent) row instead of the
      cross-channel median row (B35).
    """
    from ecgdeli._matlab.processing.check_position_ecg_waves import Check_Position_ECG_Waves
    from ecgdeli._matlab.processing.check_small_rr import Check_Small_RR

    cells = [np.asarray(c, dtype=np.float64).copy() for c in cells_in]
    n_ch = len(cells)
    if n_ch == 1:
        return cells[0], [cells[0]]

    M: list[F64] = []  # noqa: N806 -- MATLAB's name for it, as everywhere else
    synced: list[list[F64]] = [[] for _ in range(n_ch)]

    for n in range(n_ch):
        rows = cells[n].shape[0]
        comp = np.zeros((rows, n_ch))
        pos_mat = np.zeros((rows, n_ch), dtype=np.intp)
        samp = np.zeros((rows, n_ch, 12))

        for i in range(rows):
            for j in range(n_ch):
                if cells[j].size == 0:
                    continue
                dt = 1000.0 / fs * np.abs(cells[n][i, 5] - cells[j][:, 5])
                pos = int(np.argmin(dt))
                if float(dt[pos]) <= 100.0:
                    comp[i, j] = 1
                    pos_mat[i, j] = pos + pos_base
                    samp[i, j, :] = cells[j][pos, :12]

            voted = comp[i, :] == 1
            if float(voted.sum()) / n_ch >= 0.5:
                row = np.zeros(13)
                row[:12] = mround(np.median(samp[i, voted, :], axis=0))
                M.append(row)
                for lead in range(n_ch):
                    if comp[i, lead]:
                        own = np.zeros(13)
                        own[:12] = cells[lead][pos_mat[i, lead] - pos_base, :12]
                        synced[lead].append(own)
                    elif fabricate:
                        synced[lead].append(row.copy())
                    else:
                        synced[lead].append(np.zeros(13))

        for j in range(n_ch):
            drop = pos_mat[:, j] > 0
            if bool(np.any(drop)):
                cells[j] = np.delete(cells[j], pos_mat[drop, j] - pos_base, axis=0)

    if len(M) == 0:
        return np.zeros((0, 13)), [np.zeros((0, 13)) for _ in range(n_ch)]

    out = np.asarray(M, dtype=np.float64)
    arrs = [np.asarray(r, dtype=np.float64) for r in synced]
    ind = argsort_stable(out[:, 5])
    out[:, :12] = out[ind, :12]
    arrs = [c[ind, :] for c in arrs]

    _, uniq = np.unique(out[:, 5], return_index=True)
    uniq = np.sort(uniq)
    out = out[uniq, :]
    arrs = [c[uniq, :] for c in arrs]

    out, removed = Check_Small_RR(out, fs)
    if removed.size:
        arrs = [np.delete(c, removed - 1, axis=0) for c in arrs]
    out, remove = Check_Position_ECG_Waves(out)
    if remove.size:
        arrs = [np.delete(c, remove - 1, axis=0) for c in arrs]
    if out.shape[0] < 3:
        return np.zeros((0, 13)), [np.zeros((0, 13)) for _ in range(n_ch)]
    return out, arrs


def test_the_negative_control_is_correct_when_not_sabotaged() -> None:
    """``_naive_sync_beats`` with both switches off must reproduce the port exactly.

    Otherwise the two tests below are measuring the reimplementation's own bugs, not the
    defects they name -- and a negative control that is merely *different* proves nothing.
    """
    for name in UNIT_CASES:
        cells, fs, _, _ = _unit(name)
        want, want_cells = Sync_Beats(cells, fs)
        got, got_cells = _naive_sync_beats(cells, fs)
        assert_fpt_equal(got, want)
        for a, b in zip(got_cells, want_cells, strict=True):
            assert_fpt_equal(a, b)


@pytest.mark.parametrize(
    ("what", "patch"),
    [
        ("mround", "mround"),
        ("Check_Small_RR", "Check_Small_RR"),
        ("Check_Position_ECG_Waves", "Check_Position_ECG_Waves"),
    ],
)
def test_the_unit_gate_bites(monkeypatch: pytest.MonkeyPatch, what: str, patch: str) -> None:
    """Each sabotage must turn *some* unit golden red. A gate that cannot fail is decoration."""
    if patch == "mround":
        monkeypatch.setattr(f"{SB}.mround", lambda v: np.round(np.asarray(v, dtype=np.float64)))
    elif patch == "Check_Small_RR":
        monkeypatch.setattr(f"{SB}.Check_Small_RR", lambda t, fs: (t, np.zeros(0, dtype=np.intp)))
    else:
        monkeypatch.setattr(
            f"{SB}.Check_Position_ECG_Waves", lambda t: (t, np.zeros(0, dtype=np.intp))
        )

    red = 0
    for name in UNIT_CASES:
        cells, fs, want, want_cells = _unit(name)
        got, got_cells = Sync_Beats(cells, fs)
        if not np.array_equal(got, want) or not all(
            np.array_equal(a, b) for a, b in zip(got_cells, want_cells, strict=True)
        ):
            red += 1
    assert red > 0, f"sabotaging {what} left every unit golden green -- the gate is blind to it"


def test_the_fpt_multichannel_is_blind_to_b35_on_every_corpus_record() -> None:
    """★★ **The headline. The 218-record net cannot see the fabricated rows.**

    ``:143-149`` gives a channel that did *not* detect a beat the cross-channel **median
    row** (B35). That branch writes ``FPT_Cell_Synced`` and **cannot** write ``FPT_Synced``.

    Measured: turn the fabrication off and ``Sync_Beats``' first output is **bit-identical on
    all 218 corpus records** -- while the per-lead tables change on three of the five Tier-1
    records (15 fabricated rows on INCART, 8 on qtdb, 2 on mitdb).

    This is E21 one level up, and it is the entire justification for Stage 5 banking
    ``Sync_Beats``' *second* output rather than trusting ``crpm.npz::FPT_MC_qrs``. A gate
    built only on ``FPT_MultiChannel`` -- which is what PORTING-PLAN §7 asked for -- would
    have passed a port that never implemented B35 at all.
    """
    records = DEEP_RECORDS or []
    if not records:
        pytest.skip("no deep goldens; run `make goldens-deep`")

    checked = 0
    for record in records:
        got = _deep_inputs(record)
        if got is None:
            continue
        cells, fs, _ = got
        real, _ = Sync_Beats(cells, fs)
        broken, _ = _naive_sync_beats(cells, fs, fabricate=False)
        assert np.array_equal(real, broken), (
            f"{record}: turning the B35 fabrication OFF changed FPT_MultiChannel. That is "
            "good news -- the corpus net is stronger than measured -- but this test now "
            "documents a falsehood, and the Gate-C matrix in ARCHIVE/PARITY-stages.md "
            "needs updating."
        )
        checked += 1
    assert checked > 200, f"only {checked} records checked; the claim needs the whole corpus"


def test_only_the_fpt_cell_goldens_catch_b35() -> None:
    """...and the other direction: the second output **does** catch it.

    A blindness claim is worth nothing on its own -- it has to come with the gate that
    *does* bite, or the honest conclusion is "we cannot test this" rather than "this is
    covered elsewhere".
    """
    red_synced = red_cells = 0
    for name in UNIT_CASES:
        cells, fs, want, want_cells = _unit(name)
        broken, broken_cells = _naive_sync_beats(cells, fs, fabricate=False)
        if not np.array_equal(broken, want):
            red_synced += 1
        if not all(np.array_equal(a, b) for a, b in zip(broken_cells, want_cells, strict=True)):
            red_cells += 1

    assert red_synced == 0, (
        "a unit golden's FPT_Synced caught B35 -- update the matrix in ARCHIVE/PARITY-stages.md"
    )
    assert red_cells >= 3, (
        f"only {red_cells} unit goldens' FPT_Cell caught B35. The fabrication branch is the "
        "stage's most important bug and it must be pinned by more than one fixture."
    )


def test_the_naive_pos_mat_passes_every_gate_that_existed_before_stage_5() -> None:
    """★ E23. The bug the Stage-3 port actually shipped, and why nothing caught it.

    ``:153`` reads ``FPT_Cell{j}(pos_mat(pos_mat(:,j) > 0, j), :) = []`` and ``pos_mat``
    holds MATLAB's **1-based** row numbers, so ``> 0`` means "this beat was matched". Store
    0-based positions and keep the ``> 0`` test, and the beat that matched at **row 1** is
    silently exempted from the deletion. ``Sync_R_Peaks`` (Stage 3) did exactly that.

    On real data ``unique`` launders it: the undeleted beat is re-matched on the next outer
    pass and emits a *duplicate* consensus row, which ``unique`` then collapses. Measured: 0
    of 1848 corpus lead-tables diverge inside ``QRS_Detection``, and the whole 525-test
    Stage-4 suite stayed green with the bug in place.

    It is not laundered in ``Sync_Beats``, where the leads genuinely disagree -- **4 of 218
    records** diverge. And ``sync_beats__posmat_first_row`` defeats the laundering outright:
    channel 2's *first* beat is a late one, so the re-matched leftover emits a median 2
    samples off the consensus and ``unique`` has nothing to collapse.

    This test asserts the laundering, so the fixture cannot be deleted as redundant.
    """
    cells, fs, want, _ = _unit("posmat_first_row")

    naive, _ = _naive_sync_beats(cells, fs, pos_base=0)
    assert not np.array_equal(naive, want), (
        "the 0-based pos_mat now matches MATLAB on the fixture built to defeat it -- either "
        "the fixture drifted or E23 is wrong"
    )
    assert np.array_equal(Sync_Beats(cells, fs)[0], want)

    # MATLAB: R = [500 4998 5802 6602 7402]. The naive version emits 4996 -- the leftover
    # beat re-voting with only itself.
    assert 4998.0 in set(want[:, 5]) and 4996.0 not in set(want[:, 5])
    assert 4996.0 in set(naive[:, 5]), (
        "the naive variant no longer produces the tell-tale 4996; the fixture has lost its "
        "teeth and this test would pass vacuously"
    )


@pytest.mark.slow
def test_the_naive_pos_mat_is_caught_by_the_corpus_but_not_by_tier_1() -> None:
    """E23, measured on both nets -- and Tier 1 alone would have shipped it.

    4 of 218 corpus records catch it. **Zero of the five Tier-1 records do.** So neither the
    committed goldens nor Stage 4's suite could have found this; it took the deep sweep
    *and* a fixture built specifically to defeat the ``unique`` laundering.
    """
    if not DEEP_RECORDS:
        pytest.skip("no deep goldens; run `make goldens-deep`")

    corpus_red = 0
    for record in DEEP_RECORDS:
        got = _deep_inputs(record)
        if got is None:
            continue
        cells, fs, want = got
        naive, _ = _naive_sync_beats(cells, fs, pos_base=0)
        if not np.array_equal(naive, want):
            corpus_red += 1

    tier1_red = 0
    for record in ANNOTATE_RECORDS:
        g = _load(STAGE5 / f"annotate_qrs__{record}.npz")
        n = int(_scalar(g, "nleads"))
        cells = _cells(g, "in_FPT_Cell", n)
        naive, _ = _naive_sync_beats(cells, _scalar(g, "fs"), pos_base=0)
        if not np.array_equal(naive, _table(g, "MC_single")):
            tier1_red += 1

    assert corpus_red > 0, "the corpus no longer catches E23 -- the deep sweep is the only net"
    assert tier1_red == 0, (
        f"{tier1_red} Tier-1 records now catch E23. Good news, but the matrix in "
        "ARCHIVE/PARITY-stages.md says zero do, and it must be corrected."
    )


def test_argsort_stable_and_unique_are_not_pinned_by_real_data() -> None:
    """Two lines of ``Sync_Beats`` that no corpus record exercises. Say so, don't imply it.

    ``:167``'s stable sort and ``:173``'s ``unique`` both matter only when two accepted beats
    carry the **same consensus R**. Measured: **0 of 218 corpus records ever do.** So the
    sort order is uniquely determined, ``unique`` never removes a row, and sabotaging either
    leaves every real-data gate green.

    ``sync_beats__duplicate_consensus_r`` is what reaches them: channel 2 carries the same
    beat twice, its second copy survives the deletion pass, and is re-matched into a second
    ``M`` row with an identical R. That fixture makes ``unique`` bite.

    **``argsort_stable`` is still not pinned, and that is worth being honest about.** NumPy's
    default ``argsort`` is unstable *in general* -- but ``M``'s R column arrives nearly
    sorted (beats are appended in time order), and NumPy's introsort coincides with a stable
    sort on nearly-sorted input. So no input this algorithm can actually produce separates
    them. ``argsort_stable`` stays because MATLAB guarantees stability and it costs nothing,
    **not** because a test proves it necessary. Nobody should later "simplify" it away
    believing the suite covers it.
    """
    cells, fs, want, _ = _unit("duplicate_consensus_r")

    got, _ = Sync_Beats(cells, fs)
    assert_fpt_equal(got, want)

    # The fixture really does create a tie -- otherwise it pins neither line.
    r_before_unique = np.concatenate([np.arange(1000, 20001, 1000), [1000]])
    assert len(np.unique(r_before_unique)) < len(r_before_unique)

    # ...and `unique` really does bite: 21 M rows, 20 beats out.
    assert got.shape[0] == 20, "the duplicate consensus row was not collapsed by unique"

    # No corpus record does this.
    assert len(np.unique(got[:, 5])) == got.shape[0]


# ================================================ Annotate_ECG_Multi, the 'QRS' path


@pytest.mark.parametrize("record", ANNOTATE_RECORDS)
def test_annotate_qrs_end_to_end(record: str) -> None:
    """★ **Gate B. ``Annotate_ECG_Multi(signal, fs, 'QRS')``, both outputs.**

    PORTING-PLAN §7's gate: "``FPT_MultiChannel`` and every ``FPT_Cell{i}`` exactly match
    MATLAB for 'QRS' on the 12-lead record". Widened to five records -- 2-lead and 12-lead,
    250 / 257 / 360 / 500 / 1000 Hz -- because the 12-lead record is precisely the one where
    B35 never fires (see E24).
    """
    g = _load(STAGE5 / f"annotate_qrs__{record}.npz")
    n_leads = int(_scalar(g, "nleads"))
    signal = np.asarray(g["signal"], dtype=np.float64)
    fs = _scalar(g, "fs")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        got_mc, got_cells = Annotate_ECG_Multi(signal, fs, "QRS")

    assert_fpt_equal(got_mc, _table(g, "MC"))
    want_cells = _cells(g, "FPT_Cell", n_leads)
    assert len(got_cells) == n_leads
    for got, want in zip(got_cells, want_cells, strict=True):
        assert_fpt_equal(got, want)


@pytest.mark.parametrize("record", ANNOTATE_RECORDS)
def test_the_second_sync_beats_is_idempotent(record: str) -> None:
    """D2. ``'QRS'`` runs ``Sync_Beats`` **twice**, and the second pass is a no-op -- measured.

    The per-lead loop at ``:124-135`` calls neither detector for ``'QRS'``, so ``:138``
    re-syncs tables ``:117`` already synced. It is tempting to call that redundant and
    optimise it away. It is **not obviously** redundant: the fabricated rows (B35) feed the
    second pass's medians, so a second pass *could* move the table.

    MATLAB banked both (``MC_single`` = the ``:117`` pass alone, ``MC`` = the real entry
    point), so this is asserted against ground truth rather than assumed. If a future record
    breaks the idempotence, that is a finding -- not a bug, and not a reason to skip the call.
    """
    g = _load(STAGE5 / f"annotate_qrs__{record}.npz")
    n_leads = int(_scalar(g, "nleads"))

    assert_fpt_equal(_table(g, "MC"), _table(g, "MC_single"))
    for k in range(1, n_leads + 1):
        assert_fpt_equal(_table(g, f"FPT_Cell_{k:02d}"), _table(g, f"single_FPT_Cell_{k:02d}"))

    # And the port reproduces the single pass too, not just the double one.
    cells = _cells(g, "in_FPT_Cell", n_leads)
    single, single_cells = Sync_Beats(cells, _scalar(g, "fs"))
    assert_fpt_equal(single, _table(g, "MC_single"))
    for k, got in enumerate(single_cells, start=1):
        assert_fpt_equal(got, _table(g, f"single_FPT_Cell_{k:02d}"))


def test_b35_fires_on_real_records_but_not_on_the_one_the_gate_named() -> None:
    """★ E24. The record PORTING-PLAN §7's gate names is the one that cannot see B35.

    §7 asks for parity "on the 12-lead record" -- ``example10s``. Measured, counting rows in
    a lead's synced table whose R peak that lead never detected:

    ======================  =========================
    record                   fabricated rows (B35)
    ======================  =========================
    ``example10s``           **0**
    ``ptbxl__..._00001_hr``  **0**
    ``mitdb__106``           2
    ``qtdb__sel104``         8
    ``incartdb__I01``        15
    ======================  =========================

    On a clean 12-lead record every lead sees every beat, so the fabrication branch never
    runs. The gate as written was satisfiable by a port that omitted it entirely. That is
    E17's lesson again -- *"we have goldens for f" and "our goldens exercise f's interesting
    branch" are different claims* -- and it is why the gate is now five records wide.
    """
    fabricated: dict[str, int] = {}
    for record in ANNOTATE_RECORDS:
        g = _load(STAGE5 / f"annotate_qrs__{record}.npz")
        n_leads = int(_scalar(g, "nleads"))
        count = 0
        for k in range(1, n_leads + 1):
            detected = set(_table(g, f"in_FPT_Cell_{k:02d}")[:, 5])
            synced = _table(g, f"FPT_Cell_{k:02d}")[:, 5]
            count += int(sum(1 for r in synced if r not in detected))
        fabricated[record] = count

    assert fabricated["example10s"] == 0, (
        "example10s now exercises B35 -- good, but E24 says it does not, and the erratum "
        "must be corrected"
    )
    assert sum(1 for v in fabricated.values() if v > 0) >= 3, (
        f"B35 fires on fewer records than measured: {fabricated}. The Tier-1 net was widened "
        "to five records precisely to catch it; if it no longer does, the widening was futile."
    )
