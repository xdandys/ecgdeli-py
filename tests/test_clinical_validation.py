"""Stage 10, gate part 3 -- clinical validation.

Three layers, in ascending cost:

* **Offline unit tests** (always run): the annotation grammar parser and the metric
  primitives, on hand-built inputs. No network, no corpus.
* **A ±1 negative control** (always run): a one-sample shift in the compared positions
  moves the boundary error by exactly ``1000/fs`` ms. This is the guard the plan calls
  for -- gate part 3 is the one place a stray ``±1`` would be hardest to notice (D4), so
  the comparison is proven *sensitive* to one, in-tree.
* **The slow gate** (``-m slow``; skipped when ``data/ann`` is empty): runs the real
  pipeline on the fetched expert-annotated records in both fidelity modes and asserts
  R-peak detection clears a floor on LUDB and that ``fixed`` mode actually *moves* the
  T-offset error -- if it did not, B11's repair would be silently inert and this gate
  would be green for the wrong reason (the §7.1 "sabotage the gate" lesson).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from ecgdeli import Fidelity

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))

from clinical.annotations import FIDUCIALS, parse_annotation  # noqa: E402
from clinical.metrics import (  # noqa: E402
    CSE_2SD_MS,
    SCORED_FIDUCIALS,
    ErrorAccumulator,
    boundary_errors,
    match_beats,
)

ANN = REPO / "data" / "ann"
LUDB_RECORDS = sorted((ANN / "ludb").glob("*.npz")) if (ANN / "ludb").exists() else []
QTDB_RECORDS = sorted((ANN / "qtdb").glob("*.npz")) if (ANN / "qtdb").exists() else []

_COL = {name: i for i, name in enumerate(FIDUCIALS)}


# --------------------------------------------------------------------- parser (offline)


def test_parser_recovers_a_full_beat() -> None:
    """A clean ``( p ) ( N ) ( t )`` stream yields one fully-populated beat."""
    symbols = ["(", "p", ")", "(", "N", ")", "(", "t", ")"]
    samples = [10, 15, 20, 30, 35, 40, 50, 55, 60]
    table = parse_annotation(symbols, samples)
    assert table.shape == (1, 9)
    expected = {
        "p_on": 10, "p_peak": 15, "p_off": 20,
        "qrs_on": 30, "qrs_peak": 35, "qrs_off": 40,
        "t_on": 50, "t_peak": 55, "t_off": 60,
    }  # fmt: skip
    for name, val in expected.items():
        assert table[0, _COL[name]] == val


def test_parser_handles_a_missing_t_onset() -> None:
    """QTDB marks ``t )`` with no ``(`` -- T onset must come back NaN, not borrow the P's."""
    symbols = ["(", "p", ")", "(", "N", ")", "t", ")"]
    samples = [10, 15, 20, 30, 35, 40, 55, 60]
    table = parse_annotation(symbols, samples)
    assert np.isnan(table[0, _COL["t_on"]])
    assert table[0, _COL["t_peak"]] == 55
    assert table[0, _COL["t_off"]] == 60


def test_parser_groups_two_beats_and_assigns_p_and_t_by_position() -> None:
    symbols = ["(", "N", ")", "(", "t", ")", "(", "p", ")", "(", "N", ")"]
    samples = [30, 35, 40, 50, 55, 60, 90, 95, 100, 130, 135, 140]
    table = parse_annotation(symbols, samples)
    assert table.shape == (2, 9)
    # Beat 0: QRS@35, its T@55, no P before it.
    assert table[0, _COL["qrs_peak"]] == 35
    assert table[0, _COL["t_peak"]] == 55
    assert np.isnan(table[0, _COL["p_peak"]])
    # Beat 1: QRS@135, the P@95 that precedes it, no T after it.
    assert table[1, _COL["qrs_peak"]] == 135
    assert table[1, _COL["p_peak"]] == 95
    assert np.isnan(table[1, _COL["t_peak"]])


def test_parser_keeps_only_the_requested_channel() -> None:
    symbols = ["(", "N", ")", "(", "N", ")"]
    samples = [10, 15, 20, 110, 115, 120]
    chan = [0, 0, 0, 1, 1, 1]
    only0 = parse_annotation(symbols, samples, chan, keep_chan=0)
    assert only0.shape == (1, 9)
    assert only0[0, _COL["qrs_peak"]] == 15


# --------------------------------------------------------------------- metrics (offline)


def test_match_beats_counts_tp_fn_fp() -> None:
    fs = 100.0  # 1 sample = 10 ms; window 150 ms = 15 samples
    ref = [100.0, 200.0, 300.0]
    # 101/199 match; 300 is missed (no detection near it) -> FN; 150 is spurious but
    # within 1.5*RR of a reference -> FP.
    det = [101.0, 150.0, 199.0]
    matched, counts = match_beats(ref, det, fs)
    assert counts.tp == 2
    assert counts.fn == 1
    assert counts.fp == 1
    assert matched.shape == (2, 2)


def test_match_beats_ignores_detections_in_unannotated_gaps() -> None:
    """A detection far from every reference beat is neither TP nor FP (QTDB gaps)."""
    fs = 100.0
    ref = [100.0, 200.0, 300.0]  # median RR 100 -> eval radius 150 samples
    det = [100.0, 200.0, 300.0, 5000.0]  # 5000 is 4700 away -> dropped
    _matched, counts = match_beats(ref, det, fs)
    assert (counts.tp, counts.fn, counts.fp) == (3, 0, 0)


def test_boundary_error_is_signed_detected_minus_reference() -> None:
    fs = 500.0  # 1 sample = 2 ms
    ref_table = np.full((2, 9), np.nan)
    ref_table[:, _COL["qrs_peak"]] = [1000.0, 2000.0]
    ref_table[:, _COL["t_off"]] = [1100.0, 2100.0]
    matched = np.array([[0, 0], [1, 1]], dtype=np.int64)
    det = {f: np.array([np.nan, np.nan]) for f in SCORED_FIDUCIALS}
    det["t_off"] = np.array([1105.0, 2098.0])  # +5 and -2 samples
    acc = boundary_errors(matched, ref_table, det, {"t_off": _COL["t_off"]}, fs)
    s = acc.summary("t_off")
    assert s["n"] == 2
    # errors: +5 samples = +10 ms, -2 samples = -4 ms -> mean +3 ms.
    assert s["mean"] == pytest.approx(3.0)


def test_a_one_sample_shift_is_visible_in_the_boundary_error() -> None:
    """D4 negative control: the comparison must *catch* a stray ±1, never absorb it.

    Perfect agreement gives zero error; nudging the detected side by one sample must
    move the mean by exactly ``1000/fs`` ms. If it did not, a ±1 slipped into the
    comparison path would hide -- which is the failure gate part 3 exists to prevent.
    """
    fs = 250.0
    ref_table = np.full((3, 9), np.nan)
    ref_table[:, _COL["qrs_off"]] = [500.0, 900.0, 1300.0]
    matched = np.array([[0, 0], [1, 1], [2, 2]], dtype=np.int64)

    exact = {f: np.full(3, np.nan) for f in SCORED_FIDUCIALS}
    exact["qrs_off"] = ref_table[:, _COL["qrs_off"]].copy()
    acc0 = boundary_errors(matched, ref_table, exact, {"qrs_off": _COL["qrs_off"]}, fs)
    assert acc0.summary("qrs_off")["mean"] == pytest.approx(0.0)

    shifted = {f: v.copy() for f, v in exact.items()}
    shifted["qrs_off"] = shifted["qrs_off"] + 1.0
    acc1 = boundary_errors(matched, ref_table, shifted, {"qrs_off": _COL["qrs_off"]}, fs)
    assert acc1.summary("qrs_off")["mean"] == pytest.approx(1000.0 / fs)


# ------------------------------------------------------------------------- slow gate


def _score_records(
    records: list[Path], db: str, mode: Fidelity
) -> tuple[int, int, int, ErrorAccumulator]:
    import ecgdeli
    from clinical_validation import _REF_COLUMNS, _det_samples, run_pipeline
    from ecgdeli.fpt import Wave

    tp = fn = fp = 0
    acc = ErrorAccumulator()
    for path in records:
        with np.load(path, allow_pickle=False) as d:
            fs = float(d["fs"])
            leads = [str(x) for x in d["leads"]]
            chans = [int(c) for c in d["chans"]]
            ref_tables = {lead: d[f"ann__{lead}"] for lead in leads}
        signal = np.load(REPO / "data" / "raw" / db / f"{path.stem}.npy")
        with ecgdeli.fidelity(mode):
            _consensus, per_lead = run_pipeline(signal, fs)
        for lead, chan in zip(leads, chans, strict=True):
            if chan >= len(per_lead):
                continue
            fpt = per_lead[chan]
            ref = ref_tables[lead]
            matched, counts = match_beats(ref[:, _COL["qrs_peak"]], fpt.samples[:, Wave.R_PEAK], fs)
            tp += counts.tp
            fn += counts.fn
            fp += counts.fp
            errs = boundary_errors(matched, ref, _det_samples(fpt), _REF_COLUMNS, fs)
            acc.extend(errs)
    return tp, fn, fp, acc


@pytest.mark.slow
@pytest.mark.skipif(not LUDB_RECORDS, reason="run `make annotations` to fetch expert annotations")
def test_ludb_rpeak_detection_clears_the_floor() -> None:
    """On LUDB (dense per-lead reference) R-peak Se and PPV must be high in both modes."""
    sample = LUDB_RECORDS[:15]
    for mode in ("matlab", "fixed"):
        tp, fn, fp, _acc = _score_records(sample, "ludb", mode)
        se = tp / (tp + fn)
        ppv = tp / (tp + fp)
        assert se >= 0.95, f"{mode}: LUDB R-peak sensitivity {se:.3f} below floor"
        assert ppv >= 0.90, f"{mode}: LUDB R-peak PPV {ppv:.3f} below floor"


@pytest.mark.slow
@pytest.mark.skipif(not LUDB_RECORDS, reason="run `make annotations` to fetch expert annotations")
def test_boundary_errors_are_finite_for_every_cse_fiducial() -> None:
    _tp, _fn, _fp, acc = _score_records(LUDB_RECORDS[:15], "ludb", "matlab")
    for fiducial in CSE_2SD_MS:
        s = acc.summary(fiducial)
        assert s["n"] > 0, f"no {fiducial} errors accumulated"
        assert np.isfinite(s["mean"]) and np.isfinite(s["sd"])


@pytest.mark.slow
@pytest.mark.skipif(not LUDB_RECORDS, reason="run `make annotations` to fetch expert annotations")
def test_fixed_mode_moves_the_t_offset_error() -> None:
    """The B11/B9 tripwire: ``fixed`` must change the pooled T-offset error.

    If ``matlab`` and ``fixed`` produced identical T offsets, the whole point of
    reporting both modes (§6.5) would be moot and B11's repair would be inert. This
    fails loudly if a future change silently unhooks the fixed arm from the pipeline.
    """
    sample = LUDB_RECORDS[:15]
    _t, _f, _p, acc_m = _score_records(sample, "ludb", "matlab")
    _t, _f, _p, acc_x = _score_records(sample, "ludb", "fixed")
    mean_m = acc_m.summary("t_off")["mean"]
    mean_x = acc_x.summary("t_off")["mean"]
    assert abs(mean_m - mean_x) > 0.5, (
        f"fixed mode did not move the T-offset error (matlab {mean_m:.2f} ms, "
        f"fixed {mean_x:.2f} ms) -- B11's repair looks inert"
    )
