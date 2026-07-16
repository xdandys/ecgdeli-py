"""Port of ``ECG_Processing/Annotate_ECG_Multi.m`` -- the toolbox's entry point.

Detect per lead, vote across leads, delineate per lead, vote again.

Two structural facts, because both look like mistakes and neither is:

* **``'QRS'`` runs ``Sync_Beats`` twice.** The per-lead loop is a no-op for that flag, so the
  final call re-syncs already-synced tables. Not dead work: the fabricated rows (B35) feed the
  second pass's medians, so it *could* move the table (measured: it does not). Do not
  "optimise" the second call away.
* **MATLAB's ``addpath(genpath('../Filtering'))`` has no analogue here** -- it only lets the
  detectors find the filtering functions, which Python's imports already do.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike

from ecgdeli._errors import MatlabIndexError, MatlabValueError
from ecgdeli._matlab.processing.check_r_peaks_multi import Check_R_Peaks_Multi
from ecgdeli._matlab.processing.p_detection import P_Detection
from ecgdeli._matlab.processing.qrs_detection import QRS_Detection
from ecgdeli._matlab.processing.sync_beats import Sync_Beats
from ecgdeli._matlab.processing.t_detection import T_Detection
from ecgdeli.compat import F64

#: Exactly eight, and strcmp makes them case-sensitive.
_FLAGS = ("all", "PQRST", "QRS", "PQRS", "QRST", "P", "T", "PT")

#: The flags that run T_Detection.
_T_FLAGS = frozenset({"all", "PQRST", "QRST", "T", "PT"})

#: The flags that run P_Detection.
_P_FLAGS = frozenset({"all", "PQRST", "PQRS", "P", "PT"})

_N_COLUMNS = 13
_R_COLUMN = 5


def Annotate_ECG_Multi(
    signal: ArrayLike, samplerate: float, *varargin: object
) -> tuple[F64, list[F64]]:
    """Annotate every lead of a signal and sync them.

    Args:
        signal: samples x **leads**. A vector of either orientation is one lead.
        samplerate: Hz.
        *varargin: up to two. The first is the process flag, one of ``'all'`` (the default),
            ``'PQRST'``, ``'QRS'``, ``'PQRS'``, ``'QRST'``, ``'P'``, ``'T'``, ``'PT'``. The
            second is a pre-computed ``FPT_MultiChannel``, which routes every lead through
            ``Check_R_Peaks_Multi`` instead of ``QRS_Detection`` and **skips the first
            ``Sync_Beats``**.

    Returns:
        ``(FPT_MultiChannel, FPT_Cell)`` -- the consensus table and one row-aligned table
        per lead.

    Raises:
        MatlabValueError: for a bad flag or a malformed supplied FPT. MATLAB's one-argument
            ``error()`` gives these an empty identifier, so the message distinguishes them.
        MatlabIndexError: ``MATLAB:badsubscript`` for a supplied FPT with 0 rows and fewer
            than 6 columns. See B36.
    """
    sig = np.asarray(signal, dtype=np.float64)

    # Leads are COLUMNS. A vector is one lead, whichever way round it came.
    if sig.ndim == 1 or 1 in sig.shape:
        noc = 1
        sig = sig.reshape(-1, 1)
    else:
        noc = sig.shape[1]

    fs = float(samplerate)  # minus the type warning; Python has no int/double split.

    # The varargin dispatch.
    fpt_flag = False
    fpt_multichannel: F64 = np.zeros((0, _N_COLUMNS), dtype=np.float64)

    if len(varargin) == 0:
        process_flag = "all"
    elif len(varargin) == 1:
        process_flag = str(varargin[0])
    elif len(varargin) == 2:
        process_flag = str(varargin[0])
        fpt_multichannel = np.asarray(varargin[1], dtype=np.float64)
        if fpt_multichannel.ndim == 1:
            fpt_multichannel = fpt_multichannel[None, :]
        fpt_flag = True
        _validate_supplied_fpt(fpt_multichannel)
    else:
        # MATLAB's message, missing word and all.
        raise MatlabValueError("", "Number of optional must not be more than 2")

    if process_flag not in _FLAGS:
        raise MatlabValueError("", "ECG waves to detect not recognized")

    # QRS detection, or re-checking against a supplied FPT, lead by lead.
    fpt_cell: list[F64] = []
    flag_empty_fpt = 0
    for i in range(noc):
        if fpt_flag:
            table = Check_R_Peaks_Multi(sig[:, i], fs, fpt_multichannel)
        else:
            table = QRS_Detection(sig[:, i], fs)
        table = np.asarray(table, dtype=np.float64)
        if table.size == 0:
            table = np.zeros((0, _N_COLUMNS), dtype=np.float64)
            flag_empty_fpt += 1
        fpt_cell.append(table)

    # The two "too little QRS" messages differ ("detected" vs "were detected") and keep the
    # German spelling. Reproduced; they are what a user sees.
    if flag_empty_fpt == noc:
        warnings.warn(
            "Warning: Too little QRS komplexes detected. Returning an empty FPT table",
            UserWarning,
            stacklevel=2,
        )
        return np.zeros((0, _N_COLUMNS), dtype=np.float64), fpt_cell

    if not fpt_flag:
        # Skipped entirely when the caller supplied an FPT.
        fpt_multichannel, fpt_cell = Sync_Beats(fpt_cell, fs)
        if fpt_multichannel.size == 0:
            warnings.warn(
                "Warning: Too little QRS komplexes were detected. Returning an empty FPT table",
                UserWarning,
                stacklevel=2,
            )
            return fpt_multichannel, fpt_cell

    # T first, then P, per lead. For 'QRS' both `if`s are false for every lead, so this loop
    # does nothing -- which is why the call below re-syncs already-synced tables.
    #
    # Note WHICH table T_Detection is handed: `fpt_cell[i]` AFTER Sync_Beats, not the raw
    # per-lead QRS_Detection output. The two differ -- Sync_Beats fabricates a cross-channel
    # median row for beats a lead missed (B35) -- so detecting T straight off the per-lead
    # table would silently annotate a different set of beats.
    for i in range(noc):
        if process_flag in _T_FLAGS:
            fpt_cell[i] = T_Detection(sig[:, i], fs, fpt_cell[i])
        if process_flag in _P_FLAGS:
            # T and P are independent given QRS, so their order in this loop is free; it is
            # the source's order all the same.
            #
            # B34 GOES LIVE HERE. Sync_Beats's twelve `round(median(...))` reductions have no
            # `>0` mask, so a lead that found no P contributes its 0 sentinel to the consensus
            # and drags the median down. Latent until this line runs P/T detection.
            fpt_cell[i] = P_Detection(sig[:, i], fs, fpt_cell[i])

    # Unconditional, and the second Sync_Beats of the 'QRS' path. See the module docstring:
    # this is the specification, not redundant work to be optimised away.
    return Sync_Beats(fpt_cell, fs)


def _validate_supplied_fpt(fpt: F64) -> None:
    """PARITY(B36): broken in both directions, and both were measured.

    The size test is ``size(FPT,2) < 13 && size(FPT,1) >= 1``. The ``&&`` means a zero-row
    table never trips it, however narrow -- so a 0x3 table falls through to ``FPT(:,6)`` and
    dies with ``MATLAB:badsubscript`` instead of the size error written for it. And the R-peak
    test ``~all(FPT(:,6) > 0)`` passes vacuously for a 0x13 table (``all([])`` is true), so it
    sails on. Both replicated: a guard rejecting the empty table would be a fix, on an input a
    user can trivially produce (``QRS_Detection`` returns ``[]`` on a flat lead).
    """
    if fpt.shape[1] < _N_COLUMNS and fpt.shape[0] >= 1:
        raise MatlabValueError("", "FPT table does not have the correct size")

    # Reached with a 0-row table of ANY width, which is the bug.
    if fpt.shape[1] <= _R_COLUMN:
        raise MatlabIndexError("MATLAB:badsubscript", "Index in position 2 exceeds array bounds.")

    # `all([])` is true, so a 0-row table passes; `.all()` on an empty NumPy array agrees, and
    # the vacuous pass is preserved.
    if not bool((fpt[:, _R_COLUMN] > 0).all()):
        raise MatlabValueError("", "R peak positions in the FPT are not correct")
