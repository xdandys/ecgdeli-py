"""Port of ``ECG_Processing/Annotate_ECG_Multi.m`` -- the toolbox's entry point.

Detect per lead, vote across leads, delineate per lead, vote again. **Stage 8 wires the last
of it: every one of the eight flags now runs end to end, including the default, ``'all'``.**

Two structural facts worth knowing before reading the code, because both look like
mistakes and neither is:

* **``'QRS'`` runs ``Sync_Beats`` twice.** The per-lead loop at ``:124-135`` calls neither
  detector for that flag, so its body is a complete no-op -- and ``:138`` then re-syncs
  tables that ``:117`` already synced. It is not dead work: the fabricated rows (B35) feed
  the second pass's medians, so a second pass *could* move the table. Measured across the
  five Tier-1 records it does not, and ``test_the_second_sync_beats_is_idempotent`` asserts
  that against MATLAB rather than assuming it. Do not "optimise" the second call away.
* **``addpath(genpath('../Filtering'))`` at ``:51`` has no analogue here.** It is a
  relative path resolved against MATLAB's *working directory*, not the file's, and it
  exists only so the detectors can find the filtering functions. In Python the imports do
  that. (Worth noting that from any other cwd it silently adds nothing -- which is a
  MATLAB trap, not a port one.)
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

#: `Annotate_ECG_Multi.m:89-92`. Exactly eight, and `strcmp` makes them case-sensitive.
_FLAGS = ("all", "PQRST", "QRS", "PQRS", "QRST", "P", "T", "PT")

#: `:127`. The flags that run T_Detection.
_T_FLAGS = frozenset({"all", "PQRST", "QRST", "T", "PT"})

#: `:132`. The flags that run P_Detection.
_P_FLAGS = frozenset({"all", "PQRST", "PQRS", "P", "PT"})

_N_COLUMNS = 13
_R_COLUMN = 5


def Annotate_ECG_Multi(
    signal: ArrayLike, samplerate: float, *varargin: object
) -> tuple[F64, list[F64]]:
    """``Annotate_ECG_Multi.m:49``: annotate every lead of a signal and sync them.

    Args:
        signal: samples x **leads**. A vector of either orientation is one lead (``:53-57``
            transposes a row vector).
        samplerate: Hz.
        *varargin: up to two. The first is the process flag, one of ``'all'`` (the default),
            ``'PQRST'``, ``'QRS'``, ``'PQRS'``, ``'QRST'``, ``'P'``, ``'T'``, ``'PT'``. The
            second is a pre-computed ``FPT_MultiChannel``, which routes every lead through
            ``Check_R_Peaks_Multi`` instead of ``QRS_Detection`` and **skips the first
            ``Sync_Beats``** (``:116``).

    Returns:
        ``(FPT_MultiChannel, FPT_Cell)`` -- the consensus table and one row-aligned table
        per lead.

    Raises:
        MatlabValueError: for a bad flag or a malformed supplied FPT (``:81``, ``:83``,
            ``:86``, ``:91``). MATLAB's one-argument ``error()`` gives these an **empty**
            identifier, so the message is what distinguishes them.
        MatlabIndexError: ``MATLAB:badsubscript`` for a supplied FPT with 0 rows and fewer
            than 6 columns. See B36.
    """
    sig = np.asarray(signal, dtype=np.float64)

    # `:53-62`. Leads are COLUMNS. A vector is one lead, whichever way round it came.
    if sig.ndim == 1 or 1 in sig.shape:
        noc = 1
        sig = sig.reshape(-1, 1)
    else:
        noc = sig.shape[1]

    fs = float(samplerate)  # `:64-67`, minus the type warning; Python has no int/double split.

    # `:70-87`. The varargin dispatch.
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
        # `:86`. MATLAB's message, missing word and all.
        raise MatlabValueError("", "Number of optional must not be more than 2")

    # `:89-92`.
    if process_flag not in _FLAGS:
        raise MatlabValueError("", "ECG waves to detect not recognized")

    # `:97-109`. QRS detection, or re-checking against a supplied FPT, lead by lead.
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

    # `:112-122`. Note the German spelling in both messages, and that they differ from each
    # other ("detected" vs "were detected"). Reproduced; they are what a user sees.
    if flag_empty_fpt == noc:
        warnings.warn(
            "Warning: Too little QRS komplexes detected. Returning an empty FPT table",
            UserWarning,
            stacklevel=2,
        )
        return np.zeros((0, _N_COLUMNS), dtype=np.float64), fpt_cell

    if not fpt_flag:
        # `:117`. Skipped entirely when the caller supplied an FPT.
        fpt_multichannel, fpt_cell = Sync_Beats(fpt_cell, fs)
        if fpt_multichannel.size == 0:
            warnings.warn(
                "Warning: Too little QRS komplexes were detected. Returning an empty FPT table",
                UserWarning,
                stacklevel=2,
            )
            return fpt_multichannel, fpt_cell

    # `:124-135`. T first, then P, per lead. For 'QRS' both `if`s are false for every lead,
    # so this loop does nothing at all -- which is exactly why `:138` below re-syncs tables
    # that are already synced.
    #
    # Note WHICH table T_Detection is handed: `fpt_cell[i]` AFTER `:117`'s Sync_Beats, not
    # the raw per-lead QRS_Detection output. The two differ -- Sync_Beats fabricates a
    # cross-channel median row for beats a lead missed (B35) -- so a "tidier" pipeline that
    # detected T straight off the per-lead table would silently annotate a different set of
    # beats. It is also why Stage 7's Tier-2 gate reconstructs T's input FPT from the
    # `@exit` checkpoint rather than from `QRS_Detection__exit`.
    for i in range(noc):
        if process_flag in _T_FLAGS:  # `:127`
            fpt_cell[i] = T_Detection(sig[:, i], fs, fpt_cell[i])  # `:128`
        if process_flag in _P_FLAGS:  # `:132`
            # `:133`. T and P are independent given QRS -- T reads columns 6 and 8 and writes
            # 9-12; P reads 5 and 6 and writes 1-3. Neither reads the other's output, so the
            # order inside this loop is free. It is the source's order all the same.
            #
            # B34 GOES LIVE HERE. `Sync_Beats`'s twelve `round(median(...))` reductions have
            # no `>0` mask, so a lead that found no P contributes its **0 sentinel** to the
            # cross-channel consensus and drags the median down. Latent since Stage 5, live
            # from this line. It is Stage 10's problem; it is noted so that it is not a
            # surprise when the feature arrays come out wrong.
            fpt_cell[i] = P_Detection(sig[:, i], fs, fpt_cell[i])  # `:133`

    # `:138`. Unconditional, and the second Sync_Beats of the 'QRS' path. See the module
    # docstring: this is not redundant work to be optimised away, it is the specification.
    return Sync_Beats(fpt_cell, fs)


def _validate_supplied_fpt(fpt: F64) -> None:
    """`:80-84`. PARITY(B36): broken in both directions, and both were measured.

    ``:80``'s test is ``size(FPT,2) < 13 && size(FPT,1) >= 1``. The ``&&`` means a table
    with **zero rows** never trips the size check, however narrow it is -- so a 0x3 table
    falls straight through to ``:82``'s ``FPT(:,6)`` and dies with ``MATLAB:badsubscript``
    instead of the size error that was written for it. Measured, in
    ``stage5/annotate_errors::fpt_zero_rows_narrow``.

    And ``:82``'s test is ``~all(FPT(:,6) > 0)``. ``all([])`` is **true** in MATLAB, so a
    0x13 table validates **vacuously** and sails on into the pipeline. Measured too, in
    ``::fpt_zero_rows_wide`` -- it does not throw.

    Both are replicated. A guard that rejected the empty table would be a fix, and it would
    put the port out of parity on an input a user can trivially produce (``QRS_Detection``
    returns ``[]`` on a flat lead).
    """
    if fpt.shape[1] < _N_COLUMNS and fpt.shape[0] >= 1:  # `:80`
        raise MatlabValueError("", "FPT table does not have the correct size")

    # `:82`. Reached with a 0-row table of ANY width, which is the bug.
    if fpt.shape[1] <= _R_COLUMN:
        raise MatlabIndexError("MATLAB:badsubscript", "Index in position 2 exceeds array bounds.")

    # `all([])` is true, so a 0-row table passes here. `.all()` on an empty NumPy array is
    # also True -- the two languages agree, for once, and the vacuous pass is preserved.
    if not bool((fpt[:, _R_COLUMN] > 0).all()):  # `:82`
        raise MatlabValueError("", "R peak positions in the FPT are not correct")
