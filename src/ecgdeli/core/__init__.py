"""1:1 transliteration of the ECGdeli MATLAB source.

Each module names its upstream ``.m`` file in its header; the per-function porting history
(and the original MATLAB-cased names these functions carried before R5) lives in git and in
``porting/PARITY.md``.

Rules for everything under this package, enforced by ``tests/test_architecture.py``:

* **1-based indices**, with the ``0`` ("not detected") and ``NaN`` ("detection
  failed") FPT sentinels intact. This is what every golden compares against; if
  0-based indexing leaks in, the parity gate is gone.
* **No imports from** :mod:`ecgdeli.fpt` -- the 0-based facade must never reach
  the parity-tested core.
* **No bare NumPy defaults.** ``np.round``, ``np.quantile``, ``np.std`` and
  friends have different semantics from MATLAB's. Use :mod:`ecgdeli.compat`.
"""
