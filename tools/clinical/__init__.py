"""Clinical-validation harness.

Measures ECGdeli's delineation against the QTDB and LUDB **expert cardiologist**
annotations, rather than against MATLAB goldens -- the payoff for the bug-for-bug
fidelity policy (D1; see docs/PARITY.md). Nothing here is imported by ``ecgdeli``;
it is dev-only tooling, and only :mod:`tools.fetch_annotations` touches ``wfdb``.
"""
