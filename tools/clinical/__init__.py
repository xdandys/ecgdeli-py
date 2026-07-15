"""Clinical-validation harness (Stage 10, gate part 3).

Measures ECGdeli's delineation against the QTDB and LUDB **expert cardiologist**
annotations, rather than against MATLAB goldens -- the payoff for the bug-for-bug
fidelity policy (PORTING-PLAN.md D1, §6.5). Nothing here is imported by ``ecgdeli``;
it is dev-only tooling, and only :mod:`tools.fetch_annotations` touches ``wfdb``.
"""
