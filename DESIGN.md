# ecgdeli-py — design

The design decisions the library is built on. These are **live**: they describe how the code works
today. The defect register is in `docs/PARITY.md`; the clinical validation is in `docs/CLINICAL.md`.

Ported from [KIT-IBT/ECGdeli](https://github.com/KIT-IBT/ECGdeli) at commit `c3738612` (2025-05-27).
That MATLAB source is not vendored — clone it separately to cross-check against the original.

---

## Decisions

- **D1 — Bug-for-bug fidelity by default; fixes behind an opt-in flag.** ECGdeli's MATLAB source
  contains dozens of real defects (the B1–B48 register). The library replicates them exactly by
  default, so every result has an objective MATLAB ground truth. Corrections live behind
  `set_fidelity("fixed")`, each individually testable with a test asserting *both* behaviours, each
  tagged in the source with a `# PARITY(Bxx):` comment. Silently "fixing" a bug would destroy the
  only numerical target the port has.

- **D3 — Faithful core, Pythonic facade.** `ecgdeli/core/` mirrors the MATLAB 1:1 — diffable
  against the source, golden-testable, 1-based, sentinels intact, and it never leaks outward.
  `ecgdeli/` is the clean surface: `annotate()`, `filter_ecg()`, an `FPT` dataclass, snake_case.

- **D4 — 0-based indices at the API; 1-based internally. The conversion is *not* a `−1` shift.**
  Python users expect `signal[fpt.r_peak]` to work, and the QTDB/LUDB expert annotations arrive
  0-based via `wfdb` — a 1-based API would force a `±1` into precisely the code whose job is to
  catch off-by-ones. See **Indexing and the FPT sentinels** below.

## Fidelity policy in practice

```python
ecgdeli.set_fidelity("matlab")   # default: bit-compatible, bugs replicated
ecgdeli.set_fidelity("fixed")    # opt-in: documented fixes applied
```

- Replicated bugs get a `# PARITY(Bxx):` comment and are **never silently corrected**.
- Each fix is a separate, flag-guarded branch with a test asserting *both* behaviours.
- `docs/PARITY.md` is the register: bug ID, MATLAB `file:line`, symptom, replication note, fix
  status. `tests/register.toml` carries the machine-checked subset the tests look up.

**Tolerances** (the project gate — `tests/conftest.py`):

- Integer sample indices (every FPT column): **exact equality**, with `0` and `NaN` compared as
  sentinels, not numbers.
- Float signals and intermediates: `rtol=1e-9, atol=1e-12`. A stage that cannot hit these documents
  why (a handful of IIR-filter paths run at `atol=1e-10`; see `docs/PARITY.md`).

## Indexing and the FPT sentinels (D4)

The FPT is **not** a plain array of indices. Every cell carries one of three states:

| State | Meaning |
|---|---|
| positive number | a valid **1-based** sample index |
| **`0`** | **not detected / stage not run** |
| **`NaN`** | detection failed for this beat (modelled, but unreachable from ECGdeli's own pipeline — only a user-supplied FPT carries it) |

`0` works as a sentinel in MATLAB **precisely because 1-based indexing makes 0 an impossible
index.** Subtracting one destroys that:

```
sample 1        →   0     ✅
"not detected"  →  -1     ☠️   (a perfectly valid NumPy index — the last sample)
```

So `signal[fpt.p_peak]` on an undetected P wave would **silently return the last sample** instead
of raising — a loud failure turned into a plausible number, in clinical code. This is routine, not
an edge case: `annotate(..., "QRS")` leaves columns 1–3 and 9–13 all zero.

Therefore:

1. **Internal (`core/`) stays 1-based `float64` N×13 with the `0`/`NaN` sentinels intact** — it
   is what every golden compares against. If 0-based leaks inward, the parity gate is gone.
2. **The conversion lives in exactly one adapter (`fpt.py`)**, with round-trip property tests and an
   in-tree negative control (a round-trip alone cannot prove the shift is correct).
3. **The facade is 0-based and missing values cannot be used as an index** — `FPT` exposes `int64`
   positions plus an explicit validity mask; `fpt.amplitudes(signal)` / `fpt.intervals(fs)` index
   safely inside and propagate `NaN`. A bare `-1` is never handed out.
4. **`fpt.to_matlab()` returns the raw 1-based N×13** for anyone cross-checking against the toolbox.

Interval/duration features are shift-invariant (differences cancel); only *absolute positions*
move, which is exactly the boundary the adapter owns.

## Architecture

```
src/ecgdeli/
  __init__.py     Pythonic facade (D3)
  api.py          annotate(), filter_ecg() — 0-based (D4)
  fpt.py          the FPT dataclass + THE single 1-based ↔ 0-based adapter
  compat.py       MATLAB-semantics layer (mround, mquantile, mdecimate, …)
  core/           1:1 transliteration — 1-based, sentinels intact, never leaks
    filtering/    isoline_correction, ecg_*_filter, notch_filter, ecg_baseline_removal
    processing/   QRS/T/P detection, sync, blanking, features
```

**Dependencies are deliberately minimal: `numpy`, `scipy`, `pywavelets`.** No scikit-learn —
`detect_p`'s 1-component PCA + `mahal` reduces in closed form to
`(s - mean(s))² / var(s, ddof=1)`. `wfdb` is a dev dependency (fetches the corpus), never imported
by the library.

## The compat landmines (why `compat.py` exists)

MATLAB and NumPy disagree in ways that return a *plausible* number instead of raising. `compat.py`
pins the MATLAB semantics; the full catalog and measured deltas are the compat-semantics table in
`docs/PARITY.md`. The ones most likely to bite a future change:

- **`decimate(x, r)` is not `x[::r]`** — it uses a length-dependent phase offset
  `nbeg = r - (r*ceil(nd/r) - nd)`, and `r == 1` is an exact passthrough (SciPy filters). Every
  500 Hz record hits `r == 1`; 1000 Hz hits `r == 2` and the naive slice shifts every R peak.
- **`mround`** ties away from zero (`round(2.5) == 3`), not banker's rounding.
- **`mquantile`** uses Hazen plotting positions and omits NaN (`quantile(1:4, .25) == 1.5`).
- **`filtfilt` pad length** comes from the trailing-zero-stripped order and is applied per SOS
  section; `zpk2sos` needs `pairing='keep_odd'` to match `zp2sos` on odd-order low-passes.

Every primitive has a golden and a test; the behaviours here are the spec, not a convenience.
