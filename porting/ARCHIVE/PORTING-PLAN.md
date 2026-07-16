# Staged Porting Plan (archived)

> **Archived at refactor stage R2 (2026-07-16).** The port (Stages 0–12) is complete and
> validated; this is the finished roadmap, kept for reference. The **live** design decisions
> (D1/D3/D4, the fidelity policy, the sentinel/indexing rationale, the architecture) now live in
> `DESIGN.md`. The defect register is `porting/PARITY.md`; the per-stage findings are
> `porting/ARCHIVE/PARITY-stages.md`. Nothing here is load-bearing for the code.

---

# ECGdeli → Python: Staged Porting Plan

**Status:** ✅ **COMPLETE — all Stages 0–12 done (v0.9.0).** Stage 10's three gates — parity,
coverage, and clinical validation — are all green; Stage 11's `Get_P_Morphology` is exact vs
MATLAB on 749 beat-leads across five sample rates; and Stage 12 shipped the 0-based public API
(`annotate()` / `filter_ecg()` / the `FPT` dataclass), finalized the docs, machine-enforced the
coverage gate, and reproduced the example's figures — no `±1` anywhere. Every one of
`Annotate_ECG_Multi`'s eight flags runs end to end, the full `Annotate_ExampleECG.m`
pipeline (filter → annotate → the two feature functions) is reproduced bit-for-bit on the
bundled example and across the 218-record corpus, and the delineation is validated against the
QTDB + LUDB cardiologist annotations (`porting/CLINICAL.md`). PyPI publish and a port-specific
repository URL are deliberately deferred (no public repo yet).

**Target:** `ecgdeli-py` — a faithful, numerically validated Python port of
[ECGdeli](https://github.com/KIT-IBT/ECGdeli) (KIT-IBT), MATLAB ECG delineation toolbox.
**Source of truth:** `porting/original/` (git submodule), ~4,800 LOC of MATLAB across 26 files.

> **`porting/PARITY.md` is the authoritative living register.** Full per-stage findings, the
> bug register (B1–B48, with replication status and measured `MException` identifiers), every
> erratum (E6–E40), and the Gate C sabotage matrices live there. This file is the **plan** —
> the roadmap, the locked decisions, and the reference a future session needs to execute the
> remaining stages. It is deliberately kept lean; do not re-narrate finished work here.

---

## 0. Progress log

**This file is the progress tracker.** Every stage in §7 ends with a gate; when a gate goes
green, record it here *in the same session* — stage, date, closing commit — and mark the §7
heading `✅ DONE`. Put the detail (what the stage found, deviations, `MException`s) in
`porting/PARITY.md`, not here.

| Stage | Status | Closed | Commit | Note |
|---|---|---|---|---|
| **0** — Skeleton & MATLAB golden harness | ✅ **DONE** | 2026-07-13 | `6871794` | Harness gates G-instr-1/2/3 green (insert-only, inert, self-resolving). Compat/FIR-tap/crash/filtering goldens banked. |
| **1** — `compat.py` ★ | ✅ **DONE** | 2026-07-13 | `bd11907` | 16 primitives, all golden-tested. Bare-numpy-default guard (`test_no_bare_numpy_defaults`) live. |
| **2** — `filtering/` | ✅ **DONE** | 2026-07-13 | `fbb39bf` | 6 functions × 3 branches × 5 rates × 12 leads, worst residual 7.0e-13 — no tolerance deviation. |
| **3** — FPT model + adapter + helpers ★ | ✅ **DONE** | 2026-07-14 | `4aac3cd` | `fpt.py` + the single 1-based↔0-based adapter, 4 helpers, first `fixed` branches (B3, B6). |
| **4** — `QRS_Detection` + `Check_R_Peaks_Multi` ★ | ✅ **DONE** | 2026-07-14 | `957f0ba` | R peaks (cols 4–8) exact on 218 records × 12 leads × 5 rates. Deep checkpoint sweep banked (57,923 files, 10 GB). |
| **5** — `Sync_Beats` + `Sync_Channels` + QRS e2e | ✅ **DONE** | 2026-07-14 | `74b9c5e` | `Sync_Beats` exact on 218 records (fed MATLAB's own FPTs); `Annotate_ECG_Multi(…,'QRS')` e2e on Tier-1. |
| **6** — `Remove_PQRS/QRST/QRS_single` | ✅ **DONE** | 2026-07-14 | `c49cdbd` | Blanking exact on 1849 corpus lead-records (`perc` bit-exact; signals ≤2.2e-16). |
| **7** — `T_Detection` ★ | ✅ **DONE** | 2026-07-14 | `7f4de91` | 8 checkpoints exact on 1849 leads (`signal`/`Dx` at `atol=1e-10`); `'QRST'` e2e. Broad Tier-3 sweep done. |
| **8** — `P_Detection` ★ | ✅ **DONE** | 2026-07-14 | `2c190ef` | 1828/1849 exact; the 21 that differ are all measured 1-ULP near-ties, pinned exactly (E37). `'all'` runs e2e. |
| **9** — `Check_T_Wave` + `Create_Template` | ✅ **DONE** | 2026-07-15 | `10c838a` | Both corpus-exact on 436 lead-records (Check_T_Wave FPT cols 9–12; Create_Template ×3 forms). B8/B14/B20/B21/B22 handled; B20 corpus-blind (synthetic fixture), B21+`randn` dead/untestable. Gate C banked. |
| **10** — Features + full pipeline parity ★★ | ✅ **DONE** | 2026-07-15 | `d6cf1ef` | Both feature fns corpus-exact (222 fixtures); full example pipeline reproduced from raw + across corpus (16 near-tie records pinned, E37/E38). B25 `fixed` arm landed; B34/B35 live+tested; Gate C banked; 93% branch cov. **Clinical validation (part 3) done** — all 305 QTDB+LUDB records scored vs experts in both modes (`CLINICAL.md`); R-peak Se 99.8%/PPV ~100% on LUDB; `fixed` improves QRS/T boundary error (vindicates B9/B11), degrades P (flagged). No MATLAB. |
| **11** — `Get_P_Morphology` | ✅ **DONE** | 2026-07-15 | `8a9616d` | Exact vs MATLAB on 749 beat-leads × 5 rates (`PMorph` integer-exact, `Peaks` ≤1e-9); labels span `{-3..3}`. `mfindpeaks_opts` (prom/width/dist/sort, relerr 0.0), pinned FIR taps shipped + B27 `fixed` arm, FIR `filtfilt` golden-pinned. `:173` crash proved unreachable (`|` short-circuits in `if`). |
| **12** — Public API, docs, release | ✅ **DONE** | 2026-07-16 | `110d481` | 0-based facade (`cfe5972`, bit-identical to raw `_matlab`, max\|Δ\|=0) + docs/coverage-gate/`0.9.0` metadata. Gate green: ruff/format/`mypy --strict` clean, 682 passed, cov 94% (`fail_under=90`), example reproduces figures no `±1`, `check-size` OK. PyPI + port repo URL deferred. |

### Deadline-bound golden generation — ✅ COMPLETE

The only work that could **permanently** cost the project its ground truth was the MATLAB
golden generation, which must finish before the **R2026a trial expires 2026-08-03**. **As of
2026-07-14 it is all banked and nothing is outstanding:**

- `make goldens-deep` — 219 records × 12 leads, 57,923 files / 10 GB (Stage 4).
- `make goldens-broad` — Tier-3 sweep across all eight databases, 218/218 records (Stage 7).
- `gen_stage6_goldens` / `gen_stage7_goldens` / stage-8 synthetic fixtures — the blind branches,
  crash paths, and MATLAB scalar semantics no corpus record reaches.

After 2026-08-03 nothing in `tools/matlab/` can be re-run. **Stages 9–12 must still ask, per
output and per *branch*, what they need from MATLAB and buy it before the deadline** — see E28
(a checkpoint banks whatever a variable held *when it fired*, so audit per variable, not per
function) and §7.1.

---

## 1. Decisions (locked)

| # | Decision | Rationale |
|---|---|---|
| **D1** | **Bug-for-bug fidelity by default; fixes behind an opt-in flag.** | The MATLAB source contains ~26 real defects (see §10). Replicating them exactly means *every stage has an objective pass/fail gate* — a MATLAB golden. Fixes live behind `strict_matlab=False` and are individually documented. Without this we lose the numerical target and validation degenerates into eyeballing plots. |
| **D2** | **Scope = everything runnable.** | Full `Filtering/` + `ECG_Processing/`. The two genuinely broken functions (`Sync_Channels`, `Create_Template`) are ported last, with their brokenness documented and reproduced. |
| **D3** | **Faithful core + Pythonic facade.** | `ecgdeli/_matlab/` mirrors the MATLAB 1:1 (diffable against source, golden-testable). `ecgdeli/` exposes a clean API: `annotate()`, an `FPT` dataclass, snake_case. |
| **D4** | **0-based indices at the API; 1-based internally. The conversion is *not* a `−1` shift.** | Python users expect `signal[fpt.r_peak]` to work — a 1-based API forces a `−1` into every call site, and eventually someone forgets, producing a silent one-sample error in clinical code. It also aligns with `wfdb`, which hands us the QTDB/LUDB expert annotations **0-based** (§6.5) — a 1-based API would mean inserting a `±1` into precisely the code whose job is to detect off-by-one errors. **But `0` is ECGdeli's "not detected" sentinel, and it only works because 1-based indexing makes 0 an impossible index — the naive shift destroys that.** See §4.1. |

---

## 2. What we already proved (empirical, this machine)

Before planning, the riskiest numerical assumptions were tested against the local MATLAB (**R2026a trial**) using the bundled PTB signal (`s0273lre_signal.mat`, 115200 × 12 @ 1000 Hz). **These are measured results, not estimates.**

| Question | Result | Consequence |
|---|---|---|
| Can Python reproduce `Isoline_Correction`? | **max\|Δ\| = 2.2e-16** | ✅ Exact. Requires a hand-rolled `matlab_hist` (right-closed bins; `np.histogram` is left-closed). |
| Can Python reproduce the full `ECG_High_Low_Filter` cascade (butter→zp2sos→per-section filtfilt→isoline, ×2)? | **max\|Δ\| = 8.9e-13** on the real 12-lead record (signal RMS 0.139) | ✅ The filtering foundation is bit-close. ~~`scipy.signal.zpk2sos` produces the **identical section ordering and coefficients** as MATLAB `zp2sos` for every filter ECGdeli uses.~~ **FALSE for the low-pass — see Erratum E9.** SciPy's default pairing splits the zeros differently; use `pairing='keep_odd'`. `filtfilt` needs `padtype='odd', padlen=3*(max(len(b),len(a))-1)` — **where the lengths are taken with trailing zeros stripped. See Erratum E6/E7: omitting the strip costs ~1e-1, not 1e-13.** |
| Can `pywt` reproduce MATLAB's bidirectional Haar SWT detail `Dx` (the heart of QRS detection)? | **max\|Δ\| = 6.2e-15** | ✅ Exact. Recipe: `pywt.swt(x, wav, level=L, trim_approx=False, norm=False)`, which returns **coarsest-first** — MATLAB's `swd(k,:)` is `coeffs[L-k][1]`. |
| `decimate(x, 1)` — does MATLAB filter? | **MATLAB: exact passthrough (Δ = 0). scipy: filters (Δ = 1.1e-2).** | ⚠️ **Landmine.** `QRS_Detection` computes `r = floor(fs/400)`, so **every 500 Hz record hits `r == 1`**. `scipy.signal.decimate(x,1)` corrupts the signal. Must special-case `r == 1 → return x`. |
| `decimate(x, r)` for `r > 1` — which samples are kept? | **Not `y[::r]`.** MATLAB starts at `nbeg = r - (r·ceil(nd/r) - nd)` — a **length-dependent** phase offset. | ⚠️ **The second landmine, and the worse one — see Erratum E6.** `fs = 1000` → `r = 2` → `nbeg = 2`, so the naive slice shifts **every R peak by one sample**. `nbeg` is 1 for some `(nd, r)` pairs, so the naive slice is *intermittently* correct and the bug hides. |
| `round` | MATLAB `round(2.5)=3`; `np.round(2.5)=2.0` | ⚠️ Half-**away-from-zero** vs banker's. Used ~60× for sample windows, and `.5` occurs *constantly* (e.g. `round((Bound_A+Bound_B)/2)`, `round(median(...))` over an even count). |
| `quantile` | MATLAB = **Hazen** (`quantile(1:4,0.25) = 1.5`); numpy default gives `1.75` | ⚠️ Use `np.quantile(..., method='hazen')` — matches exactly, including end-clamping. Used ~30× as a threshold. Also **omits NaN** → use `nanquantile`. |
| Is the Image Processing Toolbox available? (`fspecial`, `padarray` — needed by `P_Detection`, `Notch_Filter`, `Get_P_Morphology`) | **Yes — installed.** And the intended Python `fspecial('gaussian')` formula was checked against real IPT: **Δ = 0.000e+00, bit-exact.** | ✅ No shims needed; goldens for all three are directly obtainable, and the Python reimplementation is already validated against ground truth. |

**Verified toolboxes present:** Signal, Statistics & ML, Wavelet, Curve Fitting, DSP System, **Image Processing**, Optimization, Symbolic. Every toolbox ECGdeli depends on is available.

**Bottom line: the port is achievable at ~1e-12 signal fidelity and exact integer-index fidelity.** No blocking unknowns remain.

### Randomness

Grep-verified across all 26 `.m` files: **exactly one** stochastic call — `Create_Template.m:136` `randn(...)`, on an early-return warning path, in a function nothing else calls. **No `kmeans`, no `rng`, no `rand` anywhere on any live path.** The entire delineation pipeline is deterministic, so golden-file validation is fully sound.

---

## 3. Architecture

```
ecgdeli-py/
├── pyproject.toml              # uv-managed, hatchling backend, src layout
├── uv.lock                     # committed
├── src/ecgdeli/
│   ├── __init__.py             #  ← Pythonic facade (D3)
│   ├── api.py                  #  annotate(), filter_ecg()  — 0-based (D4)
│   ├── fpt.py                  #  ★ FPT dataclass + THE 1-based <-> 0-based adapter (§4.1)
│   ├── compat.py               #  ★ MATLAB-semantics layer (see Stage 1)
│   ├── _matlab/                #  1:1 transliteration — 1-based, sentinels intact, never leaks
│   │   ├── filtering/          #    Isoline_Correction, ECG_*_Filter, Notch, Baseline
│   │   └── processing/         #    QRS/T/P detection, sync, blanking, features
│   └── py.typed
├── tests/
│   ├── goldens/                #  Tier 1: committed .npz, <1 MiB (§6.3)
│   │   └── full/               #  Tier 2: gitignored, generated locally
│   ├── ATTRIBUTION.md          #  per-snippet source + citation (ODC-BY / CC-BY)
│   └── test_*.py
├── data/                       #  gitignored — Tier 2 corpus from PhysioNet
├── tools/
│   ├── corpus.toml             #  pinned record IDs + SHA-256 per file
│   ├── fetch_corpus.py         #  wfdb downloader (dev dep only)
│   ├── make_snippets.py        #  cuts the Tier-1 snippets
│   └── matlab/
│       ├── gen_goldens.m       #  dumps every checkpoint to .mat
│       └── mat2npz.py
└── porting/
    ├── PORTING-PLAN.md         #  this file
    ├── PARITY.md               #  bug register + deviation log (living)
    └── original/               #  MATLAB submodule
```

**Dependencies (deliberately minimal):** `numpy`, `scipy`, `pywavelets`. **No scikit-learn** — `P_Detection`'s `pca(...,'NumComponents',1)` + `mahal(score,score)` reduces in closed form to `(s - mean(s))² / var(s, ddof=1)` (verified), and the 1-component score is a plain SVD.

**Tooling:** `uv` (project + lock + venv), `ruff` (lint + format), `mypy --strict`, `pytest` + `pytest-cov`, `pre-commit`, GitHub Actions CI (3.11/3.12/3.13). `wfdb` is a **dev dependency only** — used to fetch the corpus, never imported by `ecgdeli` itself.

---

## 4. Fidelity policy (D1) in practice

Every ported function takes an implicit module-level mode:

```python
ecgdeli.set_fidelity("matlab")   # default: bit-compatible, bugs replicated
ecgdeli.set_fidelity("fixed")    # opt-in: documented fixes applied
```

Rules:
- Replicated bugs get a `# PARITY(Bxx):` comment naming the register entry, and are **never silently corrected**.
- Each fix is a separate, individually-testable branch guarded by the flag, with a test asserting *both* behaviours.
- `porting/PARITY.md` is the living register: bug ID, MATLAB `file:line`, symptom, replication note, fix status.

**Tolerances:**
- Integer sample indices (all FPT columns): **exact equality**.
- Float signals / intermediates: `rtol=1e-9, atol=1e-12`.
- Any stage that cannot hit these documents why, in `PARITY.md`, before moving on.

### 4.1 Indexing and the FPT sentinels (D4)

**The FPT is not an array of indices.** Every cell carries one of *three* states, all three confirmed in the source:

| State | Meaning | Evidence |
|---|---|---|
| positive number | a valid **1-based** sample index | — |
| **`0`** | **not detected / stage not run** | `Check_Position_ECG_Waves.m:51` tests `sum(FPT,1)>0`; `ExtractAmplitudeFeaturesFromFPT.m:50` clamps `<=0 → 1`; `ExtractIntervalFeaturesFromFPT.m:63` maps `<5 → NaN` |
| **`NaN`** | **detection failed for this beat** — ⚠️ **but see E18: this state is *unreachable* from ECGdeli's own pipeline.** | `T_Detection.m:393-394` initialises `TON_vector`/`TOFF_vector` to `nan(...)` and writes them into columns 10 and 12 at `:518-520`. ~~Beats whose refinement window overran carry NaN.~~ **They do not** — `:419` catches exactly that case and writes a 75 ms fallback, and every branch below it assigns. Measured: **0 of 218 corpus records** produce a NaN FPT cell. The state is still modelled (a user-supplied FPT can carry it), but only synthetic tables validate it. |

`0` works as a sentinel in MATLAB **precisely because 1-based indexing makes 0 an impossible index.** Subtracting one destroys that property:

```
sample 1        →   0     ✅
"not detected"  →  -1     ☠️
```

…and `-1` is a perfectly valid NumPy index. So `signal[fpt.p_peak]` on an undetected P wave would **silently return the last sample of the recording** instead of raising — a loud failure converted into a plausible-looking number. This is not an edge case: run `annotate(..., "QRS")` and columns 1–3 and 9–13 are *all* zero.

**Therefore:**

1. **Internal (`_matlab/`) stays 1-based `float64` N×13, with the `0` and `NaN` sentinels intact.** Non-negotiable — it is what every golden compares against. If 0-based leaks inward, the parity gate is gone.
2. **The conversion lives in exactly one adapter** (`fpt.py`), with round-trip property tests (`to_matlab(to_python(x)) == x`, including sentinel cells). One place to get right; one place to look when it's wrong. **⚠️ The round-trip alone cannot prove the shift is correct — see E14; it needs three tests plus an in-tree negative control.**
3. **The facade is 0-based, and missing values are represented so they cannot be used as an index.** `FPT` exposes `int64` position arrays plus an explicit validity mask; the accessors people actually reach for — `fpt.amplitudes(signal)`, `fpt.intervals(fs)` — index safely inside and propagate `NaN` for missing beats. A bare `-1` is never handed out.
4. **`fpt.to_matlab()` is retained**, returning the raw 1-based N×13, for anyone cross-checking against the original toolbox or a published FPT. It is free and it is the escape hatch.

**Blast radius:** narrower than it looks. All interval/duration features are **shift-invariant** (differences cancel), so §7 Stage 10's feature arrays are unaffected. Only *absolute positions* move — exactly the boundary the adapter owns.

---

## 5. Golden-file strategy

**Generation.** `tools/matlab/gen_goldens.m` runs the MATLAB pipeline and dumps **every checkpoint** (not just final outputs) to `.mat -v7`. `mat2npz.py` converts to compressed `.npz`. **Every §5 checkpoint requires instrumenting the MATLAB source — all three detectors return only `FPT` (E5); `tools/matlab/instrument.py` and the three G-instr gates exist for this.**

**Checkpoints to dump** (these are the debugging seams — they let a failing stage be bisected in minutes rather than hours):

- *Filtering:* `offset` per lead, signal after HP, after LP, after baseline removal, after notch.
- *QRS:* decimated signal, `Dx` (post-`std`, post-clip), `Bound_A/Bound_B` per `(j,H)`, `R_Cell{1..3}`, `R_Synced`, final FPT.
- *T:* `intervalSigmoid`, filtered signal, `Dx` (all levels), `TPOS_vector`, `isoPosition`, `T_type`, `MP`/`SP`, `TPEAK_vector`, `TON/TOFF_vector`.
- *P:* `replaced_signal`, `ant`, `sum_sig`, `all_wt_max` per beat, `segments_pos`, `meansegments_pos`, `thresh_plus/minus`.

**Test corpus.** See §6 — real ECG data from PhysioNet, plus synthetic edge cases.

**Size management.** Full-record goldens are ~11 MB *per array* — far too large for git. The two-tier scheme in §6.3 keeps the committed footprint small while the real confidence comes from a large, gitignored, locally-generated Tier 2.

---

## 6. Test corpus: real-world ECG data

The bundled PTB record alone is nowhere near enough — it is one patient, one sample rate, one morphology. The corpus has to do **three distinct jobs**, and conflating them is how test suites end up green and wrong:

1. **Parity** — is Python bit-identical to MATLAB? Any signal serves; the MATLAB golden is the reference. Diversity here buys *branch* coverage, not correctness.
2. **Clinical correctness** — does the delineation actually match what a cardiologist marks? This needs expert-annotated databases, and it is the only thing that can tell us whether the `fixed` mode is genuinely better or merely different (§6.5).
3. **Branch coverage** — deliberately exercise every arm of ECGdeli's decision cascades (§6.2).

### 6.1 Databases

All eight are **open-access** on PhysioNet (ODC-BY 1.0 / CC-BY 4.0 — no credentialing, attribution required, redistribution permitted). **Every one below was verified downloadable** via `wfdb.rdrecord(rec, pn_dir=...)` while writing this plan.

| Database | `pn_dir` | Content | fs | Why it's in the corpus |
|---|---|---|---|---|
| **PTB Diagnostic** | `ptbdb/patientNNN` | 549 rec, 15-lead (12 + Frank) | **1000 Hz** | Source of ECGdeli's own example. Exercises `decimate` at `r = 2`. |
| **PTB-XL** ★ | `ptb-xl/1.0.3/records500/…` | 21,799 rec × 10 s, 12-lead, **diagnostic labels** (NORM / MI / STTC / CD / HYP) | **500 Hz** | The **`decimate(r=1)` landmine** rate, and the best diversity source by a wide margin — the labels let us *select* records that hit a specific ECGdeli branch instead of hoping to stumble into it. |
| **LUDB** ★ | `ludb/1.0.1/data` | 200 rec × 10 s, 12-lead, **full P/QRS/T delineation by cardiologists, annotated per lead** | **500 Hz** | Delineation ground truth on **12-lead**. ~15 MB entire. |
| **QT Database** ★ | `qtdb` | 105 rec, 2-lead, **manual expert P/QRS/T boundary annotations** | **250 Hz** | The classic delineation benchmark. Also a different wavelet level (`x = 3`). |
| **MIT-BIH Arrhythmia** | `mitdb` | 48 rec × 30 min, 2-lead, beat labels | **360 Hz** | Arrhythmia: PVCs, bigeminy, pauses. No decimation (360 < 400) — a distinct code path. |
| **INCART** | `incartdb` | 75 rec × 30 min, 12-lead | **257 Hz** | A deliberately *awkward* rate: odd-`fs` window arithmetic is exactly where `mround` bugs hide. |
| **European ST-T** | `edb` | 90 rec × 2 h, 2-lead | **250 Hz** | ST shifts and **T-wave morphology change** → the `T_type` polarity vote and the biphasic-T cascade. |
| **MIT-BIH Noise Stress** | `nstdb` | records + calibrated noise (EM / MA / BW) | 360 Hz | Filtering robustness and baseline wander. |

Between them these cover **250, 257, 360, 500 and 1000 Hz natively** — every wavelet-level branch and both `decimate` paths, without relying on resampling.

### 6.2 Morphology → branch coverage matrix

The point of the corpus is to hit branches. This maps each one to data that actually triggers it:

| ECGdeli branch | Trigger morphology | Where to get it |
|---|---|---|
| `R_type = -1` (negative QRS) | dominant negative deflection | **aVR in every 12-lead record** — free; also V1 |
| Biphasic QRS (`biph_crit = 2/5`) | R/S transition zone | V2–V3 in most 12-lead records |
| "M"/"W" QRS (`w_crit = 9/10`) | RSR′, notched QRS | **PTB-XL `CD`** (bundle branch block) |
| `T_type < 0` (negative T) | inverted T | aVR (free); **PTB-XL `MI` / `STTC`** |
| Biphasic-T branch (the `lvl-1` corroboration test) | biphasic T | **EDB**; PTB-XL `STTC` |
| P_Detection degenerate (absent/flat P) | atrial fibrillation | **PTB-XL AFIB**; MITDB 201, 202, 203, 219, 221 |
| `Check_Small_RR`; Poincaré normal-beat rejection | PVCs, bigeminy | **MITDB** 106, 119, 200, 203, 208, 233 |
| "Isolated beat" T window (`RR ≥ 1.9 × min RR`) | long pauses, AV block | MITDB 231, 232; PTB-XL `CD` |
| `Check_R_Peaks_Multi` (FPT-supplied path) | — | any record, called with a precomputed FPT |
| Filtering `Gauss` / `Smooth` branches | — | any record (a parameter, not a morphology) |
| Baseline wander, EM/MA noise | — | **NSTDB** |
| **B15**: `Dx(...,5)` crash below 224 Hz | — | any record resampled to 200 Hz |
| **B7**: `rms_Dx_base` undefined for signals < 4 s | — | synthetic |
| `all(abs(signal) < eps)` early return | flat lead | synthetic, plus real dead leads |
| Single-beat / two-beat FPT (**B3**, **B7** guards) | — | synthetic |

**Coverage gate (Stage 10):** ≥90% *branch* coverage on `src/ecgdeli/_matlab/processing/`. Anything uncovered must be either (a) documented in `PARITY.md` as genuinely unreachable MATLAB dead code — several are, e.g. **B14**, **B24** — or (b) given a record or synthetic case here. "Uncovered and unexplained" is not an acceptable end state.

### 6.3 Repo footprint — the tier split

Two tiers, with a hard split.

**Tier 1 — committed.** Runs in CI on every push. ~10–12 curated **5-second snippets** stored as **int16 raw ADC + gain/offset** (WFDB's native representation — lossless and 4× smaller than float64); their **FPT goldens** (integer N×13); **single-lead** intermediate-signal goldens (`Dx`, filtered signals, `TPOS`, `isoPosition`, …); and compat-layer goldens. Committed intermediates are single-lead only — it is the *12-lead* intermediates that blow the budget. `make check-size` polices the footprint. *(See E3: the original 1 MiB cap was relaxed by decision; the tier split, not the byte count, is what keeps the repo sane.)*

**Tier 2 — local / nightly. Gitignored. Tens of MB to a few GB.** Full records, all leads, all sample rates, every intermediate checkpoint, all eight databases. Fetched by `make corpus`, generated by `make goldens-full`, exercised by `pytest -m slow`.

**Tier 2 is where the real confidence lives. Tier 1 is a fast regression net, not the validation.** Do not mistake a green CI badge for a validated port.

`data/` and `tests/goldens/full/` are gitignored. `tools/corpus.toml` pins the database, record IDs and a SHA-256 per file, so Tier 2 is reproducible and tamper-evident. (The committed `MANIFEST.json` pins only what is in git — 70 files; it must **not** record hashes for the 58,000 gitignored Tier-2 files, see E22.)

### 6.4 Tooling

- `tools/fetch_corpus.py` — downloads per `corpus.toml` using `wfdb` (a **dev dependency only** — never a runtime dep of `ecgdeli`).
- `tools/make_snippets.py` — cuts the Tier-1 snippets and writes provenance alongside each (source DB, record, sample range, license, citation).
- `tools/matlab/gen_goldens.m` — takes a corpus manifest (**`data/manifest.json`, the resolved manifest `fetch_corpus.py` writes — NOT `corpus.toml`; see E20**), runs every ECGdeli entry point across it, dumps all checkpoints from §5.
- `tests/ATTRIBUTION.md` — per-snippet source and citation, satisfying ODC-BY / CC-BY.

### 6.5 Clinical validation — and why it is the payoff for D1

Parity testing proves we match MATLAB. It says nothing about whether MATLAB is *right*. So on the expert-annotated databases (**QTDB**, **LUDB**) Stage 10 additionally reports the standard delineation metrics:

- **Sensitivity and PPV** for R-peak detection;
- **mean ± SD boundary error (ms)** for P on/off, QRS on/off, T peak/off, against the CSE/IEC tolerance limits.

These are computed **twice: once in `strict_matlab` mode, once in `fixed` mode.**

That comparison is what turns the bug register from a curiosity into a result. If correcting **B11** (the systematic T-wave off-by-one) or **B9** (the discarded normal-beat selection) measurably reduces boundary error against cardiologist annotations, then the `fixed` mode has evidence behind it rather than an argument. And if a "fix" makes the metrics *worse*, that is worth knowing too — it means the MATLAB behaviour was load-bearing and the register entry should be downgraded from "bug" to "surprising but intentional."

---

## 7. The stages

Each stage is scoped to fit comfortably in **one Claude session**, and ends with a hard, mechanical gate. A stage is not done until its gate is green. **"Gate"** is what makes the stage objectively finished.

### Stages 0–8 — ✅ DONE

Skeleton + golden harness (0), `compat.py` (1), `filtering/` (2), FPT model + indexing adapter
+ pure helpers (3), `QRS_Detection` + `Check_R_Peaks_Multi` (4), `Sync_Beats`/`Sync_Channels` +
QRS end-to-end (5), the blanking layer (6), `T_Detection` (7), `P_Detection` (8). Commits are in
§0; the full per-stage narrative — what each found, every deviation, and the Gate C sabotage
matrices — is in `porting/PARITY.md`. **What Stages 9–12 inherit is §7.1 below. Do not
re-derive it.**

### 7.1 Lessons carried forward

Nine things every completed stage paid for. Each maps to starred errata in `PARITY.md`.

1. **Sabotage the gate before trusting it.** A gate that *names* the bug it catches has not been shown to *catch* it. Break the implementation in-tree and watch the specific test go red first. Three "gates that cannot fail" shipped before this became routine (E11, E14, `test_the_guard_bites`). Every `fixed` arm needs an in-tree negative control.

2. **"We have a golden for f" ≠ "our golden exercises f's interesting branch."** Committed snippets missed `Check_Small_RR`'s loop (min RR 256 ms, so B6 never ran — E17), and B35's fabrication never fires on a clean 12-lead record (E24). Confirm the fixture *reaches* the branch and assert it in a tripwire test.

3. **A refinement / `unique` / normalisation / re-derivation launders upstream errors — gate on checkpoints, not just the final FPT.** `select_qrs_peaks` absorbed a decimate phase error (E21); `unique` hid a real 0-based indexing bug for two stages (E23); `intervalSigmoid` was blind to most of `Remove_PQRS` (E29). Ask what each pipeline step can *absorb*, and aim a fixture — or a composed gate — at it.

4. **A guard that exists is not a guard that fires; a fix that compiles is not a fix that fixes.** Run every `fixed` arm against the exact state it claims to repair and **pin the count**. B23's borrowed guard rescued 0 of 178 leads (E32); another fix moved 2 leads too many (E34). `assert moved > 0` is not enough — pin the number.

5. **"Exact" is a hypothesis; run it against every record and count.** Do not loosen a tolerance to absorb mismatches — it hides real bugs in the same noise. E37 pinned 21 near-tie leads *exactly* rather than widening a tolerance, which would have swallowed B48 (a 30-sample bug). A 1-ULP near-tie can even change the beat count downstream, via `Sync_Beats`' median into `Check_Position_ECG_Waves` (E38).

6. **A compat primitive can be essential yet invisible to the stage you're in.** `mdecimate`, `mstd`, `mfindpeaks`, `argsort_stable`, `poincare_score` each moved 0 records in some stage and were load-bearing in another. Sabotage → add a *tripwire*, never delete (E21, E30, E33).

7. **Audit banked checkpoints per *variable*, not per function; compose gates from proven-exact functions.** A checkpoint that fires after an in-place overwrite banks the overwrite (E28). A clobbered return value can still be pinned by pushing a known-exact function's output onto a surviving checkpoint (the composition gate, E28/E29). Ask what a checkpoint *cannot* move before trusting what it can.

8. **A wrong reference value or line number in a gate is the most expensive error available** in a port whose register is mostly off-by-ones. The crash goldens' own `stack_line` was right about B3/B7 all along and nobody read it (E13/E19); verify every line-number inverse against the coordinate system it's in (E40).

9. **`*1/sqrt(2)*` is a DIVISION** (`*` and `/` share precedence, associate left-to-right). `_shared.poincare_score()` owns it; the multiply-by-reciprocal spelling breaks 19 records because a downstream comparison is inclusive (E27). Any operand order that looks algebraically free is not free next to an inclusive `<=`. **Stage 9's `Create_Template.m:102` carries the same line — inherit `poincare_score()`, do not re-spell it.**

---

### Stage 9 — `Check_T_Wave` + `Create_Template` ✅ DONE
Off the hot path (nothing calls them), but D2 says port them. **Done 2026-07-15** — both
corpus-exact on 436 lead-records; full narrative, Gate C matrix and per-bug status in
`porting/PARITY.md` (Stage 9 findings). What follows is the original scoping, kept for context.

⚠️ **`Create_Template`'s documented default call `Create_Template(sig,fs,FPT)` cannot run** (**B8**): `if isempty(varargin), varargin='ECG'; end` turns `varargin` into a char array, and the next `varargin{1}` throws "Brace indexing is not supported". It also contains the repo's **only** `randn` (`:136`) — on an early-return warning path. Replicate, document, and mark that path as untestable-by-golden.

`Check_T_Wave` has two ~10-line **unreachable** blocks (**B14**), because `all([])` is `true` in MATLAB, making `isempty(X) && ~all(...)` a contradiction.

Other bugs in scope: **B20** (misplaced parenthesis at `:268`; `T_Detection.m:529` has it right), **B21** (`:187` indexes columns with FPT beat numbers → out of bounds), **B22** (de-means `Template` then subtracts its now-≈0 mean → the matrix is never de-meaned), and the **`*1/sqrt(2)*` division** at `Create_Template.m:102` (E27 — use `poincare_score()`).

**Gate:** goldens where runnable; explicit tests asserting the *non*-runnable paths raise the same way MATLAB does. Buy any needed MATLAB goldens **before 2026-08-03**.

---

### Stage 10 — Feature extraction + full pipeline parity ★ — ✅ DONE
`ExtractAmplitudeFeaturesFromFPT`, `ExtractIntervalFeaturesFromFPT`, and the complete `Annotate_ECG_Multi` (`'all'` / `'PQRST'`).

**Done 2026-07-15 — all three gates green.** Both feature functions are corpus-exact on 222
fixtures; the full `Annotate_ExampleECG.m` pipeline is reproduced from raw on the bundled example
and across the 218-record corpus (16 E37/E38 near-tie records pinned/xfailed). B25 landed with a
`fixed` arm; B34/B35 are live and tested; B37 pinned dead; Gate C banked; branch coverage 93% on
`_matlab/processing/`. **Part 3 (clinical validation) is done**: `tools/clinical_validation.py`
(`make annotations` + `make clinical`) scores the delineation against the QTDB + LUDB cardiologist
annotations across all 305 annotated records, both fidelity modes, into `porting/CLINICAL.md` —
no MATLAB. Headline: LUDB R-peak Se 99.8% / PPV ~100%; `fixed` mode measurably tightens QRS/T
boundary error (vindicating B9/B11) but degrades P (flagged for a root-cause pass). Full narrative
+ Gate C matrix + clinical findings in `porting/PARITY.md`.

⚠️ `ExtractIntervalFeaturesFromFPT` hardcodes a `2.*` scale factor to convert samples→ms — i.e. **it silently assumes fs = 500 Hz** and is wrong by 2× on the bundled 1000 Hz example. This is a genuine upstream bug (**B25**), and a prime candidate for the `strict_matlab=False` fix. Uses `maxk`/`mink`.

⚠️ **B34 goes live here.** `Sync_Beats`' twelve consensus medians have **no `> 0` mask**, so a lead that matched R but detected no P/T averages its `0` sentinel in as a *value* — latent on the QRS-only path, live once T/P columns are populated. And **B35** fabricates per-lead fiducials for missed beats in `FPT_Cell{i}`, which the per-lead feature arrays will read as measurements. Both are `replicated` (no fix — the source makes no clinical judgement); the feature layer must be tested knowing they are there.

**Gate — the headline milestone, three parts (all ✅):**

1. **Parity ✅.** Running the exact `Annotate_ExampleECG.m` pipeline (baseline removal → HP/LP → notch → isoline → `Annotate_ECG_Multi`), Python reproduces `FPT_MultiChannel` and all 12 `FPT_Cell` entries **exactly**, plus both feature arrays to 1e-9 — on the bundled example **and across the full Tier-2 corpus** (§6.1): every sample rate, all leads, thousands of records. Parity on one record is a demo; parity on the corpus is a port.
2. **Coverage ✅.** ≥90% branch coverage on `src/ecgdeli/_matlab/processing/` (93%), with every uncovered branch explained in `PARITY.md` (§6.2).
3. **Clinical validation ✅.** Delineation metrics against the QTDB and LUDB expert annotations, reported in **both** `strict_matlab` and `fixed` mode (§6.5) — `porting/CLINICAL.md`, all 305 annotated records. `wfdb` yields the annotations **0-based** and they are compared against the 0-based `FPT` facade **with no shift anywhere in the comparison path** (D4); a `±1` negative-control test (`tests/test_clinical_validation.py`) proves the comparison would catch a stray shift.

**This is the moment the port is "done" in the sense that matters.**

---

### Stage 11 — `Get_P_Morphology` ✅ DONE
Deliberately last: **the hardest to match numerically**, and a leaf feature nothing else depends on.
**Done 2026-07-15** — `PMorph` integer-exact and `Peaks` ≤1e-9 vs MATLAB R2026a on 749 beat-leads
across one record per database (250/257/360/500/1000 Hz), labels spanning `{-3..3}`. Full narrative
in `porting/PARITY.md` (Stage 11 findings). Original scoping kept for context:

- `designfilt('lowpassfir', ...)` → an FIR filter *object*. **Resolved by pinning:** B27 hardcodes
  `'SampleRate', 1000`, so the taps are record-independent (two vectors, banked Stage 0); they now
  ship bit-exact in `_matlab/processing/_fir_taps.py`. `matlab` mode uses them; `fixed` re-designs
  at the true rate (`design_lowpass_fir`, `scipy.signal.remez`).
- `padarray` → `compat.mpadarray` (one-sided scalar `'pre'` form).
- Full `findpeaks` with options → `compat.mfindpeaks_opts`, ported against
  `tests/goldens/compat/mfindpeaks_prom.npz`. The feared prominence/width divergence **did not
  materialise (relerr 0.0)**; the real work was pipeline ordering + the X-location mapping.

**Gate ✅:** `PMorph` (integer class labels −3…3) matches exactly; `Peaks` to 1e-9. Regenerate the
goldens with `make goldens` (runs `gen_stage11_goldens`) — Tier-1 example committed, eight corpus
records Tier-2 (`@slow`).

---

### Stage 12 — Public API, docs, release ✅ DONE
**Done 2026-07-16** — the 0-based facade shipped in part 1 (`cfe5972`, verified bit-identical to
the raw `_matlab` call sequence, `max|Δ|=0`); part 2 finalized the docs, machine-enforced the
coverage gate (`fail_under=90`), bumped the release metadata to `0.9.0`/Beta, and confirmed the
example reproduces its figures with no `±1`. PyPI publish and a port-specific repository URL are
deferred (no public repo yet; `Homepage` stays on upstream). Full note in `porting/PARITY.md`
(Stage 12 findings). Original scoping kept for context:

`ecgdeli.annotate(signal, fs)`, `filter_ecg()`, the `FPT` dataclass — **0-based throughout (D4)**, snake_case, full type coverage, docstrings carrying the MATLAB provenance. The README must state the indexing convention prominently and show the `to_matlab()` escape hatch, since anyone arriving from the MATLAB toolbox will expect 1-based and needs to be told once, loudly, that they won't get it.

Port `Annotate_ExampleECG.m` to a script/notebook and reproduce its figures. ⚠️ **B28:** the example extracts `FPT_Cell{3,1}` and plots `ecg_filtered_isoline(:,3)` — **lead 3** — while naming the variable `FPT_LeadI`; reproduce lead 3, not lead 1. `README`, `PARITY.md` finalized, `CITATION.cff` carried over, GPL-3.0 inherited from upstream. Publish to PyPI.

**Gate:** `mypy --strict` clean; `ruff` clean; coverage > 90%; the example script runs from a clean `uv sync` and reproduces the reference figures — **indexing the signal directly with facade FPT values, no `±1` anywhere in the example.** If the example needs a shift, D4 has failed.

---

## 8. Algorithm reference (condensed)

**QRS_Detection** — HP 0.5 / LP 30 Butterworth → `decimate` to ~400 Hz (`r = floor(fs/400)`, **passthrough at fs<800**) → pad to a power of 2 with edge replication → **bidirectional Haar SWT** at level `x = ceil(log2(fs/60))`, forward + time-reversed, summed (this cancels Haar's group delay → zero-phase detail envelope) → `abs`, normalize by `std(ddof=1)`, clip at the 99th percentile → adaptive descending-threshold sweep (20 steps × 3 repetitions) over 4-second blocks, thresholds relative to a per-block 95th-percentile baseline → merge regions closer than 100 ms, keep those 5–250 ms long → stop at the first threshold where the region count stops growing → **R = region midpoint** → 3-way consensus vote across the 3 repetitions (≥2 must agree) → per-beat Q/R/S selection: find all extrema by derivative sign change in ±100 ms, build a dominant-polarity template from rhythmically normal beats (45° rotation of the Poincaré RR plot, IQR-trimmed), then classify each beat as biphasic / positive / negative and pick R, with Q and S as the extrema immediately adjacent *in time*. QRS on/off = Q/S ± 25 ms.

**T_Detection** — blank PQRS with sigmoids → HP 0.3 / LP 20 → two-stage median baseline removal → **bidirectional `rbio3.3` SWT** (negated sum, all levels kept) → coarse T position = strongest `|WT|` peak in [QRS-off + 75 ms, midpoint to next R] → isoline positions from WT sign changes → global T polarity from an IQR-trimmed median vote over WT and signal extrema → per-beat 7-branch decision cascade (single peak / negative-only / dominant / late-outlier rejection / negative T / **biphasic discrimination via corroboration at wavelet level `lvl-1`** / default) → refine to a signal max/min within ±40 ms → delineate on/offset by wavelet-energy cumulative distribution (30% / 70% thresholds) cross-checked against level `lvl-1` extrema. J point = `0.5·Ton + 0.5·QRSoff`.

**P_Detection** — Gaussian band-pass (1–15 Hz, identity-minus-Gaussian HP) → blank QRST → **bidirectional custom quadratic-spline SWT** → per RR interval, take the largest-`|WT|` extremum in [R + ant·RR − 35 ms, next Q − 35 ms], validated against a real sign change in the filtered signal → delineate via a **rolling 50-beat template**: PCA + Mahalanobis outlier rejection, compute the template's own on/offset by cumulative-energy thresholds (5% / 85%), then apply the resulting energy *fractions* per beat and snap to the nearest local `|WT|` maximum. First/last beats extrapolated from median offsets.

---

## 9. Risk register

| Risk | Severity | Mitigation |
|---|---|---|
| `Get_P_Morphology`'s `designfilt` FIR + full `findpeaks` prominence/width semantics don't match | Medium | Isolated to Stage 11; nothing depends on it. FIR taps already dumped and pinned (Stage 0). Accept a documented tolerance if exactness proves infeasible. |
| Golden files bloat the repo | Low | Two-tier scheme (§6.3): int16 5 s snippets + single-lead intermediates committed under a `make check-size` gate; everything else gitignored and generated on demand. |
| PhysioNet unavailable, or a database is revised and record contents shift | Low | `tools/corpus.toml` pins record IDs **and a SHA-256 per file**. Tier 1 is committed, so CI never depends on the network. |
| Corpus records hit MATLAB crash paths (**B7**, **B15**, **B41**, …) during bulk golden generation | Medium | Expected, not a defect — those crashes are part of the spec. `gen_goldens.m` wraps each record in `try/catch` and records the **failure mode** as the golden. |
| MATLAB **trial** license expires mid-port (**2026-08-03**) | **RESOLVED** | Every deadline-bound golden run completed by 2026-07-14 (see §0). Nothing in `tools/matlab/` needs to run again — **unless Stages 9–12 discover a new golden they need, in which case buy it before the deadline.** |
| Accumulated float drift flips an `argmax` and shifts a sample index | Medium | The checkpoint dumps localize it immediately. Observed drift is ~1e-13, ~3 orders below anything that could flip a realistic comparison — **except at genuine near-ties (E37), which are pinned rather than tolerated.** |

---

## 10. Bug register — the remaining stages

**`porting/PARITY.md` is the authoritative register** (B1–B48, with per-bug replication status,
`fixed`-arm behaviour, measured `MException`s, and reachability). The seed table that used to
live here is fully subsumed by it. Below is only the subset the **remaining** stages must handle;
consult PARITY.md for everything else and for interactions.

| ID | Location | Defect | Stage |
|---|---|---|---|
| B8 | `Create_Template.m:55` | `varargin='ECG'` → char array → `varargin{1}` throws. Documented default call cannot run. Holds the repo's only `randn` (`:136`). | 9 |
| B14 | `Check_T_Wave.m:173,191` | Two ~10-line **unreachable** blocks (`all([])==true`). Dead. | 9 |
| B20 | `Check_T_Wave.m:268` | Misplaced parenthesis; `T_Detection.m:529` has it right. | 9 |
| B21 | `Create_Template.m:187` | Indexes `Matrix_ecg` columns with FPT beat numbers → out of bounds. | 9 |
| B22 | `Create_Template.m:222` | De-means `Template`, then subtracts its ≈0 mean → matrix never de-meaned. | 9 |
| B25 | `ExtractIntervalFeaturesFromFPT.m:71-81` | Hardcoded `2.*` samples→ms **assumes fs = 500 Hz**; wrong 2× at 1000 Hz. Prime `fixed` candidate. | 10 |
| B34 | `Sync_Beats.m:129-140` | Consensus medians have no `> 0` mask → `0` sentinels averaged in as values. Live once T/P populated. | 10 |
| B35 | `Sync_Beats.m:147` | Missed beats handed the median row → `FPT_Cell{i}` carries fabricated fiducials per lead. | 10 |
| B37 | `Sync_Beats.m:168` | Column 13 never permuted. Dead in `Sync_Beats` (col 13 ≡ 0). | 10 |
| B27 | `Get_P_Morphology.m:58,226` | Both `designfilt` hardcode `'SampleRate',1000` → taps are record-independent (two vectors total). | 11 |
| B28 | `Annotate_ExampleECG.m:102,110` | Example plots **lead 3** while naming it `FPT_LeadI` — a landmine in the "reproduce the figures" gate. | 12 |

Also relevant to Stage 9: the **`*1/sqrt(2)*` division** at `Create_Template.m:102` (E27 — inherit `poincare_score()`), and B9's `Check_T_Wave.m:131` MP/SP-loop counter bug (ported in Stage 7's `T_Detection` twin; mirror the treatment).

---

## 11. Errata — live hazards for the remaining stages

**All errata E1–E40 are recorded in full in `porting/PARITY.md`**, each verified against MATLAB
R2026a. Their meta-lessons are consolidated in §7.1. Listed here are only the ones that remain a
**live numerical hazard** for Stages 9–12 — hazards a future session could re-trip:

- **E6 / E7** — `decimate` samples at a length-dependent phase `nbeg`, not phase 0; `filtfilt`'s `padlen` uses lengths **with trailing zeros stripped** (order 3 → pad 3, not 6). Omitting either costs ~1e-1. Use `compat.mdecimate` / `compat.mfiltfilt`.
- **E8** — the even-kernel `conv 'same'` offset trap fires at **fs = 257** (INCART) as well as 500. Use `compat.mconv_same`.
- **E9** — SciPy `zpk2sos` ≠ MATLAB `zp2sos` for an odd-order **low-pass**; use `pairing='keep_odd'`. Latent inside padded filters, but **live for any later stage that `filtfilt`s an unpadded signal**.
- **E14** — the FPT round-trip test **cannot** prove the shift is correct; the adapter needs three tests + an in-tree negative control (already in place — don't regress it).
- **E16 / E18** — the `NaN` FPT state is unreachable from the pipeline but reaches **column 9** via the J point (`NaN ~= 0` is true in MATLAB). The model keeps the three states; don't encode a false "NaN only in 10/12" constraint.
- **E27** — `*1/sqrt(2)*` is a division; `Create_Template.m:102` (Stage 9) carries it. Inherit `poincare_score()`.
- **E31 / B40** — MATLAB's `single op double → single` is the opposite of NumPy's promotion; ~8% of blanked samples land one float32 ULP out on the (ECGdeli-unreachable) single-precision path. Covered by one synthetic fixture; don't chase bit-exactness.
- **E37 / E38** — the P peak is numerically **undecidable** at 1-ULP ties; the 21 divergent leads are pinned exactly, and a tie can change the beat count. Any Stage-10 gate touching the P column must expect this, not tolerance it away.

---

## 12. Sequencing summary

```
Stage 0  skeleton + golden harness      ─┐
Stage 1  compat.py  ★                    │  foundation — done, proven to 1e-13
Stage 2  filtering/                     ─┘

Stage 3  FPT model + pure helpers       ─┐
Stage 4  QRS_Detection ★                 │  R peaks: the anchor everything reads — done
Stage 5  Sync_Beats + QRS end-to-end    ─┘

Stage 6  Remove_PQRS / QRST / QRS_single ─┐
Stage 7  T_Detection ★                    │  done
Stage 8  P_Detection ★                    │
Stage 9  Check_T_Wave + Create_Template  ─┘  ✅ done

Stage 10 features + FULL PIPELINE PARITY ★★  ✅ done (parity + coverage + clinical validation)
Stage 11 Get_P_Morphology                    ✅ done; exact on 749 beat-leads × 5 rates
Stage 12 API, docs, release                  ✅ done (v0.9.0; 0-based facade, docs, gate)
```

**Hard ordering contract** (from the MATLAB): `QRS_Detection` (writes cols 4–8) → `T_Detection` (reads 6, 8; writes 9–12) → `P_Detection` (reads 5, 6; writes 1–3). T and P do not read each other's columns, so they are independent given QRS. Stage 9's two functions are off the hot path (nothing calls them), so 9–11 may be reordered; Stage 10 is the parity milestone and Stage 12 depends on everything.
