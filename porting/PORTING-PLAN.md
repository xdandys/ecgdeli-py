# ECGdeli → Python: Staged Porting Plan

**Status:** in progress — Stages 0–8 complete (see §0 Progress log). **Every one of `Annotate_ECG_Multi`'s eight flags now runs end to end, including its default, `'all'`** — the last hole in the toolbox's entry point, and the first time this project has been able to gate it.

> ⚠️ **Stage 8 found that its own written gate was *unachievable*, not merely insufficient (E37).** `P_Detection.m:203` decides the P peak by sorting two `|amplitude|`s that can agree to **one ULP**, and MATLAB's `conv` is not bit-reproducible by *any* NumPy/SciPy method (five were measured). 1828 of 1849 corpus leads are exact; the other **21 are all near-ties, zero unexplained**, and the set is **pinned exactly** — because a loosened tolerance would have hidden B48, a real 30-sample bug, in the same noise. **Stages 9–12 should assume the same of their own gates: "exact" is a hypothesis, and the only way to find out is to run it against every record and *count*.**

**Target:** `ecgdeli-py` — a faithful, numerically validated Python port of [ECGdeli](https://github.com/KIT-IBT/ECGdeli) (KIT-IBT), MATLAB ECG delineation toolbox.
**Source of truth:** `porting/original/` (git submodule), ~4,800 LOC of MATLAB across 26 files.

---

## 0. Progress log

**This file is the progress tracker.** Every stage in §7 ends with a gate; when a gate goes green, record it here *in the same session* — stage, date, the commit that closed it, and anything the next stage needs to know. A stage is not finished until it has a row below. Keep the table in stage order and the Status line at the top of this file in sync with it.

Also update, in the same pass:
- **§7** — mark the stage heading `✅ DONE` (or `🚧 IN PROGRESS`).
- **`porting/PARITY.md`** — any bug replicated, any deviation taken, any measured `MException`.
- **§12 Errata** — anything the plan got *wrong* that the stage exposed. The plan is a hypothesis; errata are how it stays honest.

| Stage | Status | Closed | Commit | Notes |
|---|---|---|---|---|
| **0** — Project skeleton & MATLAB golden harness | ✅ **DONE** | 2026-07-13 | `6871794` | Gate green: `make ci`, `make corpus` (SHA-256 verified), `make goldens`. All three harness gates (**G-instr-1/2/3**) pass — the instrumented MATLAB tree is proven insert-only, inert, and self-resolving. Banked while the license lives: compat primitives, both `designfilt` FIR tap vectors, crash-path `MException`s, filtering goldens. Surfaced errata **E1–E5** and bugs **B27–B28**. |
| **1** — `compat.py` ★ | ✅ **DONE** | 2026-07-13 | `bd11907` | Gate green: `make ci` (ruff, `mypy --strict`, 109 tests). All **16** banked primitives implemented and golden-tested — the plan's 13 plus `mpadarray`, `mpca_mahal`, `msmooth`/`mpchip`, so Stages 2/8/11 need no compat detour. Surfaced errata **E6** (`decimate` phase offset) and **E7** (`filtfilt` trailing-zero strip) — both would have silently corrupted the port. Closed 11 golden gaps while the licence lives, incl. **`findpeaks`-with-options** (the un-retired twin of the `designfilt` risk). The Stage-1 lint gate is live and self-tested. |
| **2** — `filtering/` | ✅ **DONE** | 2026-07-13 | `fbb39bf` | Gate green: all six functions × 3 branches × fs ∈ {250, 257, 360, 500, 1000} × **12 leads**, worst residual **7.0e-13** — inside the standard tolerance, so **no deviation needed**. Found **B29** (ECGdeli has no smooth high-pass), **E9** (`zpk2sos` ≠ `zp2sos` for the low-pass), **E10** (a `compat.mhist` bug that Stage 1's goldens structurally could not see), and a **defect in the Stage-0 goldens themselves** (`y ≠ f(x)` — a correct port failed them). Goldens repaired and re-banked while the licence lives, now 42 arrays/rate incl. the `overlap=1`, dead-lead, row-vector, Nyquist-clamp and SOS branches. |
| **3** — FPT model + adapter + pure helpers ★ | ✅ **DONE** | 2026-07-14 | `4aac3cd` | Gate green: `make ci` (ruff, `mypy --strict`, **299** tests). `fpt.py`, the four helpers, and the first two `fixed`-mode branches in the codebase (**B3**, **B6**). **The stage's own gate was wrong — see E14:** the round-trip test cannot catch the `−1` bug, and *this was demonstrated, not argued* (under a naive `−1` adapter the round-trip stays **green** while `test_missing_cells_are_not_usable_indices` goes red). Proved **B6 is inverted** rather than "appears inverted", with an adversarial golden where MATLAB deletes the real beat and keeps the artefact. Found **B30**, **B31**, and errata **E12–E18** — including **E18**: the `NaN` sentinel §4.1 is built around is *unreachable* from ECGdeli's own pipeline (0 of 218 corpus records). Banked 20 new goldens while the licence lives, incl. the 7 records that actually reach `Check_Small_RR`'s loop. |
| **4** — `QRS_Detection` + `Check_R_Peaks_Multi` ★ | ✅ **DONE** | 2026-07-14 | `957f0ba` | Gate green: R peaks (and all of cols 4–8) **exactly** equal MATLAB's on **all 218 corpus records × 12 leads** at fs ∈ {250, 257, 360, 500, 1000}, plus 5 committed Tier-1 records. `make ci` (ruff, `mypy --strict`, **377** tests) and **453** Tier-2 tests. The port was exact on the first run; the whole stage went into proving the goldens could *see* the bugs — and three could not. **Fixed the two deadline-bound golden runs, which had never executed (E20), and ran the full deep sweep: 58k checkpoints, 10 GB.** `Check_R_Peaks_Multi` had **zero** ground truth before this stage. Found **B32**, **B33**, errata **E19–E21**, and — the headline — that **the FPT gate is structurally blind to `mdecimate` and `mstd`**; only the checkpoints pin them. |
| **5** — `Sync_Beats` + `Sync_Channels` + QRS end-to-end | ✅ **DONE** | 2026-07-14 | `74b9c5e` | Gate green: `Sync_Beats` **exactly** reproduces MATLAB on **all 218 corpus records** (fed MATLAB's own per-lead FPTs), and `Annotate_ECG_Multi(…,'QRS')` reproduces **both** outputs on 5 Tier-1 records × 2/12 leads × all five rates. `make ci` (ruff, `mypy --strict`, **449** tests), **1147** with Tier 2. The port was exact first-run again; the stage went into the **Gate C sabotage matrix**, which found that the 218-record net is **blind to B35** and that `Check_Position_ECG_Waves`, `argsort_stable` and `unique` are invisible to *all* real data. **Headline: E23 — Stage 3 shipped a real bug (`pos_mat` stored 0-based under MATLAB's `>0` test) that Stage 4's 525-test suite could not see, because `unique` launders it.** Found **B34–B37**, errata **E23–E26**; **B2 downgraded `open` → `dead`** (it sits below the throw). |
| **6** — `Remove_PQRS` / `Remove_QRST` / `Remove_QRS_single` | ✅ **DONE** | 2026-07-14 | `c49cdbd` | Gate green: `Remove_QRST` reproduces MATLAB on **all 1849 corpus lead-records** (`sig_killed` 2.2e-16, **`perc` bit-exact**); `Remove_PQRS`'s `intervalSigmoid` **exact** on 1849 and `replaced_signal` on 1837; `Remove_QRS_single` — which had **zero** ground truth of any kind — all three outputs on 1837. `make ci` (ruff, `mypy --strict`, **481** tests), **930** with Tier 2. Exact first-run for the third stage running, so the time went into the **Gate C sabotage matrix**. **Headline: E27 — `*1/sqrt(2)*` is a *division*, and the obvious multiply-by-the-reciprocal spelling silently breaks 19 of 1849 records.** Also **E28** (the "Stages 6–8 have their ground truth" claim was false here: `Remove_PQRS`'s output 1 is clobbered by its caller, `Remove_QRS_single` had nothing at all — both bought from MATLAB before the deadline), **E29** (`intervalSigmoid`, the *only* `Remove_PQRS` output ever banked, is **blind** to the sigmoid span *and* the entire baseline block), **E30** (**the first gate in the project that can see `mstd`** — 137/1849; and `mmin2`, added to fix a hazard, is **inert**), **E31**. Found **B38–B41** (incl. **B41**, a live crash: `Remove_QRST` throws on any FPT with <3 beats, and `P_Detection` calls it unguarded); **B7b** `open` → `fixed`, with a **second door** E4 missed. |
| **7** — `T_Detection` ★ | ✅ **DONE** | 2026-07-14 | `7f4de91` | Gate green: **all 8 checkpoints exact on all 1849 corpus lead-records** (integers bit-exact; `signal`/`Dx` at a documented `atol=1e-10`, see below), and `Annotate_ECG_Multi(…,'QRST')` reproduces **both** outputs on 4 records × 250/257/360/500 Hz. `make ci` (ruff, `mypy --strict`, **539** tests), **1849** Tier-2. Exact first-run for the fourth stage running — so the stage went into **Gate C**, which found **five blind rows**. **Headline: E32 — the obvious fix for B23 is a no-op** (`Check_T_Wave`'s guard is a *fourth* unreachable block), and the real door is `:217`'s own pre-trim length test. Also **E33** (`mfindpeaks`/`argsort_stable`/`poincare_score` are **all invisible** to this stage's 1849-lead gate), **E34** (Gate C caught a bug in the *fix*: B23's arm moved 180 leads where the bug is on 178). Found **B42–B44** (three live crash paths); corrected the register on **B11** (30 wrong sites, not ~25; exactly 2 right) and **B15** (**not** an unconditional sub-224 Hz crash — 9 of 12 leads). **`make goldens-broad` is DONE**: the project's last deadline-bound item is retired. |
| **8** — `P_Detection` ★ | ✅ **DONE** | 2026-07-14 | `2c190ef` | Gate green: **1828 of 1849** corpus lead-records reproduce MATLAB's P columns **exactly**; the other **21 are all measured 1-ULP near-ties, zero unexplained** — see **E37**, the first stage whose written gate was not merely insufficient but **unachievable**. `Annotate_ECG_Multi`'s **default flag `'all'` now runs end to end** — the last hole in the toolbox's entry point. `make ci` (ruff, `mypy --strict`, **573** tests), **237** Tier-2. **Headline: E37 — `:203` decides the P peak by sorting two `\|amplitude\|`s that can agree to 1 ULP, and MATLAB's `conv` is not bit-reproducible by *any* NumPy/SciPy method (5 tested).** Also **E38** (a 1-ULP tie changes the **beat count**, via `Sync_Beats`' median into `Check_Position_ECG_Waves` — a function **dead for eight stages** and load-bearing from this one), **E39** (the plan's "most irreplaceable probe" was wrong: `mahal` does *not* throw on a rank-0 score; the dead lead dies at `:329` on an empty `cumsum`), **E40** (Stage 7's line-number inverse is off by one near a checkpoint site — it shipped `:328` for a throw at `:329`). Found **B45–B48** (incl. **B48**, where assigning a column to an `N×0` matrix **grows it** and fabricates a P wave on top of the QRS); **B16 downgraded to DEAD CODE** and **B18 to INERT** — both proven, not argued. Bought the `take_wt_max=0` half of `search_p`, which had **zero** ground truth. |
| **9** — `Check_T_Wave` + `Create_Template` | ⬜ not started | — | — | — |
| **10** — Features + full pipeline parity ★★ | ⬜ not started | — | — | The milestone that matters. |
| **11** — `Get_P_Morphology` | ⬜ not started | — | — | — |
| **12** — Public API, docs, release | ⬜ not started | — | — | — |

### Outstanding, deadline-bound

Independent of stage order, and the only thing here that can **permanently** cost the project its ground truth (§9):

| Item | Deadline | Status |
|---|---|---|
| `make goldens-deep` — full checkpoint dumps (§5) | **2026-08-03** (MATLAB trial expiry) | ✅ **DONE** (2026-07-14, Stage 4) — 219 records × 12 leads, **57,923 files / 10 GB**, zero errors. Covers the `QRS_Detection`, `Check_R_Peaks_Multi`, `T_Detection` and `P_Detection` checkpoints. ~~so Stages 6–8 already have their ground truth on disk.~~ **That inference was wrong — see E28.** A checkpoint banks whatever the variable held *when it fired*; `Remove_PQRS`'s output had already been overwritten by then, and `Remove_QRS_single` has no caller and therefore no checkpoint at all. **Stages 7 and 8 must verify the same thing for themselves, per output, not per function.** |
| `gen_stage7_goldens` — T_Detection's unreachable branches (Stage 7) | **2026-08-03** | ✅ **DONE** (2026-07-14) — the branches the 10 GB sweep is **blind** to: **B13** and **B19** (both fire on **0 of 1849** leads), three unregistered crash paths (**B42/B43/B44**), the degenerate-FPT doors, B15's crash **and its negative control**, the end-to-end `'QRST'` gate, and the 17 MATLAB scalar semantics that decide every one of them. Every fixture runs on the *instrumented* tree and banks the checkpoint that **proves** it reached its branch. Also **re-banked B15's Stage-0 crash golden, which shipped no input** and was therefore unreproducible by the port — a live E11 violation since Stage 0. |
| `gen_stage6_goldens` — the blanking layer (Stage 6) | **2026-08-03** | ✅ **DONE** (2026-07-14, Stage 6) — the sweep the deep run could not provide: `Remove_PQRS`'s `replaced_signal` and **all three** `Remove_QRS_single` outputs across 218 records × 12 leads (278 MB, Tier 2), plus the synthetic fixtures for the **four branches no corpus record reaches**, both B7b crash doors, and the six MATLAB scalar semantics (`min(NaN,5)`, `std(7)`, `linspace(·,·,-25)`, …) that decide every degenerate-FPT branch. |
| `make goldens-broad` — Tier-3 sweep across all eight databases (§6.1) | **2026-08-03** | ✅ **DONE** (2026-07-14, Stage 7) — 218/218 records, zero errors. **The project no longer has a deadline-bound item outstanding.** Note it runs `Annotate_ECG_Multi` with the **default** flag (`'all'`), so it includes `P_Detection` and cannot gate `'QRST'` until Stage 8 — Stage 7 bought that gate separately (`stage7/qrst__*`, 4 records × 4 rates). |

After 2026-08-03 nothing in `tools/matlab/` can be re-run. Any stage still lacking its golden on that date loses it for good.

> **As of 2026-07-14 the list is empty.** Stage 7 ran the broad sweep and bought T_Detection's
> unreachable branches. Stages 8–12 should still ask, per output and per *branch*, what they
> need from MATLAB — but nothing is now scheduled to be lost.

> **Both of these had never run.** They passed `tools/corpus.toml` where `gen_goldens.m`
> `jsondecode`s `data/manifest.json`, and threw on contact — see **E20**. The table above
> called them "outstanding" for two stages while they were, in fact, *unrunnable*. The deep
> run is now banked; the broad run is one `make` away.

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
│   ├── make_snippets.py        #  cuts the Tier-1 <1 MiB snippets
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
2. **The conversion lives in exactly one adapter** (`fpt.py`), with round-trip property tests (`to_matlab(to_python(x)) == x`, including sentinel cells). One place to get right; one place to look when it's wrong.
3. **The facade is 0-based, and missing values are represented so they cannot be used as an index.** `FPT` exposes `int64` position arrays plus an explicit validity mask; the accessors people actually reach for — `fpt.amplitudes(signal)`, `fpt.intervals(fs)` — index safely inside and propagate `NaN` for missing beats. A bare `-1` is never handed out.
4. **`fpt.to_matlab()` is retained**, returning the raw 1-based N×13, for anyone cross-checking against the original toolbox or a published FPT. It is free and it is the escape hatch.

**Blast radius:** narrower than it looks. All interval/duration features are **shift-invariant** (differences cancel), so §7 Stage 10's feature arrays are unaffected. Only *absolute positions* move — exactly the boundary the adapter owns.

---

## 5. Golden-file strategy

**Generation.** `tools/matlab/gen_goldens.m` runs the MATLAB pipeline and dumps **every checkpoint** (not just final outputs) to `.mat -v7`. `mat2npz.py` converts to compressed `.npz`.

**Checkpoints to dump** (these are the debugging seams — they let a failing stage be bisected in minutes rather than hours):

- *Filtering:* `offset` per lead, signal after HP, after LP, after baseline removal, after notch.
- *QRS:* decimated signal, `Dx` (post-`std`, post-clip), `Bound_A/Bound_B` per `(j,H)`, `R_Cell{1..3}`, `R_Synced`, final FPT.
- *T:* `intervalSigmoid`, filtered signal, `Dx` (all levels), `TPOS_vector`, `isoPosition`, `T_type`, `MP`/`SP`, `TPEAK_vector`, `TON/TOFF_vector`.
- *P:* `replaced_signal`, `ant`, `sum_sig`, `all_wt_max` per beat, `segments_pos`, `meansegments_pos`, `thresh_plus/minus`.

**Test corpus.** See §6 — real ECG data from PhysioNet, plus synthetic edge cases.

**Size management.** Full-record goldens are ~11 MB *per array* — far too large for git. The two-tier scheme in §6.3 keeps the committed footprint under 1 MiB while the real confidence comes from a large, gitignored, locally-generated Tier 2.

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

### 6.3 Repo footprint — the 1 MiB rule

Two tiers, with a hard split.

**Tier 1 — committed. Hard budget: 1 MiB.** Runs in CI on every push.

- ~10–12 curated **5-second snippets**, stored as **int16 raw ADC + gain/offset** — WFDB's native representation, so it is lossless *and* 4× smaller than float64. A 5 s × 12-lead @ 500 Hz snippet is **120 KB** raw (`5000 × 12 × 2 B`), ≈70 KB `savez_compressed`. *(Corrected — see Errata E3. The original figure of 60 KB was 2× low, and twelve such snippets would have exceeded the budget before a single golden was added. Cut **leads**, not records: record diversity is the point of Tier 1, lead diversity is free in Tier 2.)*
- Their **FPT goldens** — integer N×13 tables; a 5 s snippet holds ~7 beats, so ~1 KB each. Negligible.
- **Single-lead** intermediate-signal goldens (`Dx`, filtered signals, `TPOS`, `isoPosition`, …). A 5 s single-lead float64 checkpoint is 20 KB; it is the *12-lead* intermediates that blow the budget, so committed intermediates are single-lead only.
- Compat-layer goldens (scalars, tiny arrays).

Estimate: ~400 KB of snippets + ~300 KB of goldens ≈ **700 KB**. `make check-size` fails CI above 1 MiB.

**Tier 2 — local / nightly. Gitignored. Tens of MB to a few GB.** Full records, all leads, all sample rates, every intermediate checkpoint, all eight databases. Fetched by `make corpus`, generated by `make goldens-full`, exercised by `pytest -m slow`.

**Tier 2 is where the real confidence lives. Tier 1 is a fast regression net, not the validation.** Do not mistake a green CI badge for a validated port.

`data/` and `tests/goldens/full/` are gitignored. `tools/corpus.toml` pins the database, record IDs and a SHA-256 per file, so Tier 2 is reproducible and tamper-evident rather than "whatever PhysioNet served that day."

### 6.4 Tooling

- `tools/fetch_corpus.py` — downloads per `corpus.toml` using `wfdb` (a **dev dependency only** — never a runtime dep of `ecgdeli`).
- `tools/make_snippets.py` — cuts the Tier-1 snippets and writes provenance alongside each (source DB, record, sample range, license, citation).
- `tools/matlab/gen_goldens.m` — takes a corpus manifest, runs every ECGdeli entry point across it, dumps all checkpoints from §5.
- `tests/ATTRIBUTION.md` — per-snippet source and citation, satisfying ODC-BY / CC-BY.

### 6.5 Clinical validation — and why it is the payoff for D1

Parity testing proves we match MATLAB. It says nothing about whether MATLAB is *right*. So on the expert-annotated databases (**QTDB**, **LUDB**) Stage 10 additionally reports the standard delineation metrics:

- **Sensitivity and PPV** for R-peak detection;
- **mean ± SD boundary error (ms)** for P on/off, QRS on/off, T peak/off, against the CSE/IEC tolerance limits.

These are computed **twice: once in `strict_matlab` mode, once in `fixed` mode.**

That comparison is what turns the 26-entry bug register from a curiosity into a result. If correcting **B11** (the systematic T-wave off-by-one) or **B9** (the discarded normal-beat selection) measurably reduces boundary error against cardiologist annotations, then the `fixed` mode has evidence behind it rather than an argument. And if a "fix" makes the metrics *worse*, that is worth knowing too — it means the MATLAB behaviour was load-bearing and the register entry should be downgraded from "bug" to "surprising but intentional."

---

## 7. The stages

Each stage is scoped to fit comfortably in **one Claude session**, and ends with a hard, mechanical gate. A stage is not done until its gate is green.

Read this column first: **"Gate"** is what makes the stage objectively finished.

---

### Stage 0 — Project skeleton & MATLAB golden harness ✅ DONE (2026-07-13, `6871794`)
*No porting. Build the rig.*

**Deliverables**
- `uv init`; `pyproject.toml` (src layout, hatchling, `requires-python = ">=3.11"`), `uv.lock` committed.
- Deps: `numpy`, `scipy`, `pywavelets`. Dev: `pytest`, `pytest-cov`, `ruff`, `mypy`, `pre-commit`.
- `ruff` config (lint + format, `select = ["E","F","I","N","UP","B","SIM","NPY","RUF"]`), `mypy --strict` clean on an empty package.
- `.pre-commit-config.yaml`; GitHub Actions CI (lint + type + test, matrix 3.11–3.13).
- **Corpus (§6):** `tools/corpus.toml` (pinned records + SHA-256), `fetch_corpus.py`, `make_snippets.py`, `tests/ATTRIBUTION.md`. `Makefile`: `make corpus`, `make snippets`, `make check-size`.
- `tools/matlab/gen_goldens.m` + `mat2npz.py`; `Makefile`: `make goldens` (Tier 1) and `make goldens-full` (Tier 2).
- `tests/conftest.py` with a `golden(name)` fixture, a `slow` marker for Tier 2, and the shared tolerance constants.
- `porting/PARITY.md` seeded with the bug register from §10.

**Gate (revised — see Errata E2):** `make ci` green (`ruff`, `mypy --strict`, `pytest`); `make corpus` fetches every pinned record and re-verifies its SHA-256; `make goldens` produces the filtering `.npz` set from the real MATLAB.

Plus three gates on the harness itself, which the original plan did not have and without which no golden can be trusted:

- **G-instr-1** — stripping the injected `ECGDELI_CKPT` lines from the instrumented tree reproduces `porting/original/` **byte-for-byte** (proves the instrumentation is *insert-only*).
- **G-instr-2** ★ — `pristine` / `instr-disarmed` / `instr-armed` produce **bit-identical** `FPT_MultiChannel` and all 12 `FPT_Cell{i}` (proves it is *inert*). G-instr-1 alone only shows the lines are removable, not that they change nothing.
- **G-instr-3** — every ECGdeli function resolves inside the active build tree, re-checked *after* the first `Annotate_ECG_Multi` call, because that function runs its own `addpath`.

---

### Stage 1 — `compat.py`: the MATLAB semantics layer ★ ✅ DONE (2026-07-13)
*The single most important stage. Everything downstream is built on it.*

**Delivered:** `src/ecgdeli/compat.py` (16 primitives — the 13 below plus `mpadarray`,
`mpca_mahal`, `msmooth`/`mpchip`, so Stages 2/8/11 need no compat detour) and
`tests/test_compat.py` (54 golden tests). It found two errata, **E6** and **E7**, each of
which would have silently corrupted every downstream stage. It also closed 11 gaps in the
golden set — most importantly `findpeaks`-with-options, the un-retired twin of the
`designfilt` risk, which Stage 11 needs and no future MATLAB could have produced.

Every function below is a place where the naive NumPy translation is **silently wrong**. Implement each, and golden-test each in isolation against MATLAB.

| Function | Replicates | Trap |
|---|---|---|
| `mround` | `round` | half-away-from-zero, **not** banker's |
| `mquantile` | `quantile` | Hazen; NaN-omitting |
| `mstd` | `std` | `ddof=1` |
| `mfiltfilt` | `filtfilt` | `padtype='odd'`, `padlen = 3*(max(len(b),len(a))-1)` **with trailing zeros stripped (E7)**; applied **per SOS section**, not `sosfiltfilt` |
| `mhist` | legacy `hist(v,n)` | **right-closed** bins `(a,b]`; plus a degenerate branch for a constant (dead) lead |
| `mconv_same` | `conv(x,h,'same')` | offset `len(h)//2`, **not** numpy's `(len(h)-1)//2` — differs whenever `len(h)` is even, which happens at fs=500 **and fs=257 (E8)** |
| `mfindpeaks` | `findpeaks` | MATLAB returns the **first** index of a plateau; scipy returns the middle |
| `mdecimate` | `decimate` | **`r == 1` must be a passthrough** — *and* `r > 1` starts at a length-dependent phase offset `nbeg`, **not** at 0 (**E6**) |
| `wextend_sp0` | `wextend(1,'sp0',…)` | edge replication → `np.pad(mode='edge')` |
| `mswt` | `swt` | coarsest-first ordering; `norm=False` |
| `fspecial_gaussian` | IPT `fspecial` | must include MATLAB's `eps`-truncation step. **Formula already verified bit-exact against real IPT** (§2) |
| `argsort_stable` | `sort` | MATLAB sort is stable; `np.argsort` default is not |
| `msortrows`, `dsearchn` | — | key order / tie-breaking |

**Gate — green.** Every helper has a golden test dumped from MATLAB: exact, except the two IIR-filtered ones (`mfiltfilt` 2.2e-12, `mdecimate` 1.1e-11), whose tolerance deviation is documented in `PARITY.md`.

**Calling a raw NumPy default (`np.round`, `np.quantile`, `np.std`, …) anywhere in `src/` is now a test failure.** It is enforced by `tests/test_architecture.py::test_no_bare_numpy_defaults`, an AST walker rather than a `ruff` rule — `ruff` cannot express "banned attribute call", and a grep would fire on comments and docstrings. `compat.py` is its single exemption. Two things were added here that the original gate did not ask for and that it needed:

- the walker now resolves **nested** attribute chains, so `scipy.signal.filtfilt(...)` is caught and not just `np.round(...)`. The single-level version waved through exactly the import style `compat.py` itself uses;
- `test_the_guard_bites` runs the walker against deliberately violating source. Until Stage 2 lands there is no real code in `_matlab/` to scan, so the guard would otherwise pass on an empty set and prove nothing — a gate that cannot fail is decoration.

The D4 guard (**`_matlab/` may not import `fpt.py`**) is live and green, and stays vacuous until Stage 3 creates `fpt.py`.

---

### Stage 2 — `filtering/` ✅ DONE (2026-07-13)
`Isoline_Correction`, `ECG_High_Filter`, `ECG_Low_Filter`, `ECG_High_Low_Filter`, `ECG_Baseline_Removal`, `Notch_Filter`.

All three filter branches (`Butterworth` / `Gauss` / `Smooth`) — only `'B'` is on the hot path, but D2 says port everything. `smooth` is Curve Fitting Toolbox (moving average, hand-roll). `ECG_Baseline_Removal` uses `pchip` → `scipy.interpolate.PchipInterpolator`. `Notch_Filter` is FFT-domain and uses `fspecial`.

**Gate — green.** All six functions match the goldens on the **12-lead** record at `rtol=1e-9`, for the Butterworth, Gauss and Smooth branches, at fs ∈ {250, **257**, 360, 500, 1000}. Worst residual **7.0e-13** (Butterworth cascade), which is inside the project's standard `atol=1e-12` — **Stage 2 needs no tolerance deviation**, unlike Stage 1.

Four things the plan did not anticipate, each measured and each now pinned by a tripwire test:

- **B29** — `ECG_High_Filter`'s `'Smooth'` branch **silently runs Butterworth** (`if case_var==1 || case_var==3`). ECGdeli has no smooth high-pass; the dispatch accepts the word and ignores it. Measured `max|hp_S − hp_B| = 0.0` at all five rates. Replicated, with no `fixed`-mode fix — inventing a smooth high-pass would put the port's only unvalidatable branch in its hottest path.
- **E9** — SciPy's `zpk2sos` **does not** reproduce MATLAB's `zp2sos` for the low-pass (§2's claim was checked on the high-pass, which happens to agree). Use `pairing='keep_odd'`. Latent *inside* these filters — the 10 s edge extension absorbs it — and worth up to 1e-1 on any unpadded `filtfilt`, which is a live hazard for later stages.
- **E10** — `compat.mhist` built its bin edges from the centres instead of the other way round: a **Stage-1 bug**, systemic (every filter ends in `Isoline_Correction`), and structurally invisible to Stage 1's goldens.
- **The Stage-0 filtering goldens were themselves broken** — `y_golden ≠ f(x_golden)`, so a *correct* port failed them. Repaired and re-banked.

**The two lessons worth carrying into Stage 3+:**

1. **A golden must satisfy `y == f(x)` for the `x` it ships.** Slicing an input after filtering it is only valid for pointwise operations, and almost nothing here is pointwise. `test_the_golden_is_self_consistent` is now the cheapest test in the suite and the one that would have saved the most time.
2. **Resampled fixtures are not real data.** Four of the five filtering rates are produced by MATLAB `resample`, which smooths away the ADC quantisation that E10 depends on. A green suite built only on resampled signals says nothing about the records users will actually pass in. Where a stage's behaviour can turn on quantisation, test against the **snippets** (native, un-resampled) too.

---

### Stage 3 — FPT model + the indexing adapter + pure helpers ★ ✅ DONE (2026-07-14)
`fpt.py`, plus `Check_Position_ECG_Waves`, `Check_Small_RR`, `l_operator`, `Sync_R_Peaks`.

**Delivered:** `src/ecgdeli/fpt.py` (the `FPT` dataclass + the single adapter),
`src/ecgdeli/_errors.py` (the `MatlabError` hierarchy, which finally turns the Stage-0 crash
goldens into a *gate*), the four helpers in `_matlab/processing/`, and the **first two
`fixed`-mode branches in the codebase** (B3, B6). 299 tests; 20 new goldens banked.

**Gate — green,** but the gate as originally written was **not sufficient**, and that is the
stage's most important finding.

- ~~Round-trip property tests: `to_matlab(to_python(x)) == x` … this is the test that catches the `−1` bug.~~ **FALSE — see E14.** Any injective encoding round-trips, the naive `−1` adapter included. *Demonstrated, not argued:* sabotage the adapter into a bare `−1` shift and the round-trip on the real goldens stays **green (12 passed)** while `test_missing_cells_are_not_usable_indices` goes red. The round-trip pins reversibility and says nothing about correctness.
- The gate is carried by three tests, and the plan named one: the **round-trip** (reversibility), **`test_missing_cells_are_not_usable_indices`** (the `−1` bug itself), and **`test_zero_based_positions_land_on_the_real_r_peaks`** (the shift's *direction* — the only test a `+1` adapter fails). Plus `test_the_round_trip_alone_cannot_prove_the_shift_is_right`, which runs the naive adapter in-tree and asserts it passes the round-trip — Stage 3's `test_the_guard_bites`.
- Column 13 is a **class label, not a fiducial point**, so the old gate's "columns 1–3 and 9–**13** … reported as missing" was a modelling error (**E15**). The model makes it unstateable: `missing` is (N, 12) and `Wave` has no `CLASS` member.
- Golden tests for the four helpers: **synthetic + real**, and the real half matters more than expected — see E17.

**What the stage found:**

- **B6 is inverted, not "apparently" inverted.** An adversarial golden puts a spurious beat 100 ms from a real one in an otherwise perfect 800 ms rhythm; dropping the artefact restores it exactly (roughness 0). MATLAB drops the **real beat**. The mirror case takes the *other* arm of the `if` and gets it wrong the same way. Both arms, both wrong. Evidence in `PARITY.md`.
- **E17 — the committed goldens could not see the bug this stage ports.** All 12 snippet FPTs have a minimum RR of **256 ms**, so `Check_Small_RR`'s `while` loop — which is where B6 lives — never runs on any of them. A corpus sweep found **7 of 218 records that do reach it** (mitdb 106/107/200/203, qtdb sel49/102/104), vindicating `corpus.toml`'s own note that mitdb/106 is in the corpus *because of* `Check_Small_RR`. Both the real 7 and a synthetic battery are banked, and a tripwire test asserts the loop fires.
- **E18 — the `NaN` sentinel is unreachable.** §4.1 builds the three-state model partly on `T_Detection` leaving `NaN` behind. It never does: the assignment is total, and **0 of 218 corpus records** produce a NaN FPT cell. The state is still modelled (cheap, clearly intended, and user-supplied tables can carry it) — but only synthetic tables validate it, and no golden ever can.
- **B30** (`Sync_R_Peaks.m:118` drops beats the vote *rejected*) and **B31** (`Check_Small_RR.m:77` computes `removed_index` by value, so colliding R peaks silently misalign the channels).

**The lesson worth carrying into Stage 4+:** *a gate that names the bug it catches has still not been shown to catch it.* Two of this stage's three real gate items were absent from the plan, and the one the plan did name is the one that cannot fail. Sabotage the implementation and watch the gate go red **before** trusting it — it costs minutes.

---

### Stage 4 — `QRS_Detection` + `Check_R_Peaks_Multi` ★ ✅ DONE (2026-07-14, `957f0ba`)
The first big one. Full algorithm in §8.

**Delivered:** `_matlab/processing/_shared.py` (the shared selection block),
`qrs_detection.py`, `check_r_peaks_multi.py`, four new `fixed`-mode branches (B4, B5, B7,
B26), `tools/matlab/gen_stage4_goldens.m`, `tools/matlab/tally_stage4.py`, and — finally —
**the deadline-bound Tier-2 corpus sweep, all 218 records × 12 leads, which had never run.**

**The shared block is *one line* wide, not 10%.** `QRS_Detection.m:297-448` and
`Check_R_Peaks_Multi.m:106-257` are a **verbatim copy**, diffed token by token, and the only
line that differs inside them is `donoff` (**B26**: 25 ms vs 20 ms, both comments saying 20).
The plan's second claimed difference — `WB` as `round(0.05*fs)` vs `ceil(50e-3*fs)` — is real
in the source and a **no-op at every corpus rate** (both give 13/13/18/25/50 at
250/257/360/500/1000). It is transliterated and deliberately **not** tested, because a test
built around it cannot fail.

**The factoring detail that matters:** `select_qrs_peaks` takes `R_Synced` and `QRS_region` as
**independent arguments of possibly different lengths**. That is what keeps **B4** expressible.
Fuse them — derive the window from the beat, the obvious API — and the bug is silently fixed
and the parity gate is gone.

**Gate — green.** R-peak sample indices **exactly** equal MATLAB's on all 12 leads, at fs ∈
{250, 257, 360, 500, 1000}, on **all 218 corpus records** (Tier 2) and the five committed
Tier-1 records. All five FPT columns (4–8), not just column 6. First pass, no bisection
needed — Stages 1–3 had already absorbed every landmine.

> **Reference values — corrected 2026-07-13 (see Errata E1), re-confirmed by the port.**
> Demo chain `raw → HP/LP(1,40) → Notch(50,1) → Isoline`, lead 1 of the bundled record.
> **The gate names which table it asserts** — the two differ by one sample on most beats,
> because `Sync_Beats` votes across channels, and `FPT_MultiChannel` is **Stage 5's** gate.
>
> | Table | Beats | First 8 R peaks (1-based) |
> |---|---|---|
> | `QRS_Detection` direct ≡ pipeline `FPT_Cell{1}` | 197 | `[457 1039 1621 2199 2773 3346 3915 4481]` |
> | `FPT_MultiChannel` | 197 | `[457 1040 1622 2200 2774 3347 3916 4483]` |

**What the stage found:**

- **E20 — the two deadline-bound golden runs had never executed.** `make goldens-deep` and
  `make goldens-broad` passed `tools/corpus.toml` where `gen_goldens.m` `jsondecode`s
  `data/manifest.json`. Both threw on contact. The §0 table called them "outstanding"; they
  were *unrunnable*, and the single deep golden on disk had been made by hand. **A
  deadline-bound target nobody has executed is not a plan, it is an assumption.**
- **`Check_R_Peaks_Multi` had zero ground truth of any kind** — no checkpoint site, no golden,
  not one byte. It would have been validated entirely by proxy through the twin it shares 150
  lines with. It now has four checkpoint sites, five input-FPT goldens, and Tier-2 coverage at
  every rate.
- **B33 — the ±WB template window is unclamped**, and the *two fixtures written to prove it
  did not reach it.* `Ind_QRS_normal` is trimmed by `(2:end-1)`, and since the survivor list is
  sorted, that always drops beat 2 and beat *nR−1* — so the template can only ever read beats
  3…nR−2, and moving an edge beat does nothing. Reaching it needs an *interior* beat at an
  edge: reuse an FPT after cropping the signal, and it throws. **A hypothesised crash path is
  not a crash path until MATLAB has been made to take it.**
- **B32 — fewer than 5 beats gives an all-NaN template**, hence `R_type = NaN`, hence
  `if R_type>=0` is false, hence every biphasic beat silently takes the **negative** arm. Live
  on a committed snippet (`mitdb__106` has a 4-beat FPT). Replicated, not fixed: `:323` already
  has an `isempty` guard the author chose not to extend, so a fix would be an invention.
- **E19 — B7 throws at `:186`, not `:156`**, and `B7_short_signal.npz` had said so since Stage
  0. The third time a banked golden already held the answer to a question the register got
  wrong (cf. E13).
- **`rms_Dx_base` is stateful across the three repetitions** — never cleared, while `NR_vec`
  beside it is. The obvious refactor (hoist the loop body) repairs it invisibly, and the one
  deep golden that existed **could not see it**: `example10s`'s `Tl` *shrinks*, so the stale
  path never fires. `tally_stage4.py` answers "does any record reach it" from MATLAB's own
  checkpoints, and commits the answer.
- **B3 is reachable *through* `QRS_Detection`** (a linear ramp yields no region → nothing
  clears the vote → `Sync_R_Peaks.m:123` dies). Stage 3 pinned B3 by calling the helper
  directly; nothing had pinned it where a user would actually meet it.

- **E21 ★★ — the FPT gate is blind to `mdecimate` and `mstd`.** Sabotage either into its naive
  NumPy spelling and the FPT stays **bit-identical on every record**. `Dx` is normalised by
  `std(Dx)` and every threshold after it is a quantile *of `Dx`*, so the sweep is
  scale-invariant; and the wavelet stage only produces a **seed**, which
  `select_qrs_peaks` then refines against the original signal within ±100 ms — absorbing a
  one-sample decimation phase error whole. **A Stage-4 gate built only on the committed FPT
  goldens would have passed a port carrying E6's decimate bug.** The `@dx_ready` checkpoint is
  what pins them, and it exists only because E20 was fixed first.
- **B32 is not a "fewer than 5 beats" bug** — the synthetic fixture said it was, and was wrong.
  `Ind_QRS_normal` is also empty when the Poincaré test rejects all but two beats, which an
  *irregular rhythm* does with a full complement of them. The real fixture (EDB e0108 lead 2)
  has **9 beats and a NaN template**.
- **`'peaksQRS'` is indistinguishable from the default path on a clean lead.** On lead 1 the two
  return identical tables, so a test written there would pass against a port that never
  implemented the branch. It separates on **aVR**.

**The lesson worth carrying into Stage 5+:** *the fixtures are the weakest link, not the code.*
The port was exact on the first run, on all 218 records. Every hour of this stage went into
proving the goldens could **see** the bugs — and four could not, until they were rebuilt.

**And the sharper one, E21:** *"the gate is exact on the final output" does not imply "the gate
constrains the code that produced it."* Any algorithm with a refinement stage launders the
errors upstream of it. `T_Detection` and `P_Detection` both have one — so Stages 7 and 8 must
gate on their **checkpoints**, not only on the FPT they emit.

---

### Stage 5 — `Sync_Beats` + `Sync_Channels` + QRS-only end-to-end ✅ DONE (2026-07-14)

**Delivered:** `sync_beats.py`, `sync_channels.py`, `annotate_ecg_multi.py`,
`MatlabValueError`, `tools/matlab/gen_stage5_goldens.m` (22 new goldens), and **a fix to
Stage 3's `Sync_R_Peaks`** — see E23.

⚠️ **`Sync_Channels` cannot run** — `Sync_Class` **does not exist anywhere in the repo** or its
history (**B1**). But the plan's "port the reachable body… document that it is unvalidatable"
was two-thirds wrong on both counts. The function has exactly **three exits**, and **two return
normally**: the single-channel return (`:51-56`) and the empty-vote return (`:161-165`), both
*above* the throw. Both are now golden-pinned, measured while the licence lived. And **B2 is
not an open bug — it is dead code** (`:169` sits below the throw *and* below the empty return,
so no input reaches it). Status corrected `open` → `dead`; see **E26**.

**Gate — green, and widened.** The gate as written ("on the 12-lead record") was **not
sufficient** — see **E24**. What actually carries the stage:

- **Tier 2, all 218 corpus records:** `Sync_Beats` fed MATLAB's own per-lead FPTs
  (`QRS_Detection__exit`) reproduces `crpm.npz::FPT_MC_qrs` **exactly**. This gates the vote
  against MATLAB with MATLAB's inputs, decoupled from `QRS_Detection`, across 2/12/15-lead
  records at every rate. **No new deep sweep was needed** — both of `Sync_Beats`' outputs are
  *return values*, so banking the second one directly beats instrumenting for it.
- **Tier 1:** `Annotate_ECG_Multi(…, 'QRS')` reproduces **both** outputs on five records, not
  one — because the 12-lead record is precisely the one where B35 never fires.
- **Gate C, the sabotage matrix** (in `PARITY.md`): every defect sabotaged in-tree, every gate
  re-run, the result committed. This is where the stage's time went.

**What the stage found:**

- **E23 ★★ — Stage 3 shipped a bug, and 525 tests could not see it.** `pos_mat` holds MATLAB's
  **1-based** row numbers, and `:118`'s `pos_mat(:,j) > 0` is its *"was this beat matched"*
  test. Stage 3 stored 0-based positions and kept the `> 0` test, so the beat matching at
  **row 1** was never deleted. `unique` launders it on real data — **0 of 1848** corpus
  lead-tables diverge inside `QRS_Detection` — so Stage 3's goldens *and* Stage 4's 218-record
  sweep were both blind. It diverges on **4 of 218** records in `Sync_Beats`, and
  `sync_beats__posmat_first_row` defeats the laundering outright (MATLAB: **4998**; the buggy
  port: **4996**).
- **E24 ★ — the gate named the one record that cannot see B35.** The fabricated median row
  (`:147`) writes `FPT_Cell` and *cannot* write `FPT_MultiChannel`: turn it off and the first
  output is bit-identical on **all 218 records**. It fires 15× on INCART, 8× on qtdb, 2× on
  mitdb — and **0× on `example10s`**.
- **B34** (the twelve medians have no `> 0` mask, so a lead's "not detected" `0` is averaged in
  as a value — latent now, **live for Stage 10**), **B35**, **B36** (the supplied-FPT
  validation is broken in *both* directions), **B37** (column 13 is never permuted — latent,
  and unexercisable).
- **`Check_Position_ECG_Waves` is a no-op on every QRS-only table**, so no real record can tell
  whether it runs. `argsort_stable` and `unique` are invisible to all 218 records too — 0 of
  them ever produce two beats with the same consensus R.
- **D7** — with two channels the vote is **vacuous** (the self-vote alone clears `V >= 1/2`), so
  ECGdeli does not vote at all on **83 of the 218 corpus records**.

**The lesson worth carrying into Stage 6+:** *ask what in the pipeline could be **absorbing**
an error, and aim a fixture at it.* Stage 4 (E21) found that a refinement stage launders
everything upstream of it. Stage 5 found the same shape one level up — `unique` silently
repaired a real indexing bug for two whole stages. Wherever the algorithm has a step that
*normalises*, *dedupes* or *re-derives*, the gate downstream of it is weaker than it looks.

---

### Stage 6 — Signal blanking: `Remove_PQRS` / `Remove_QRST` / `Remove_QRS_single` ✅ DONE (2026-07-14, `c49cdbd`)

**Delivered:** `remove_pqrs.py`, `remove_qrst.py`, `remove_qrs_single.py`,
`_shared.poincare_score()`, `compat.mmin2`/`mmax2`/`mlinspace`, `tools/matlab/gen_stage6_goldens.m`
(the last deadline-bound MATLAB this stage will ever need), `tools/matlab/sabotage_stage6.py`,
and the B7b `fixed` branch.

The three functions stayed three functions. They *look* like twins and diverge in six places
(baseline block live / commented out / absent; sigmoid span −6..6 vs −7..7; `Remove_L` and
`Remove_R` by different formulae from different FPT columns; two outputs vs three). Fusing
them would also have had to parameterise **B7b**, which exists *only* as a difference between
two branches of one function — and a bug you must deliberately reintroduce is a bug that
quietly stops being reintroduced. Exactly one line was extracted: `poincare_score()`, and
that line is the stage's headline.

**Gate — green.** `Remove_QRST` reproduces MATLAB on **all 1849 corpus lead-records**
(`sig_killed` at 2.2e-16, `perc` **bit-exact**); `Remove_PQRS` reproduces `intervalSigmoid`
**exactly** on all 1849 and `replaced_signal` on all 1837 of the new sweep;
`Remove_QRS_single` reproduces **all three** outputs on 1837. `make ci` (ruff, `mypy --strict`,
**481** tests), **930** with Tier 2. Exact on the first run, for the third stage running — so
the whole stage went into the **Gate C sabotage matrix** (`PARITY.md`), which is where the
findings are.

**What the stage found:**

- **E27 ★★ — `*1/sqrt(2)*` is a DIVISION, and the obvious spelling breaks 19 records.** Six
  files carry the line; `_shared.py:130` already had it right *by luck of transcription*,
  with nothing recording why. Now owned by `poincare_score()` with the measurement in its
  docstring, for Stages 7 and 9 to inherit.
- **E28 ★ — §0's "Stages 6–8 already have their ground truth on disk" was wrong for this
  stage.** `Remove_QRST` was fully banked (input, both outputs, one workspace — a **free**
  1849-lead gate). `Remove_PQRS`'s `replaced_signal` was **clobbered** by
  `T_Detection.m:67`. `Remove_QRS_single` had **nothing at all**, and its third output had
  never been observed by anything. The last two were bought from MATLAB before the deadline.
- **`intervalSigmoid` — the only `Remove_PQRS` output the 9.4 GB sweep banked — is BLIND to
  the sigmoid span and to the entire baseline block** (0 of 1849, both). The **composition
  gate** covers them, and it cost no MATLAB: push `replaced_signal` through Stage 2's
  already-exact filters and land on the banked `signal`.
- **★ Stage 6 is the first gate in the project that can see `mstd`.** Stage 4 measured it as
  structurally blind (E21) because `Dx` is scale-normalised. Here `Thl1`/`Thl2` are
  **absolute** thresholds on the Poincaré mask, so `ddof` reaches `perc`: **137 of 1849**.
- **B41** — `Remove_QRST` **throws on any FPT with fewer than 3 beats**, and
  `P_Detection.m:98` calls it unguarded. A live crash path nobody had recorded.
- **B7b has two doors**; E4 corrected the register once and stopped one short. **B38** is one
  defect wearing three faces (a crash, a *different* crash, and silent corruption). **B39** —
  `Remove_QRST`'s Poincaré block is **dead code on 549 of 1849 leads**. **B40** — no
  `double()` guard, so `P_Detection` can blank in single precision.
- **`compat.mmin2` is inert** — added on a hypothesis (`min(NaN, ·)`) that the code then
  refuted: B41 throws before a NaN can escape. Kept, banked, and documented as inert rather
  than sold as a gate.

**The lesson worth carrying into Stage 7+:** *the cheap gate and the gate that works are
rarely the same gate, and the cheap one is the one you already have.* `intervalSigmoid` was
free, exact on 1849 leads, and blind to most of the function. Before trusting a banked
checkpoint, ask what it **cannot** move — and if the answer is "most of the code", go and
compose the one that can.

---

### Stage 7 — `T_Detection` ✅ DONE (2026-07-14)

**Delivered:** `t_detection.py` (the port, split into eight private stages that mirror the nine
MATLAB checkpoints 1:1), `compat.mmedian`, `tools/matlab/gen_stage7_goldens.m`,
`sabotage_stage7.py`, `tally_stage7.py`, six named `fixed`-mode toggles, and the `'QRST'`/`'T'`
wiring in `Annotate_ECG_Multi`. **`make goldens-broad` also ran — the project's last
deadline-bound item is retired.**

**Gate — green, and much wider than the one written here.** The gate as originally written
(*"`TPOS_vector`, `T_type`, `TPEAK/TON/TOFF` exactly match, all 12 leads, fs ∈ {250, 500,
1000}. Assert the fs<224 Hz crash is reproduced"*) was **insufficient on both clauses** — see
E33 and the B15 correction below. What actually carries the stage:

- **Tier 2, all 1849 corpus lead-records × 8 checkpoints**, fed MATLAB's own
  `signal_prefiltered` and the input FPT reconstructed from `@exit` by zeroing cols 9–12.
  Every integer bit-exact; `signal`/`Dx` at a documented `atol=1e-10` (the five-filter
  composition; PARITY).
- **End-to-end** `Annotate_ECG_Multi(…,'QRST')`, **both** outputs, 4 records × 250/257/360/500 Hz.
- **Group C** — the branches no corpus record reaches, every fixture run on the *instrumented*
  tree so it **proves** it took its branch.
- **Gate C, the sabotage matrix** (PARITY), which is where the stage's time went.

**What the stage found:**

- **E32 ★★ — the obvious fix for B23 is a no-op.** Borrowing `Check_T_Wave.m:143`'s
  `isempty(MP_plus)` guard — the plan of record — rescues **0 of the 178** leads it targets:
  `MP` is `0×2` there, so the guard's own fallback `median(MP(:,1))` is NaN again. A *fourth*
  unreachable block. The real door is `:217`, in this file, which tests the length **before**
  the trim that empties it.
- **E33 ★★ — three compat primitives are invisible to this stage's 1849-lead gate.** Sabotage
  `mfindpeaks`, `argsort_stable` or `poincare_score` and **not one record moves** — `Dx` is a
  continuous float, so exact plateaus and sort ties never occur. They are still essential
  (`poincare_score` is load-bearing in `Remove_QRST`; `mfindpeaks`' plateau rule is what keeps
  `:326` dead), which is the point: *a primitive can be essential to the project and invisible
  to the stage you are standing in.*
- **E34 ★ — Gate C caught a bug in the *fix*.** B23's `fixed` arm moved **180** leads where the
  bug is on **178**: it was also rewriting two leads B23 never touches. A `moved > 0` assertion
  passes; only the exact count exposes it.
- **B42/B43/B44** — three live crash paths nobody had recorded (`:151`'s half-second window,
  `:212`'s <3-beat shape rule, `:178`'s undefined `zerocrossings`).
- **The register was wrong about B11 and B15.** B11 is **30** wrong sites and exactly **2**
  right, not "~25 and ~4". And **B15 is not an unconditional sub-224 Hz crash** — the column-5
  read is short-circuited, so at fs=200 it throws on **9 of 12 leads and not on aVL/V2/V3**. A
  port raising unconditionally below 224 Hz would have passed the gate as written; the negative
  control is now banked beside the crash.
- **B13 and B19 fire on 0 of 1849 leads** and are Group-C-only. B13 *hides* B19 (a stale tail
  refills the vector that B19 needs empty), so the B19 fixture had to be **searched for**.
- **`:508`'s clause D was silently dead** in the first run — the filters return an `(N,1)`
  column and `np.diff` defaults to `axis=-1`, so `sum(diff(...))` was `0` and `D` was `0 < 0`
  on every beat. It cost one beat in ten on the first lead tried.
- **§7's own text was wrong about the running means:** `:508` reads a **NaN**-initialised
  `TOFF_vector` (hence a *prefix* mean via `nanmean`), not a zero-initialised one. Sabotaging
  that moves **1793 of 1849** leads.

**The lesson worth carrying into Stage 8+:** *a guard that exists is not a guard that fires, and
a fix that compiles is not a fix that fixes.* Both of this stage's headline findings are the
same shape — a plausible, reviewable, **borrowed** repair that changes nothing (E32) or changes
too much (E34). Run the fix against the state it is supposed to repair, and **pin the count**.

---

### Stage 8 — `P_Detection` ★ ✅ DONE (2026-07-14)

> ⚠️ **Three things Stage 7 learned that Stage 8 inherits.** (1) The deep sweep banks
> `P_Detection`'s checkpoints — **audit them per *variable*, not per function** (E28/E29): a
> checkpoint that fires after an in-place overwrite banks the overwrite. (2) `P_Detection`
> calls `Remove_QRST` **unguarded**, which throws on any FPT with fewer than 3 beats (**B41**).
> (3) Its `fixed`-mode fixes must be **run against the state they claim to repair, with the
> count pinned** — Stage 7 shipped one fix that rescued 0 leads (E32) and another that moved
> 2 leads too many (E34), and both read perfectly in review.

477 lines. Gaussian band-pass (`fspecial`), custom quadratic-spline SWT (`h = [1/8,3/8,3/8,1/8]`, `g = [0,-2,2,0]`, unnormalized), PCA+Mahalanobis outlier rejection, rolling 50-beat template delineation.

- `pca(...,'NumComponents',1)` + `mahal(score,score)` → closed form `(s-mean(s))²/var(s,ddof=1)`; the PCA sign convention is irrelevant because the score is only used squared. **No sklearn needed.**
- ⚠️ **`mconv_same` matters here**: the LP Gaussian kernel length is `round(8*sigma)`, which is **even at fs=500** — exactly where MATLAB and NumPy `'same'` disagree.
- ⚠️ `P_Detection` **never transposes its input** — a column vector is a hard precondition.
- **B16:** `p_pos(i,6)` is written where `(i,7)` was meant (Pon clobbered instead of Poff clamped).
- **B17:** the retry loop's entry test uses `and(...)`/`|| p<=on` and its continue test uses `xor(...)`/`&& p>=on` — different, partly contradictory predicates.

**Gate — green, and the written one above was UNACHIEVABLE.** Every prior stage found its gate
*insufficient*; this is the first to find its gate *impossible*. `:203` decides the P peak by
sorting two `|amplitude|`s that can agree to **one ULP**, and MATLAB's `conv` is not
bit-reproducible by any NumPy/SciPy method (five tested). What actually carries the stage:

- **Tier 2, all 1849 corpus lead-records**, every stage replayed independently against its own
  checkpoint. **1828/1849 exact; the 21 that differ are all measured near-ties, zero unexplained**,
  and the set is **pinned exactly** rather than absorbed into a tolerance — which is what would
  have hidden B48.
- **`take_wt_max = 0`** — the entire `else` half of `search_p`, 35 lines and six sub-branches, on
  8 records × 2 leads × 7 rates. It had **zero ground truth** before this stage (E28's shape).
- **Group A–G**, 53 Tier-1 fixtures: five crash doors, the shape rules, the kernels no checkpoint
  holds, and the 34 MATLAB scalar semantics that decide each one.
- **End-to-end `'all'`** — the toolbox's **default** entry point, gated for the first time.
- **Gate B** (`tally_stage8.py`) and **Gate C** (`sabotage_stage8.py`), in PARITY.

**What the stage found:** E37–E40 and B45–B48; **B16 downgraded to *dead code*** and **B18 to
*inert*** — both proven. See `porting/PARITY.md`.

**The lesson worth carrying into Stage 9+:** *the plan's most confident claim was its most wrong
one.* "`mahal` will throw on a rank-0 score — buy it day 1 or the port has a hole it cannot see"
was the Stage-8 plan's starred risk. It does not throw. The hole was elsewhere, four lines down,
and the only reason we know is that the probe was actually **run** instead of reasoned about.

---

### Stage 9 — `Check_T_Wave` + `Create_Template`
Off the hot path (nothing calls them), but D2 says port them.

⚠️ **`Create_Template`'s documented default call `Create_Template(sig,fs,FPT)` cannot run** (**B8**): `if isempty(varargin), varargin='ECG'; end` turns `varargin` into a char array, and the next `varargin{1}` throws "Brace indexing is not supported". It also contains the repo's **only** `randn` (`:136`) — on an early-return warning path. Replicate, document, and mark that path as untestable-by-golden.

`Check_T_Wave` has two ~10-line **unreachable** blocks (**B14**), because `all([])` is `true` in MATLAB, making `isempty(X) && ~all(...)` a contradiction.

**Gate:** goldens where runnable; explicit tests asserting the *non*-runnable paths raise the same way MATLAB does.

---

### Stage 10 — Feature extraction + full pipeline parity ★
`ExtractAmplitudeFeaturesFromFPT`, `ExtractIntervalFeaturesFromFPT`, and the complete `Annotate_ECG_Multi` (`'all'` / `'PQRST'`).

⚠️ `ExtractIntervalFeaturesFromFPT` hardcodes a `2.*` scale factor to convert samples→ms — i.e. **it silently assumes fs = 500 Hz** and is wrong by 2× on the bundled 1000 Hz example. This is a genuine upstream bug (**B25**), and a prime candidate for the `strict_matlab=False` fix. Uses `maxk`/`mink`.

**Gate — the headline milestone, three parts:**

1. **Parity.** Running the exact `Annotate_ExampleECG.m` pipeline (baseline removal → HP/LP → notch → isoline → `Annotate_ECG_Multi`), Python reproduces `FPT_MultiChannel` and all 12 `FPT_Cell` entries **exactly**, plus both feature arrays to 1e-9 — on the bundled example **and across the full Tier-2 corpus** (§6.1): every sample rate, all leads, thousands of records. Parity on one record is a demo; parity on the corpus is a port.
2. **Coverage.** ≥90% branch coverage on `src/ecgdeli/_matlab/processing/`, with every uncovered branch explained in `PARITY.md` (§6.2).
3. **Clinical validation.** Delineation metrics against the QTDB and LUDB expert annotations, reported in **both** `strict_matlab` and `fixed` mode (§6.5). Because `wfdb` yields those annotations **0-based**, they are compared against the 0-based facade **with no shift anywhere in the comparison path** (D4) — the one place a stray `±1` would be hardest to notice.

**This is the moment the port is "done" in the sense that matters.**

---

### Stage 11 — `Get_P_Morphology`
Deliberately last: **the hardest to match numerically**, and a leaf feature nothing else depends on.

- `designfilt('lowpassfir', ...)` → an FIR filter *object*. MATLAB's design (order, window/equiripple) must be reproduced or its coefficients dumped and pinned. Plan: **dump the taps from MATLAB and golden-test against them**, then reimplement.
- `padarray` → Image Processing Toolbox (available).
- Full `findpeaks` with `'MinPeakProminence'`, `'MinPeakDistance'`, `'SortStr','descend'`, plus width/prominence outputs. MATLAB's width/prominence definitions differ subtly from `scipy.signal.peak_widths` (reference-level conventions). Expect this to be the fiddliest matching work in the project.

**Gate:** `PMorph` (integer class labels −3…3) matches exactly; `Peaks` to 1e-9.

---

### Stage 12 — Public API, docs, release
`ecgdeli.annotate(signal, fs)`, `filter_ecg()`, the `FPT` dataclass — **0-based throughout (D4)**, snake_case, full type coverage, docstrings carrying the MATLAB provenance. The README must state the indexing convention prominently and show the `to_matlab()` escape hatch, since anyone arriving from the MATLAB toolbox will expect 1-based and needs to be told once, loudly, that they won't get it.

Port `Annotate_ExampleECG.m` to a script/notebook and reproduce its figures. `README`, `PARITY.md` finalized, `CITATION.cff` carried over, GPL-3.0 inherited from upstream. Publish to PyPI.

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
| `Get_P_Morphology`'s `designfilt` FIR + full `findpeaks` prominence/width semantics don't match | Medium | Isolated to Stage 11; nothing depends on it. Dump and pin the FIR taps. Accept a documented tolerance if exactness proves infeasible. |
| Golden files bloat the repo | Low | Two-tier scheme (§6.3): int16 5 s snippets + single-lead intermediates committed under a 1 MiB `make check-size` gate; everything else gitignored and generated on demand. |
| PhysioNet unavailable, or a database is revised and record contents shift | Low | `tools/corpus.toml` pins record IDs **and a SHA-256 per file**, so a silent upstream change fails loudly instead of quietly moving the goldens. Tier 1 is committed, so CI never depends on the network. |
| Corpus records hit MATLAB crash paths (**B7**, **B15**) during bulk golden generation | Medium | Expected, not a defect — those crashes are part of the spec. `gen_goldens.m` wraps each record in `try/catch` and records the **failure mode** as the golden, so the port is validated against MATLAB's errors too, not just its successes. |
| MATLAB **trial** license expires mid-port | **High** | **Generate the complete golden set — every checkpoint, every sample rate, all 12 leads, all filter branches — during Stages 0–1, while the license is live.** Do not defer golden generation to the stage that consumes it. Once the goldens are on disk, the rest of the port needs no MATLAB at all. |
| Accumulated float drift flips an `argmax` and shifts a sample index | Medium | The checkpoint dumps localize it immediately. Observed drift is ~1e-13, ~3 orders below anything that could flip a realistic comparison. |

> **The license-expiry risk is the one that can actually sink the project.** Front-load golden generation.
>
> **The MATLAB R2026a trial on this machine expires `2026-08-03`.** (Measured from `/opt/MATLAB/R2026a/licenses/trial_13956355_R2026a.lic`.) Every golden must exist on disk before then; after that date nothing in `tools/matlab/` can be re-run, and any stage still lacking its ground truth loses it permanently. Stage 0 banked the artefacts that cost minutes (compat primitives, the two `designfilt` FIR tap vectors, the crash-path `MException`s, filtering). The multi-hour runs — `make goldens-deep` and `make goldens-broad` — are still outstanding and must land before the deadline.

---

## 10. Bug register (seed for `PARITY.md`)

| ID | Location | Defect |
|---|---|---|
| B1 | `Sync_Channels.m:143` | Calls `Sync_Class`, **which does not exist in the repo**. Function cannot run. |
| B2 | `Sync_Channels.m:169` | Sorts by column 3 (P-offset) instead of 6 (R); the permutation is applied to one output but not the other → the two returns are mutually misaligned. |
| B3 | `Sync_R_Peaks.m:122` | No `isempty(M)` guard (both siblings have one) → throws when no beat is accepted. |
| B4 | `QRS_Detection.m:271` | `QRS_region` built from the **untrimmed** `R_Synced`, then indexed with **trimmed** row numbers → row misalignment whenever trimming fires. |
| B5 | `QRS_Detection.m:278` | Tests `R_Synced(1)+WB` where `R_Synced(end)` is meant, then keeps the tail. |
| B6 | `Check_Small_RR.m:57` | The `d1 > d2` roughness comparison appears **inverted** (removes the beat that yields the *rougher* series). |
| B7 | `QRS_Detection.m:156` | `rms_Dx_base` never preallocated; `n2 = -1` for signals < 4 s → "Undefined variable" throw. |
| B8 | `Create_Template.m:55` | `varargin='ECG'` makes it a char array; the next `varargin{1}` throws. **The documented default call cannot run.** |
| B9 | `T_Detection.m:226,239` | MP/SP loop indexes with the loop counter instead of `Ind_QRS_normal(i)` → the normal-beat selection is silently discarded. (Same bug at `Check_T_Wave.m:131`.) |
| B10 | `QRS_Detection.m:245` | `cell(3)` creates a **3×3** cell array, not 3×1. Works only by accident of linear indexing. |
| B11 | `T_Detection.m` (~25 sites) | **Systematic but inconsistent off-by-one** converting window-relative indices to absolute samples (`+offset` vs `+offset-1`). ~4 sites are correct. T peaks/onsets land 1 sample late. |
| B12 | `T_Detection.m:120` | Right search bound is the midpoint to the **previous** R — i.e. before the left bound → the `find` is almost always empty → always takes the fallback. |
| B13 | `T_Detection.m:157` | `zerocrossings` never cleared between beats; a stale tail can survive into `find`. |
| B14 | `Check_T_Wave.m:173,191` | Two ~10-line blocks are **unreachable**: `isempty(X) && ~all(Dy(X)<0)` is a contradiction because `all([]) == true`. |
| B15 | `T_Detection.m:478` | Hardcoded `Dx(..., 5)` where `lvl` is meant. **Crashes for fs < 224 Hz**; silently selects a different wavelet level at every other rate. |
| B16 | `P_Detection.m:383` | Sets column 6 (Pon) where column 7 (Poff) is meant. |
| B17 | `P_Detection.m:224` vs `:227` | Retry-loop entry uses `and(...)`, continue uses `xor(...)`; `||`/`&&` also inverted. |
| B18 | `P_Detection.m:294` | Uses the global `p(i,1)` where the block-local `p_pos(i,1)` is meant → wrong beat for blocks after the first. |
| B19 | `T_Detection.m:196` | NaN-repair **deletes** `isoPosition(1)` instead of repairing → shifts the array → out-of-bounds. |
| B20 | `Check_T_Wave.m:268` | Misplaced parenthesis: `round(k*(FPT(:,10)+(1-k)*FPT(:,7)))`. `T_Detection.m:529` has it right. |
| B21 | `Create_Template.m:187` | Indexes `Matrix_ecg`'s columns with FPT beat numbers → out of bounds. |
| B22 | `Create_Template.m:222` | De-means `Template`, *then* subtracts `mean(Template)` (now ≈0) from `Template_matrix` → the matrix is never actually de-meaned. |
| B23 | `T_Detection.m:253` | No empty-guard on the four `median(...)` → `T_type` can be NaN → silently takes the negative branch. `Check_T_Wave` guards this; `T_Detection` doesn't. |
| B24 | `QRS_Detection.m:53` | `size(varargin,1)==2` is never true for a row cell → the `'mute'` option is **unreachable**. |
| B25 | `ExtractIntervalFeaturesFromFPT.m:71-81` | Hardcoded `2.*` samples→ms factor **assumes fs = 500 Hz**; wrong by 2× on the bundled 1000 Hz example. |
| B26 | `QRS_Detection.m:428` vs `Check_R_Peaks_Multi.m:237` | `donoff` is 25 ms in one and 20 ms in the other; **both comments say 20 ms**. |
| **B27** | `Get_P_Morphology.m:58,226` | **Added 2026-07-13.** Both `designfilt` calls hardcode `'SampleRate', 1000`, ignoring the `samplerate` argument. Same class as B25 — and the silver lining is that it makes the FIR taps record-independent, so there are only **two** tap vectors in the whole project. |
| **B28** | `Annotate_ExampleECG.m:102,110` | **Added 2026-07-13.** The example extracts `FPT_Cell{3,1}` and plots `ecg_filtered_isoline(:,3)` — **lead 3** — while naming the variable `FPT_LeadI`. Not a library bug, but a landmine in Stage 12's "reproduce the figures" gate. |

The live register, with replication status and measured `MException` identifiers, is `porting/PARITY.md`.

---

## 12. Errata

Found while building the Stage-0 harness; each verified against MATLAB R2026a on this machine. Details and evidence in `porting/PARITY.md`.

| # | Correction |
|---|---|
| **E1** | **Stage 4's gate quoted the wrong R peak.** `4482` matches neither `FPT_Cell{1}` (**4481**) nor `FPT_MultiChannel` (**4483**). The gate now names which table it asserts. In a port whose register is largely off-by-ones, a wrong reference value in the gate is the most expensive error available. |
| **E2** | **Stage 0's gate contradicted §9/§11** — it asked only for the filtering goldens, while §9 says to generate everything while the license lives. Resolved by splitting on cost, not on stage: Stage 0 banks everything that takes **minutes** (compat primitives, the two `designfilt` FIR tap vectors, crash-path `MException`s, filtering), and the multi-**hour** deep-checkpoint and broad-sweep runs are deferred to their consuming stages, one `make` call away. |
| **E3** | **§6.3's snippet arithmetic was 2× low** (120 KB, not 60 KB, for a 5 s 12-lead @500 Hz int16 snippet). The 1 MiB cap has since been relaxed by decision; the tier split, not the byte count, is what keeps the repo sane. |
| **E4** | **B7's second site was mis-stated.** `Remove_QRS_single` does *not* throw on a single-beat FPT — a realistic beat takes the guarded branch. Reaching the unguarded `:99` requires `FPT(i,6) == 0`, the "not detected" sentinel. See PARITY. |
| **E5** | **Every §5 checkpoint requires instrumenting the MATLAB source.** All three detectors return only `FPT`; `T_Detection`'s help block advertises ten outputs against a one-output declaration. The plan assumed these intermediates were obtainable from outside. They are not — hence `tools/matlab/instrument.py` and the three G-instr gates. |
| **E6** | **`decimate` does not sample at phase 0, and §2's table missed it.** §2 caught the `r == 1` landmine but assumed `r > 1` keeps `y(1:r:end)`. It does not: `decimate.m` computes `nbeg = r - (r*ceil(nd/r) - nd)` and keeps `y(nbeg:r:nd)` — a start offset that depends on the signal **length**. `fs = 1000` gives `r = 2`, where `nbeg = 2`, so the naive slice shifts **every R peak by one sample** — exactly the failure Stage 4's gate cannot diagnose. Worse, `nbeg` is 1 for *some* `(nd, r)` pairs, so the naive slice is intermittently correct (6 of 12 measured pairs) and the bug hides. Now pinned across `nd ∈ {999,1000,1001} × r ∈ {1..4}`. |
| **E7** | **§2's `filtfilt` recipe is incomplete.** It gives `padlen = 3*(max(len(b),len(a))-1)` but omits that MATLAB computes the order with **trailing zeros stripped**. `zp2sos` renders an odd-order filter's first section as a first-order one zero-padded to biquad width, and every Butterworth in ECGdeli is order 3 — so it gets `3*(2-1)=3`, not `3*(3-1)=6`. Without the strip the error is **~1e-1** on every filtered signal in the toolbox; with it, 2.2e-12. |
| **E8** | **The even-kernel `conv 'same'` trap fires at fs = 257 as well as fs = 500.** §2 and Stage 8 name only fs=500. The P_Detection low-pass kernel is `round(8·sigma)` taps, which is **22 at 257 Hz** and 42 at 500 Hz — both even. INCART (257 Hz) is in the corpus, so the one-sample shift is live there too. |
| **E9** | **§2's `zpk2sos` claim is false for the low-pass.** MATLAB `zp2sos` and SciPy `zpk2sos` factor a 3rd-order Butterworth **low**-pass differently — MATLAB gives the real-pole section one zero, SciPy's default `pairing='nearest'` gives it two. `pairing='keep_odd'` matches bit-exactly (2.2e-16). The **high**-pass agrees under both, which is how the original check passed. Because `filtfilt` runs per section, the split also moves `padlen` from 3 to 6, so it perturbs the **edge transients** — worth **7.8e-05…1.1e-01** on a *bare* signal, but only **~1e-15** inside `ECG_Low_Filter`, whose 10 s edge extension absorbs it. **So Stage 2 could not have caught this from its outputs; the SOS matrices are now golden-pinned directly.** The hazard is live for any later stage that `filtfilt`s an unpadded signal. |
| **E10** | **`compat.mhist` (Stage 1) built its bin edges from the centres; `hist.m` does the reverse.** `xx = miny + binwidth*(0:nbins)` first, centres derived from it. The two differ by one ULP — irrelevant on smooth data, decisive on **quantised** data, where samples sit exactly on edges. It misbins 1618 samples on the bundled 1000 Hz record and, on lead 10 at 512 bins, moves the histogram mode a whole bin → a **3e-3 DC error on the entire lead** from `Isoline_Correction`, silently. **It is a quantisation bug, not a rate bug**: real PTB-XL @500 Hz and QTDB @250 Hz snippets are hit too. Stage 1's goldens (small integer vectors, constants) and four of the five filtering goldens (**resampled**, hence smooth) structurally could not see it. Fixed in `compat.py`; strictly better on every pre-existing golden. |
| **E11** | **The Stage-0 filtering goldens were not self-consistent.** `gen_filter_goldens.m` filtered the full 10 s × 12-lead signal, then sliced lead 1 / 5 s out of *both* input and output — valid only for a pointwise operation, and none of the six are (`Isoline_Correction`'s offset is a histogram mode over the whole signal). The committed goldens therefore shipped `x_5s` beside `f(x_full)`: **a correct port failed them by ~one bin width**, and the failure looks exactly like an off-by-one in the port. Repaired by slicing the input first; pinned forever by `test_the_golden_is_self_consistent`. |
| **E12** | **B6's line number is wrong.** The inverted comparison is at `Check_Small_RR.m:59` (`if d1>d2`), not `:57`, which merely defines `d1`. |
| **E13** | **B3's line number is wrong, and the crash golden already said so.** `Sync_R_Peaks.m:122` builds the 0×13 zeros table without complaint; it is `:123`'s `sort(M(:,6))` that dies. `tests/goldens/crash/B3_sync_r_peaks_empty.npz` has carried `stack_line = 123` since Stage 0 — nobody read it. The *guard* belongs at :122; the *throw* is at :123. |
| **E14** ★ | **Stage 3's headline gate cannot catch the bug it is named for.** The plan calls the round-trip `to_matlab(to_python(x)) == x` "the test that catches the `−1` bug". It does not. **Any injective encoding passes it**, including `to_python = t−1` / `to_matlab = p+1` — the exact adapter §4.1 warns about, which turns "not detected" into `−1` and reads the last sample. It equally passes for a `+1` adapter that hands out every position one sample late, so it cannot even pin the shift's *direction*. **Measured:** sabotaging `fpt.py` into the naive `−1` shift leaves `test_round_trip_real_goldens` **green (12 passed)** while `test_missing_cells_are_not_usable_indices` fails. The gate needs three tests, not one — reversibility, the poison, and an absolute anchor against the signal — plus an in-tree negative control. This is the third "gate that cannot fail" this project has shipped (cf. E11, `test_the_guard_bites`), and the first one that was in the plan by design rather than by accident. |
| **E15** | **Stage 3's gate item 3 asserts a modelling error.** It asks that columns "1–3 and 9–**13**" report as missing on a QRS-only FPT. Column 13 is the **class label**, not a fiducial point: its `0` is a *value*, not an absent detection, and it is `0` in every FPT ECGdeli produces — including a full PQRST one. Corrected to 1–3 and 9–**12**. `fpt.py` keeps the class column in a separate field of different shape and dtype, so the wrong assertion cannot even be written. |
| **E16** | **`NaN` reaches column 9, not just 10 and 12.** `T_Detection.m:524` guards with `all(FPT(:,10)~=0)`, and `NaN ~= 0` is **true** in MATLAB — so a NaN T-onset passes the guard and `:526` propagates it into the J point. Any validation keyed to "NaN is legal only in columns 10 and 12" would reject genuine MATLAB output. (Moot in practice — see E18 — but the model must not encode the false constraint.) |
| **E17** ★ | **The committed goldens structurally cannot see the bug Stage 3 ports.** All 12 snippet FPTs have a minimum RR of **256 ms**, so `Check_Small_RR`'s `while ~isempty(RR250pos)` loop **never executes on any of them** — and **B6 lives inside that loop**. A golden set built from them would pass against a port that omitted the loop entirely. A corpus sweep found **7 of 218 records that do reach it** (mitdb 106/107/200/203, qtdb sel49/102/104) — so real-data coverage was available all along, and `corpus.toml` had *predicted* it: mitdb/106's entry reads "frequent PVCs → Check_Small_RR". Generalises: **"we have goldens for f" and "our goldens exercise f's interesting branch" are different claims**, and only the second one is worth anything. `test_the_check_small_rr_goldens_actually_enter_the_loop` now asserts the difference. |
| **E18** ★ | **§4.1's `NaN` sentinel is unreachable from ECGdeli's own pipeline.** §4.1 justifies the three-state FPT model partly on `T_Detection` leaving `NaN` behind for "beats whose refinement window overran". It never does. Reading `T_Detection.m:397-515`, the assignment is **total**: the `:419` guard (`L_width<2 \|\| R_width<2 \|\| overrun`) — i.e. *precisely the overrun case* — writes a 75 ms fallback into **both** vectors, and the TON (`:463-486`) and TOFF (`:495-513`) cascades each terminate in an unconditional `else`. The `nan(...)` initialisation at `:393-394` is defensive and never survives. **Confirmed empirically: 0 of 218 corpus records produce a NaN FPT cell**, and every committed FPT golden is `uint16`, which structurally cannot carry one. The three-state model is kept regardless — it costs nothing, the source clearly intends it, and an FPT can arrive from a user or another toolbox — but the `FAILED` state is validated by synthetic tables only, and **no golden can ever validate it**, because the pipeline cannot produce it. The `0` sentinel, which is what actually causes the `−1` bug, is real and abundant. |
| **E19** | **B7's line number is wrong, and — for the third time — the crash golden already said so.** The register blames `QRS_Detection.m:156`, the missing `rms_Dx_base` preallocation. The **throw** is at **`:186`** (`rms_Dx = threshold(H)*rms_Dx_base`), the first *use*, thirty lines below and inside the `H` loop. `tests/goldens/crash/B7_short_signal.npz` has carried `stack_line = 186` since Stage 0 and nobody read it — precisely the E13 pattern, precisely the E17 lesson. A port that raises at loop entry produces a stack that does not correspond to MATLAB's. |
| **E20** ★ | **`make goldens-deep` and `make goldens-broad` had never run.** Both passed `tools/corpus.toml` as `gen_goldens`'s `MANIFEST` argument, but `gen_goldens.m:39` does `jsondecode(fileread(...))` and its own docstring names `data/manifest.json` — the *resolved* manifest that `fetch_corpus.py` writes. The TOML made both targets **throw on contact**. So the two **deadline-bound** items in §0 — the only things in this project that can be lost permanently — were not merely "outstanding", they were *unrunnable*, and the one-record deep golden on disk (`example10s`) had been produced by hand from an ad-hoc manifest. Fixed in Stage 4; the full 218-record sweep now runs clean. **The lesson is the same one as E17, one level up: a deadline-bound target nobody has executed is not a plan, it is an assumption.** |
| **E21** ★★ | **The FPT parity gate is structurally blind to two compat primitives, and §7's Stage-4 gate did not know it.** The stage's gate is "R-peak sample indices exactly equal MATLAB's". Measured across all five rates: sabotaging **`mdecimate`** into the naive `y[::r]`, or **`mstd`** into `ddof=0`, leaves the FPT **bit-identical on every record**. Neither is luck. `Dx` is divided by `std(Dx)` and every threshold after it is a *quantile of `Dx`* — so the sweep is **scale-invariant** and `ddof` cannot reach the output at all. And the wavelet sweep only produces a **seed**: `select_qrs_peaks` re-derives R/Q/S from the *original* signal's extrema within ±100 ms, which absorbs a one-sample decimation phase error whole — while at 500 Hz `r == 1` and at 250/257/360 Hz nothing decimates. **So a Stage-4 gate built only on the committed FPT goldens passes a port carrying E6's decimate bug.** What pins those two is the `@dx_ready` checkpoint, which exists only because E20 was fixed and the deep sweep ran. **Generalises, and it is the sharpest form of the E17 lesson yet: "the gate is exact on the final output" does not imply "the gate constrains the code that produced it."** An algorithm with a refinement stage launders errors in everything upstream of it — and T_Detection and P_Detection both have one. |
| **E22** | **`MANIFEST.json` recorded a SHA-256 for every *gitignored* golden.** Invisible while the deep tree held one record (388 entries, 88 KB). The first real corpus sweep made it **57,993 entries and 14.3 MB** — a committed file that was, by a wide margin, the single biggest contributor to the `make check-size` budget it exists to help police, and which failed CI. It was also meaningless: the Tier-2 tree is gitignored and regenerated per machine, so pinning hashes for its 58,000 files in a *committed* file records nothing anyone can verify. The manifest now covers only what is in git (70 files, 14 KB), plus a one-line summary of the local tier. |
| **E23** ★★ | **Stage 3's `Sync_R_Peaks` shipped a real indexing bug, and every gate this project had was blind to it.** `pos_mat` holds MATLAB's **1-based** row numbers — `Sync_R_Peaks.m:118` uses `pos_mat(:,j) > 0` as its *"was this beat matched"* predicate, with `0` as the no-match fill. The port stored **0-based** positions and kept the `> 0` test, so a beat that matched at **row 1** read as unmatched and was never deleted. This is the project's **first port-authored bug** (as opposed to a replicated MATLAB one). It survived because `unique` **launders** it: the undeleted beat is re-matched on the next outer pass, emits a *duplicate* consensus row, and `unique` collapses it. **Measured: 0 of 1848 corpus lead-tables diverge inside `QRS_Detection`**, and Stage 4's full 525-test suite — the 218-record sweep included — stayed green with the bug in place. In `Sync_Beats`, where the leads genuinely disagree, **4 of 218 records diverge**; and `sync_beats__posmat_first_row` defeats the laundering by construction (channel 2's *first* beat is a late one, so the re-matched leftover emits a median 2 samples off the consensus and there is nothing for `unique` to collapse). **MATLAB: `R = [500 4998 5802 6602 7402]`. The 0-based port: `4996`.** Fixed; Stage 4's gate stays green after the fix, which is what proves it was masked rather than absent. **Generalises, and it is the sharpest lesson since E21: ask what in the pipeline could be *absorbing* an error, and aim a fixture at it.** A `unique`, a re-derivation, a refinement, a normalisation — each one is a place where a gate downstream is weaker than it looks. |
| **E24** ★ | **Stage 5's gate named the one record that cannot see the stage's headline bug.** §7 asked for "`FPT_MultiChannel` and every `FPT_Cell{i}` … on the 12-lead record". But `Sync_Beats.m:147` (**B35**) hands a channel that *missed* a beat the cross-channel **median row**, and that branch writes `FPT_Cell_Synced` and **cannot** write `FPT_Synced`. Measured: turn the fabrication off and the first output is **bit-identical on all 218 corpus records**. And on a clean 12-lead record every lead sees every beat, so the branch **never fires on `example10s`** — 0 fabricated rows, against 15 on INCART, 8 on qtdb__sel104 and 2 on mitdb__106. So the gate, as written, was satisfiable by a port that never implemented B35 at all. Widened to five records (2-lead and 12-lead, all five rates). Same class as E17: *"we have goldens for f" and "our goldens exercise f's interesting branch" are different claims.* |
| **E25** | **B31 is unreachable from all three of its callers.** The register says `Check_Small_RR.m:77`'s value-based `removed_index` is reachable "because `Sync_R_Peaks.m:105` fills column 6 with `round(median(...))`, which can collide". The medians can collide — but **every caller runs `unique` on column 6 immediately before calling `Check_Small_RR`** (`Sync_R_Peaks.m:129`, `Sync_Beats.m:173`, `Sync_Channels.m:175`), so by the time it is called column 6 is *distinct* and the lookup by value is exact. B31 is reachable only by calling `Check_Small_RR` **directly** with a duplicate-R table — which a user can do, since it is a public function, so the entry stays `replicated` rather than `dead`. `test_b31_is_unreachable_from_sync_beats` asserts the precondition on every fixture, so reordering those two lines fails loudly. |
| **E26** | **B2 is dead code, not an open bug.** `Sync_Channels` has exactly three exits: the single-channel return (`:51-56`), the empty-vote return (`:161-165`), and the `Sync_Class` throw (`:143`). B2's `sort(M(:,3))` is at **`:169`** — below *all three*. **No input reaches it**, so it can never be validated, by any MATLAB, ever. Status `open` → `dead`; it joins B14 and B24. (Sharpening, too: the register says the permutation "is applied to one output but not the other". In fact `Sync_Beats.m:168`'s `FPT_Synced(:,1:12)=M(ind,1:12);` was **deleted outright** from the copy — only its trailing comment survives, sitting on the bare `FPT_Synced=M;` as a fossil of the statement that used to be there.) The mirror finding is the useful one: §7 called the whole function "unvalidatable", and **two of its three exits return normally and are now golden-pinned.** |
| **E27** ★★ | **`*1/sqrt(2)*` is a DIVISION, and spelling it as a multiplication silently breaks 19 of 1849 records.** Six MATLAB files carry `SCORE=(X-[...])*1/sqrt(2)*[1,-1;1,1]` byte-for-byte (`QRS_Detection.m:306`, `Check_R_Peaks_Multi.m:115`, `Remove_QRST.m:60`, `T_Detection.m:212`, `Check_T_Wave.m:124`, `Create_Template.m:102`). `*` and `/` share precedence in MATLAB and associate **left to right**, so it parses as `((X-MU)*1)/sqrt(2)*M` — a division. `x/sqrt(2)` and `x*(1/sqrt(2))` are algebraically identical and differ by **one ULP**, and one ULP is decisive because `Remove_QRST.m:78`'s fallback mask is an **inclusive** comparison (`>= min(...)`, `<= max(...)`) between rows of `SCORE` that can be *mathematically equal* (any two beats whose `RR_k − RR_k+1` agree). Flip one row's membership → `median(X(index,2))` → `L2` → `perc` → every blanking window. **Measured against the banked `ant` on all 1849 corpus lead-records: divide → 0 wrong, worst 0.0; multiply → 19 wrong, worst 2.674e-03.** `_shared.py:130` already divided, *by luck of transcription*, with nothing documenting why — so a "simplification" was free to land at any time. Now owned by `_shared.poincare_score()`, with the measurement in its docstring and a test that refuses the rewrite. **Generalises: an operand order that looks algebraically free is not free when a downstream comparison is inclusive.** |
| **E28** ★ | **§0's "Stages 6–8 already have their ground truth on disk" is false for Stage 6, and the recovery is the interesting part.** Measured: **`Remove_QRST`** is *fully* banked — `P_Detection.m:98` is its caller and nothing overwrites `replaced_signal` before `P_Detection@exit`, so its **input, both outputs and its FPT sit in one workspace**, 1849 times, with E11 holding by construction; that gate cost **zero MATLAB**. **`Remove_PQRS`**'s `replaced_signal` is **clobbered** — `T_Detection.m:65` returns it into `signal` and `:67`/`:72` overwrite it before any checkpoint — so only `intervalSigmoid` survived. **`Remove_QRS_single`** had **nothing at all** (no caller ⇒ no checkpoint), and its third output `intervalNotSigmoid` had never been observed by anything, anywhere. The last two were generated before the deadline. But the clobbered output was *also* recoverable for free: its **input** was banked, so a **composition gate** — push the port's `replaced_signal` through `ECG_High_Low_Filter` + the two `ECG_Baseline_Removal` passes, all proved exact in Stage 2, and land on the banked post-filter `signal` — pins it on all 1849 leads. **Generalises: before declaring a stage ground-truth-less, ask what the banked checkpoints let you *compose*. A return value a caller overwrites may still be pinned through a function you have already proved exact.** |
| **E29** ★ | **The cheap gate and the gate that works are rarely the same gate.** `intervalSigmoid` was the only `Remove_PQRS` output the 9.4 GB deep sweep banked: free, integer-exact, available on all 1849 leads. It is also **blind to the sigmoid span and to the entire baseline block** — sabotage either and it does not move on a single lead, while the composition gate goes red on 60 of 60. A Stage-6 gate built on "the deep sweep already covers it" would have passed a port that got **both** wrong. This is E17/E21/E24 again, but sharper: the failure is not that the goldens miss a *branch*, it is that an exact gate on a *real output* constrains almost none of the function that produced it. **Ask what a checkpoint cannot move, before trusting what it can.** |
| **E30** | **Stage 6 is the first gate in the project that can see `mstd` — and `mmin2`, added to fix a hazard, turned out inert.** Stage 4 (E21) measured `mstd → ddof=0` as *structurally* invisible: `Dx` is normalised by `std(Dx)` and every threshold after it is a quantile **of `Dx`**, so the sweep is scale-invariant. `Remove_QRST` breaks the symmetry — `Thl1 = 2.5*std(D1)` and `Thl2 = 0.7*std(D2)` are **absolute** thresholds on the Poincaré mask — so `ddof` reaches `perc` on **137 of 1849** leads. The mirror finding is the cautionary one: `compat.mmin2` was added because `Remove_QRST.m:49,50,81,82` wrap `min(...)` around a `median(...)` that *looks* NaN-able. Both NaN sources are closed (**B41** throws before a one-beat `median(diff(...))` can escape; the fallback mask is never empty), and sabotaging `mmin2` into `np.minimum` leaves **all 1849 leads green**. It is kept and banked — the golden is irreplaceable after 2026-08-03 — but recorded as **inert**. *A compat primitive added on a hypothesis the code then refutes is still worth banking; it is not worth believing in.* |
| **E31** | **`replaced_signal` is not bit-exact, and chasing it is a trap.** The floor is **2.2e-16**, from MATLAB's `exp` — *not* its `linspace`. NumPy's `linspace` does disagree with MATLAB's `d1 + (0:n-1).*(d2-d1)/(n-1)` in the last bit, but implementing that spelling **does not recover exactness**, so it was rejected. 2.2e-16 is four orders inside the project's `atol=1e-12`; signals are asserted with `assert_close` and `perc`/`intervalSigmoid` **exactly**. (`compat.mlinspace` does exist — but for a *correctness* reason, not a precision one: `linspace(-6,6,-25)` is an empty vector in MATLAB and a `ValueError` in NumPy, and `Remove_QRST`'s count goes negative on a backwards R column.) The one real precision deviation is **B40**: MATLAB's `single op double` → **single** is the *opposite* of NumPy's promotion, and no operand ordering reproduces it exactly — ~8% of blanked samples land one float32 ULP out. That path is unreachable from ECGdeli itself, is covered by one synthetic fixture, and is logged in PARITY rather than hidden. |
| **E32** ★★ | **The obvious fix for B23 is a no-op, and only measuring it said so.** §7 and the register both note that *"`Check_T_Wave` guards this; `T_Detection` doesn't"* — so borrowing `Check_T_Wave.m:143`'s `isempty(MP_plus) || isempty(MP_minus)` guard reads as the model in-repo borrow. It rescues **nothing**. Measured on all 1849 banked leads: `T_type` is NaN on **178**, and on **178/178** of them `Ind_QRS_normal` is empty and `MP` is `0×2` — so the guard's own fallback, `median(MP(:,1))` on a `0×1`, is **NaN again**. `Check_T_Wave`'s guard is a *fourth* unreachable block (cf. B14, B24, B2). **The real door is `:217`, inside `T_Detection`:** `if length(Ind_QRS_normal)<2` tests the length *before* the `:220` trim `(2:end-1)` that empties it. **178/178** of the NaN leads arrive through the trim; **0/178** through the guard — which is not dead (it fires on 39 other leads), it simply *cannot reach a B23 lead*. Moving the test after the trim makes the author's already-written `:218` fallback fire on exactly those 178. **Generalises: a guard that exists is not a guard that fires.** Before borrowing one, run it against the state it is supposed to catch — three lines of MATLAB, and it would have saved the design. |
| **E33** ★★ | **Three compat primitives are structurally invisible to Stage 7's 1849-lead gate — and are not therefore optional.** Sabotage **`mfindpeaks`** (SciPy's plateau midpoint), **`argsort_stable`** (unstable sort) or **`poincare_score`** (multiply by the reciprocal instead of dividing) and **not one of the 1849 corpus lead-records moves, on any of the nine gates.** None of it is luck: `Dx` is a continuous float wavelet coefficient, so exact plateaus and exact sort ties do not occur in real data, and `:215`'s inclusive `>=` never lands on the one ULP that separates `x/sqrt(2)` from `x*(1/sqrt(2))`. **But all three are load-bearing elsewhere**: `poincare_score`'s division breaks **19 of 1849** records inside `Remove_QRST` (E27), and `mfindpeaks`' plateau rule is what keeps `T_Detection.m:326`'s unguarded `pos_neg(end)` **dead** — a naive peak-finder that skips flat peaks can produce two maxima with no minimum between them, turning dead code into a live `IndexError`. **Generalises, and it is E21 with new names: a primitive can be simultaneously essential to the project and invisible to the stage you are standing in.** The stage's own gate is the wrong instrument for deciding whether a primitive earns its keep — and "we sabotaged it and nothing moved" is an argument for a *tripwire*, never for deletion. |
| **E34** ★ | **Gate C caught a bug in the *fix*, and no `> 0` assertion would have.** B23's `fixed` arm moved **180** corpus leads against a measured NaN count of **178**. The two extra were leads whose pre-trim selection had exactly *one* element: the first spelling of the fix kept that element alive where MATLAB's `:217` guard would have replaced it with the fallback — so the "fix" was also rewriting two leads **on which B23 never fires**. The obvious test shape (`assert moved > 0`) passes happily; only pinning the **exact** count exposes it. Every `fixed` arm in Stage 7 now has its count pinned (B23 → 178, B15 → 103, B11 → 1849, B9 → 122, B13 → 0). **A fix that changes behaviour outside the bug it repairs is not a fix; it is a second bug wearing the first one's name.** |
| **E35** | **§7's Stage-7 text was wrong about the running means, and the error is load-bearing.** It says the means at `:322`/`:361`/`:508` are computed over "**partially-filled, zero-initialised** vectors". True for `:322`/`:361` (`TPEAK_vector` is `zeros(...)`, and every branch assigns before moving on, so the prefix is fully filled). **False for `:508`**, which reads `nanmean(TOFF_vector - TPEAK_vector)` where `TOFF_vector` is **`nan(...)`**-initialised (`:394`) — so `nanmean` silently drops the un-delineated tail and it is a *prefix* mean *de facto*, and at beat 1 the whole vector is NaN, both `||` clauses go false, and the test collapses to its `&&` chain. A port that zero-initialises `TOFF_vector`, as §7 invites, computes the mean over the **whole array**: measured, that moves **1793 of 1849** leads. (§7 also says to "parenthesize `:508` explicitly". Parentheses that *match* MATLAB's parse — `(A && B && C && D) || E || F` — are fine and are what the port ships; the hazard is a *different* grouping, e.g. `(A && B) && (C && D || E || F)`, which would make the bounds guards protect `E` and `F` as well. They do not, and that asymmetry is the bug.) |
| **E36** ★ | **`search_p`'s parameter is *named* `filteredsignal` and both call sites pass `replaced_signal`.** `P_Detection.m:424`'s signature says one thing; `:217` and `:239` do another. So the P-peak amplitude comes from the **QRST-blanked** signal, not the band-passed one — and under the default `take_wt_max = 1` a port that trusts the name is **invisibly** wrong, because `:438` writes the amplitude into `p(1,2)` and nothing downstream ever reads it. Gate C confirms it exactly: the sabotage moves the `p` gate on **22 of 120** leads and the final FPT on **0**. Only the `take_wt_max = 0` goldens — which had zero ground truth before this stage — and a `p` gate that compares **all five columns** can see it. |
| **E37** ★★★ | **The P peak is numerically UNDECIDABLE, and Stage 8's written gate was therefore unachievable.** Every prior stage found its gate *insufficient*; this is the first to find its gate *impossible*. `:203` sorts an RR interval's wavelet extrema by `\|amplitude\|` and the winner **becomes** the P peak — but a symmetric feature has a symmetric wavelet response, so the top two routinely agree to within a few ULP, and then float noise decides. MATLAB's own two values on `qtdb__sel104` lead 2 differ by **one ULP** (7e-18 on 0.024). It cannot be engineered away: measured against the banked `conv` goldens, `np.convolve`, `scipy.signal.convolve(direct)`, `fftconvolve`, `oaconvolve` **and** an `lfilter` formulation (MATLAB's `conv.m` *is* `filter`) all land 1e-16…1e-15 away, **none closer**. Measured: **41 of 24,876 beats** are in that regime, on **35 of 1849** leads, and the port differs on **21** — **all of them near-ties, zero unexplained**. The gate demands exactness everywhere the answer is *determined* and **pins the 21-lead set exactly**, because a loosened tolerance would have swallowed **B48**, a real 30-sample bug, in the same noise. |
| **E38** ★★ | **A 1-ULP tie can change the *number of beats* — and it woke a function that had been dead for eight stages.** On `qtdb__sel104` the tie moves one P peak by 32 samples → `Sync_Beats.m:130`'s cross-channel **median** moves by 16 → `Check_Position_ECG_Waves.m:62`'s ordering test flips → **MATLAB deletes a beat the port keeps** (5 rows vs 6). The undecidability is *not* confined to columns 1–3. And `Check_Position_ECG_Waves.m:51` guards on `sum(FPT,1) > 0`, so on a QRS-only or QRS+T table the whole function is a **no-op** — Stage 5 measured it as invisible to all real data (E24). **Stage 8 populates the P column and on its very first real record it deletes a beat.** Which is precisely why the `'all'` end-to-end gate had to be *bought*, not inferred. |
| **E39** ★★ | **The plan's most confident claim was its most wrong one.** §7's Stage-8 risk list starred `mahal` on a rank-0 score: *"`compat.mpca_mahal` computes `0/0` → a silent NaN. If MATLAB throws instead, the port has a hole it cannot see. **Buy it on day 1.**"* Measured: **MATLAB's `mahal` returns all-NaN and does not throw.** `mpca_mahal` was already correct; the hole was not there. What actually kills a dead lead is an **empty-template cascade** four lines further on: `:311`'s `find` returns empty, `:316`'s `if [] >= segmint-1` is **false** (so the guard written for exactly this case cannot fire), and `:329`'s `(end)` on an empty `cumsum` throws. *The probe was worth buying — but for the opposite reason to the one given, and the only way to learn that was to **run** it rather than reason about it.* |
| **E40** ★ | **Stage 7's line-number inverse is wrong, and it shipped.** `to_pristine_line` computes `L - sum(sites < L)`, comparing a **pristine** site number against an **instrumented** line number — different coordinate systems. It miscounts by one whenever a throw lands in the window just below a checkpoint site. None of Stage 7's four crash lines fell in such a window, so it was right *by luck*. Stage 8's dead-lead crash does: the old formula reported **`:328`** for a throw that is really at **`:329`** — a different line with a different meaning, and the whole of E39's mechanism hangs on knowing which. Fixed in both generators by solving the inverse properly. **A golden that quietly reports a line number from a tree the port has never seen is the kind of lie that cost this project four stages on B15.** |

## 11. Sequencing summary

```
Stage 0  skeleton + golden harness      ─┐
Stage 1  compat.py  ★                    │  foundation — do not rush
Stage 2  filtering/                     ─┘  (proven to 1e-13)

Stage 3  FPT model + pure helpers       ─┐
Stage 4  QRS_Detection ★                 │  R peaks: the anchor everything reads
Stage 5  Sync_Beats + QRS end-to-end    ─┘

Stage 6  Remove_PQRS / QRST / QRS_single ─┐
Stage 7  T_Detection ★                    │  T and P are independent given QRS —
Stage 8  P_Detection ★                    │  Stages 7 and 8 may be done in either order
Stage 9  Check_T_Wave + Create_Template  ─┘

Stage 10 features + FULL PIPELINE PARITY ★★  ← the milestone that matters
Stage 11 Get_P_Morphology                    (hardest to match; leaf)
Stage 12 API, docs, release
```

**Hard ordering contract** (from the MATLAB): `QRS_Detection` (writes cols 4–8) → `T_Detection` (reads 6, 8; writes 9–12) → `P_Detection` (reads 5, 6; writes 1–3). T and P do not read each other's columns, so they are independent given QRS.

**Do first, before anything else:** fetch the corpus (§6.1) and generate the complete golden set across it — every record, rate, lead and checkpoint — **while the MATLAB trial license is live** (§9). Once those files are on disk, Stages 1–12 need no MATLAB at all. If the license lapses first, the port loses its only source of ground truth.
