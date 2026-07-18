# ECGdeli Python — MATLAB parity & bug register

How faithfully the `ecgdeli` Python port reproduces the MATLAB ECGdeli toolbox — measured
end to end on real ECG databases — plus the full register of known ECGdeli defects.

- **Parity evidence** — whole-database comparison against live MATLAB, clinical validation
  against cardiologist annotations, deliberate API deviations, and compat-layer semantics.
- **Bug register** — the B1–B48 catalogue, each defect's replication status, and which are
  switchable behind `set_fidelity("fixed")`.

All measurements against MATLAB R2026a.

---

## Full-database MATLAB parity

One-off reference measurement of the port (default `matlab` fidelity) against the **live MATLAB
original** over the complete QTDB + LUDB — not a golden, not a subset. The standing regression net
is the Python oracle (`tests/goldens/oracle/`); this section is evidence, not a gate.

**Method.** Both engines run the identical `Annotate_ExampleECG` chain (`ECG_High_Low_Filter` →
`Notch_Filter` → `Isoline_Correction` → `Annotate_ECG_Multi`) on raw records. Marks compared
0-based; beats paired per lead by the R fiducial (±150 ms) so a gained/lost beat can't masquerade
as a deviation. Sign is port − MATLAB, in ms. Corpus: QTDB (210 single-lead delineations) + LUDB
(2400) + multichannel consensus for all 305 records.

**Results.**
- **Robustness** — 2610 single-lead delineations + 305 consensus tables, **0 crashes, 0 failures,
  no NaN blow-ups** on either side.
- **Bit-identity** — **2546/2610 leads (97.55%)** reproduce MATLAB sample-for-sample (LUDB
  99.42%, QTDB 76.19%). Every residual difference is a P-wave placement; nothing else moves.
- **Beat detection** — LUDB: identical R-peak set on all 2400 leads. QTDB: 78 disagree of
  250,332 beats (99.97% agreement), all at ambiguous/edge beats. QRS morphology on every *matched*
  beat is bit-identical.
- **Per-fiducial deviation** — bias ≈ 0 on every mark. **QRS (all six) and the entire T wave are
  0-ULP exact across a quarter-million beats**; only the P wave deviates, and there it is exact on
  99.7–99.9% of beats.

| Fiducial | N (both) | exact % | bias (ms) | SD (ms) | max \|dev\| (ms) |
|---|--:|--:|--:|--:|--:|
| p_on   | 250,272 | 99.68 | +0.013 | 4.70 | 148.0 |
| p_peak | 250,288 | 99.88 | +0.011 | 4.06 | 166.0 |
| p_off  | 250,280 | 99.81 | +0.006 | 2.97 | 148.0 |
| qrs_on | 250,288 | **100.000** | 0 | 0 | 0 |
| q      | 250,288 | **100.000** | 0 | 0 | 0 |
| r      | 250,288 | **100.000** | 0 | 0 | 0 |
| s      | 250,288 | **100.000** | 0 | 0 | 0 |
| qrs_off| 250,288 | **100.000** | 0 | 0 | 0 |
| j_point| 250,288 | **100.000** | 0 | 0 | 0 |
| t_on   | 250,288 | **100.000** | 0 | 0 | 0 |
| t_peak | 250,288 | **100.000** | 0 | 0 | 0 |
| t_off  | 250,288 | **100.000** | 0 | 0 | 0 |

**Largest deviations.** Every non-exact P point is a *whole-wave* jump, never a small wobble:
all 288 `p_peak` disagreements are ≥ 40 ms (254 > 100 ms) — the engines select **different P
candidates**. The tail concentrates in ~6 QTDB records (`sel104`, `sel102`, `sel42`, `sel221`,
`sel223`, `sel114`); LUDB is near-clean.

**Root cause: single-precision P delineation, tipped by a conv-`same` ulp.** The divergence is
localised entirely inside `P_Detection`, which runs its own internal band-pass in single precision
then picks the P wave by `argmax`. Two ulp-scale sources feed the pick — MATLAB's `conv(…,'same')`
centre slice lands one sample off NumPy's at the even kernel length used at fs = 500
(`src/ecgdeli/core/processing/p_detection.py:262`), and single-precision accumulation order differs
between MATLAB and SciPy. On a near-degenerate beat (two comparable P bumps, a flat/biphasic P) these
tip the `argmax` to the neighbouring candidate — hence the deviation distribution is **bimodal:
exactly 0, or a whole P-wave away, almost nothing between**. Verified, not inferred (e.g. `sel104`
@48.8 s: port picks a 0.20 mV point, MATLAB a 0.01 mV point 34 samples away). This is the boundary of
what any Python port of a single-precision selection step can reach across two floating-point stacks.

---

## Clinical validation — the `matlab`-vs-`fixed` verdict

Full report: `docs/CLINICAL.md` (`make clinical`). Runs on all 305 QTDB + LUDB expert-annotated
records in both fidelity modes; no MATLAB, no goldens — the reference is PhysioNet's cardiologists,
both sides 0-based. R-peak detection is essentially solved (LUDB Se 99.78% `matlab` / 99.95%
`fixed`, PPV 99.98%). Boundary error vs experts (LUDB, ms, mean ± SD):

| Fiducial (LUDB) | `matlab` | `fixed` | verdict |
|---|---|---|---|
| QRS onset | −9.7 ± 15.2 | −3.7 ± 15.2 | **better** (mean halved) |
| QRS offset | +19.1 ± 21.6 | +13.1 ± 21.6 | **better** |
| T peak | +11.4 ± 44.3 | +4.7 ± 36.2 | **better** (mean and SD) |
| T offset | +17.5 ± 53.3 | +11.1 ± 45.5 | **better** (mean and SD) |
| P onset | −27.4 ± 38.4 | −28.1 ± 38.6 | **≈ `matlab`** (B17 retracted) |
| P peak | +4.9 ± 29.7 | +4.9 ± 29.5 | **≈ `matlab`** (B17 retracted) |

- **B9 / B11 are vindicated by the experts** — fixing the discarded normal-beat selection (B9) and
  the systematic T off-by-one (B11) moves every QRS and T fiducial toward the cardiologist mark.
- **B17's P-wave fix was RETRACTED** — it alone reproduced the whole P degradation; reverting it
  recovers P to `matlab` levels while keeping every QRS/T gain, so `fixed` is same-or-better than
  `matlab` on every fiducial by RMS error.
- Absolute errors exceed CSE/IEC 2·SD limits for every fiducial — expected on multi-lead LUDB/QTDB.
  Corroborated by Chuma et al. (KU Leuven, EMBC 2026) within a few ms on a different dataset.

Gate: `tests/test_clinical_validation.py` — offline metric tests and a ±1 negative control always
run; the slow LUDB-floor tests skip when `data/ann` is absent.

---

## Deviations — the facade departs from MATLAB, deliberately

These are **not** replicated bugs — places where `ecgdeli.fpt` (the 0-based public API)
intentionally differs from the MATLAB it wraps. The faithful behaviour still exists in `core/`,
golden-tested.

| ID | Facade | MATLAB | Why |
|---|---|---|---|
| **D-fpt-1** | `FPT.amplitudes()` returns **NaN** for an out-of-range index. | `ExtractAmplitudeFeaturesFromFPT.m:49` **clamps** to the last sample. | Clamping silently returns a plausible number. Out-of-range indices are routine (measured on 4 of 12 snippets — the last beat's T runs off the record), so the facade can't raise *or* clamp by default. `out_of_range="clamp"` reproduces MATLAB. |
| **D-fpt-2** | `FPT.intervals(fs)` uses the **real** `fs`; last beat's RR is NaN. | `ExtractIntervalFeaturesFromFPT.m` hardcodes a `2.*` factor (**B25**: assumes fs = 500) and duplicates the last RR. | Two functions, one job, different contracts. The parity port keeps B25 by default, real-`fs` behind `set_fidelity("fixed")`. **Do not unify them.** |

---

## Compat layer — measured MATLAB semantics

`src/ecgdeli/compat.py`. **Not ECGdeli defects** — places where MATLAB and NumPy disagree and the
naive translation returns a *plausible* number instead of raising. Each gets a wrapper, a golden,
and a test, measured against `tests/goldens/compat/*.npz`.

| Primitive | MATLAB semantics NumPy does not share | Δ |
|---|---|---|
| `mround` | ties away from zero; signed zero preserved | exact |
| `mquantile` | Hazen positions; NaN omitted; clamped at extremes | exact |
| `mstd` / `mvar` | `ddof=1`; **0, silently**, for a single sample | exact |
| `mhist` | right-closed bins; edges first, centres derived; returns centres | exact |
| `mconv_same` | `'same'` offset is `len(h)//2`, not `(len(h)-1)//2` | exact |
| `mfindpeaks` | plateau → first index; 1-based; endpoints never peak | exact |
| `mdecimate` | `r==1` passthrough; phase offset `nbeg` (E6) | 1.1e-11 |
| `mfiltfilt` | pad from trailing-zero-stripped order (E7); per SOS section | 2.2e-12 |
| `mswt` | levels finest-first; `norm=False`; raw filter banks | 8.9e-16 |
| `fspecial_gaussian` | integer grid, half-integer centre for even `n`; `eps`-truncation | 4.2e-17 |
| `argsort_stable`/`msort`/`msortrows` | stable; negative column = descending | exact |
| `dsearchn` | 1-based; exact tie → **lower** index wins | exact |
| `maxk` / `mink` | NaN sorts last | exact |
| `msmooth` | even span reduced by one; end windows shrink symmetrically | 8.9e-16 |
| `mpchip` | extrapolates with the end cubic | exact |
| `mpca_mahal` | 1-component PCA + Mahalanobis → closed form | 1.1e-15 |
| `mnanmean` | NaN on an all-NaN slice, without a warning | exact |

**Why the subtle ones hide.** **E6** — `decimate` starts at a length-dependent offset, not `x[::r]`;
at 1000 Hz it shifts every R peak one sample, *intermittently*, so a single-length golden misses it.
**E7** — MATLAB strips trailing zeros before taking the order, so the order-3 Butterworth pads by 3,
not 6; omitting it is wrong by ~1e-1 on every filtered signal. **E9** — SciPy's `zpk2sos` splits an
odd-order low-pass differently; use `pairing='keep_odd'`. Latent, but lethal one call site away.
**E10** — `hist.m` builds edges then centres; the reverse is one ULP off, flipping bin membership for
quantised samples and shifting `Isoline_Correction`'s DC offset by ~3e-3.

IIR goldens held at `atol=1e-10`; `Remove_PQRS` at `atol=1e-9`; `Remove_QRST` single-precision (B40)
at `rtol=1e-6` — each measured, ~8 orders below the smallest index-flipping perturbation.

---

## Bug register

Every known ECGdeli defect, its replication status, and whether a fix exists behind
`set_fidelity("fixed")`.

**Policy (D1).** Bugs are replicated **bit-for-bit by default** — that is each function's objective
pass/fail gate against a MATLAB golden. Every fix is opt-in behind `set_fidelity("fixed")`,
individually testable (a test asserts *both* behaviours), and marked in source with a `# PARITY(Bxx):`
comment. Machine-checked map: `tests/register.toml`; the tables below are its human-readable twin.

**Status legend.** `replicated` — reproduced bit-for-bit, no fix. `fixed` — corrected branch behind
the flag. `dead` — unreachable MATLAB code, transliterated, never fires. `retracted` — fix arm
withdrawn (it degraded output vs ground truth). `open` — not a library defect.

### Verified crash behaviours (committed goldens under `tests/goldens/crash/`)

| ID | Probe | MATLAB behaviour |
|---|---|---|
| B1 | `Sync_Channels({FPT,FPT,FPT}, fs)` | throws `MATLAB:UndefinedFunction` (`Sync_Class` missing) |
| B3 | `Sync_R_Peaks` with no acceptable beat | throws `MATLAB:badsubscript` |
| B7 | `QRS_Detection` on a 3 s signal | throws `MATLAB:UndefinedFunction` (`rms_Dx_base`) |
| B8 | `Create_Template(sig, fs, FPT)` — documented call | throws `MATLAB:cellRefFromNonCell` |
| B15 | `T_Detection` at fs = 200 Hz | throws `MATLAB:badsubscript` |
| — | `QRS_Detection` on an all-zero lead | does **not** throw: warns, returns `[]` |

### Register

| ID | Location | Defect | Status |
|---|---|---|---|
| B1 | `Sync_Channels.m:143` | Calls `Sync_Class`, which exists nowhere → `MATLAB:UndefinedFunction`. Reachable only by a direct multi-channel call. | replicated |
| B2 | `Sync_Channels.m:169` | Sorts by column 3 (P-offset) instead of 6 (R). Sits below the B1 throw. | dead |
| B3 | `Sync_R_Peaks.m:123` | No `isempty(M)` guard → `sort(M(:,6))` throws when no beat is accepted. `fixed` adds the guard. | fixed |
| B4 | `QRS_Detection.m:271` | `QRS_region` built from untrimmed `R_Synced`, indexed with trimmed row numbers → misalignment when trimming fires. | fixed |
| B5 | `QRS_Detection.m:278` | Tests `R_Synced(1)+WB` where `R_Synced(end)` is meant, then keeps the tail. | fixed |
| B6 | `Check_Small_RR.m:59` | `d1 > d2` roughness comparison inverted — removes the beat whose removal leaves the *rougher* rhythm. | fixed |
| B7 | `QRS_Detection.m:186` | `rms_Dx_base` never preallocated; a signal under 4 s throws `MATLAB:UndefinedFunction`. `fixed` routes short signals to the whole-signal branch. | fixed |
| B7b | `Remove_QRS_single.m:99` | Missing `i < size(FPT,1)` guard → `MATLAB:badsubscript`. `fixed` borrows branch 3's guard. | fixed |
| B8 | `Create_Template.m:55` | `if isempty(varargin), varargin='ECG'` makes `varargin` a char array → next `varargin{1}` throws. Documented default call cannot run. | replicated |
| B9 | `T_Detection.m:225` | MP/SP loop indexes by loop counter instead of `Ind_QRS_normal(i)`, discarding the normal-beat selection. `fixed` repairs the three leaf reads. | fixed |
| B10 | `QRS_Detection.m:245` | `cell(3)` makes a 3×3 cell array, not 3×1; works only by accident of linear indexing. | replicated |
| B11 | `T_Detection.m` (30 sites) | Systematic off-by-one lands every T fiducial one sample late. `fixed` corrects all 30 atomically. | fixed |
| B12 | `T_Detection.m:120` | Right search bound is the midpoint to the *previous* R, before the left bound → `find` always empty, fallback always fires. No fix. | replicated |
| B13 | `T_Detection.m:157` | `zerocrossings` never cleared between beats; a longer prior beat leaves a stale tail. Unreachable from pipeline. | replicated |
| B14 | `Check_T_Wave.m:173` | Two blocks unreachable: `isempty(X) && ~all(Dy(X)<0)` is a contradiction (`all([])` is true). | dead |
| B15 | `T_Detection.m:478` | Hardcoded `Dx(...,5)` where `lvl` is meant → wrong wavelet level (out-of-bounds below ~224 Hz). `fixed` reads `lvl`. | fixed |
| B16 | `P_Detection.m:383` | Writes column 6 (Pon) where column 7 (Poff) was meant. Fires on the clinical set (`qtdb/sele0112` beat 1070). `fixed` clamps column 7. | fixed |
| B17 | `P_Detection.m:224` | Retry loop's entry (`and`) and continue (`xor`) tests coincide only when `p == on(i)` exactly → effectively dead. `fixed` arm **retracted** (degraded P placement). | retracted |
| B18 | `P_Detection.m:294` | Wrong block index after the first. Numerically inert: only changes *which* exception is raised. | replicated |
| B19 | `T_Detection.m:196` | NaN-repair loop deletes `isoPosition(1)` instead of estimating it → array shrinks, `:308` overruns. Unreachable (B13 hides it). | replicated |
| B20 | `Check_T_Wave.m:268` | Misplaced parenthesis computes `round(k·Ton + k·(1-k)·S)`. Reached only when QRS-offset absent but S present — no corpus FPT does this. | replicated |
| B21 | `Create_Template.m:187` | Indexes columns with FPT beat numbers → out of bounds. Its `if any(T2>=Th)` guard is always true, so it never runs. | dead |
| B22 | `Create_Template.m:222` | De-means `Template`, then subtracts that (≈0) from `Template_matrix`, so the matrix is never de-meaned. `fixed` uses per-column mean. | fixed |
| B23 | `T_Detection.m:217` | No empty-guard on the medians → `T_type = sign(NaN) = NaN` → every beat silently takes the negative-T arm. `fixed` tests length before the trim. | fixed |
| B24 | `QRS_Detection.m:53` | `size(varargin,1)==2` never true for a row cell → the `'mute'` option is unreachable. | dead |
| B25 | `ExtractIntervalFeaturesFromFPT.m:53` | Hardcoded `2.*` samples→ms factor assumes fs = 500 (no `samplerate` arg), wrong by 2× elsewhere. `fixed` adds the argument. | fixed |
| B26 | `QRS_Detection.m:428` | `donoff` is 25 ms here vs 20 ms in `Check_R_Peaks_Multi.m:237`; both comments say 20. `fixed` uses 20. | fixed |
| B27 | `Get_P_Morphology.m:58` | Both `designfilt` calls hardcode `'SampleRate', 1000`, ignoring the argument (class of B25). `fixed` re-designs at the true rate. | fixed |
| B28 | `Annotate_ExampleECG.m:102` | Extracts `FPT_Cell{3,1}` while naming it `FPT_LeadI`. Mislabel in the example, not a library bug. | open |
| B29 | `ECG_High_Filter.m:105` | A `'Smooth'` high-pass silently returns a Butterworth (no smooth high-pass exists). Measured identical to Butterworth. | replicated |
| B30 | `Sync_R_Peaks.m:118` | The line removing *accepted* beats also deletes vote-*rejected* ones, silently dropping them. `fixed` deletes only what cleared the vote. | fixed |
| B31 | `Check_Small_RR.m:77` | `removed_index` computed by value, not position → two beats sharing an R value both report removed. Callers run `unique` first; reachable only by direct call. | replicated |
| B32 | `QRS_Detection.m:323` | `Ind_QRS_normal` empty for records with < 5 beats → NaN cascade → every biphasic beat takes the negative arm. No fix. | replicated |
| B33 | `Check_R_Peaks_Multi.m:124` | ±WB template window not bounds-checked, and takes a caller-supplied FPT → `MATLAB:badsubscript`. | replicated |
| B34 | `Sync_Beats.m:129` | Consensus `round(median(...))` reductions have no `>0` mask, so a lead that found no P contributes its `0` sentinel, dragging consensus toward zero. | replicated |
| B35 | `Sync_Beats.m:147` | A channel that detected no beat is handed the cross-channel median row, so `FPT_Cell{i}` carries fiducials it never produced. | replicated |
| B36 | `Annotate_ECG_Multi.m:80` | Supplied-FPT validation broken both ways: a 0-row table skips the size check, and `~all(FPT(:,6)>0)` validates a 0×13 table vacuously. | replicated |
| B37 | `Sync_Beats.m:168` | Permutes columns 1-12, leaves column 13 unsorted (B2's lineage). Cannot bite: col 13 is hardcoded 0. | dead |
| B38 | `Remove_QRS_single.m:106` | Right-clip end uses `size(sig,1)` = 1 for a row vector → interval ends before it starts. Survivor has no caller in `src/`. | replicated |
| B39 | `Remove_QRST.m:70` | `Preselected_Beats_Index` assigned and never read; the described template is never built. Inert on 549/1849 leads. | replicated |
| B40 | `Remove_QRST.m:43` | No `double`/`isvector` cast; a `single` signal blanks in single precision. Not bit-exact (MATLAB `single op double`→single is NumPy's opposite; within 1 float32 ULP on ~8% of samples). | replicated |
| B41 | `Remove_QRST.m:60` | With < 3 beats, `mean(X(index,2))` throws `MATLAB:badsubscript`; `P_Detection.m:98` calls it unguarded. No fix. | replicated |
| B42 | `T_Detection.m:150` | Guard asks for a full second before the beat, then the fallback takes half a second without re-checking → non-positive index → throws. | replicated |
| B43 | `T_Detection.m:210` | With < 3 beats `X` is 1×0 and `X(index,1)` throws; boundary is exactly three beats. Class of B41. | replicated |
| B44 | `T_Detection.m:171` | B13's other face: two equal consecutive QRS onsets leave `zerocrossings` unassigned → `find` throws `MATLAB:UndefinedFunction`. | replicated |
| B45 | `P_Detection.m:351` | Six sites conflate a `cumsum` index space with a `find`/`diff` one; dominant effect is Poff one sample early. `fixed` corrects all six atomically. | fixed |
| B46 | `P_Detection.m:443` | `search_p`'s left clip invents an offset for a window starting at sample 1 → wrong position or a crash. Reachable only with `take_wt_max = 0`. `fixed` returns `idx`. | fixed |
| B47 | `P_Detection.m:443` | 0-based guards in a 1-based language: `< 0` never fires so a slice hits index 0; `if find(...)` on empty is false, so degenerate-template guards can't fire. `fixed` corrects both. | fixed |
| B48 | `P_Detection.m:190` | Assigning a column to an N×0 matrix grows it → an empty P search yields phantom rows on the R peak instead of "no P wave". Reachable from the public API. No fix. | replicated |

B1–B26 were seeded from the original register; B27–B48 were found while building the port.

### Disposition taxonomy

Orthogonal to `Status`, each entry's **disposition** decides whether it is exposed on the
`set_fidelity` switch. Only `output-affecting` bugs are switchable; default mode is `"matlab"`.
Machine-checked map: `tests/register.toml [taxonomy]`.

| class | meaning | switchable? | bugs |
|---|---|---|---|
| `dead` | provably cannot execute under any input | no | B2, B14, B21, B24, B37 |
| `inert` | would-be fix moves 0 corpus leads (synthetic / direct-call only) | no | B13, B18, B19, B20, B44 |
| `output-affecting` | moves corpus numbers, or repairs a crash into a value | **yes** | B3–B7b, B9, B11, B15, B16, B22, B23, B25–B27, B30, B45–B47 |
| `replicated` | reproduced bit-for-bit, no fix arm | no | B1, B8, B10, B12, B17, B29, B31–B36, B38–B43, B48 |
| `open` | not a library defect | no | B28 |

**Notes on the tricky cases.**
- **B16 & B17 are corpus-invisible but clinically reachable.** Both look unreachable on the
  218-record corpus, yet on the clinical set (`qtdb/sele0112` beat 1070) B17's retry loop runs —
  that beat has `p == on(i)` exactly — and its overrunning P offset makes B16's clamp fire. So B16
  stays switchable, B17 stays `replicated`. A corpus-only reachability proof is not a clinical one.
- **B1, B31, B33 are `replicated`, not dead** — each is reachable through the public API (a direct
  multi-channel call, a direct `Check_Small_RR` with a duplicate-R FPT, a caller-supplied FPT into
  `Check_R_Peaks_Multi`). Treating any as dead would change public-API behaviour; precondition guards
  keep them latent from the pipeline.
- **B12 is `replicated`, not dead** — its `find` at `:120` is dead *computation* (always empty), but
  the code is live and its fallback shapes the output on every beat.

---

## Documentation defects (not bugs, but they will cost someone a day)

- **`T_Detection`'s help block advertises ten outputs** while the declaration returns only `FPT`.
  This is *why* the golden harness has to instrument the source — none of those intermediates is
  obtainable from outside.
- **`P_Detection.m` is the only file using terminated-function syntax.** Its main function ends at
  line 422; `search_p` spans 424–476. Any tool that appends at end-of-file lands inside `search_p`.
