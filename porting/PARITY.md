# PARITY register

Living record of every known ECGdeli defect, its replication status in the
Python port, and whether a fix exists behind `set_fidelity("fixed")`.

**Policy (PORTING-PLAN D1).** Bugs are replicated **bit-for-bit by default**.
That is not deference to the original — it is what gives every stage an
objective pass/fail gate against a MATLAB golden. A "fix" applied silently would
destroy the only ground truth the port has. Every fix is therefore:

* opt-in, behind `ecgdeli.set_fidelity("fixed")`;
* individually testable, with a test asserting **both** behaviours;
* marked in the source with a `# PARITY(Bxx):` comment naming its entry here.

**Status legend.** `open` — not yet ported. `replicated` — Python reproduces the
MATLAB behaviour and a golden proves it. `fixed` — a corrected branch exists
behind the flag. `dead` — unreachable MATLAB code; documented, not ported.

Entries B1–B26 are seeded from PORTING-PLAN §10. B27–B28 and the corrections
below were found while building the Stage-0 harness and verified against MATLAB
R2026a.

---

## Verified against MATLAB during Stage 0

These are not predictions. Each was executed; the captured `MException` is
committed under `tests/goldens/crash/`.

| ID | Probe | MATLAB behaviour (measured) |
|---|---|---|
| B1 | `Sync_Channels({FPT,FPT,FPT}, fs)` | throws `MATLAB:UndefinedFunction` (`Sync_Class` does not exist) |
| B3 | `Sync_R_Peaks` with no acceptable beat | throws `MATLAB:badsubscript` |
| B7 | `QRS_Detection` on a 3 s signal | throws `MATLAB:UndefinedFunction` (`rms_Dx_base`) |
| B8 | `Create_Template(sig, fs, FPT)` — the *documented* call | throws `MATLAB:cellRefFromNonCell` |
| B15 | `T_Detection` at fs = 200 Hz | throws `MATLAB:badsubscript` |
| — | `QRS_Detection` on an all-zero lead | **does not throw**: warns, returns `[]` |

---

## Register

| ID | Location | Defect | Status |
|---|---|---|---|
| B1 | `Sync_Channels.m:143` | Calls `Sync_Class`, which **does not exist in the repo**. The function cannot run. Nothing calls it. | open |
| B2 | `Sync_Channels.m:169` | Sorts by column 3 (P-offset) instead of 6 (R); the permutation is applied to one output but not the other, so the two returns come back mutually misaligned. Unreachable in practice — B1 kills the function first. | open |
| B3 | `Sync_R_Peaks.m:123` | No `isempty(M)` guard (both siblings have one) → throws when no beat is accepted. **Line corrected from :122 (E13):** `:122` builds the 0×13 zeros table happily; `:123`'s `sort(M(:,6))` is what dies. The guard *belongs* at :122. `matlab` raises `MatlabIndexError("MATLAB:badsubscript")`, asserted against the crash golden's own identifier; `fixed` adds the siblings' guard and returns an empty FPT. | **fixed** |
| B4 | `QRS_Detection.m:271` | `QRS_region` is built from the **untrimmed** `R_Synced`, which is then trimmed on the following lines and indexed with **trimmed** row numbers → row misalignment whenever trimming fires. Bisect with the `@qrs_region` and `@qrs_vectors` checkpoints. | open |
| B5 | `QRS_Detection.m:278` | Tests `R_Synced(1)+WB` where `R_Synced(end)` is meant, then keeps the tail. | open |
| B6 | `Check_Small_RR.m:59` | The `d1 > d2` roughness comparison **is inverted** — it removes the beat whose removal leaves the *rougher* rhythm. **Line corrected from :57 (E12)** (:57 merely defines `d1`), and the verdict upgraded from "appears inverted" to proven — see below. `fixed` inverts the comparison. | **fixed** |
| B7 | `QRS_Detection.m:156` | `rms_Dx_base` is never preallocated; for signals under 4 s, `n2 = -1` and the `if ~n2` guard takes the wrong branch → "Undefined variable". **Measured: throws `MATLAB:UndefinedFunction`.** | open |
| B7b | `Remove_QRS_single.m:99` | **Register entry corrected — see below.** The missing `i < size(FPT,1)` guard is real, but reaching it needs `FPT(i,6) == 0`, not merely a single-beat FPT. | open |
| B8 | `Create_Template.m:55` | `if isempty(varargin), varargin='ECG'; end` makes `varargin` a char array; the next `varargin{1}` throws. **The documented default call cannot run.** Also holds the repo's only `randn` (`:136`), on an early-return warning path. | open |
| B9 | `T_Detection.m:226,239` | The MP/SP loop indexes `TPOS_vector(i)` / `FPT(i,·)` with the **loop counter** instead of `Ind_QRS_normal(i)` → the carefully-computed "rhythmically normal beats" selection is silently discarded. (`QRS_Detection` does the same thing *correctly*, which proves the intent.) Same bug at `Check_T_Wave.m:131`. | open |
| B10 | `QRS_Detection.m:245` | `cell(3)` creates a **3×3** cell array, not 3×1. Works only by accident of linear indexing. | open |
| B11 | `T_Detection.m` (~25 sites) | **Systematic but inconsistent off-by-one** converting window-relative indices to absolute samples (`+offset` where `+offset-1` is meant). ~4 sites are correct. T peaks and onsets land one sample late. **Port index-for-index; do not "tidy".** | open |
| B12 | `T_Detection.m:120` | The right search bound is the midpoint to the **previous** R — i.e. before the left bound — so the `find` is almost always empty and the fallback always fires. | open |
| B13 | `T_Detection.m:157` | `zerocrossings` is never cleared between beats; a stale tail can survive into `find`. | open |
| B14 | `Check_T_Wave.m:173,191` | Two ~10-line blocks are **unreachable**: `isempty(X) && ~all(Dy(X)<0)` is a contradiction, because `all([])` is `true` in MATLAB. | dead |
| B15 | `T_Detection.m:478` | Hardcoded `Dx(..., 5)` where `lvl` is meant. **Crashes below ~224 Hz** and silently selects a different wavelet level at every other rate. **Measured: throws `MATLAB:badsubscript` at fs = 200.** | open |
| B16 | `P_Detection.m:383` | Writes column 6 (Pon) where column 7 (Poff) was meant — Pon is clobbered instead of Poff being clamped. | open |
| B17 | `P_Detection.m:224` vs `:227` | The retry loop's entry test uses `and(...)` with `\|\| p<=on`; its continue test uses `xor(...)` with `&& p>=on`. Different, partly contradictory predicates. | open |
| B18 | `P_Detection.m:294` | Uses the global `p(i,1)` where the block-local `p_pos(i,1)` is meant → the wrong beat for every block **after the first**. Only reachable with more than 50 beats, which is why `corpus.toml` keeps full-length records. | open |
| B19 | `T_Detection.m:196` | The NaN-repair loop **deletes** `isoPosition(1)` instead of repairing it → shifts the array → out-of-bounds later. | open |
| B20 | `Check_T_Wave.m:268` | Misplaced parenthesis: `round(k*(FPT(:,10)+(1-k)*FPT(:,7)))`. `T_Detection.m:529` has it right. | open |
| B21 | `Create_Template.m:187` | Indexes `Matrix_ecg`'s columns with FPT beat numbers → out of bounds. | open |
| B22 | `Create_Template.m:222` | De-means `Template`, *then* subtracts `mean(Template)` (now ≈0) from `Template_matrix` → the matrix is never actually de-meaned. | open |
| B23 | `T_Detection.m:253` | No empty-guard on the four `median(...)` calls → `T_type` can be `NaN`, which then silently takes the negative branch. `Check_T_Wave` guards this; `T_Detection` doesn't. | open |
| B24 | `QRS_Detection.m:53` | `size(varargin,1)==2` is never true for a row cell → the `'mute'` option is **unreachable**. | dead |
| B25 | `ExtractIntervalFeaturesFromFPT.m:71-81` | Hardcoded `2.*` samples→ms factor **assumes fs = 500 Hz**; wrong by 2× on the bundled 1000 Hz example. Prime `fixed`-mode candidate. | open |
| B26 | `QRS_Detection.m:428` vs `Check_R_Peaks_Multi.m:237` | `donoff` is 25 ms in one and 20 ms in the other; **both comments say 20 ms**. | open |
| **B27** | `Get_P_Morphology.m:58,226` | **NEW.** Both `designfilt` calls hardcode `'SampleRate', 1000`, ignoring the `samplerate` argument entirely. Same class as B25. | open |
| **B28** | `Annotate_ExampleECG.m:102,110` | **NEW.** The example extracts `FPT_Cell{3,1}` and plots `ecg_filtered_isoline(:,3)` — that is **lead 3**, while the variable is named `FPT_LeadI` and the comment says Lead I. Not a library bug, but a landmine in Stage 12's "reproduce the example's figures" gate. | open |
| **B29** | `ECG_High_Filter.m:105` | **NEW (Stage 2).** The Butterworth branch is guarded by `if case_var==1 \|\| case_var==3` — case 1 is **Smooth**, case 3 is Butterworth. So asking for the `'Smooth'` high-pass silently gets you a **Butterworth** one: ECGdeli has no smooth high-pass, and the dispatch accepts the word then ignores it. `ECG_Low_Filter` has a real three-way `switch`, which is what makes this look like an omission rather than a design. **Measured: `max\|hp_S − hp_B\| = 0.000e+00` at all five sample rates.** Consequence: `ECG_High_Low_Filter(…,'S')` is a *hybrid* — Butterworth HP + genuinely smoothed LP — and nothing in the source says so. | replicated |

| **B30** | `Sync_R_Peaks.m:118` | **NEW (Stage 3).** The comment reads "Remove beats that were accepted", but `pos_mat(i,j)` is written at `:97` for every beat that **matched** within `Time_Limit`, whether or not it went on to clear the vote at `:104`. So this line also deletes beats the vote **rejected** — they end up in neither `M` nor the surviving `FPT_Cell` and are silently dropped. Both siblings do the same (`Sync_Beats.m:153`, `Sync_Channels.m:156`), which suggests a copy-paste rather than three independent slips. | replicated |
| **B31** | `Check_Small_RR.m:77` | **NEW (Stage 3).** `removed_index` is computed **by value** — `~ismember(FPT(:,6), FPT_Checked(:,6))` — not by position. Two beats sharing an R sample value therefore both report as removed, or neither does. This is reachable: `Sync_R_Peaks.m:105` fills column 6 with `round(median(...))` across channels, which can collide. All three callers use `removed_index` to delete rows from their per-channel tables, so a misreport **silently misaligns the channels against each other** — the worst failure mode in the file, because nothing downstream can detect it. | replicated |

---

## Stage 3 findings

### B6 is not "apparently" inverted. It is inverted, and here is the proof.

The seed register hedged ("appears inverted"). It does not need to hedge. With
`k = RR250pos(i)` and `Rloc = R(k-2 … k+3)`:

* `RR1` (`:55`) is the RR series with beat **k** removed → `d1` is its roughness;
* `RR2` (`:56`) is the RR series with beat **k+1** removed → `d2` is its roughness.

Lower roughness is the better hypothesis. So `d1 > d2` means *"dropping k leaves the rougher
rhythm"* — which is the argument for dropping **k+1**. Line 59 drops **k**.

Measured, in golden `stage3/check_small_rr_synth`:

| case | input R peaks (1 kHz) | d1 | d2 | MATLAB drops | leaves |
|---|---|---|---|---|---|
| `roughness_drops_true_beat_A` | 1000 1800 **2600** ~~2700~~ 3400 4200 5000 5800 | 400 | 0 | **2600** — the true beat | 800, **900, 700**, 800, 800 |
| `roughness_drops_true_beat_B` | 1000 1800 2600 ~~3300~~ **3400** 4200 5000 5800 | 0 | 400 | **3400** — the true beat | 800, **700, 900**, 800, 800 |

In case A a spurious detection sits 100 ms *after* a real beat in an otherwise perfect 800 ms
rhythm. Dropping the artefact restores that rhythm exactly (roughness 0). MATLAB drops the
real beat and keeps the artefact. Case B is the mirror image, takes the **other arm** of the
`if`, and gets it wrong the same way. Both arms, both wrong — which is what rules out
"maybe the author meant something subtler".

`fixed` flips the comparison to `d1 < d2`. On both cases it drops the artefact and the
rhythm comes back clean. Whether that actually reduces boundary error against cardiologist
annotations is Stage 10's question (§6.5); this branch is what lets Stage 10 ask it.

### The B3 crash goldens became a gate

Stage 0 banked the `MException` identifier for every replicated throw, but until Stage 3
nothing asserted them — they were documentation. `ecgdeli._errors.MatlabError` now carries
`.identifier`, so `test_b3_sync_r_peaks_has_no_empty_guard` asserts the port raised **for
MATLAB's reason** (`MATLAB:badsubscript`), not merely that something blew up. The subclasses
also inherit the natural Python type (`MatlabIndexError(MatlabError, IndexError)`), so
callers who only want `except IndexError` still get it. Stages 4/6/7/9 inherit the mechanism.

### The single-channel path really does skip `Check_Small_RR`

`Sync_R_Peaks.m:46-51` returns `FPT_Cell{1}` verbatim. Every other path prunes sub-250 ms RR
intervals; this one does not. Confirmed against MATLAB with a hand-built table carrying a
100 ms RR: **5 beats in, 5 beats out** (golden `stage3/sync_r_peaks__single_channel_short_rr`).
The obvious real-data fixture *cannot* show this — a per-lead FPT comes out of
`QRS_Detection`, which already strips short RRs at its own `:475`, so "nothing was removed"
is vacuously true for it.

---

## Deviations — the facade departs from MATLAB, deliberately

These are **not** replicated bugs. They are places where `ecgdeli.fpt` (the 0-based public
API, D3/D4) intentionally does something different from the MATLAB it wraps. The faithful
behaviour still exists, in `_matlab/`, golden-tested.

| ID | Facade | MATLAB | Why |
|---|---|---|---|
| **D-fpt-1** | `FPT.amplitudes()` returns **NaN** for an index past the end of the signal. | `ExtractAmplitudeFeaturesFromFPT.m:49` **clamps** it to the last sample (and `:50` clamps `<= 0` up to sample 1). | Clamping an out-of-range index to the last sample *is* the "silently returns a plausible number" failure D4 exists to prevent. Out-of-range indices are **routine**, not corruption — measured on 4 of the 12 committed snippets (INCART beat 7 has T-off at 1304 against 1285 samples), because the last beat's T wave runs off the end of the record. So the facade can neither raise by default nor clamp by default. `out_of_range="clamp"` reproduces MATLAB exactly for anyone who wants it. |
| **D-fpt-2** | `FPT.intervals(fs)` uses the **real** `fs`, and the last beat's RR is NaN. | `ExtractIntervalFeaturesFromFPT.m:71-81` hardcodes a `2.*` samples→ms factor (**B25**: it assumes fs = 500 Hz) and duplicates the previous RR for the last beat. | Two functions, one job, different contracts. The parity port keeps B25 and lands in `_matlab/processing/` at Stage 10. **Do not unify them.** |

---

## Corrections to the seed register

Three entries in PORTING-PLAN §10 turned out to be wrong or imprecise. Each was
checked against MATLAB R2026a.

### B7, second site — `Remove_QRS_single` does *not* throw on a single-beat FPT

**Claimed:** "`Remove_QRS_single:99` lacks an `i < size(FPT,1)` guard (branch 3
has one) → throws on a single-beat FPT."

**Measured:** a single-beat FPT with a realistic R peak (sample 457) returns
normally. The missing guard is real, but line 99 lives inside the
`FPT(i,6) - Remove_L < 1` branch, and for `i == 1`,
`Remove_L = round(FPT(1,6)/6)`. So reaching it requires

```
R - round(R/6) < 1    <=>    R == 0
```

i.e. an FPT row carrying the **`0` "not detected" sentinel** in the R column —
not merely a short FPT. With `R = 0` it does throw `MATLAB:badsubscript`, as the
golden `tests/goldens/crash/B7b_remove_qrs_single_r_zero.npz` records.

This matters beyond pedantry: a Stage-6 test written against the register as
stated would have asserted a throw, seen a clean return, and been "fixed" by
weakening the test — hiding the real branch.

### Stage-4 gate — the reference R peaks were wrong

**PORTING-PLAN §7 Stage 4 quotes:** first R peaks `[457, 1039, 1621, 2199, 2773,
3346, 3915, 4482]`.

**Measured** (R2026a, demo chain `raw → HP/LP(1,40) → Notch(50,1) → Isoline`, lead 1):

| Table | Beats | First 8 R peaks (1-based) |
|---|---|---|
| `QRS_Detection` direct ≡ pipeline `FPT_Cell{1}` | 197 | `[457 1039 1621 2199 2773 3346 3915 **4481**]` |
| `FPT_MultiChannel` | 197 | `[457 1040 1622 2200 2774 3347 3916 **4483**]` |

`4482` matches **neither**. The gate must also name *which* table it asserts —
the two differ by a sample on most beats, because `Sync_Beats` votes across
channels. In a port whose register is largely off-by-ones, a wrong reference
value in the gate is the most expensive kind of error available.

### B29 has no fix behind the flag, deliberately

`set_fidelity("fixed")` is **identical** to `strict_matlab` for B29, which is the only
entry in this register where that is true on purpose.

The obvious "fix" is to give the high-pass a real smooth branch — a delta minus a moving
average, mirroring the way the Gauss branch is a delta minus a Gaussian. But there is no
ground truth for what ECGdeli's smooth high-pass *should* be, because it never existed:
no golden can be generated for it, from any MATLAB, ever. Shipping it would put the only
unvalidatable branch in the port inside its hottest code path, guarded by a flag whose
entire purpose is to be *better*, not merely different.

Revisit only if Stage 10's clinical metrics (§6.5) give a reason to.

### Stage-2 goldens were not self-consistent — `y_golden ≠ f(x_golden)`

`gen_filter_goldens.m` ran all six functions on the **full 10 s × 12-lead** signal, then
sliced lead 1 / first 5 s out of *both* the input and the output to make Tier 1.

That is valid only for a pointwise operation, and **none of these six are**:
`Isoline_Correction` subtracts the mode of a histogram taken over the *whole* signal. So the
committed goldens shipped `x_5s` alongside `f(x_full)`.

Measured at 1000 Hz: the stored `iso_offset` is `−0.024811` — the mode of the full 10 s lead —
while the true offset of the 5 s slice shipped as `x` is `−0.039892`. Every one of the six
functions inherits the error, because they all end in `Isoline_Correction`.

**A correct port fails these goldens by about one bin width.** That is the expensive kind of
defect: it does not look like a broken golden, it looks like a broken port, and the natural
response is to go hunting for an off-by-one that isn't there.

Fixed by filtering the *sliced* input, and pinned by
`test_the_golden_is_self_consistent`, which recomputes one output and compares. The same
MATLAB run banked the branches that had no golden at all and, after 2026-08-03, never could:
`overlap == 1`, a dead/constant lead through `Isoline_Correction`, the row-vector
`transposeflag` path, the above-Nyquist clamp, and the four Butterworth SOS matrices.

### §6.3 snippet budget — the arithmetic was 2× low

A 5 s × 12-lead @ 500 Hz int16 snippet is `5000 × 12 × 2 B` = **120 KB**, not the
60 KB claimed. Twelve of them exceed the 1 MiB budget before a single golden is
added. (Moot in practice: the budget has since been relaxed by decision — the
tier split, not the byte count, is what keeps the repo sane.)

---

## Compat layer (Stage 1) — measured MATLAB semantics

`src/ecgdeli/compat.py`. These are **not ECGdeli defects** — they are places where
MATLAB and NumPy simply disagree, and where the naive translation returns a
*plausible* number instead of raising. They get no `B` number; they get a wrapper,
a golden, and a test. Every delta below was measured against
`tests/goldens/compat/*.npz` (MATLAB R2026a).

| Primitive | MATLAB semantics NumPy does not share | Measured Δ |
|---|---|---|
| `mround` | ties away from zero; signed zero preserved | exact |
| `mquantile` | Hazen plotting positions; NaN **omitted**; clamped at the extremes | exact |
| `mstd` / `mvar` | `ddof=1`; **0, silently**, for a single sample (NumPy: NaN + `RuntimeWarning`) | exact |
| `mhist` | right-closed `(a,b]` bins; **edges built first, centres derived from them** (see below); returns **centres**; degenerate branch for a constant lead | exact |
| `mconv_same` | `'same'` offset is `len(h)//2`, not `(len(h)-1)//2` | exact |
| `mfindpeaks` | plateau → **first** index (SciPy: midpoint); 1-based; endpoints never peak | exact |
| `mdecimate` | `r==1` passthrough; **phase offset `nbeg`** (E6) | 1.1e-11 |
| `mfiltfilt` | pad length from the **trailing-zero-stripped** order (E7); applied **per SOS section** | 2.2e-12 |
| `mswt` | levels finest-first; `norm=False`; raw filter banks | 8.9e-16 |
| `fspecial_gaussian` | integer grid, half-integer centre for even `n`; `eps`-truncation | 4.2e-17 |
| `argsort_stable`/`msort`/`msortrows` | stable; negative `sortrows` column = descending | exact |
| `dsearchn` | 1-based; on an exact tie the **lower** index wins (measured, undocumented) | exact |
| `maxk` / `mink` | NaN sorts **last** in both | exact |
| `msmooth` | even span silently reduced by one; end windows **shrink symmetrically** | 8.9e-16 |
| `mpchip` | extrapolates past the ends with the end cubic | exact |
| `mpadarray` | one-sided + scalar-value forms | exact |
| `mpca_mahal` | 1-component PCA + Mahalanobis → closed form; sign cancels | 1.1e-15 |
| `mnanmean` | NaN on an all-NaN slice, **without** a warning | exact |

### E6 — `decimate` does not sample at phase 0

`decimate.m` does **not** return `y(1:r:end)`. It computes a 1-based start offset that
depends on the signal **length**:

```
nout = ceil(nd/r);   nbeg = r - (r*nout - nd);   y = y(nbeg:r:nd);
```

`QRS_Detection.m:103` decimates whenever `fs > 400`, with `r = floor(fs/400)` — so the
bundled **1000 Hz** record takes `r = 2`, where `nd = 1000` gives `nbeg = 2`, i.e. a
0-based offset of **1**. A naive `y[::r]` therefore shifts **every R peak by one sample**,
which Stage 4's exact-equality gate would have reported as an inexplicable algorithm bug.

It is adversarial in the worst way: `nbeg` is 1 for *some* `(nd, r)` pairs and the naive
slice is then **correct**. Measured across `nd ∈ {999, 1000, 1001} × r ∈ {1..4}`, the naive
slice is right in 6 of 12 cases and wrong by ~0.3 in the other 6. A golden testing only
`nd=1000, r=3` would have certified the bug. All 12 are now pinned
(`mdecimate.npz::dec_<nd>_<r>`), plus MATLAB's own pre-downsample filtered signal
(`filt_<nd>_<r>`) so a future mismatch bisects into "wrong filter" vs "wrong phase".

### E10 — `mhist` built its bin edges the wrong way round (a Stage-1 bug, found in Stage 2)

`hist.m` computes the **edges** and derives the centres from them:

```
xx = miny + binwidth*(0:nbins);      % edges
x  = xx(1:end-1) + binwidth/2;       % centres
```

Stage 1's `mhist` did it backwards — centres first, then `edges = centers[:-1] + width/2`.
Algebraically identical; **not bit-identical**, by one ULP.

That is ignorable right up until the input is **quantised**, when samples sit exactly on an
edge in their thousands and the ULP decides which bin each one lands in. It is therefore a
*quantisation* bug, not a sample-rate bug, and it lands on real records at **every** rate:

| fixture | misbinned samples (centres-first vs MATLAB) |
|---|---|
| bundled 12-lead PTB @ **1000 Hz**, 1024 bins | **1618** |
| PTB-XL snippet @ **500 Hz**, lead 6 | **86** |
| QTDB snippet @ **250 Hz**, lead 1 | **10** |
| the same record resampled to 250 / 257 / 360 / 500 Hz | **0** |

The last row is why Stage 1 shipped it green, and it is the lesson worth keeping: four of the
five filtering goldens are **resampled** in MATLAB, and resampling smooths the ADC quanta
away. The fixture had a property the real data does not, so the suite tested a signal nobody
will ever feed it. Stage 1's own `mhist` goldens are small integer vectors and constants —
they cannot see this at all, and both constructions pass them.

Whether the misbinning does visible harm is then luck. Usually the argmax does not move and
the offset is right to an ULP. **Sometimes it does:** on the bundled record at 1000 Hz, lead
10, 512 bins, the mode shifts one bin and `Isoline_Correction` returns `0.601` where MATLAB
returns `0.598` — a **3e-3 DC error across the entire lead**, with no NaN and no warning.

`Isoline_Correction` runs at the tail of every filter in the toolbox, so this was systemic.
Fixed in `compat.py`; the corrected construction reproduces every pre-existing `mhist` golden
exactly (and tightens the n=7 centres from 1.78e-15 to 0.0), plus `iso_freq` bit-exactly on
all five rates × 12 leads. Guarded by `test_mhist_builds_the_edges_first` and
`test_centres_first_histogram_would_be_wrong`.

### E9 — `zp2sos` and `zpk2sos` factor an odd-order low-pass differently

MATLAB's `zp2sos` and SciPy's `zpk2sos` **do not agree** on the 3rd-order Butterworth
low-pass ECGdeli builds. They factor the same transfer function and disagree on how to split
it between the two sections:

| section | MATLAB `zp2sos` | SciPy `pairing='nearest'` (the default) |
|---|---|---|
| real pole | one zero, `b = [k, k, 0]` | two zeros, `b = [k, 2k, k]` |
| complex pair | two zeros, `b = [1, 2, 1]` | one zero, `b = [1, 1, 0]` |

`pairing='keep_odd'` reproduces MATLAB **bit-exactly (2.2e-16)** at every sample rate. The
**high**-pass comes out identical under either pairing — which is exactly how this hides:
check one filter, conclude SciPy agrees with MATLAB, ship a differently-factored low-pass.
PORTING-PLAN §2 asserted the two were identical "for every filter ECGdeli uses"; it was
checked on the high-pass.

**On the blast radius, be precise — the intuitive answer is wrong.** The re-association would
be harmless if the cascade were applied whole. It is not: `filtfilt` runs **per section**, and
its pad length comes from that section's own trailing-zero-stripped order (E7), so SciPy's
full-width first numerator takes `padlen` from 3 to 6. That changes the **edge transients**,
and nothing else. So:

| `filtfilt` applied to… | max abs error, naive vs MATLAB pairing |
|---|---|
| a **bare** signal | **7.8e-05 – 3.6e-03** (goldens' record) / up to **1.1e-01** (`compat/mfiltfilt` fixture) |
| a signal inside **`ECG_Low_Filter`** | **~1e-15** |

Every filter in `Filtering/` replicates each edge for **ten seconds** before filtering
(`ECG_High_Filter.m:87-95`), so the transient forms in flat padding and the two pairings
converge. **Within Stage 2, SciPy's default would have passed every golden.**

E9 is therefore *latent here and lethal one call site away* — any future stage that designs a
Butterworth and `filtfilt`s it without ECGdeli's extension. `keep_odd` is used because it is
right, not because Stage 2 can feel it, and `test_sos_matches_matlab_zp2sos` pins the four
coefficient matrices directly so the guarantee does not rest on an output that masks them.

### E7 — `filtfilt`'s pad length strips trailing zeros

MATLAB's `filtfilt` derives its edge-transient length from the filter order with **trailing
zeros removed**. `zp2sos` renders an **odd**-order filter's first section as a *first*-order
one zero-padded to biquad width — `b = [b0, b1, 0]`, `a = [1, a1, 0]` — and **every
Butterworth in ECGdeli is order 3**. So that section gets `3*(2-1) = 3`, not `3*(3-1) = 6`.

Taking the raw length is wrong by **~1e-1** on a unit-amplitude signal, on *every filtered
signal in the toolbox*. With the strip, all ten `mfiltfilt` goldens (5 rates × HP/LP) match
to **2.2e-12**. PORTING-PLAN §2's recipe states the `3*(max(len(b),len(a))-1)` formula but
omits the strip, which is why it read as correct.

### Tolerance deviation (PORTING-PLAN §4)

The project tolerance is `rtol=1e-9, atol=1e-12`. The two **IIR-filtered** goldens —
`mfiltfilt` and `mdecimate` — are tested at `atol=1e-10` instead (`RTOL` unchanged).
`filtfilt`'s edge transients accumulate through the cascade and land at ~1e-11 absolute;
the observed maxima are 2.2e-12 (`mfiltfilt`) and 1.1e-11 (`mdecimate`, at `r=4`). This is
~8 orders below the smallest sample-index-flipping perturbation, and it is *absolute*
slack on signals of order 1 — `rtol` still binds everywhere the signal is large.

### Residual gaps

* **`findpeaks` with options is banked but not implemented.** `Get_P_Morphology` needs the
  four-output form (prominence, half-prominence width, `SortStr`, `MinPeakDistance`), whose
  conventions differ from `scipy.signal.peak_prominences`/`peak_widths`. This was the same
  class of risk as `designfilt` — and unlike `designfilt` it had *not* been retired. The
  ground truth is now in `tests/goldens/compat/mfindpeaks_prom.npz` and coherence-checked by
  `test_findpeaks_with_options_golden_is_banked`. **Stage 11 must port it against that
  golden; no MATLAB will exist by then.**
* **`mfiltfilt` on an FIR filter is untested.** `Get_P_Morphology` calls
  `filtfilt(designfilt_object, x)`, i.e. `a = [1]`. `_nfact` handles it (`3*(ntaps-1)`), but
  no golden pins the result. Stage 11 should cross-check against `designfilt_taps.npz`.
* **`fspecial_gaussian` is golden-tested only in the `[n,1]` column form.** `Notch_Filter.m:65`
  uses the `[1,lg]` row. The kernel is symmetric so the values are identical, but it is
  asserted by construction, not by measurement.

---

## Documentation defects (not bugs, but they will cost someone a day)

* **`T_Detection`'s help block advertises ten outputs** —
  `[FPT,signal,intervalSigmoid,Dx,isoPosition,T_type,TON,TOFF,Dx1,Dx2]` — while
  the declaration is `function [FPT] = T_Detection(...)`. Only `FPT` is returned.
  This is *why* the golden harness has to instrument the source: none of those
  intermediates is actually obtainable from outside.
* **`P_Detection.m` is the only file in the repo using terminated-function
  syntax.** Its main function ends at line 422; `search_p` is a subfunction
  spanning 424–476. Any tool that appends at end-of-file lands inside `search_p`.
