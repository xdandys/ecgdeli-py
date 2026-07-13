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
| B3 | `Sync_R_Peaks.m:122` | No `isempty(M)` guard (both siblings have one) → throws when no beat is accepted. | open |
| B4 | `QRS_Detection.m:271` | `QRS_region` is built from the **untrimmed** `R_Synced`, which is then trimmed on the following lines and indexed with **trimmed** row numbers → row misalignment whenever trimming fires. Bisect with the `@qrs_region` and `@qrs_vectors` checkpoints. | open |
| B5 | `QRS_Detection.m:278` | Tests `R_Synced(1)+WB` where `R_Synced(end)` is meant, then keeps the tail. | open |
| B6 | `Check_Small_RR.m:57` | The `d1 > d2` roughness comparison appears **inverted** — it removes the beat that yields the *rougher* series. | open |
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

### §6.3 snippet budget — the arithmetic was 2× low

A 5 s × 12-lead @ 500 Hz int16 snippet is `5000 × 12 × 2 B` = **120 KB**, not the
60 KB claimed. Twelve of them exceed the 1 MiB budget before a single golden is
added. (Moot in practice: the budget has since been relaxed by decision — the
tier split, not the byte count, is what keeps the repo sane.)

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
