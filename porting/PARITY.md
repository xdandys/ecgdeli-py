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
| B1 | `Sync_Channels.m:143` | Calls `Sync_Class`, which **does not exist in the repo** — not as a file, not as a subfunction, not in any commit (`git log -S "Sync_Class"` returns only the initial import, which added the *call*). Nothing calls `Sync_Channels`. **Stage 5 sharpened this:** the function has exactly three exits and **two of them return normally** — the single-channel early return (`:51-56`) and the empty-vote return (`:161-165`), both reached before `:143` can fire. Both are now golden-pinned (`stage5/sync_channels`), measured while the licence lived. The throw is `MATLAB:UndefinedFunction` at `:143`. **No `fixed` fix** — see below. | **replicated** |
| B2 | `Sync_Channels.m:169-170` | Sorts by column 3 (P-offset) instead of 6 (R) — and `Sync_Beats.m:168`'s `FPT_Synced(:,1:12)=M(ind,1:12);` was **deleted outright** from this copy, leaving only its trailing comment as a fossil. So `ind` is applied to `FPT_Cell_Synced` and to nothing else, and `:175`'s `unique` then recomputes a *second* permutation from the unsorted table — the two outputs end up bearing no row correspondence at all. **Status corrected `open` → `dead` (E26): `:169` sits BELOW the throw at `:143` and BELOW the empty return at `:161`. No input reaches it.** Transliterated and marked unreachable; no golden exists for it and none can ever be made. | **dead** |
| B3 | `Sync_R_Peaks.m:123` | No `isempty(M)` guard (both siblings have one) → throws when no beat is accepted. **Line corrected from :122 (E13):** `:122` builds the 0×13 zeros table happily; `:123`'s `sort(M(:,6))` is what dies. The guard *belongs* at :122. `matlab` raises `MatlabIndexError("MATLAB:badsubscript")`, asserted against the crash golden's own identifier; `fixed` adds the siblings' guard and returns an empty FPT. | **fixed** |
| B4 | `QRS_Detection.m:271` | `QRS_region` is built from the **untrimmed** `R_Synced`, which is then trimmed on the following lines and indexed with **trimmed** row numbers → row misalignment whenever trimming fires. Bisect with the `@qrs_region` and `@qrs_vectors` checkpoints. | **fixed** |
| B5 | `QRS_Detection.m:278` | Tests `R_Synced(1)+WB` where `R_Synced(end)` is meant, then keeps the tail. | **fixed** |
| B6 | `Check_Small_RR.m:59` | The `d1 > d2` roughness comparison **is inverted** — it removes the beat whose removal leaves the *rougher* rhythm. **Line corrected from :57 (E12)** (:57 merely defines `d1`), and the verdict upgraded from "appears inverted" to proven — see below. `fixed` inverts the comparison. | **fixed** |
| B7 | `QRS_Detection.m:156` (declared) → **`:186` (throws)** | `rms_Dx_base` is never preallocated; for a signal under 4 s, `n2 = -1`, `~n2` is **false** (any non-zero is truthy), so the per-block `else` is taken — and its loop header `for i=1:n2+1` is `for i=1:0` and never runs. **Line corrected (E19):** the throw is at **`:186`** (`rms_Dx = threshold(H)*rms_Dx_base`), the *first use*, thirty lines below the missing declaration. `tests/goldens/crash/B7_short_signal.npz` has carried `stack_line = 186` since Stage 0. **Measured: `MATLAB:UndefinedFunction` at `QRS_Detection:186`.** `fixed` sets `n2 = 0`, routing a short signal into the whole-signal branch that already exists three lines away for exactly this case. | **fixed** |
| B7b | `Remove_QRS_single.m:99` | The missing `i < size(FPT,1)` guard is real — branch 3 (`:117`) guards the **identical** expression, so the sibling twelve lines down *is* the specification. It has **two doors, and E4 found only one** (see Stage 6 findings). Door 1 (`i == 1`): `Remove_L = round(R/6)`, so `R - Remove_L < 1` iff `R == 0` — the column-6 sentinel. Door 2 (`i > 1`): `Remove_L = FPT(i-1,6) - FPT(i-1,4)`, so a **0 in column 4** plus a backwards step in the R column reaches it with **no sentinel in column 6 at all**. Both measured: `MATLAB:badsubscript` at **`:99`** (`stage6/b7b`). `fixed` borrows branch 3's guard. | **fixed** |
| B8 | `Create_Template.m:55` | `if isempty(varargin), varargin='ECG'; end` makes `varargin` a char array; the next `varargin{1}` throws. **The documented default call cannot run.** Also holds the repo's only `randn` (`:136`), on an early-return warning path. **Stage 9: replicated** — the empty-`varargin` call raises `MATLAB:cellRefFromNonCell` (banked `crash/B8_create_template_default`, re-affirmed `stage9/crash__b8_default`); the three runnable forms (`'ECG'`/`'QRS'`/`[L1 L2]`) are golden-exact on 436/436 corpus lead-records. The `randn` path is unreachable from a degenerate FPT — a `<3`-beat FPT throws `badsubscript` at `:102` first (`stage9/crash__ct_nbeats{1,2}`) — and its values are random, so it stays **untestable-by-golden**; only its deterministic scalars are defined. | replicated |
| B9 | `T_Detection.m:225-240` | The MP/SP loop indexes `TPOS_vector(i)` / `FPT(i,·)` with the **loop counter** instead of `Ind_QRS_normal(i)` → the "rhythmically normal beats" selection is silently discarded; `Ind_QRS_normal` survives only as a *count*. (`QRS_Detection.m:314` does it *correctly*, which proves the intent.) Same bug at `Check_T_Wave.m:131`. **Stage 7 correction: the register's "`:226`,`:239`" understates the fix surface by 4×** — the loop body has **eight** beat-indexed expressions, and four of them (`:227`,`:228`,`:231`,`:234`) reach for *neighbouring* beats. `QRS_Detection`'s loop has no RR branching, so it says nothing about whether those become `Ind_QRS_normal(i)±1` or `Ind_QRS_normal(i±1)`. The `fixed` arm therefore repairs only the three **leaf** reads and leaves the residue alone, loudly. Moves **122 of 1849** leads. **Stage 9: the `Check_T_Wave.m:131` twin is now ported** — there the loop body has only the single leaf read `TPOS_vector(i)`, so the repair is unambiguous (no neighbour residue); `fixed` selects `Ind_QRS_normal(i)` and moves **54 of 436** corpus leads (0 of 8 committed — a minority defect the clean committed leads cannot see). | replicated + `fixed` (leaf reads only) |
| B10 | `QRS_Detection.m:245` | `cell(3)` creates a **3×3** cell array, not 3×1. Works only by accident of linear indexing. | replicated |
| B11 | `T_Detection.m` (**30 sites**) | **Systematic but inconsistent off-by-one** converting window-relative indices to absolute samples (`+offset` where `+offset-1` is meant), so **every T fiducial lands one sample late**. **Stage 7 correction: it is 30 wrong sites and exactly TWO right ones** — not "~25 and ~4". The register's "4 correct" counted `:139`, `:186-190` and `:460`, which are not conversions at all (`locs` is already absolute). The only sites carrying the `-1` are **`:490` and `:492`** — and they are the *adjacent block* doing the **identical** cumulative-energy lookup to `:458`, which does not. That asymmetry is the strongest evidence in the file that the `+1` is an error. The `fixed` arm corrects all 30 **atomically** (`_b11_off()`): the correction is a *cascade*, not a shift — moving `:428`/`:442` by one flips membership in `:431`/`:445`'s **inclusive** `<=` prunes, so the result is a different *peak*. Moves **1849 of 1849**. | replicated + `fixed` |
| B12 | `T_Detection.m:120` | The right search bound is the midpoint to the **previous** R — before the left bound — so the `find` is **unconditionally** empty and the fallback *always* fires. Not "almost always": `:120` is dead computation. Measured: **2370 beats on 1849 leads** reach it (every lead's last beat, plus 521 post-pause beats), and the fallback resolves 1527 leads through `:132` and **364 through `:130`**, whose magic `length(signal)-3` clamp is therefore load-bearing on a fifth of the corpus. **No `fixed` arm, deliberately**: since the `find` is provably empty there is no MATLAB *behaviour* to be faithful to, so "correcting" the bound would invent a computation rather than repair one — and the author cannot have meant `i+1`, because the branch is only entered when the next beat is far away or absent. Same call as B32/B41. | replicated, **no fix** |
| B13 | `T_Detection.m:157,171` | `zerocrossings` is never cleared between beats. Beat *i* overwrites only elements `1..K`; if beat *i-1* left a **longer** vector behind, the tail survives — and after `:165`/`:167`/`:178` it holds **absolute sample positions**, which `find` then reports as crossings. **Unreachable from the pipeline** (like B31): it fires on **0 of 1849** corpus leads, and not by luck — `:67` low-passes at 20 Hz, capping crossing density at ~40/s, while `Check_Small_RR` floors RR at 250 ms, so over **26,725 beats the closest approach is −54 samples**. The door is FPT **column 4**, which *nothing* upstream polices (`Check_Small_RR` polices column 6), so a caller-supplied FPT opens it. Caught in the act in `stage7/synth__b13_stale_tail`: `isoPosition(3)` lands on **3517**, one sample *past* the end of its own search window. `fixed` re-preallocates per beat, borrowing what `:182` already does for `diffiso`. | replicated + `fixed` (Group C only) |
| B14 | `Check_T_Wave.m:173,191` | Two ~10-line blocks are **unreachable**: `isempty(X) && ~all(Dy(X)<0)` is a contradiction, because `all([])` is `true` in MATLAB. **Stage 9: confirmed dead and transliterated faithfully** — both blocks carry a `B14 -- DEAD` tag; `test_the_two_dead_b14_blocks_are_present` greps for exactly two so a "tidy" cannot silently delete them, and `stage9/matlab_semantics` pins `all([]) == 1`. | dead |
| B15 | `T_Detection.m:478` | Hardcoded `Dx(..., 5)` where `lvl` is meant. **Stage 7 correction: "crashes below ~224 Hz" is an OVER-CLAIM.** The read sits behind a short-circuit chain (`length(loco_on_lvl)>1 && signal(TPEAK)<iso && …`), so column 5 is only *touched* when some beat has more than one WT on-peak **and** a T peak below the isoline. Measured at fs = 200 on the bundled record: it throws on **9 of the 12 leads and does NOT throw on aVL, V2, V3** — and a 12 s slice of lead I does not throw either (20 s is the shortest prefix that does). **A port that raises unconditionally below 224 Hz is wrong**; both the throw and the negative control are banked (`stage7/crash__b15_fs200_I`, `…_aVL`). The silent-wrong-level arm is live: `lvl` is `{5:346, 6:1236, 7:267}` across the corpus, so the column is wrong on **1503 of 1849** leads and actually flips `TON_vector` on **103**. `fixed` reads `lvl`. | replicated + `fixed` |
| B16 | `P_Detection.m:383` | **STATUS CORRECTED (Stage 8): `:382` IS UNREACHABLE. B16 IS DEAD CODE.** `:383` writes column 6 (Pon) where column 7 (Poff) was meant — but the guard above it, `if p_pos(i,7) > length(signal)`, **can never be true**. Proof: `p_pos(i,7)` is set at `:370`/`:373` to `p_pos(i,1) + k`, where `k` indexes `segments_pos(i, segmint+2:end)` and is therefore at most `segmint - 1`. So `Poff <= p_pos + segmint - 1`. If `Poff > length(signal)` then `p_pos + segmint > length(sum_sig)`, which takes `:294`'s segmentation branch — and **that always throws** (`:296`'s RHS is strictly shorter than its LHS; with B18 present it falls to `:299` and throws `badsubscript` instead). Either way the beat dies *before* reaching `:382`. **Measured: `:382` fires on 0 of 4815 corpus beats**, and Gate C's `B16 repaired` row is blank across every gate. A `fixed` arm is kept (it is a one-token change and unambiguously what was meant) but it is provably inert. | **replicated, DEAD** |
| B17 | `P_Detection.m:224` vs `:227` | **SHARPENED (Stage 8).** With `A = not(valid minimum)` and `B = not(valid maximum)` — and at most one of the underlying tests can hold — `:224`'s `and(A,B) || p<=on` is true exactly when the candidate is **not** an extremum, while `:227`'s `xor(A,B) && p>=on` continues only while it **is** one. `A and B` excludes `A xor B`, so both can hold only when `p == on(i)` **exactly**. **Measured on the full corpus: `:224` fires on 17,041 of 24,876 beats (69%); `:227`'s body runs on 0, and `p == on(i)` happens 0 times.** The retry loop is dead everywhere. Its real consequence is that P peaks landing **outside** their own declared search window `[on, off]` are never rejected — **817 beats on 273 of 1849 leads**. The interval is decorative. `fixed` reuses `:224`'s predicate as the `while` test (the only reading under which the author's own comment is true) and moves **115 of 120** sampled leads — but **its output has no ground truth**: it resurrects a loop that has never executed anywhere, in any version of this toolbox. The *predicate* is defensible; the *result* is unvalidatable, and that is said out loud rather than buried. **RETRACTED (Stage 10):** the clinical run supplied the missing ground truth and the fix failed — on LUDB it alone drove P-onset −27→−80 ms and P-peak +5→−45 ms vs the experts (root cause: under `take_wt_max=1` the accept-test judges the wavelet pick against the *filtered* signal, rejecting it wholesale and collapsing to the window midpoint). The `fixed` arm now returns `False` in both modes; B17 joins B48/B12/B32/B41 as replicate-document-do-not-guess. See "Stage 10 clinical findings". | **replicated + fix retracted (Stage 10)** |
| B18 | `P_Detection.m:294` | **STATUS CORRECTED (Stage 8): B18 IS NUMERICALLY INERT. It cannot change an FPT — only the *name of the exception*.** The register said "the wrong beat for every block after the first". True, but misleading: the wrong beat is always an **early** one, and an early beat never satisfies `p + segmint > length(sum_sig)`. So in block `a > 1` the condition is **false** where it should be true, control falls to `:299`'s `else`, and that indexes `sum_sig` past its end → **`MATLAB:badsubscript` at `:299`**. Under the `fixed` arm the condition is true, `:296` runs, and its RHS is shorter than its LHS → **`MATLAB:subsassigndimmismatch` at `:296`**. Same beat, same signal, different exception, never a different number. Reachable only with `numberit > 1` — **17 of 1849** corpus leads. The fixture that proves it (`stage8/seg__b18_numberit2`, with `stage8/seg__rightpad_block1` as the block-1 control) exists for no other purpose, and Gate C's `B18 repaired` row is **blank by construction, not by oversight**. | **replicated + `fixed` (inert)** |
| B19 | `T_Detection.m:196-204` | The NaN-repair loop **deletes** `isoPosition(1)` (`:199`) instead of estimating it → the array shrinks to `N-2` where every consumer expects `N-1` → `:308` runs off the end. **Now observed, not just predicted** (`stage7/synth__b19_delete_first`): raw `isoPosition = [NaN, 6966, 9968, 12941]` → repaired `= [6966, 9968, 12941]` — **four in, three out** — followed by `MATLAB:badsubscript` at `:308`. **The loop runs on 0 of 1849 corpus leads**: `dIso` (assigned only in the `:201` arm) is absent from every banked `@isopos` checkpoint, and raw ≡ repaired on all 1849. Its *only* door is an **empty** `zerocrossings` — `:187-189` is dead code and can never assign the NaN — and B13 actively **hides** B19, because a stale tail refills the vector. Both doors are synthetic-only and unbuyable after 2026-08-03. `fixed` keeps the length. | replicated + `fixed` (Group C only) |
| B20 | `Check_T_Wave.m:268` | Misplaced parenthesis: `round(k*(FPT(:,10)+(1-k)*FPT(:,7)))` — computes `round(k·Ton + k·(1-k)·S)` instead of `round(k·Ton + (1-k)·S)`. `:265`/`:271` and `T_Detection.m:529` have it right. **Stage 9: replicated + `fixed`.** The arm is only reached when QRS offset (col 8) is absent while S (col 7) is present, which **no corpus FPT does** — so it is a documented Gate-C blindness, caught only by the synthetic `stage9/b20__sw_lpoint_arm` (col 8 zeroed), on which the fix moves **all 17** L points. `fixed` restores `:265`'s grouping. | replicated + `fixed` |
| B21 | `Create_Template.m:187` | Indexes `Matrix_ecg`'s columns with FPT beat numbers → out of bounds. **Stage 9: confirmed dead.** It is the `else` of `if any(T2>=Th)` with `Th=quantile(T2,0.15)`, and `quantile(·,0.15) <= max` always, so `any(T2>=Th)` is **always true** and `:187` never runs (`stage9/matlab_semantics::q15_le_max = 1`). Transliterated in `_mean_columns_by_beat_number` (raises `badsubscript` if ever reached); a sabotage-only flag substitutes the average-of-all-columns "fix", which Gate C confirms moves **0** leads. No genuine `fixed` arm — the intended fallback is unrecorded. | dead |
| B22 | `Create_Template.m:222` | De-means `Template`, *then* subtracts `mean(Template)` (now ≈0) from `Template_matrix` → the matrix is never actually de-meaned. **Stage 9: replicated + `fixed`.** Live only on the `'QRS'` path. `fixed` subtracts `Template_matrix`'s own per-column mean; pinned exactly — moves **435 of 436** corpus leads and **8 of 8** committed. | replicated + `fixed` |
| B23 | `T_Detection.m:217,253` | No empty-guard on the four `:253` medians → `T_type = sign(NaN) = NaN` → `if T_type>0` is **false** → every beat silently takes the **negative-T** arm. Not a throw; a wrong branch. Live on **178 of 1849** leads. **Stage 7 correction: "`Check_T_Wave` guards this" is true and USELESS.** Borrowing `Check_T_Wave.m:143`'s `isempty(MP_plus)‖isempty(MP_minus)` guard is a **no-op** — on all 178 leads `MP` is `0×2`, so the guard's own fallback `median(MP(:,1))` is NaN *again*. It is a fourth unreachable block, next to B14/B24/B2 (`stage7/semantics__b23_guard_is_a_noop`). **The real door is `:217`, in this file**: `if length(Ind_QRS_normal)<2` tests the length *before* the `:220` trim `(2:end-1)` that empties it. Resolved from the banked `SCORE`/`Thl1`: **178/178** of the NaN leads arrive through the trim, **0/178** through the guard (which does fire — on 39 other leads — it just cannot reach a B23 lead). Testing the *post-trim* length makes the author's own `:218` fallback fire on exactly those 178. That is the `fixed` arm. | replicated + `fixed` |
| B24 | `QRS_Detection.m:53` | `size(varargin,1)==2` is never true for a row cell → the `'mute'` option is **unreachable**. | dead |
| B25 | `ExtractIntervalFeaturesFromFPT.m:53-85` | Hardcoded `2.*` samples→ms factor **assumes fs = 500 Hz**; wrong by 2× on the bundled 1000 Hz example. **Ported Stage 10.** The bug is that the function has **no `samplerate` argument** — it cannot know the rate, so it assumes one. The `fixed` arm adds an optional `samplerate` and uses the true `1000/fs`; on the 1000 Hz example every interval halves exactly, moving all finite non-zero entries. Measured blindness: the repair moves **118 of 222** corpus fixtures — the other 104 are **at exactly 500 Hz**, where `2.*` is already correct, so B25 is invisible there. That is why it shipped. | replicated + `fixed` |
| B26 | `QRS_Detection.m:428` vs `Check_R_Peaks_Multi.m:237` | `donoff` is 25 ms in one and 20 ms in the other; **both comments say 20 ms**. | **fixed** |
| **B27** | `Get_P_Morphology.m:58,226` | Both `designfilt` calls hardcode `'SampleRate', 1000`, ignoring the `samplerate` argument entirely. Same class as B25. | **replicated + `fixed` arm** (Stage 11): `matlab` loads the two pinned taps; `fixed` re-designs at the true rate (`_fir_taps.design_lowpass_fir`). |
| **B28** | `Annotate_ExampleECG.m:102,110` | **NEW.** The example extracts `FPT_Cell{3,1}` and plots `ecg_filtered_isoline(:,3)` — that is **lead 3**, while the variable is named `FPT_LeadI` and the comment says Lead I. Not a library bug, but a landmine in Stage 12's "reproduce the example's figures" gate. | open |
| **B29** | `ECG_High_Filter.m:105` | **NEW (Stage 2).** The Butterworth branch is guarded by `if case_var==1 \|\| case_var==3` — case 1 is **Smooth**, case 3 is Butterworth. So asking for the `'Smooth'` high-pass silently gets you a **Butterworth** one: ECGdeli has no smooth high-pass, and the dispatch accepts the word then ignores it. `ECG_Low_Filter` has a real three-way `switch`, which is what makes this look like an omission rather than a design. **Measured: `max\|hp_S − hp_B\| = 0.000e+00` at all five sample rates.** Consequence: `ECG_High_Low_Filter(…,'S')` is a *hybrid* — Butterworth HP + genuinely smoothed LP — and nothing in the source says so. | replicated |

| **B30** | `Sync_R_Peaks.m:118` / `Sync_Beats.m:153` / `Sync_Channels.m:156` | **NEW (Stage 3).** The comment reads "Remove beats that were accepted", but `pos_mat(i,j)` is written at `:97` for every beat that **matched** within `Time_Limit`, whether or not it went on to clear the vote at `:104`. So this line also deletes beats the vote **rejected** — they end up in neither `M` nor the surviving `FPT_Cell` and are silently dropped. All three siblings do the same, which says copy-paste rather than three independent slips. **Stage 5 gave it a `fixed` branch** (delete only what cleared the vote — the line's own comment is the specification). Repairing it is *nearly invisible*: it changes **1 of 218** corpus records and **0 of 5** Tier-1 ones, and the synthetic fixture written to demonstrate the destruction (`matched_but_rejected`) cannot see the repair at all. `sync_beats__b30_repair_visible` is what reaches it — see the Stage 5 findings. | **fixed** |
| **B31** | `Check_Small_RR.m:77` | **NEW (Stage 3).** `removed_index` is computed **by value** — `~ismember(FPT(:,6), FPT_Checked(:,6))` — not by position. Two beats sharing an R sample value therefore both report as removed, or neither does. **Reachability corrected (E25):** the register claimed this was reachable because `round(median(...))` can make channels' R peaks collide. It can — but **all three callers run `unique` on column 6 immediately before calling `Check_Small_RR`** (`Sync_R_Peaks.m:129`, `Sync_Beats.m:173`, `Sync_Channels.m:175`), so by then column 6 is distinct and the value-based lookup is exact. B31 is therefore reachable **only by calling `Check_Small_RR` directly** with a duplicate-R table — which a user can do, since it is a public function. `test_b31_is_unreachable_from_sync_beats` asserts the precondition on every fixture, so a future reordering of those two lines fails loudly. | replicated |
| **B34** | `Sync_Beats.m:129-140` / `Sync_Channels.m:131-142` | **NEW (Stage 5).** The twelve `round(median(...))` reductions run over the channels that matched the **R peak**, with **no `> 0` mask**. So a lead that matched R but detected no P wave contributes its `0` "not detected" sentinel to the P columns **as a value**, dragging the consensus P/T positions toward zero. Latent on the QRS-only path (every P/T column is 0 in every lead, so the median is 0 regardless) and **live at `Annotate_ECG_Multi.m:138`** once `T_Detection` and `P_Detection` have run — i.e. it is **Stage 10's problem, found in Stage 5**. Replicated; no fix, because what the consensus P position *should* be when half the leads found no P is a clinical judgement the source never makes. | replicated |
| **B35** | `Sync_Beats.m:147` / `Sync_Channels.m:150` | **NEW (Stage 5). The stage's headline.** A channel that did **not** detect a beat is handed `M(end,:)` — the cross-channel **median row** — as its own row. So `FPT_Cell{i}`, documented as "the FPT table of every channel", silently carries fiducial points that channel never produced, and per-lead amplitude/interval features (Stage 10) will read them as if they were measurements. **It is invisible to `FPT_MultiChannel`:** measured, turning the fabrication off leaves `Sync_Beats`' first output **bit-identical on all 218 corpus records**. Fires 15× on incartdb__I01, 8× on qtdb__sel104, 2× on mitdb__106 — and **0× on `example10s`**, the one record PORTING-PLAN §7's gate named (E24). Replicated; no fix (it is the source's design, not a slip). | replicated |
| **B36** | `Annotate_ECG_Multi.m:80-84` | **NEW (Stage 5).** The supplied-FPT validation is broken in **both** directions, and both were measured. `:80`'s `size(FPT,2)<13 && size(FPT,1)>=1` means a **0-row** table never trips the size check however narrow it is — so a 0×3 table falls through to `:82`'s `FPT(:,6)` and dies with **`MATLAB:badsubscript` at `:82`** instead of the perfectly good message written for it one line above. And `:82`'s `~all(FPT(:,6)>0)` is `~true` for an empty table, because **`all([])` is `true`** — so a 0×13 table validates **vacuously** and sails into the pipeline. Both replicated; a guard would be a fix, and it would break parity on an input a user trivially produces (`QRS_Detection` returns `[]` on a flat lead). | replicated |
| **B37** | `Sync_Beats.m:168` | **NEW (Stage 5).** `FPT_Synced(:,1:12)=M(ind,1:12)` permutes columns 1–12 and leaves **column 13 in `M`'s original, unsorted order**. Same copy-paste lineage as B2. **It cannot bite in `Sync_Beats`**, because `:142` hard-codes column 13 to `0` and permuting a column of zeros is the identity — so this is not a missing fixture, it is an impossibility, and `test_column_13_is_always_zero` pins the *reason*. The only function that ever writes a class is `Sync_Channels`, which cannot run (B1). Latent forever, unless someone completes `Sync_Class`. | **dead** |
| **B32** | `QRS_Detection.m:323-328` / `Check_R_Peaks_Multi.m:132-137` | **NEW (Stage 4).** `Ind_QRS_normal` is empty for **any record with fewer than 5 beats** — `find(index)` yields at most N−2 entries, `+1`, and then `(2:end-1)` needs three of them to survive. MATLAB then walks off a cliff, quietly: `quantile([])` is NaN → the IQR mask is all-false → `QRS_Matrix_selected` is empty → `:324` takes the `mean(QRS_Matrix, 2)` fallback **of a (2·WB+1, 0) matrix**, which is a column of NaN → `R_type = sign(NaN) = NaN` → `if R_type>=0` at `:352` is **false** → every biphasic beat silently takes the **negative** arm, whatever the lead's actual polarity. Same class as B23. Not exotic: the committed snippet `snippets_fpt/mitdb__106.npz` carries a **4-beat** FPT. **No fix behind the flag** — see below. | replicated |
| **B33** | `Check_R_Peaks_Multi.m:124` / `QRS_Detection.m:315` | **NEW (Stage 4).** The ±WB template window `signal(R−WB : R+WB)` is **not bounds-checked**. In `QRS_Detection` the head is protected by the `:274-277` trim and the tail *only* by B5 — which tests the wrong end and therefore never fires. `Check_R_Peaks_Multi` clamps **neither** end and takes a **caller-supplied** FPT, so it is genuinely reachable. **Measured: throws `MATLAB:badsubscript` at `Check_R_Peaks_Multi:124`**, in both directions (see the probe table). | replicated |
| **B38** | `Remove_QRS_single.m:106,120` / `Remove_PQRS.m:99` | **NEW (Stage 6).** All three blanking functions write `size(replaced_signal,1)` as the right-clip interval end, and `:48`/`:50` accept a **row** vector (`isvector`, with no transpose). For a row, `size(·,1)` is **1** — an interval that ends thousands of samples before it starts. **The same defect presents in three different ways, which is what makes it worth an entry:** `Remove_PQRS` never reaches it (its own baseline block feeds `pchip` a 1-row array and throws `MATLAB:chckxy:NotEnoughPts` from `ECG_Baseline_Removal.m:92`); `Remove_QRST` never reaches it either (its first window write dies with `MATLAB:subsassigndimmismatch` at `:115`); and **`Remove_QRS_single` — the one whose baseline block is commented out — survives and returns the corrupt table.** Measured: `intervalSigmoid(4,:) == [9930, 1]`. `fixed` writes the true length. | **fixed** |
| **B39** | `Remove_QRST.m:70,80,86` | **NEW (Stage 6).** `Preselected_Beats_Index` is assigned at `:70` and `:80` and **never read** — except through `length(...)` in the `:74` test. The comments at `:47-55` describe selecting beats "to create a template"; `TemplateLength = L` and **no template is ever built**. Consequence, measured: on **549 of the 1849** corpus leads the fallback at `:74` does not fire, and the entire Poincaré block `:56-84` therefore has **no effect whatsoever** — `L1`/`L2` keep the values `:49-50` gave them. Its only channel to the output is `L2`, and only from inside the fallback. Transliterated; nothing to fix (it is vestigial, not wrong). | replicated |
| **B40** | `Remove_QRST.m:43` | **NEW (Stage 6).** No `isa(signal,'double')` cast and no `isvector` check — **both siblings have both**. `P_Detection.m:93-95` can hand it a **`single`** signal (it does so whenever the caller's signal was single), and the whole blanking then runs in single precision while `perc` stays double. Replicated — but **not bit-exactly**: MATLAB's mixed-precision rule (`single op double` → **single**, the double operand demoted) is the *opposite* of NumPy's (`float32 op float64` → `float64`), and demoting the ramp up front, which is MATLAB's documented behaviour, still leaves ~8% of the blanked samples one float32 ULP out. See the deviation table. | replicated |
| **B41** | `Remove_QRST.m:60` | **NEW (Stage 6).** **A live crash path.** With fewer than **3** beats there are fewer than 2 RR intervals, so `:57`'s `X=[RR(1:end-1),RR(2:end)]` has **no second column**, and `:60`'s `mean(X(index,2))` throws `MATLAB:badsubscript` — *"Index in position 2 exceeds array bounds"*. Measured on both a 1-beat and a 2-beat FPT (`stage6/synth__qrst__one_beat`, `__two_beat`); 3 beats is the minimum that survives. This is not academic: **`P_Detection.m:98` calls `Remove_QRST` unguarded**, so any lead where `QRS_Detection` finds two beats or fewer takes P detection down with it — and short or noisy leads do exactly that. Replicated; no fix, because what `perc` *should* be for a rhythm with no rhythm is not something the source ever says. | replicated |
| **B42** | `T_Detection.m:150-155` | **NEW (Stage 7). A live crash path.** The guard asks *"is there a full **second** before this beat?"* (`:150`) and its fallback then takes **half** a second (`:151`) **without re-asking**. So any beat reached through the post-pause branch whose **QRS onset** is `<= round(0.5·fs)` indexes `Dx` from a non-positive row and throws `MATLAB:badsubscript` at `:151`. The branch itself is live on real data — **5 of 1849** corpus leads take the half-second window — but none of them underflows; the crash needs a caller-supplied FPT, which `Annotate_ECG_Multi(…,'T')` accepts. Banked: `stage7/crash__half_second_window`. Replicated; no fix (the author's *intent* — a 1 s window or a 0.5 s one — is not recoverable from the source). | replicated |
| **B43** | `T_Detection.m:210-212` | **NEW (Stage 7). A live crash path, and a shape rule rather than an empty-vector rule.** With fewer than **3** beats, `T_Detection` throws `MATLAB:badsubscript` at `:212`. `RR` is a *vector*, so an empty index keeps the **index's** orientation: with one RR interval, `RR(1:end-1)` is `RR(1:0)` → a `1×0` **row**, and `X = [RR(1:end-1), RR(2:end)]` is therefore `1×0` — **one row, zero columns**. `:211` sets `index = 1:size(X,1) = 1`, and `:212`'s `X(index,1)` asks for a column that does not exist. Two RR intervals give a genuine `1×1` column and `X` is `1×2`, which survives — **so the boundary is exactly three beats**, and all three cases are banked (`stage7/crash__one_beat`, `synth__nbeats2`, `synth__nbeats3`). Same *class* as B41, a different *mechanism*. Replicated; no fix. | replicated |
| **B44** | `T_Detection.m:171,178` | **NEW (Stage 7).** B13's second face. When two consecutive **QRS onsets are equal**, the `k`-loop at `:171` is `1:0` and never runs — so on the **first** isoline iteration `zerocrossings` has never been assigned at all, and `:178`'s `find(zerocrossings)` throws **`MATLAB:UndefinedFunction`**. Same defect as the stale tail (the variable is loop-carried and never cleared); the difference is that at `i == 2` there is no stale value to inherit, so instead of *corrupting* the answer it *throws*. Banked: `stage7/crash__equal_onsets`. Fixed by B13's `fixed` arm, which preallocates per beat. | replicated + `fixed` |
| **B45** | `P_Detection.m:351,353,356,368,370,373` | **NEW (Stage 8).** The delineation conflates **two index spaces**. `segments_pos(i,:)` column `j` is absolute sample `p_pos - segmint + j - 1`. But `area_*` is a `cumsum` index (a **column** index: `m` → `base + m - 1`) while `inflpoint_*` is a `find` over a `diff` (index `k` means the peak is at column `k+1`: `k` → `base + k`). One formula is applied to both, so they land **diagonally**: `:353` correct, `:356` one **late**, `:370` one **early**, `:373` correct — plus `:351`/`:368`, where `dsearchn` compares a diff-space index directly against a column-space one. Measured on 708 banked beats: the dominant defect is **Poff one sample EARLY on 696/708**; late-Pon fires on **1**. *The obvious repair — "add the missing `-1` to Pon", which is B11's shape — would have made the dominant site worse and left the real one untouched.* One defect, six sites, **one atomic toggle**. `fixed` moves **120 of 120** sampled leads. | **replicated + `fixed`** |
| **B46** | `P_Detection.m:443-445, 459-461` | **NEW (Stage 8). A live crash path, and it is a *documented public option*.** `search_p`'s left clip reconstructs `p(1,1) = 2*wt_max - p_width + idx - 1` for a window that **starts at sample 1**, so the correct answer is simply `idx`. The other two branches get this right (`window_start + idx - 1`); only the clipped one invents an offset. Two faces: a **wrong position** (`clip__left_max`: `wt_max=17` → reports 9, not 1) and, for a small enough `wt_max`, a **non-positive** index that `:454` then reads → `MATLAB:badsubscript` (`clip__left_crash_max`, fs=500, `wt_max=4` → `p(1,1) = -5`). Reachable **only** with `take_wt_max = 0` — the half of `search_p` that had **zero ground truth** before this stage. `fixed` returns `idx`, removing both faces at once. | **replicated + `fixed`** |
| **B47** | `P_Detection.m:443, 459, 316, 319` | **NEW (Stage 8).** Two faces of one habit — a guard written for a 0-based world in a 1-based language. **(a)** `wt_max - p_width == 0` makes `:443`'s strict `< 0` **false**, so control falls to `:449`'s `else`, which slices `filteredsignal(0 : 2*p_width)` — **index zero**, `MATLAB:badsubscript` at `:450`. A one-sample boundary between B46's wrong answer and a crash (`clip__boundary`). **(b)** When the template is degenerate, `:311`/`:312`'s `find(...,1,'first')` returns **empty**, and `if [] >= segmint-1` is `if []`, which MATLAB evaluates as **false** — so the two guards written to catch a degenerate template **cannot fire on a degenerate template**, and the 50 ms fallbacks below them are dead. `:327` then builds an empty `cumsum` and `:329`'s `(end)` throws. **That is what actually kills a dead lead — NOT `mahal`, which returns all-NaN without complaint** (measured; the plan expected a crash there and there is none). Banked: `synth__flat_lead` (throws at `:329`). | **replicated + `fixed`** |
| **B48** | `P_Detection.m:190-192` | **NEW (Stage 8). A shape rule, not an empty-vector rule** — same species as B43, one function over. `:190` concatenates two **empty** `find` results and `:192` then assigns `all_wt_max(:,3) = -1`. **Assigning a column to an `N×0` matrix GROWS it to `N×3`**, so an empty search does **not** stay empty and `:196`'s `~isempty` is *true*. How many rows it grows to depends on the **orientation** of the empties, which depends on `numel(d_sum_sig_i)`: **1** (equal consecutive R peaks) → finds are `1×0` → concat `2×0` → **`2×3`, two phantom rows**; **2** (adjacent R peaks) → finds are `0×0` → concat `0×0` → **`1×3`, one phantom row**; **≥3** (normal) → finds are `0×1` → concat `0×1` → `0×3`, still empty → the `:205` fallback survives. The phantom rows carry position `0`, so `:197`'s `+ rpeak(i)` puts them **exactly on the R peak**. **Result: on a degenerate RR interval ECGdeli does not report "no P wave" — it reports a P wave on top of the QRS complex**, and the `:205`/`:247` fallback the author wrote for exactly this case is unreachable. Reachable from the public API (`Annotate_ECG_Multi(…,'P',FPT)`; nothing polices column 6). 0 of 1849 corpus leads; banked `synth__equal_rpeaks`. **No `fixed` arm** — the honest repair is the author's own fallback, but that is a guess about intent, and a midpoint of a 10-sample window is no more meaningful than a P wave on the R peak. Replicate, document, do not guess. | **replicated** |

---

## Stage 12 findings

The public 0-based facade (`api.py`, `fpt.py`, the flat `__init__.py`) shipped in Stage 12
part 1 (`cfe5972`) and was verified **bit-identical to the raw `_matlab` call sequence** on both
`decimate` paths (LUDB 500 Hz `r=1`, bundled PTB 1000 Hz `r=2`): filtered signal, consensus FPT
+ all 12 per-lead `FPT_Cell`, and P-morphology labels all match, `max|Δ| = 0`. Part 2 (this
close) added the release scaffolding only — **no new numerical surface, and therefore no new
MATLAB golden was needed** (nothing was bought against the 2026-08-03 trial deadline; there was
nothing to buy). The facade is a coordinate adapter over already-validated cores, so its one
load-bearing risk is a stray `±1`, and that is guarded in-tree, not by a golden:
`tests/test_api.py::test_annotate_introduces_no_shift` asserts the facade FPTs equal
`FPT.from_matlab(raw_core_output)` cell-for-cell — the D4 tripwire (E14: a round-trip cannot
prove the shift; a negative control can).

- **Gate — all green.** `ruff` + `ruff format --check` clean; `mypy --strict` clean (37 files);
  `pytest -m "not slow"` 682 passed / 1 xfailed; coverage **94%**, now machine-enforced at
  `fail_under = 90` (`[tool.coverage.report]`) so a regression reddens CI instead of drifting;
  `make check-size` 13.2/16 MiB.
- **Example reproduces the figures.** `examples/annotate_example_ecg.py` runs from the installed
  package (needs the `examples` extra for matplotlib), annotates the bundled record (197 beats),
  writes the three figures, and prints per-lead P morphology — **indexing the signal directly
  with 0-based facade positions, no `±1` anywhere**. `--lead 2` reproduces **B28** (the
  `FPT_LeadI`-named lead-III plot) exactly.
- **Release metadata:** version `0.9.0`, Development Status Beta. PyPI publish and a
  port-specific repository URL were deliberately deferred (no public repo yet; `Homepage` stays
  on upstream KIT-IBT). See the deviation table (`D-fpt-*`) for where the facade departs from
  MATLAB on purpose.

## Verified against MATLAB during Stage 10

The two feature functions are **off the hot path** — only `Annotate_ExampleECG.m` calls them, at
the very end. So (like Stage 9) their goldens bank the FULL inputs and outputs, generated by
driving the exact example pipeline (`ECG_High_Low_Filter(1,40)` → `Notch_Filter(50,1)` →
`Isoline_Correction` → `Annotate_ECG_Multi('all')`) across the corpus and running both feature
functions on the result. 222 fixtures: 4 Tier-1 committed + 218 Tier-2.

| Probe | MATLAB behaviour (measured) |
|---|---|
| `ExtractAmplitudeFeaturesFromFPT(FPT_Cell, signal)` on 222 fixtures | `amp` (L×N×5) **exact on 222/222** |
| `ExtractIntervalFeaturesFromFPT(FPT_Cell, FPT_MultiChannel)` on 222 | `intv_lw` (L×N×7) + `intv_sync` (N×8) **exact on 222/222** |
| full pipeline (from raw) + both features on `example10s` | `FPT_MultiChannel`, all 12 `FPT_Cell`, the filtered signal, and all three feature arrays **exact** |
| full pipeline on 218 corpus records (from banked filtered signal) | **exact on 202**; the **16 near-tie records are pinned/xfailed** (E37/E38), not tolerated |
| 15-lead PTB record | `amp`/`intv_lw` **grow to 15 rows** — MATLAB's `zeros(12,...)` auto-grows when the write loop reaches `size(signal,2)=15`; the true row count is `max(12, n_leads)` |
| `2.*(off-on)` when `off<on` (a missed T-off, etc.) | a **negative** double duration — 15 corpus records carry one, and `save` stores them signed, so MATLAB is **not** doing saturating `uint16` arithmetic |
| `save -v7` of an integer-valued FPT/duration | stored as **lossless `uint16`**; signed/fractional arrays stay signed — a storage detail `loadmat` inverts, not a value change (same for every prior stage's FPT golden) |

## Stage 11 findings

`Get_P_Morphology` — the last MATLAB function — ported and validated **exact against MATLAB
R2026a on all 749 beat-leads of a curated 9-record set** (`tools/matlab/gen_stage11_goldens.m`):
one record per database, native rates **250 / 257 / 360 / 500 / 1000 Hz**, `PMorph`
integer-exact and `Peaks` ≤ 1e-9. Between them the records reach the **full label set
`{-3,-2,-1,0,1,2,3}`** (incartdb alone hits all seven). The Tier-1 golden (the bundled example)
is committed; the eight corpus records are Tier-2 (`@slow`, gitignored). No end-to-end golden
existed before — the function is a leaf and was deferred — so it was banked before the trial
licence expired.

**`compat.mfindpeaks_opts` retired the project's other top-severity risk.** The four-output
`findpeaks(x, loc, 'MinPeakProminence', …, ['MinPeakDistance', …,] ['SortStr', …])` form is
implemented against `tests/goldens/compat/mfindpeaks_prom.npz`. The feared MATLAB/scipy
divergence in prominence and half-prominence width **did not materialise — measured relative
error is 0.0** on the golden; `scipy.signal.peak_prominences` and `peak_widths(rel_height=0.5)`
reproduce MATLAB's conventions exactly. The real fidelity work was the **pipeline ordering**
(prominence cut *before* `MinPeakDistance`, unlike scipy's combined `find_peaks`) and the
**X-location mapping** (`locs` come back in `loc` coordinates, not as 0-based offsets) — the
latter guarded by a shifted-`loc` tripwire, since the golden's `loc = 1:200` makes a naive
`peak_index + 1` accidentally correct.

**B27 — replicated, with a `fixed` arm.** Both `designfilt` low-pass filters hardcode
`'SampleRate', 1000`, so the taps are record-independent: two vectors (order 469 @15 Hz, 454
@45 Hz), banked in Stage 0 and now shipped bit-exact in `_matlab/processing/_fir_taps.py`.
`matlab` mode loads them regardless of `fs`; `fixed` mode re-designs the equiripple low-pass at
the true rate (`design_lowpass_fir`, `scipy.signal.remez` + a Kaiser order estimate). The
`fixed` arm has **no golden** (there is no ground truth for the behaviour B27 should have had),
so it is validated two ways: the designer reproduces the pinned filter's *magnitude response*
at fs = 1000, and `test_b27_matlab_arm_ignores_samplerate_fixed_arm_does_not` is the negative
control — on the 500 Hz `ptbxl__00001_hr` it proves `matlab` mode reproduces the golden while
`fixed` mode's re-designed filter changes the signal well above the parity tolerance.

**`mfiltfilt` on an FIR filter (`a = [1]`, ~470 taps) is now golden-pinned** via the two
filtered checkpoints (`signalLP` @15 Hz, `MsignalLP` @45 Hz), matching MATLAB to ~1e-15.

### The `:173` crash is unreachable, because `|` short-circuits inside an `if`

Line 173's polarity test is `(isnan(pks) && ~isempty(negmonopks)) | (~isempty(negmonoprom) &&
negmonoprom/prom > 1)`. When the positive `findpeaks` finds nothing, `prom` is empty and
`negmonoprom/prom` would be `1x0`, and `true && (1x0 logical)` throws
**`MATLAB:nonLogicalConditional`** (measured — *not* `MATLAB:dimagree`, which is what a `0x0`
empty gives; `findpeaks` returns a `0x1` column). But it never fires: **inside an `if`/`while`
condition MATLAB short-circuits `|` and `&` on scalar operands** (measured), and empty `prom`
implies `pks` is NaN, which makes the left clause true, so the right clause is never evaluated.
The port reproduces the short-circuit and raises the same identifier on the dead path — like
B14, modelled but unreachable. This was the bug that made the first draft raise where MATLAB
completed; the filtered signal matched to 1.5e-15, so the divergence was purely this control
flow.

### Coverage note — the padded first-beat branch's column asymmetry is inert

`:85-86` fills the pad to column 4 (QRS-onset) while the window runs to column 3 (P-offset); the
M-shape pass (`:243-244`) uses column 4 for both. 28 of 749 beat-leads reach the padded branch
(onset ≤ 25) and all match MATLAB. But sabotaging the biphasic pad from column 4 to column 3
changes **nothing**: `findpeaks` reads only `[0 : off3+25]`, and both `m = col3` and `m = col4 ≥
off3` fill that window identically, so the source's column asymmetry has **no numerical
consequence** on this path. The M-shape padded sub-branch's column choice is likewise not
outcome-sensitive on the corpus (reclassification to ±3 requires two balanced peaks 15-45
samples apart, which no padded beat here produces). Documented rather than chased with a
synthetic fixture, since the observable behaviour is provably unchanged.

## Stage 10 findings

Both feature functions ported and validated to **bit-exactness on all 222 fixtures** for the
isolated gate, and the full example pipeline reproduces MATLAB end to end **from the raw signal**
(the "exact `Annotate_ExampleECG.m` pipeline" of the plan's gate part 1). The isolated feature
gate never runs a detector, so it is exact on every record including the near-tie set; only the
Python **full-pipeline** gate inherits E37/E38, where 16 records are pinned and xfailed exactly
(derived from Stage 8's per-lead `KNOWN_TIE_LEADS`, so the two cannot drift). Feature tolerance is
the project default (`assert_close`, 1e-9/1e-12); every FPT column is exact.

**Coverage.** Branch coverage on `src/ecgdeli/_matlab/processing/` is **93%** (statement 94%),
above the 90% gate; both new files are at **100%**. Uncovered branches are the same
already-documented dead/degenerate paths carried by prior stages (`create_template`, `check_t_wave`,
`p_detection`, `t_detection`) — none introduced by Stage 10.

**B25 gets the stage's one `fixed` arm** (`open → replicated + fixed`). The function's real defect
is that it has no rate argument; the port adds an optional `samplerate` and, under
`set_fidelity("fixed")`, uses `1000/fs`. Both arms are tested; the fix is pinned to the count of
finite non-zero intervals it moves (E34), and the corpus-level measurement is that it is
**invisible at 500 Hz** (104 of 222 fixtures) — the reason the bug was never caught upstream.

**B34/B35 go live and are left live.** Once T and P columns are populated, `Sync_Beats`' maskless
medians (B34) and its fabricated cross-channel median rows (B35) reach the per-lead feature arrays
as if they were measurements. The goldens carry MATLAB's own B34/B35-afflicted output, so
reproducing them **is** the parity claim. `test_b34_b35_artifacts_flow_into_features_unmasked` is
the negative control: a synthetic lead with a `0` P sentinel must read sample 1 (the `<=0→1`
clamp) and yield a `0` P-duration, proving the port does not silently "helpfully" drop them.

**B37 stays dead**; `test_column_13_is_always_zero` pins column 13 ≡ 0 across the goldens.

## Stage 10 clinical findings (gate part 3)

**Done 2026-07-15.** The full report is `porting/CLINICAL.md`, regenerated by
`make clinical` (`tools/clinical_validation.py`). It runs the exact `Annotate_ExampleECG.m`
pipeline on **all 305** QTDB (105) + LUDB (200) records that carry expert annotations —
**22 013 LUDB matched beats, 3 623 QTDB** — in both fidelity modes, and reports R-peak
Se/PPV plus per-fiducial boundary error against the cardiologist delineations. **No MATLAB,
no goldens**: the reference is PhysioNet's experts, both sides 0-based, no `±1` in the path
(D4). Annotations fetched + SHA-pinned by `tools/fetch_annotations.py` (`make annotations`)
into `tools/annotations.lock.toml`; `data/ann` is Tier-2 (gitignored). This is the first
thing to exercise the *whole* pipeline under `fixed` mode end-to-end.

**R-peak detection is essentially solved.** LUDB: Se **99.78%** (`matlab`) / **99.95%**
(`fixed`), PPV **99.98%**. QTDB Se **99.2%**; its PPV is **not reported** — `.q1c` delineates
a *subset* of beats (often two runs a minute apart), so a detected beat with no nearby
annotation is an unannotated true beat, not a false positive. Detection is scored only within
a span+radius of the annotated beats (`metrics.match_beats`); the edge-beat and interior-gap
artifacts this removes were real (FP fell 4629→4 on LUDB once edge beats were excluded).

**The `matlab`-vs-`fixed` verdict — nuanced, and exactly what §6.5 was for:**

| Fiducial (LUDB) | `matlab` | `fixed` | `fixed` verdict |
|---|---|---|---|
| QRS onset | −9.7 ± 15.2 | −3.7 ± 15.2 | **better** (mean halved) |
| QRS offset | +19.1 ± 21.6 | +13.1 ± 21.6 | **better** |
| T peak | +11.4 ± 44.3 | +4.7 ± 36.2 | **better** (mean and SD) |
| T offset | +17.5 ± 53.3 | +11.1 ± 45.5 | **better** (mean and SD) |
| P onset | −27.4 ± 38.4 | −28.1 ± 38.6 | **≈ `matlab`** (B17 fix retracted; was −79.9 ± 84.7) |
| P peak | +4.9 ± 29.7 | +4.9 ± 29.5 | **≈ `matlab`** (B17 fix retracted; was −44.9 ± 79.9) |

- **B9 / B11 are vindicated by the experts.** Correcting the discarded normal-beat selection
  (B9) and the systematic T off-by-one (B11) moves **every** QRS and T fiducial *toward* the
  cardiologist mark and tightens the T-offset SD by ~8 ms. The evidence the register wanted
  (`:1084`, `:1225`, `:1317`) now exists: these are genuine improvements, not merely different.
- **The P-wave repair was a net negative — localised to B17 and RETRACTED.** The first
  measurement (before the root-cause pass) showed `fixed` P-onset blowing out to −80 ± 85 ms
  and P-peak to −45 ± 80 ms on LUDB (same direction on QTDB) — the §6.5 "a fix makes the
  metrics *worse*" case. The follow-up localisation ran each P_Detection `fixed` arm in
  isolation against the LUDB experts (holding every other arm at `matlab`):

  | config | P-onset (ms) | P-peak (ms) |
  |---|---|---|
  | `matlab` baseline | −27.4 ± 38.4 | +4.9 ± 29.7 |
  | `matlab` + **B17** only | −78.7 ± 87.3 | −42.2 ± 80.4 |
  | `matlab` + B45 only | −22.9 ± 41.7 | +7.9 ± 35.8 |
  | `matlab` + B16 / B46 / B47 only | (each identical to baseline) | |
  | full `fixed` − B17 reverted | −22.9 ± 41.7 | +7.9 ± 35.8 |

  **B17 alone reproduces the entire degradation, and reverting B17 alone fully recovers it.**
  The prime suspect (B47-family) was **wrong**: B47's degenerate-template face never fires on
  real leads (`template_distribution` always reaches its 0.05/0.85 fractions), and B46/B16 are
  unreachable under `take_wt_max = 1`. Root cause: under the live default `take_wt_max = 1`,
  `search_p` returns the *wavelet* maximum verbatim and never refines it, so B17's resurrected
  retry loop (~103k iterations on LUDB) judges each candidate with an accept-test evaluated on
  the *filtered* signal — a **different signal** than the one it was ranked on — rejects the
  strongest P candidate on most beats, and walks the sorted list or collapses to the window
  midpoint; moving the peak drags P onset/offset with it (the template block centres on the
  peak). This is exactly the "unvalidatable fix" B17 was flagged as at Stage 8. It is now
  **replicated, documented, no `fixed` arm** (B48/B12/B32/B41 posture). `fixed` mode with the
  retraction recovers P to `matlab` levels *and keeps every QRS/T gain*, so it is now at least
  as good as `matlab` on every fiducial. Parity is untouched (`matlab` mode was already B17-off).
- **The T-onset mean drift is benign — investigated, no arm retracted.** `fixed` moves LUDB
  T-onset from −10.9 to −15.8 ms, the one fiducial where the *signed mean* looks worse. Per-arm
  localisation (each T arm forced fixed against the experts, holding the rest at `matlab`) shows
  **no single culprit**: it is the coupled side effect of **B9** (normal-beat selection), **B11**
  (the T off-by-one) and **B23** (the selection guard), the very fixes that pull T-peak (+11.4→+4.7)
  and T-offset (+17.5→+11.1) toward the experts — they shift *all* T fiducials earlier, and since
  T-onset already sits ~11 ms negative the same correction grows its mean magnitude while shrinking
  its scatter (SD 44.2→41.0). B15's fixed arm actually pulls T-onset back toward zero and is already
  engaged, so there is no unused lever. And by **RMS error** (`√(mean²+SD²)`, bias+scatter combined)
  `fixed` T-onset is in fact **better**: 43.9 vs 45.5 ms — the tighter scatter outweighs the larger
  bias, on a fiducial with no CSE limit. So `fixed` is same-or-better than `matlab` by RMS on every
  fiducial (better on 6, tie on P-onset). Retracting B9/B11/B23 for onset would forfeit the larger
  T-peak/T-offset gains to cosmetically shrink one mean; it is **replicate-and-keep**, not a defect.
- **Absolute errors exceed the CSE/IEC 2·SD limits for every fiducial** (all rows `OVER`). That
  is expected, not a regression: those limits were set on the single-lead CSE reference database
  and most published multi-lead delineators exceed them on LUDB/QTDB; the *means* sit in the
  right band (QRS ±10 ms, T-offset ~15 ms). QTDB errors are uniformly larger than LUDB's — 250 Hz,
  2-lead, the wavelet `x=3` branch — a database-difficulty effect, not a bug.

**External corroboration — the port reproduces the *published* ECGdeli.** Chuma et al.,
*Performance Assessment of ECG Delineators on Single-Lead Wearable Ambulatory Data* (KU Leuven,
EMBC 2026), Table II, benchmarks ECG-deli at a **150 ms tolerance (== our R-match window)** on
their RHDECG set. Their ECG-deli boundary **σ** (ms) vs ours (LUDB, `matlab`): P-on 37.3 vs
**38.4**, QRS-on 14.2 vs **15.2**, T-on 47.3 vs **44.2**, T-off 46.1 vs **53.3** — the scatter,
ECGdeli's precision fingerprint, matches within a few ms **on a different dataset**, which is
independent evidence the transliteration is faithful. Their **means** differ (often
mirror-flipped: P-on +24.9 vs our −27.4; QRS-off −25.6 vs +19.1) — the expected signature of a
reference-annotation-convention difference between RHDECG and LUDB (and a different rate/lead),
not an algorithm gap. Their ECG-deli also exceeds every CSE 2·σ limit (QRS-on 14.2 vs 6.5, …),
confirming the `OVER` rows are ECGdeli's nature, not our run. Detection tiers agree (~99% QRS).
Caveat for a strict read: our earlier informal comparison to the paper's *DNN* frontier
(Attention-1D-U-Net, σ ~14–19 ms) was apples-to-oranges — against ECG-deli's *own* row we match.

**Gate.** `tests/test_clinical_validation.py`: offline parser + metric unit tests and a **±1
negative control** (a one-sample shift must move the boundary error by exactly `1000/fs` ms —
the D4 tripwire) always run; three `@pytest.mark.slow` tests (skipped when `data/ann` is absent)
assert the LUDB detection floor, finite boundary stats, and — the sabotage guard — that `fixed`
**moves** the T-offset error, so B11's repair can never go silently inert.

### Gate C — sabotage matrix (`tools/matlab/sabotage_stage10.py`, 222 fixtures)

Observables are the three banked outputs. The unflagged reimplementation reproduces every golden
(baseline green), so each row flips exactly one thing away from a faithful baseline.

```
                                           amp     intv_lw   intv_sync
----------------------------------------------------------------------
B25 repaired (real 1000/fs factor)           .         118         118
amp: drop the <=0 -> 1 clamp                 .           .           .   <- BLIND
amp: drop the > N -> N clamp                 2           .           .
amp: read P from col 1 not col 2           222           .           .
interval: drop the < 5 -> NaN mask           .           .          81
interval: maxk/mink NaN-first                .           .          81
```

**The one blind row is explained and covered.** `amp: drop the <=0 -> 1 clamp` moves nothing on
the corpus because B35 hands every "missed" beat a positive fabricated median row, so no read
column (2/5/6/7/11) is ever `<= 0` on real data — if the port dropped that clamp, every Stage-10
corpus test would stay green. The covering fixture is
`test_b34_b35_artifacts_flow_into_features_unmasked`, which constructs the `0`-P lead the corpus
never produces. Every other row moves ≥1 fixture: the `>N` clamp is exercised by the 2 records
whose delineation runs past the signal end (D-fpt-1's INCART case — dropping it crashes on an
out-of-range read, counted as the divergence); the column mapping is load-bearing on all 222; and
both sync sabotages move 81 (records where a lead's `<5` cell or the NaN ordering changes the
2nd-extreme vote).

---

## Verified against MATLAB during Stage 9

Both functions are **off the hot path** — nothing in ECGdeli calls them — so their goldens are
generated by *driving* them: each corpus lead is filtered (`ECG_High_Low_Filter(1,40)` +
`Isoline_Correction`) and delineated (`QRS_Detection` → `T_Detection`), and the two functions
run on MATLAB's own filtered signal and FPT. Every fixture ships the exact `(signal, FPT)` it
was run on (E11), so the Python gate is isolated from any upstream filter/detector drift.

| Probe | MATLAB behaviour (measured) |
|---|---|
| `Check_T_Wave(sig, fs, FPT)` on 436 corpus lead-records | FPT columns 9–12 **exact on 436/436** (integer positions; sentinels structural) |
| `Create_Template(sig, fs, FPT, 'ECG'/'QRS'/[L1 L2])` on 436 leads | `Template`/`posRpeak`/`ampRpeak`/`Template_matrix` **exact on 436/436**, all three forms |
| `Create_Template(sig, fs, FPT)` — the documented default | throws `MATLAB:cellRefFromNonCell` at `:70` |
| `Create_Template` with a `<3`-beat FPT | throws `MATLAB:badsubscript` at `:102` (no size guard, unlike `Check_T_Wave`) |
| `Check_T_Wave` with a `<3`-beat FPT | warns and returns an **empty** FPT (`:60-64`) — a non-crash |
| `all([])`, `all([]<0)` | `1` — the rule B14/B21's deadness rests on |
| `quantile(v,0.15) <= max(v)` | `1` — so `any(T2>=Th)` at `:184` is always true, hence B21 dead |
| `[~,idx]=sort([.5 -.5 .5 -.2 .5])` | `idx = [2 4 1 3 5]` — stable, ascending, 1-based (`:167`) |

## Stage 9 findings

`Check_T_Wave` and `Create_Template` ported and validated to **bit-exactness on the whole
corpus** — 0 mismatches on 436 lead-records for either function, no near-tie set to pin. The
interesting content is not the parity (it is clean) but the **reachability** of the four
defects, which is where an off-the-hot-path function differs from a pipeline one.

### The corpus cannot see B20 — the synthetic fixture is not optional

`Check_T_Wave`'s L point (column 9) is placed by a three-way cascade on which fiducials are
present: QRS offset (`:263`, k=0.5), else S wave (`:266`, k=0.55), else R peak (`:269`, k=0.6).
**B20's misplaced parenthesis lives only in the middle arm**, and that arm is reached only when
column 8 (QRS offset) is *absent* while column 7 (S) is present. Every FPT the pipeline
produces has column 8 populated — `QRS_Detection` writes it — so **B20 is unreachable from any
real record**. Repairing it moves 0 corpus leads (Gate C row below is blank). It is caught only
by `stage9/b20__sw_lpoint_arm`, a fixture that zeroes column 8 (nothing polices it) and on which
the fix moves all 17 L points. This is the E24/E17 lesson again: "we have a golden for f" ≠ "our
golden reaches f's interesting branch."

### B21 and the `randn` path are both genuinely dead / untestable

`Create_Template.m:187` (B21) is the `else` of `if any(T2>=Th)` with `Th=quantile(T2,0.15)`;
since a Hazen quantile at 0.15 never exceeds the max, `any(T2>=Th)` is **always true** and `:187`
never runs. The `randn` template (`:136`) needs ≥3 beats *and* an empty pre-selection, which no
real record produces; and a `<3`-beat FPT throws at `:102` before it. Its values are random, so
even if reached it has no value golden — only `posRpeak`/`ampRpeak`/`length` are deterministic.
Both are transliterated and pinned by tripwires rather than value goldens.

### Gate C — the sabotage matrix

140 leads (the 8 committed + a spread of Tier-2). Each sabotage breaks one thing; the cell is
the number of leads whose banked observable moved away from MATLAB. `.` = **documented
blindness** (if the port had this bug, every Stage-9 test would stay green).

| sabotage | ctw_FPT | ct_ecg_T | ct_qrs_T | ct_qrs_M |
|---|---|---|---|---|
| B9 twin repaired (select) | 19 | . | . | . |
| **B20 repaired (fix paren)** | **.** | . | . | . |  ← blind on corpus; `b20__sw_lpoint_arm` catches it (17/17) |
| B22 repaired (de-mean matrix) | . | . | . | 139 |
| B21 "fixed" (avg all columns) | . | . | . | . |  ← dead code; nothing to move |
| mround → banker's | 133 | 9 | 1 | 2 |
| mquantile → linear | 16 | 42 | 42 | 42 |
| mstd → ddof=0 | 2 | 20 | 20 | 20 |
| msort → unstable | . | . | . | . |  ← `:167`'s tie order not load-bearing on the corpus |
| poincare → `*(1/sqrt2)` | . | 1 | 1 | 1 |  ← E27's 1-ULP effect, minority as expected |

**The generalisation:** an off-the-hot-path function's defects are disproportionately
*unreachable from real data* (B20, B21, the `randn` path — three of four here), because the
pipeline never exercises the degenerate inputs that open them. The corpus sweep proves
correctness where the function is used; the synthetic fixtures and tripwires are what keep the
*documented* defects documented. A parity gate alone would have reported three green blindnesses.

## Stage 8 findings

### ★★★ E37 — the P peak is **numerically undecidable**, and the plan's gate was unachievable

Every prior stage found its written gate *insufficient*. Stage 8 is the first to find its
written gate — *"P on/peak/off exactly match, all 12 leads, fs ∈ {250, 500, 1000}"* —
**impossible**.

`P_Detection.m:203` sorts an RR interval's wavelet extrema by `|amplitude|` descending
(`sortrows(all_wt_max, [-6 -1])`) and **the winner becomes the P peak**. A symmetric feature
has a symmetric wavelet response, so the top two candidates routinely agree to within a few
ULP — and then the winner is decided by floating-point noise. MATLAB's own two values on
`qtdb__sel104` lead 2 differ by **one ULP** (7e-18 on 0.024). Neither implementation is
"right"; the algorithm is chaotic at that point.

And it cannot be engineered away. The band-pass convolution alone is not bit-reproducible:
measured against the banked `conv` goldens, `np.convolve`, `scipy.signal.convolve(method=
'direct')`, `fftconvolve`, `oaconvolve` **and** an `lfilter` formulation (MATLAB's `conv.m` is
implemented via `filter`) all land 1e-16…1e-15 from MATLAB, **none of them closer**. A ULP
difference in `sum_sig` is inevitable, and `:203` amplifies it into a 30-sample jump.

**Measured over the full corpus** (`tools/matlab/tally_stage8.py`):

| | |
|---|---|
| beats where the top-2 `\|amp\|` agree to 1e-12 relative | **41 / 24,876** (0.165 %) |
| leads containing at least one such beat | **35 / 1849** (1.89 %) |
| leads where the port reproduces MATLAB's P columns **exactly** | **1828 / 1849** (98.86 %) |
| leads that differ | **21** (23 P peaks) — **every one a measured near-tie, zero unexplained** |

So the gate demands **exactness everywhere the answer is determined** and **pins the exact
21-lead set where it is not** (`KNOWN_TIE_LEADS`). It is deliberately *not* a loosened
tolerance: a tolerance would have swallowed **B48** — a real bug that moved a P peak by 30
samples — inside the same noise band. An exact pin fails loudly when anything moves.

### ★★ E38 — a 1-ULP tie can change the **number of beats**, and it woke a function that had been dead for eight stages

E37's teeth are much sharper than "a P peak moved". On `qtdb__sel104` (5 s, 2 leads, 250 Hz),
lead 1 beat 2 has two extrema (samples 58 and 90) whose `|amp|` is **bit-identical in the port**
and separated by ~1 ULP in MATLAB. Then:

1. `:203`'s tie-break (descending **position**) takes 90 for the port; MATLAB's 1-ULP edge takes 58.
2. `Sync_Beats.m:130` takes the **cross-channel median** of the P peak: MATLAB
   `round(median([58, 147])) = 103`; the port `round(median([90, 147])) = 119`.
3. `Check_Position_ECG_Waves.m:62` requires beat *i*'s last peak to precede beat *i+1*'s first.
   Beat 1's T peak is 114. `114 < 103` is **false** → MATLAB **deletes beat 1**. `114 < 119` is
   true → the port keeps it.
4. Final `FPT_MultiChannel`: **5 rows in MATLAB, 6 in the port.**

And note *what made this visible at all*. `Check_Position_ECG_Waves.m:51` guards on
`sum(FPT,1) > 0`, so on a QRS-only or QRS+T table the P column is all zero, fewer than two
waves are selected, and **the entire function is a no-op**. Stage 5 measured it as invisible to
all real data and could only test it synthetically (E24). **Stage 8 populates the P column, and
on its very first real record the function deletes a beat.** A function that had been dead for
eight stages is now load-bearing — which is exactly why the `'all'` end-to-end gate had to be
bought rather than inferred.

### ★★ E39 — `mahal` does **not** throw on a rank-0 score; the dead lead dies four lines later

The plan named this the stage's most irreplaceable probe: *"`compat.mpca_mahal` computes
`0/0` → a **silent NaN**. If MATLAB throws instead, the port has a hole it cannot see."*
**Measured: MATLAB's `mahal` returns all-NaN, without complaint.** The feared hole was not
there, and `mpca_mahal` was already correct. The "obvious crash" was a guess.

What actually kills a dead lead is an **empty-template cascade**, and it is unregistered until
now (B47b): `sum_sig ≡ 0` → `acc` all false → `meansegments_pos` all NaN →
`template_distribution` NaN → `:311`'s `find` returns **empty** → `:316`'s `if [] >= segmint-1`
is **false**, so the guard written for exactly this case cannot fire → `:327` builds a `1×0`
`cumsum` → **`:329`'s `(end)` throws**. Four guards in a row that cannot fire, because `if []`
is false in MATLAB.

*The lesson: the plan's "most irreplaceable probe" measured the wrong thing, and the only
reason we know is that it was actually run.*

### ★ E40 — the line-number inverse was wrong, and Stage 7 shipped it

`gen_stage7_goldens.m`'s `to_pristine_line` computes `L - sum(sites < L)`, comparing a
**pristine** site number against an **instrumented** line number — two different coordinate
systems. It silently miscounts by one whenever the throw lands in the window just below a site.
None of Stage 7's four crash lines happened to fall in such a window, so it shipped correct
answers *for the wrong reason*. Stage 8's dead-lead crash does fall in one: the old formula
reported `:328` for a throw that is really at **`:329`** — a different line, with a different
meaning (`area_minus = cumsum(...)` vs `thresh_minus = area_pwavetemp_minus(end)/...`), and the
whole B47b mechanism above hangs on knowing which. Fixed in both generators by solving the
inverse properly.

### `:182` is **not** a defect — the `cell2mat` empty-drop reconciles it

`p = cell(length(off), 3)` allocates `N-1` rows; `:182` fills only `N-2`; `cell2mat` **silently
drops** the trailing `0×0`. So `p` has exactly `N-2` rows = `size(FPT(2:end-1,:), 1)`. Coherent.
But it is the most dangerous line in the file to transcribe: a `list.append` that adds a row for
the unsearched last interval shifts **every** downstream template-block index by one, and the
failure surfaces 200 lines away. Pinned by `matlab_semantics.npz::cell2mat_rows` and by a shape
assertion on all 1849 leads.

### A right clip **always** dies, and B16 can therefore never fire

`segmint = round(0.15·fs)` is **six times** `p_width = round(fs/40)` at every rate. So a P peak
within `p_width` of the end is necessarily within `segmint` of it, which necessarily takes
`:294`, which **always throws**. `search_p`'s right-clip arm is reachable; a record that reaches
it can never produce a finished FPT. The same arithmetic kills B16 (see the register): `Poff ≤
p_pos + segmint − 1`, so `Poff > length(signal)` implies `p_pos + segmint > length(sum_sig)` —
`:294` again. Two registered/candidate defects, one structural reason, and neither is reachable.

### Tolerance deviation — `sum_sig` and the composed band-pass

| Path | Tolerance | Why |
|---|---|---|
| `filteredsignal`, `replaced_signal`, `sum_sig`, `Dx`/`Dx2` | `atol = 1e-10` | Two Gaussian convolutions (`fspecial` + `conv`, up to 1275 taps), the sigmoid blanking, and a bidirectional SWT. MATLAB's `conv` is not bit-reproducible by **any** NumPy/SciPy method (measured, see E37). |
| Every integer FPT column | **exact**, except the 21 pinned near-tie leads (E37) | The integers are what bite; a loose tolerance here would have hidden B48. |

### DEVIATION — the `:173` non-terminating loop

`round(10e-3 · fs)` is **0 for fs < 50** (measured: `round(0.2) = 0` at fs=20, `round(0.4) = 0`
at fs=40, `= 1` at fs=50). So `while on(x(i)) >= off(x(i)); off(x(i)) = off(x(i)) + 0; end`
**never terminates**: MATLAB hangs. **The port raises `MatlabValueError` at the site instead.**
This is the project's only deliberate behavioural deviation, and it is forced: an unbounded loop
cannot be replicated in a test suite and **no golden can ever pin it**. The golden generator
itself refuses to build such a fixture (`assert_no_widening`) rather than hang at 3 a.m.

### ★ Gate C — the sabotage matrix

The port was exact on the first run for the **fifth stage running**. That proves the code is
right; it proves nothing about whether the gates would have caught it being wrong. 120 corpus
lead-records, near-tie leads excluded (or every row would inherit 21 free hits and the matrix
would lie):

```
                                       filtsig   replaced    sum_sig     on/off     wt_amp          p       FPTp   FPT[1:3]
---------------------------------------------------------------------------------------------------------------------------
B16 repaired (clamp col 7)                   .          .          .          .          .          .          .          . <- BLIND
B17 loop resurrected (sabotage-only)         .          .          .          .        115        115        115        115
B18 repaired (block-local p_pos)             .          .          .          .          .          .          .          . <- BLIND
B45 repaired (index spaces aligned)          .          .          .          .          .          .        120        120
B46 repaired (clip reconstruction)           .          .          .          .          .          .          .          . <- BLIND
B47 repaired (guards fire)                   .          .          .          .          .          .          .          . <- BLIND
B48 repaired (no phantom rows)               .          .          .          .          .          .          .          . <- BLIND
mround -> np.round (banker's)                .          .          .          3          .          3          .         51
mconv_same -> np.convolve                   95         95         95          .         48         95         95         95
mmean_rows -> axis=0                         .          .          .          .          .          .          .          . <- BLIND
msortrows -> unstable, no tie-break          .          .          .          .          .          .          .          . <- BLIND
dsearchn -> upper tie                        .          .          .          .          .          .          8          8
mstd -> ddof=0                               .          .          .          .          .          .          .          . <- BLIND
mmedian -> np.median                         .          .          .          .          .          .          .          . <- BLIND
search_p gets filteredsignal                 .          .          .          .         22         22          .          .
wavelet level x+1, not x                     .          .        120          .        120        120        120        120
spline bank normalized                       .          .        120          .          .          .          .          .
HP kernel: no identity spike               120        120        120          .        120        120        120        120
```

**Gate C caught Gate C.** The `search_p gets filteredsignal` row was blank on the first run —
because `sabotage_stage8.py`'s own `_stage_values` hardcoded `replaced` when computing the `p`
gate, so the gate could not see the sabotage *at all*. A gate that cannot fail, inside the
script whose entire job is to find gates that cannot fail. Fixed; the row now moves `p` on
**22/120** leads while `FPT[1:3]` stays blank — which **confirms** the claim it was written to
test: under `take_wt_max = 1` the amplitude `p(1,2)` is written and never read, so wiring up the
wrong signal is invisible in the output and visible **only** in `p` itself.

**The blind rows, each explained and each with the fixture that covers it:**

| Blind row | Why the corpus cannot see it | What covers it |
|---|---|---|
| **B16 repaired** | `:382` fires on **0 of 4815** corpus beats — and is **provably unreachable** (see the register). | Nothing, and nothing can. It is dead code; the proof is the coverage. |
| **B18 repaired** | Inert **by construction** — it changes the exception, never a number. | `seg__b18_numberit2` (badsubscript at `:299`) vs `seg__rightpad_block1` (subsassigndimmismatch at `:296`). |
| **B46 repaired** | The clip needs `wt_max` within `p_width` of an end. **0 of 3230** corpus beats, at any rate. | `clip__left_max`, `clip__left_min`, `clip__left_crash_max` — all synthetic, all searched not guessed. |
| **B47 repaired** | Same, plus a degenerate template that no real lead produces. | `clip__boundary` (throws at `:450`), `synth__flat_lead` (throws at `:329`). |
| **B48 repaired** | Needs equal or adjacent R peaks; `Check_Small_RR` keeps real ones apart. **0 of 1849**. | `synth__equal_rpeaks`, plus `semantics__empty_shapes` for all three shape regimes. |
| **`mmean_rows` → `axis=0`** | Needs the PCA/Mahalanobis mask to keep **exactly one** segment. Never happens on real data (a dead lead keeps *zero*). | `matlab_semantics::mean_row_size` only. **An honest gap: no behavioural fixture reaches it.** Stated rather than papered over. |
| **`msortrows` → unstable, no tie-break** | Measured: moves **0 of 120** clean leads **and 0 of the 21 near-tie leads** — on real data the amplitudes differ, however slightly, so the tie-break never arbitrates. | The `e2e__qtdb__sel104` fixture, where the port's two `\|amp\|` are **bit-identical** and the descending-position rule genuinely decides. E33's shape, one stage on: *a primitive can be essential to the project and invisible to the stage you are standing in.* |
| **`mstd` → ddof=0** | `:306`'s `acc = tsq <= mean + std` threshold is robust to the ddof change on every corpus lead. | Nothing behavioural. Golden-pinned in `test_compat.py`; recorded as invisible here. |
| **`mmedian` → `np.median`** | The two agree except on an **empty** selection, which needs a degenerate FPT. | `synth__nbeats3` (every template block skipped → the medians go NaN). |

---

## Verified against MATLAB during Stage 7

Executed on R2026a and committed under `tests/goldens/stage7/`. Every fixture below runs on the
**instrumented** tree, so it does not merely *claim* to reach its branch — it banks the
checkpoint that proves it. (`T_Detection` returns only `FPT`; from the outside there is no way
to see whether `isoPosition` ever went NaN. Stage 4's B33 is the cautionary tale: two fixtures
written to prove a crash path *did not reach it*.)

| Probe | MATLAB behaviour (measured) |
|---|---|
| `median(zeros(0,1))` | **`NaN`, silently.** NumPy returns NaN *and warns* — under `-W error` the port would raise where MATLAB shrugs. This is the whole of **B23**. Hence `compat.mmedian`. |
| `median(zeros(0,2))` | **`1×2` of NaN** — per column, not `1×0`. |
| `median([NaN 1 2])` | **`NaN`** — `median` **propagates** NaN, unlike `quantile`/`min`/`max`, which omit it. The asymmetry is why `median` needs its own primitive. |
| `quantile(zeros(0,1), 0.25)` | **`NaN`**, no warning. `Th11…ThS22` take this path on the same 178 leads. |
| `sign(NaN)` | **`NaN`** — which is what makes `T_type` NaN rather than an error. |
| `NaN > 0` | **`0`** — so `:310`'s `if T_type > 0` is **false**, and a NaN `T_type` silently takes the negative-T arm. |
| `NaN ~= 0`, `all([NaN 1] ~= 0)` | **`1`** — E16: a NaN T-onset passes `:524`'s L-point guard and `round(NaN)` propagates into column 9. |
| `nanmean([NaN NaN])` | **`NaN`**, with a warning. `:508` reads this on beat 1, where `TOFF_vector` is still all-NaN — so both `‖` clauses go false and the test collapses to its `&&` chain. |
| `length(zeros(3,7))` | **`7`** — `max(size)`, not `numel`. `:419`'s bound is on `Dx`, a matrix. |
| `nanmean([1 2 NaN NaN])` vs `mean([1 2 0 0])` | **`1.5`** vs **`0.75`** — the difference between a NaN-initialised `TOFF_vector` (a *prefix* mean) and a zero-initialised one (a mean over the whole array). Sabotaging this moves **1793 of 1849** leads. |
| `T_Detection` — 1-beat and 2-beat FPT | throws **`MATLAB:badsubscript` at `:212`** (B43). **3 beats does not throw** — the boundary is exact. |
| `T_Detection` — QRS onset `<= round(0.5·fs)` after a pause | throws **`MATLAB:badsubscript` at `:151`** (B42) |
| `T_Detection` — two equal consecutive QRS onsets | throws **`MATLAB:UndefinedFunction` at `:178`** (B44) |
| `T_Detection` — NaN at `isoPosition(1)` | `:199` **deletes** it: 4 entries in, **3 out**, then `MATLAB:badsubscript` at `:308` (B19) |
| `T_Detection` at fs = 200, **lead I** | throws **`MATLAB:badsubscript` at `:478`** (B15) — but only from 20 s of signal on |
| `T_Detection` at fs = 200, **aVL** | **does not throw.** The negative control. B15 is *not* an unconditional low-rate crash. |
| `Check_T_Wave.m:143`'s guard on an empty `MP` | `MP_plus` is empty ⇒ fallback `median(MP(:,1))` = **`NaN`** ⇒ `T_type` = **`NaN`**. **The guard rescues nothing.** |

---

## Stage 7 findings

### ★★ The obvious fix for B23 is a no-op, and only measuring it said so

The plan of record was: *B23's `fixed` arm borrows `Check_T_Wave.m:143`'s
`isempty(MP_plus) || isempty(MP_minus)` guard, which `T_Detection` conspicuously lacks. That is
a borrow, not an invention.* It reads well. It is wrong.

Measured on all 1849 banked leads:

| Fact | Count |
|---|---|
| `T_type` is `NaN` | **178** / 1849 |
| …of those, `Ind_QRS_normal` is empty and `MP` is `0×2` | **178 / 178** |
| leads with a non-empty `MP` whose IQR selection is empty | **0** / 1849 |

So `isempty(MP_plus) ‖ isempty(MP_minus)` ⟺ `isempty(MP)`, and the guard's own fallback —
`median(MP(:,1))` on a `0×1` — is **NaN again**. `Check_T_Wave`'s guard is a *fourth*
unreachable block, next to B14, B24 and B2. Borrowing it produces `T_type = NaN` on exactly
the 178 leads it is supposed to rescue: a fix that passes review and changes nothing.

**The real door is `:217`, in `T_Detection` itself.**

```matlab
:216  Ind_QRS_normal=find(index)+1;
:217  if length(Ind_QRS_normal)<2
:218      Ind_QRS_normal=2:1:size(X,1);        % the author's own fallback
:220      Ind_QRS_normal=Ind_QRS_normal(2:end-1);   % <-- length 2 => EMPTY
```

The guard tests the length **before the trim that empties it**. Resolved from the banked
`SCORE`/`Thl1`: **178/178** of the NaN leads arrive through the `(2:end-1)` trim, and **0/178**
through the guard. The guard is not dead — it fires on **39** other leads — it simply *cannot
reach a B23 lead*. Move the test after the trim and the author's already-written fallback fires
on precisely those 178. One token, an in-file borrow, and it moves exactly the right leads.

**Generalises:** *a guard that exists is not a guard that fires.* Before borrowing one, run it
against the state it is supposed to catch. Three lines of MATLAB (`stage7/semantics__b23_guard_is_a_noop`)
would have saved the design.

### ★★ Gate C — the sabotage matrix

Break one thing, re-run every gate, count the corpus lead-records that go red. Reproduced by
`tools/matlab/sabotage_stage7.py`. Baseline: all nine gates green on all 1849 leads.

| Sabotage | signal | Dx | TPOS_vector | isoPosition | T_type | TPEAK_vector | TON_vector | TOFF_vector | FPT[9:12] |
|---|---|---|---|---|---|---|---|---|---|
| `B9` — MP/SP by loop counter | . | . | . | . | 122 | 122 | 120 | 122 | 122 |
| `B11` — the missing `-1` (30 sites) | . | . | . | **1849** | . | **1849** | **1849** | **1849** | **1849** |
| `B12` — the dead search bound | . | . | 1342 | . | 3 | 536 | 113 | 531 | 536 |
| `B13` — stale `zerocrossings` | . | . | . | . | . | . | . | . | . |  ← **BLIND** |
| `B15` — hardcoded `Dx(…,5)` | . | . | . | . | . | . | 103 | . | 103 |
| `B19` — `isoPosition(1)=[]` | . | . | . | . | . | . | . | . | . |  ← **BLIND** |
| `B23` — pre-trim length test | . | . | . | . | **178** | 139 | 127 | 139 | 139 |
| `mround` → banker's | . | . | 9 | . | . | 17 | 17 | 38 | 1768 |
| `mstd` → `ddof=0` | . | . | . | . | 28 | 24 | 23 | 24 | 24 |
| `mquantile` → linear | . | . | . | . | 464 | 364 | 342 | 364 | 364 |
| `mmedian` → `np.median` | . | . | . | . | . | . | . | . | . |  ← **BLIND** |
| `mnanmean` → `np.mean` | . | . | . | . | . | . | . | 508 | 508 |
| `mfindpeaks` → SciPy midpoint | . | . | . | . | . | . | . | . | . |  ← **BLIND** |
| `argsort_stable` → unstable | . | . | . | . | . | . | . | . | . |  ← **BLIND** |
| `poincare_score` → `*(1/sqrt(2))` | . | . | . | . | . | . | . | . | . |  ← **BLIND** |
| `TOFF_vector` zero-init | . | . | . | . | . | . | . | 1793 | 1793 |
| `:71` baseline pass 2 from `signal` | 1848 | 1848 | 197 | 577 | 67 | 977 | 391 | 448 | 1121 |

`.` = the gate did not move on **any** of the 1849 lead-records.

**A row that is entirely `.` is a documented blindness, not a pass.** Five of them, and two are
new to this project:

* **B13 and B19 are blind by design** — neither executes on any corpus record. A port that
  simply cleared `zerocrossings` every beat and repaired `isoPosition` properly would pass the
  entire 1849-lead sweep. That is what Group C is for, and it is why every Stage-7 fixture runs
  on the *instrumented* tree and banks the checkpoint that proves it reached its branch.
* **`mmedian` is inert on value.** NumPy agrees with MATLAB on the *number* and disagrees on
  the *warning*. It is a warning-hygiene primitive, not a numerical one — the E30 pattern
  (`mmin2`) again: *a compat primitive added on a hypothesis the code then refutes is still
  worth banking; it is not worth believing in.* It is what keeps `-W error` runs honest, and
  `test_architecture.py` now bans bare `np.median` because of it.
* **★ `mfindpeaks`, `argsort_stable` and `poincare_score` are all invisible to this stage.**
  Stage 1 built all three for MATLAB fidelity. Sabotage any one and the 1849-lead gate does not
  move a single record — because `Dx` is a continuous float wavelet coefficient, so exact
  plateaus and exact sort ties simply never occur in real data, and `:215`'s inclusive `>=` never
  lands on the one ULP that separates `x/sqrt(2)` from `x*(1/sqrt(2))`.

  **They are not therefore optional.** `poincare_score`'s division is load-bearing in
  *`Remove_QRST`* (E27: 19 of 1849 records), and `mfindpeaks`' plateau rule is load-bearing for
  the **`:326`/`:365` deadness argument** below — a naive peak-finder that skips flat peaks can
  produce two maxima with no minimum between them, which turns dead code into a live
  `IndexError`. Three tripwire tests pin exactly that.

  **Generalises, and it is E21 with new names:** *a primitive can be simultaneously essential to
  the project and invisible to the stage you are standing in.* The stage's gate is the wrong
  instrument for deciding whether a primitive earns its keep.

### ★ Gate C caught a bug in the *fix*, which no `> 0` assertion would have

B23's `fixed` arm moved **180** leads against a measured NaN count of **178**. The two extra
were leads where the pre-trim selection had exactly *one* element: the first spelling of the fix
kept that one element alive, where MATLAB's `:217` guard would have replaced it with the
fallback. So the "fix" was also rewriting two leads **on which B23 never fires**.

A test asserting `moved > 0` — the obvious shape — passes happily. Only pinning the *exact*
count exposes it. `test_each_fixed_arm_moves_at_least_one_lead` now pins all five
(B23 → 178, B15 → 103, B11 → 1849, B9 → 122, B13 → 0).

*A fix that changes behaviour outside the bug it repairs is not a fix; it is a second bug
wearing the first one's name.*

### `:326`/`:365` dereference an empty vector — and are dead. Conditionally.

Both cascades reach for `pos_neg(end)` / `pos_pos(end)` with **no emptiness check**. Reaching
`:326` with `pos_neg` empty needs `length(pos_pos) >= 2` (`==1` is caught by `:312`, `==0` by
`:298`). It cannot happen:

> **Interleaving.** Between any two maxima `findpeaks` reports there is a reported minimum
> *strictly between them*. So `|I_ext_pos| >= 2` forces `|I_ext_neg| >= 1`. The prune at
> `:288-296` cannot break it, because it deletes from **both** lists with the **same bound**: if
> two maxima survive, so does the valley between them.

So it is dead code — joining B14, B24, B2 and `:187-189`. But it is dead **only** while three
things hold, and each is now a tripwire test, because breaking any one makes a real crash live:

1. **the two prunes share one bound** (`test_the_two_prunes_share_a_bound`);
2. **`Dx` is NaN-free** — `[0 1 0 NaN 0 1 0]` has two peaks and no valley (`_wavelet` asserts it);
3. **`mfindpeaks` keeps MATLAB's plateau rule** — `diff(sign(diff(x)))` reports a flat peak
   *zero* times, which on quantised data yields two maxima and no minimum
   (`test_mfindpeaks_keeps_matlabs_plateau_rule`).

### `:187-189` is dead, and that is what makes B19 hard to reach

`isnan(isoPosition(i-1)) || isempty(diffiso(k)) || isoPosition(i-1)==0` can never fire: the
argmin over a non-empty `diffiso` is always in `[1,n]`, and `diffiso(k)` is a scalar. So it
**never assigns NaN**. `isoPosition` is NaN only when `:180`'s `~isempty(zerocrossings)` is
skipped — i.e. only when the crossing list is **empty** — which is B19's *sole* door. And B13
**hides** it: a stale tail refills the vector and defeats the emptiness. The two bugs are
entangled, and the `stage7/synth__b19_interpolate` fixture had to be *searched for* rather than
guessed (three hand-picked windows all missed).

### The `:508` precedence monster, and the shape bug that silenced a quarter of it

`:508` parses as `(A && B && C && D) || E || F`. `A` and `B` are bounds guards for `D`'s
slicing — and they guard **only** the `&&` chain: the branch is still reachable through `E` or
`F` with no bounds check at all.

The port's first run got clause `D` **permanently false** — and not from a logic error. The
filters hand back an `(N, 1)` **column**, and NumPy's `diff` defaults to `axis=-1`, which on an
`(N,1)` array is the length-1 axis and returns an **empty** result. So
`abs(sum(diff(signal(a:a+w))))` was `0`, and `D` was `0 < 0` on every beat of every record. It
cost exactly **one beat in ten** on the first lead tried — which is precisely how a shape bug
hides: the clause is only load-bearing when it is the deciding one.

### The register was wrong about B11 and B15, in opposite directions

* **B11 is 30 wrong sites and exactly 2 right** — not "~25 and ~4". Three of the four the
  register counted as *correct* are not conversions at all.
* **B15 does not simply "crash below 224 Hz."** The column-5 read is short-circuited behind
  `signal(TPEAK) < iso`, so at fs = 200 it throws on **9 of 12 leads and not on aVL, V2, V3** —
  and not on a 12 s slice of lead I either. The negative control is now banked next to the
  crash, because a port that raises unconditionally below 224 Hz would pass a gate built only
  on the throw.

### Tolerance deviation — the composed pre-filter chain

`T_Detection`'s input is not a filtered signal, it is a **composition of five**: `Remove_PQRS` →
`ECG_High_Low_Filter(0.3, 20)` → two `ECG_Baseline_Removal` passes (median windows + a pchip
spline) → a subtraction. Each is exact in isolation (Stage 2: 7.0e-13; Stage 6's
`replaced_signal`: 2.2e-16) but the cascade accumulates, and the 0.3 Hz corner makes for a long
edge transient.

Measured across all 1849 corpus lead-records:

| | |
|---|---|
| worst \|Δ\| | **2.93e-11** (on a lead of RMS 0.125 → 2.3e-10 relative) |
| `atol` needed at `rtol=1e-9` | max **1.95e-11**, p99 6.0e-12, median 1.6e-13 |
| leads needing `atol > 1e-12` (the project default) | **195** / 1849 |
| leads needing `atol > 1e-10` | **0** / 1849 |

So `signal` and `Dx` are asserted at **`atol = 1e-10`** (`ATOL_T_CHAIN`), `rtol` unchanged. The
number that matters is the one absent from that table: **every integer the stage emits —
`TPOS_vector`, `isoPosition`, `T_type`, `TPEAK_vector`, `TON_vector`, `TOFF_vector` and FPT
columns 9–12 — is exact on 1849/1849.** The drift is four orders below anything that could flip
a comparison, and demonstrably never does.

### Branch reachability

Committed by `tools/matlab/tally_stage7.py`, over 1849 lead-records / 28,574 beats. The rows
that matter for Stage 10's coverage gate:

| Branch | leads | beats |
|---|---:|---:|
| `:120` — **B12's dead bound** | 1849 | 2370 |
| `:130` — the `length(signal)-3` clamp | 364 | 364 |
| `:220` — the `(2:end-1)` trim (**B23's door**) | 1810 | 1810 |
| `:218` — the author's `<2` fallback (fires, but never on a B23 lead) | 39 | 39 |
| `:253` — **B23**: `T_type` is NaN | 178 | 178 |
| `:151` — the half-second window, taken safely | 5 | 5 |
| `lvl == 5 / 6 / 7` | 346 / 1236 / 267 | — |
| **`:196`/`:199` — B19's repair loop** | **0** | 0 |
| **`:151` underflow — B42's crash door** | **0** | 0 |
| `:236` — a `continue` left a `[0,0]` row in `MP` | **0** | 0 |
| E16 — a NaN T-onset reaching column 9 | **0** | 0 |

The zeros are the point: four branches that **no corpus record reaches**, each with a MATLAB
fixture and a test asserting it took the branch it was written for.

---

## Verified against MATLAB during Stage 6

Executed on R2026a and committed under `tests/goldens/stage6/`. The scalar semantics are the
cheapest and most irreplaceable arrays in the stage: six numbers that decide every
degenerate-FPT branch, and after **2026-08-03** nobody can produce them.

| Probe | MATLAB behaviour (measured) |
|---|---|
| `min(NaN, 5)`, `min(5, NaN)` | **`5`** — MATLAB **omits** NaN. NumPy propagates it; Python's builtin `min` is *order-dependent* with NaN. Hence `compat.mmin2`. |
| `max(NaN, 5)`, `max(5, NaN)` | **`5`** — same rule. |
| `median([])`, `std([])` | **`NaN`** |
| `std(7)` — one element | **`0`** (NumPy's `ddof=1` gives NaN + a warning). Already handled by `compat.mvar`. |
| `linspace(-6, 6, -25)` | **`1x0` empty** — *not* an error. NumPy raises. Hence `compat.mlinspace`; reached whenever `Remove_QRST`'s `Remove_R = round(RRint(i)*perc)` goes negative on a backwards R column. |
| `Remove_QRST(sig, fs, FPT)` — 1- or 2-beat FPT | throws **`MATLAB:badsubscript` at `Remove_QRST:60`** (B41) |
| `Remove_QRST(sig, fs, FPT)` — 3-beat FPT | **does not throw** — three is the minimum |
| `Remove_QRS_single` — last row with `FPT(i,6) == 0` | throws **`MATLAB:badsubscript` at `:99`** (B7b, door 1 — E4's) |
| `Remove_QRS_single` — last row, `FPT(i-1,4) == 0` and R stepping backwards | throws **`MATLAB:badsubscript` at `:99`** (B7b, **door 2 — the one E4 missed**; no sentinel in column 6 anywhere) |
| `Remove_QRS_single` — a realistic single beat | **does not throw** (E4's negative control) |
| `Remove_PQRS` — **row**-vector signal | throws **`MATLAB:chckxy:NotEnoughPts`** from `ECG_Baseline_Removal.m:92` (B38) |
| `Remove_QRST` — **row**-vector signal | throws **`MATLAB:subsassigndimmismatch` at `:115`** (B38) |
| `Remove_QRS_single` — **row**-vector signal | **does not throw**; returns `intervalSigmoid(4,:) == [9930, 1]` (B38 — the only sibling that lives to show the bug) |

---

## Stage 6 findings

### ★★ E27 — `*1/sqrt(2)*` is a **division**, and the obvious spelling breaks 19 records

Six MATLAB files carry this line byte-for-byte (`QRS_Detection.m:306`,
`Check_R_Peaks_Multi.m:115`, `Remove_QRST.m:60`, `T_Detection.m:212`, `Check_T_Wave.m:124`,
`Create_Template.m:102`):

```matlab
SCORE=(X-[mean(X(index,1))*ones(...),mean(X(index,2))*ones(...)])*1/sqrt(2)*[1,-1;1,1];
```

`*` and `/` share precedence in MATLAB and associate **left to right**, so this is
`((X-MU) * 1) / sqrt(2) * M` — a **division** by `sqrt(2)`. Not a multiplication by the
reciprocal. The two are algebraically identical and differ by **one ULP**.

One ULP is decisive, because `Remove_QRST.m:78`'s fallback mask is an **inclusive**
comparison — `SCORE(:,1) >= min(SCORE(index,1)) & SCORE(:,2) <= max(SCORE(index,2))` — and
two different rows of `X` can be *mathematically identical* in `SCORE` (any two beats whose
`RR_k − RR_k+1` agree). Under the divide they compare equal and the row is kept; under the
multiply they differ in the last bit and the row is dropped. That changes
`median(X(index,2))` → `L2` → the template length → **`perc`**, which sets every blanking
window the function cuts.

**Measured against the banked `ant` on all 1849 corpus lead-records:**

| spelling | `perc` exact | worst error |
|---|---|---|
| `((X - mu) / sqrt(2)) @ M` | **1849 / 1849** | **0.0** |
| `((X - mu) * (1/sqrt(2))) @ M` | 1830 / 1849 | **2.674e-03** |

`_shared.py:130` already had the divide, by luck of transcription, with nothing recording
why — so a future "simplification" would have been free to land. The line now lives in
`_shared.poincare_score()`, with the measurement in its docstring, and
`test_the_poincare_rotation_divides_by_sqrt2_and_does_not_multiply` refuses the rewrite.
Stages 7 and 9 inherit the guarantee.

**The generalisation:** *an operand order that looks algebraically free is not free when a
downstream comparison is inclusive.* The `>=`/`<=` in the mask is what turns a 1-ULP
perturbation into a 2.7e-03 one.

### ★ E28 — the deep sweep gated one of these functions completely, one half-way, one not at all

`PORTING-PLAN.md:3` claimed the banked sweep meant "Stages 6–8 already have their ground
truth on disk". For Stage 6 that was two-thirds right, and the wrong third was recoverable:

- **`Remove_QRST` — complete, and free.** `P_Detection.m:98` is its caller, and nothing
  overwrites `replaced_signal` before `P_Detection@exit` fires. So its **input, both outputs
  and the FPT it ran on all sit in one banked workspace**, 1849 times, and E11 holds by
  construction. The Tier-2 gate for this function cost **zero MATLAB**.
- **`Remove_PQRS` — output 1 was clobbered.** `T_Detection.m:65` returns it into `signal`,
  and `:67`/`:72` overwrite it with the band-passed, baseline-subtracted version before any
  checkpoint. Only `intervalSigmoid` survived. **But the input survived too**, so a
  **composition gate** — push the port's `replaced_signal` through `ECG_High_Low_Filter` and
  the two `ECG_Baseline_Removal` passes, all proved exact in Stage 2, and land on the banked
  `signal` — gates output 1 indirectly on all 1849 leads, for free.
- **`Remove_QRS_single` — nothing at all.** No caller ⇒ no checkpoint ⇒ not one byte. Its
  third output, `intervalNotSigmoid`, had **never been observed by anything**. Bought from
  MATLAB in this stage; it could not have been bought after 2026-08-03.

**The generalisation:** *before declaring a stage ground-truth-less, ask what the banked
checkpoints let you **compose**.* A return value a caller overwrites may still be pinned
through a function you have already proved exact.

### ★ The `intervalSigmoid` blindness — why the composition gate is not redundant

`Remove_PQRS`'s output 2 was the **only** thing about it the 9.4 GB deep sweep ever banked.
It is blind to the two biggest things the function does:

| Sabotage of `Remove_PQRS` | composition gate | `intervalSigmoid` |
|---|---|---|
| sigmoid span `[-6,6]` → `[-7,7]` | **RED** | **0 leads — blind** |
| delete the baseline block entirely | **RED** | **0 leads — blind** |

A Stage-6 gate built on `intervalSigmoid` alone — which is what "the deep sweep already
covers it" would have meant — passes a port that gets **both** wrong.
`test_interval_sigmoid_cannot_see_the_sigmoid_or_the_baseline` asserts the blindness in both
directions, so nobody deletes the gate that does the work believing the cheap one covers it.

### Gate C — the sabotage matrix

Every defect sabotaged in-tree, every gate re-run, the counts committed. Reproduce with
`uv run python tools/matlab/sabotage_stage6.py`. Numbers are **lead-records that go red**.

| Sabotage | QRST `sig_killed` (1849) | QRST `perc` (1849) | PQRS `intervalSigmoid` (1849) | PQRS `replaced` (1837) | composition (60) | SINGLE `replaced` (1837) |
|---|---|---|---|---|---|---|
| *none* (the port as shipped) | 0 | 0 | 0 | 0 | 0 | 0 |
| **E27**: `/sqrt(2)` → `*(1/sqrt(2))` | **19** | **19** | 0 | 0 | 0 | 0 |
| `mround` → `np.round` | **179** | **57** | **106** | **108** | **37** | **226** |
| `mstd` → `ddof=0` | **137** | **137** | 0 | 0 | 0 | 0 |
| QRST right-clip reads `FPT(i,6)` not `(i+1,6)` | **803** | **0** | 0 | 0 | 0 | 0 |
| QRST left-clip `<= 1` → `< 1` | **4** | **0** | 0 | 0 | 0 | 0 |
| QRST loop `1:N-1` → `1:N` | **1848** | 4† | 0 | 0 | 0 | 0 |
| **PQRS sigmoid span `[-6,6]` → `[-7,7]`** | 0 | 0 | **0 — BLIND** | **1836** | **60** | 0 |
| **PQRS baseline block deleted** | 0 | 0 | **0 — BLIND** | **1836** | **60** | 0 |
| SINGLE sigmoid span `[-7,7]` → `[-6,6]` | 0 | 0 | 0 | 0 | 0 | **1836** |
| `mmin2` → `np.minimum` (NaN-propagating) | **0** | **0** | 0 | 0 | 0 | 0 |

† not a `perc` failure: four records *throw* under that sabotage and are counted red in both
columns. `perc` itself is computed before the loop and cannot move.

**Five things fall out of it, and three were not in the plan.**

1. **`intervalSigmoid` is blind to the sigmoid span and to the entire baseline block** —
   0 of 1849, both times. It was the *only* `Remove_PQRS` output the deep sweep banked. The
   composition gate is what covers them, and it goes red on 60/60.

2. **`perc` is blind to every window branch.** Break the right-clip test and 803 leads'
   signals go wrong while `perc` stays bit-identical. So
   `test_perc_is_bit_exact_on_every_corpus_lead`, strong as it is, constrains only the
   Poincaré block — E21's lesson, one stage later, in a different function.

3. **★ Stage 6 is the first gate in the project that can see `mstd`.** Stage 4 measured it as
   *structurally blind* (E21): `Dx` is normalised by `std(Dx)` and every threshold after it is
   a quantile **of `Dx`**, so the sweep is scale-invariant and `ddof` cannot reach the output.
   Here `Thl1 = 2.5*std(D1)` and `Thl2 = 0.7*std(D2)` are **absolute** thresholds on the
   Poincaré mask, so `ddof` changes which beats are selected → `L2` → `perc`. **137 of 1849
   leads.** The primitive that no gate could constrain for two stages is now pinned.

4. **★ `mmin2` is inert — 0 red, and it is *unreachable*, not merely unexercised.** The plan
   introduced it because `Remove_QRST.m:49,50,81,82` wrap `min(...)` around a `median(...)`
   that can be NaN. Both NaN sources turn out to be closed: `median(diff(FPT(:,6)))` is NaN
   only for a **1-beat** FPT, and **B41 throws** before the value can escape; and the
   fallback's `median(X(index,2))` is never empty, because both arms of `:75-79` produce a
   mask containing at least the rows that survived the loop. So on **every path that
   returns**, both arguments are finite. The primitive stays — it is correct, it is cheap,
   its MATLAB golden is banked and irreplaceable, and a user-supplied FPT is not the only
   possible future caller — but it is recorded here as **inert**, not as a gate. *A compat
   primitive added on a hypothesis the code then refutes is still worth banking; it is not
   worth believing in.*

5. **The corpus cannot see four branches at all** — `Remove_PQRS`'s left-clip and its 80 ms
   arm, `Remove_QRS_single`'s left-clip, and B7b's throw: **0 of 28,574** beat-iterations.
   The synthetic fixtures in `stage6/synth__*` are the only things in existence that reach
   them, and `test_the_synthetic_fixtures_are_the_only_thing_that_reaches_four_branches`
   asserts it.

### The other things the stage found

- **B41 is a live crash.** `Remove_QRST` throws on any FPT with fewer than 3 beats, and
  `P_Detection.m:98` calls it unguarded. Nothing had ever exercised it.
- **B7b has two doors, not one.** E4 corrected the register once and stopped one door short.
  The second needs no sentinel in column 6 at all.
- **B38 is the same defect wearing three faces** — a crash in `Remove_PQRS`, a *different*
  crash in `Remove_QRST`, and silent corruption in `Remove_QRS_single`. Only the sibling
  whose baseline block is commented out lives long enough to show it.
- **`Remove_QRST`'s Poincaré block is dead code on 549 of 1849 leads** (B39). The comments
  describe building a template. No template is ever built.
- **`intervalNotSigmoid`'s NaN arm fires 85 times** in the entire corpus — an arm of an
  output nothing consumes, on 0.3% of leads. Pinned by count so it cannot quietly reach zero.

---

## Verified against MATLAB during Stage 5

Each executed on R2026a and committed under `tests/goldens/stage5/`.

| Probe | MATLAB behaviour (measured) |
|---|---|
| `Sync_Channels({FPT}, fs)` — one channel | **does not throw**: returns `FPT_Cell{1}` verbatim (the `:51-56` exit) |
| `Sync_Channels` — 5 channels, nothing clears the vote | **does not throw**: returns `[]` (the `:161-165` exit; `:143` is never reached) |
| `Sync_Channels` — any input where a beat is accepted | throws `MATLAB:UndefinedFunction` **at `Sync_Channels:143`** (B1) |
| `Annotate_ECG_Multi(sig, fs, 'QRS', FPT, 'extra')` | throws, **empty identifier**, `'Number of optional must not be more than 2'` (`:86`) |
| `Annotate_ECG_Multi(sig, fs, 'QRSX')` | throws, **empty identifier**, `'ECG waves to detect not recognized'` (`:91`) |
| `Annotate_ECG_Multi(sig, fs, 'QRS', zeros(3,5))` | throws, **empty identifier**, `'FPT table does not have the correct size'` (`:81`) |
| `Annotate_ECG_Multi(sig, fs, 'QRS', zeros(0,3))` | throws **`MATLAB:badsubscript` at `:82`** — B36, direction 1 |
| `Annotate_ECG_Multi(sig, fs, 'QRS', zeros(0,13))` | **does not throw** — B36, direction 2: `all([])` is `true`, validation is vacuous |

All four hand-written `error('...')` calls produce an **empty `MException` identifier** (the
one-argument form of `error`), so the message text is the only thing that distinguishes
them. `MatlabValueError` carries `identifier == ""` and the tests assert the message.

---

## Stage 5 findings

### ★★ Gate C — which gate catches which defect, measured

Stage 4's lesson (E21) was that *"the gate is exact on the final output" does not imply "the
gate constrains the code that produced it."* So every defect `Sync_Beats` carries was
**sabotaged in-tree** and every gate re-run. The numbers are counts of *records or fixtures
that go red*, not estimates:

| Sabotage | deep MC (218) | Tier-1 MC (5) | Tier-1 Cell (5) | unit MC (14) | unit Cell (14) |
|---|---|---|---|---|---|
| `mround` → `np.round` | **202** | 5 | 1 | 6 | 2 |
| vote `>=` → `>` | **20** | 2 | 2 | 2 | 2 |
| `Check_Small_RR` → no-op | **7** | 2 | 2 | 1 | 1 |
| **E23**: `pos_mat` 0-based | **4** | 0 | 0 | 1 | 1 |
| `Time_Limit` `<=` → `<` | **1** | 0 | 0 | 1 | 1 |
| **B30** repaired (in isolation) | **1** | 0 | 0 | 1 | 1 |
| **B35**: no fabricated row | **0** | 2 | 3 | 0 | 4 |
| `Check_Position_ECG_Waves` → no-op | **0** | **0** | **0** | 1 | 1 |
| `unique()` dropped | **0** | 0 | 0 | 0 | 1 |
| `argsort_stable` → `np.argsort` | **0** | **0** | **0** | **0** | **0** |
| **B37**: permute all 13 columns | **0** | **0** | **0** | **0** | **0** |

Four things fall out of it, and three were not in the plan.

**1. The 218-record corpus net is blind to B35.** The fabricated row (`:147`) writes
`FPT_Cell_Synced` and *cannot* write `FPT_Synced`. Turn it off and `Sync_Beats`' first output
is bit-identical on **every corpus record**. PORTING-PLAN §7's gate — "`FPT_MultiChannel` and
every `FPT_Cell{i}` … on the 12-lead record" — named the right outputs but one record, and
**that record is the one where B35 never fires** (E24). A gate built on `FPT_MultiChannel`
alone would have passed a port that never implemented B35 at all. This is E21 one level up,
and it is the entire reason Stage 5 banks `Sync_Beats`' *second* output.

**2. `Check_Position_ECG_Waves` is a no-op on every QRS-only table**, so no real record —
Tier 1 or Tier 2 — can tell whether it runs. Only `sync_beats__check_position_{noop,removes}`
can. Exactly the E17 pattern: *"we have goldens for f" and "our goldens exercise f's
interesting branch" are different claims.*

**3. `argsort_stable` is not pinned by anything, and cannot be.** Both `:167`'s stable sort
and `:173`'s `unique` matter only when two accepted beats carry the **same consensus R** —
and **0 of 218 corpus records ever do**. `sync_beats__duplicate_consensus_r` reaches `unique`
(channel 2 carries a doubled beat whose second copy survives the deletion pass and re-votes
into an identical R). It does **not** separate `argsort_stable` from `np.argsort`: NumPy's
default sort is unstable *in general*, but `M`'s R column arrives **nearly sorted** (beats are
appended in time order) and NumPy's introsort coincides with a stable sort on nearly-sorted
input. No input this algorithm can produce separates them. `argsort_stable` stays because
MATLAB guarantees stability and it costs nothing — **not** because a test proves it necessary,
and `test_argsort_stable_and_unique_are_not_pinned_by_real_data` says so out loud.
(A first attempt used a 5-row fixture and proved nothing at all: NumPy's quicksort falls back
to *insertion sort* below 16 elements, and insertion sort is stable. A fixture that is
*almost* big enough is a fixture that lies.)

**4. B37 is unexercisable, not untested.** Column 13 is hard-coded to `0` at `:142`, so
permuting it is the identity. Pin the reason, not the bug.

### ★★ E23 — the Stage-3 port shipped a bug, and 743 tests could not see it

`Sync_R_Peaks.m:118` reads

```matlab
FPT_Cell{j}(pos_mat(pos_mat(:,j) > 0, j), :) = [];
```

`pos_mat` holds MATLAB's **1-based** row numbers, and `> 0` is therefore its *"was this beat
matched"* predicate — `0` is the no-match fill. **Stage 3 stored 0-based positions and kept
the `> 0` test**, so the beat that matched at **row 1** read as unmatched and was never
deleted. That is a *port* bug, not a MATLAB one — the first one this project has shipped.

**Nothing caught it.** On real data `unique` launders it: the undeleted beat is re-matched on
the next outer pass, emits a *duplicate* consensus row, and `unique` collapses it. Measured:
**0 of 1848 corpus lead-tables** diverge inside `QRS_Detection`, and Stage 4's entire
525-test suite — including the 218-record sweep — stayed green with the bug in place.

It is *not* laundered in `Sync_Beats`, where the leads genuinely disagree: **4 of 218 records**
diverge. And `sync_beats__posmat_first_row` defeats the laundering outright — channel 2's
*first* beat is a late one, so the re-matched leftover emits a median two samples off the
consensus and `unique` has nothing to collapse. **MATLAB: `R = [500 4998 5802 6602 7402]`. The
0-based port: `4996`.**

Fixed in `sync_r_peaks.py` and correct by construction in `sync_beats.py` and
`sync_channels.py`. Stage 4's full gate stays green after the fix, which is the proof that the
bug was masked rather than absent.

**The lesson, and it is a new one:** *a green gate over 218 records tells you the port and
MATLAB agree on those 218 records.* It says nothing about a code path whose error a later
stage of the same algorithm silently repairs. `unique` was that repair. Ask what in the
pipeline could be *absorbing* an error, and aim a fixture at it.

### B30's repair is almost invisible — and the fixture written for the bug cannot see it

`matched_but_rejected` shows the destruction plainly: five channels, a beat in two of them,
`V = 0.4`, and B30 deletes it from both. But `fixed` mode returns a **bit-identical table** on
that fixture. Not deleting the beat only means it survives to be *reconsidered* on the next
pass — where it is present in the same two channels of five, scores `V = 0.4` again, and is
rejected again. Repairing the deletion changes nothing that reaches an output.

Measured, in isolation: the repair changes **1 of 218** corpus records and **0 of 5** Tier-1
records. So until `sync_beats__b30_repair_visible` existed the `fixed` branch had **no gate at
all**.

What reaches it is a **chain**. The beat sits at 5000 / 5100 / 5190 in channels 1/2/3 — each
within 100 ms of its neighbour, but channels 1 and 3 are 190 ms apart and cannot see each
other. Reference channel 1 scores it `V = 0.4`, and B30 deletes it from channels 1 **and 2** —
destroying the middle lead's copy, which is the only one that can see both others. Had it
survived to be the reference it would have scored `V = 0.6` and been accepted. MATLAB: 4 beats.
Repaired: 5, the recovered beat landing at 5100.

**A measurement trap worth recording:** the first attempt measured B30's repair by flipping
`set_fidelity("fixed")` globally, which *also* flips **B6 inside `Check_Small_RR`**. That
showed 6 of 218 records changing, and every one of them was 2-lead — i.e. exactly E17's
`Check_Small_RR` records. The number was entirely B6's. Measuring one bug's repair through
another's is how a confounded figure gets into a register; the tests now patch
`strict_matlab` in `sync_beats`' own namespace so the two cannot mix.

### D7 — the two-channel vote is vacuous, on 83 of the 218 corpus records

`comp_mat(i,n)` is always 1 — a beat always matches itself — so with `N_Channels == 2` the
self-vote alone gives `V = 0.5`, and `:128`'s `>=` accepts it. **Every beat of every lead is
accepted, including one the other lead never saw.** The "synchronization" degenerates to a
union. Not a defect the source can be said to have *made* (the `>=` is deliberate), but it
means the vote does no work at all on MITDB, QTDB, EDB and NSTDB — **83 of 218 records** —
and any claim that ECGdeli "votes across channels" is false for half the corpus.
Pinned by `sync_beats__two_channel_vacuous_vote`.

### D10 — the single-channel return skips *every* check, not just the vote

`Sync_Beats.m:50-55` returns `FPT_Cell{1}` verbatim: no `Check_Small_RR`, no
`Check_Position_ECG_Waves`, no `< 3` guard. A one-lead signal is therefore systematically
*less* cleaned than a two-lead one. The fixture's input carries a 100 ms RR interval **and** a
beat whose T peak precedes its own R; both survive untouched. (Stage 3 recorded the same
asymmetry for `Sync_R_Peaks`; it is all three siblings.)

### D2 — `'QRS'` runs `Sync_Beats` twice, and that is the specification

`Annotate_ECG_Multi`'s per-lead loop (`:124-135`) calls neither detector for `'QRS'`, so
`:138` re-syncs tables `:117` already synced. It is tempting to call that redundant. It is not
*obviously* redundant — the fabricated rows (B35) feed the second pass's medians, so a second
pass **could** move the table. MATLAB banked both (`MC_single` = the `:117` pass alone, `MC` =
the real entry point) and the port asserts idempotence against ground truth rather than
assuming it. It holds on all five Tier-1 records. If a future record breaks it, that is a
finding — not a bug, and not a licence to skip the call.

---

## Verified against MATLAB during Stage 4

Not predictions. Each was executed on R2026a and is committed under
`tests/goldens/stage4/branches.npz`.

| Probe | MATLAB behaviour (measured) |
|---|---|
| `QRS_Detection(sig(1:3000), 1000)` — 3 s | throws `MATLAB:UndefinedFunction` **at `QRS_Detection:186`** (B7) |
| `QRS_Detection(linspace(-1,1,10000)', 1000)` — a ramp | throws `MATLAB:badsubscript` **at `Sync_R_Peaks:123`** — B3, reached *through* `QRS_Detection` |
| `QRS_Detection(sin(2π·0.5·t), 1000)` | **does not throw**: warns, returns `[]` — the `:284` "too few beats" exit |
| `QRS_Detection(zeros(5000,1), 1000)` | **does not throw**: warns, returns `[]` — the `:76` flat-lead exit |
| `Check_R_Peaks_Multi(sig(1:5000), 1000, FPT_of_10s)` | throws `MATLAB:badsubscript` at `:124` — *"Index exceeds the number of array elements. Index must not exceed 5000."* (B33) |
| `Check_R_Peaks_Multi(sig, 1000, FPT with beats at 1..20)` | throws `MATLAB:badsubscript` at `:124` — *"Array indices must be positive integers or logical values."* (B33, the other direction) |
| `Check_R_Peaks_Multi(sig, 1000, a 2-beat FPT)` | **does not throw**: the `:89` guard returns `[]` |

---

## Stage 4 findings

### The two fixtures that were *supposed* to reach B33 did not — and that is the finding

The first attempt moved **beat 2** to sample 5, and **beat *end−1*** to five samples from the
end, expecting the ±WB template window to run off the signal. MATLAB returned a clean 17×13
table both times.

The reason is structural, and it constrains the bug permanently. `Ind_QRS_normal` is
`find(index)+1` **trimmed by `(2:end-1)`**. The survivor list is sorted ascending, so beat 2 —
if it survives the Poincaré test at all — is always its **first** entry, and beat *nR−1* always
its **last**. The trim drops both, every time. The template can therefore only ever read beats
**3 … nR−2**, and the per-beat loop below it never indexes the signal at all: it only compares
`I_ext` against the region bounds.

B33 needs an *interior* beat within WB of an edge. Three fixtures reach it, and all three are
things a user can actually do:

* **reuse an FPT after cropping the signal** — the realistic one, and exactly what a
  re-filtering workflow does;
* an FPT whose beats are **packed into the first 20 samples** (a badly labelled table);
* the same, packed against the end.

The lesson generalises past this bug: *a hypothesised crash path is not a crash path until
MATLAB has been made to take it.* Two plausible fixtures, both wrong — and a green test suite
would have recorded B33 as "replicated" while never once executing the raise.

### B7 throws at `:186`, not `:156` — and the crash golden had said so since Stage 0

The register blamed `QRS_Detection.m:156` (the missing `rms_Dx_base` preallocation).
`tests/goldens/crash/B7_short_signal.npz` has carried `stack_line = 186` since **Stage 0**, and
Stage 4's own probe re-measured it: the throw is at `:186` —
`rms_Dx = threshold(H)*rms_Dx_base`, the **first use**, thirty lines below the missing
declaration and inside the `H` loop.

This is the *third* time a banked golden already contained the answer to a question the register
got wrong (cf. E13, where `B3_sync_r_peaks_empty.npz` had said `:123` all along). The port
raises at first use, so its stack corresponds to MATLAB's. Erratum **E19**.

### `rms_Dx_base` is stateful across repetitions, and no golden we had could see it

`:156` resets `NR_vec` on every repetition. `rms_Dx_base` and `Tl`, three lines away, are
**never** cleared. `Tl` is then reassigned *from the data* at `:230`, so `n1 = floor(fs·Tl)`
changes per repetition — and if `Tl` grows past the record length, `n2 = −1`, the block loop
`for i=1:n2+1` does not execute at all, and the **previous** repetition's `rms_Dx_base` is
silently reused. (`n2 < 0` on the *first* repetition is B7: a crash instead.)

The asymmetry between the reset `NR_vec` and the un-reset `rms_Dx_base` is the single most
fixable-looking thing in the file, and hoisting the repetition body into a helper — the obvious
refactor — repairs it invisibly.

**The one deep golden that existed before Stage 4 structurally could not see this.**
`example10s/lead01` has `Tl = [4, 2.328, 2.376]` and `n2 = [1, 3, 3]`: `Tl` *shrinks*, so
`rms_Dx_base` is rewritten in full every pass, and a port that cleared it would have passed.
`tools/matlab/tally_stage4.py` answers "does any corpus record actually reach it" from MATLAB's
own checkpoints, and commits the answer instead of assuming one.

### B32 gets no fix behind the flag, deliberately

The tempting repair is to fall back to *all* beats when none is rhythmically normal. That is an
**invention**: `:323` already has an `isempty(QRS_Matrix_selected)` guard and the author did not
extend it to an empty `QRS_Matrix`. Nothing in the source — no sibling, no comment, no adjacent
guard — says what the template should be when no beat qualifies, so a "fix" would put the port's
only unvalidatable branch on its hottest path. Same posture as B29.

It is not cosmetic, and the test proves it: guarding the NaN and assuming a positive `R_type`
**moves R peaks** on the 4-beat fixture. Stage 10's clinical metrics (§6.5) now answer whether
that movement is an improvement: **it is** — `fixed` mode's QRS/T fiducials move measurably
toward the LUDB/QTDB experts (see "Stage 10 clinical findings"; the one P arm that moved *away*,
B17, was localised and retracted). This stage's job was to record that the behaviour is
load-bearing, not to guess.

### B33 gets no fix in `Check_R_Peaks_Multi`, for the same reason

`fixed` mode's **B5** repair retires `QRS_Detection`'s instance for free — the tail beats whose
window overruns are exactly the ones B5's clamp was meant to trim. The `Check_R_Peaks_Multi`
instance stays: clamping there would mean inventing a policy for a beat that has no window, and
because the FPT is caller-supplied that is a real decision rather than an obvious one.

### ★ The FPT gate is BLIND to two of the primitives the stage depends on

The negative controls were pointed at all six compat primitives `QRS_Detection` uses.
**Two of them cannot be caught by the FPT on any record in the corpus.** Measured, across all
five Tier-1 records (250 / 257 / 360 / 500 / 1000 Hz):

| Sabotage | FPT goes red? | Caught by |
|---|---|---|
| `mdecimate` → naive `y[::r]` | **never** | `@dx_ready` checkpoint only |
| `mstd` → `ddof=0` | **never** | `@dx_ready` checkpoint only |
| `mround` → `np.round` | at 250 and 500 Hz | FPT |
| `mquantile` → NumPy default | at 250 Hz | FPT |
| `swd[x-1]` → `swd[x]` | at 250 and 1000 Hz | FPT |
| `I_ext` loses its `+1` | every record | FPT |

Neither blindness is luck; both are structural.

* **`mstd`.** `Dx` is divided by `std(Dx)`, and every threshold downstream is a *quantile of
  `Dx`* — `saturation`, `Thend`, `rms_Dx_base`. The sweep is therefore **scale-invariant**,
  and the `ddof` simply cannot reach the output.
* **`mdecimate`.** The wavelet sweep only produces a **seed**. `select_qrs_peaks` then
  re-derives R, Q and S from the extrema of the *original* signal within ±2·WB (±100 ms), so a
  one-sample phase error in the decimated domain is absorbed whole. And at 500 Hz `r == 1`
  anyway, while 250/257/360 Hz never decimate at all — so the `r > 1` phase offset (E6) has
  exactly one rate where it is even live, and the refinement eats it there.

**Consequence.** A Stage-4 gate built only on the committed FPT goldens would have passed a
port carrying E6's decimate bug, and one with the wrong `ddof`. What actually pins them is the
`@dx_ready` checkpoint — which exists only because `make goldens-deep` was repaired and run
(E20). Had that stayed broken, this stage would have shipped green with two unpinned
primitives underneath it.

`test_the_fpt_cannot_see_mdecimate_or_mstd_on_any_record` asserts the blindness explicitly, in
both directions, so that nobody later "simplifies away" the Tier-2 checkpoint tests believing
the FPT covers them.

### B32 is not a "fewer than 5 beats" bug — the real fixture said so

The synthetic fixture written first was a 4.5 s cut, on the theory that `Ind_QRS_normal` is
empty exactly when there are fewer than 5 beats. The cut produced **8** beats and the test
failed on its own premise.

`Ind_QRS_normal` is *also* empty whenever the Poincaré test rejects all but two beats — and on
an **irregular rhythm** that happens with a full complement of them. The fixture is now EDB
`e0108` lead 2 (ST-T database, 250 Hz): **9 beats, and `R_type` is still NaN.** The corpus
tally counts **203 leads** with a NaN template.

Had the synthetic fixture been kept, the register would have carried a materially wrong
description of when B32 fires.

### `'peaksQRS'` is indistinguishable from the default path on a clean lead

On lead 1 of the bundled record, `QRS_Detection(x, fs, 'peaksQRS')` returns a table **identical
to the default path**: on a dominantly-positive QRS, the plain maximum inside the region *is*
the extremum the dominant-type template picks, and the adjacent minima *are* Q and S.

So a `'peaksQRS'` test written on lead 1 would pass against a port that never implemented the
branch. It separates on **aVR** (lead 4), where the dominant QRS is negative — the default path
follows `R_type < 0` to the minimum and `'peaksQRS'` takes the maximum, and all five QRS columns
move. That is why `gen_stage4_goldens.m` banks lead 4 alongside lead 1.

### `MANIFEST.json` was recording 58,000 gitignored files

`mat2npz` wrote a SHA-256 entry for **every** golden, Tier-2 included. Invisible while the deep
tree held one record (388 entries, 88 KB); the first real corpus sweep turned it into **57,993
entries and 14.3 MB** — a committed file that was itself, by a wide margin, the biggest
contributor to the `check-size` budget it was supposed to help police.

It was also meaningless: the deep tree is gitignored and regenerated per machine, so pinning a
hash for each of its 58,000 files in a **committed** file records nothing anyone can verify.
The manifest now describes only what is in git (70 files, 14 KB) plus a one-line summary of the
local tier.

### The one line that differs in 150 shared lines

`QRS_Detection.m:297-448` and `Check_R_Peaks_Multi.m:106-257` are a verbatim copy of one
another. Diffed token by token, **exactly one line inside the shared region differs**:

| | `QRS_Detection.m:428` | `Check_R_Peaks_Multi.m:237` |
|---|---|---|
| `donoff` | `round(25e-3*samplerate)` | `round(20e-3*samplerate)` |

Both comments read `%Place QRSon 20ms prior to Q wave`. That is B26, and it is why the shared
block in `_matlab/processing/_shared.py` is parameterized by `(WB, donoff)`.

PORTING-PLAN §7 also lists `WB` as a difference — `round(0.05*fs)` vs `ceil(50e-3*fs)`. It is a
real difference in the *source* and a **no-op on every rate in the corpus**: both give
13/13/18/25/50 at 250/257/360/500/1000 Hz, and they diverge only when `fs mod 20` lands in 1…9.
It is transliterated verbatim and deliberately **not** given a test, because a test built around
it could not fail.

### Why `R_Synced` and `QRS_region` are two arguments and not one

`select_qrs_peaks(signal, R_Synced, QRS_region, WB, donoff)` takes the beats and their search
windows as **independent** arguments of possibly different lengths. That is not an API
convenience — it is what keeps **B4** expressible. `QRS_Detection` builds `QRS_region` from the
*untrimmed* `R_Synced` at `:271` and trims `R_Synced` on the next lines, so the beat loop indexes
the regions with trimmed row numbers. Fuse the two arguments, derive the window from the beat,
and the bug is silently fixed — which would be the single easiest way to lose this stage's
parity gate without anyone noticing.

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
rhythm comes back clean. Stage 10's clinical run (§6.5) has now asked the question against
the experts: `fixed` mode as a whole tightens QRS/T boundary error on LUDB and QTDB (the lone P regression,
B17, was localised and retracted — see "Stage 10 clinical findings"), so the direction of this
branch is corroborated.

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
| **D-fpt-2** | `FPT.intervals(fs)` uses the **real** `fs`, and the last beat's RR is NaN. | `ExtractIntervalFeaturesFromFPT.m:53-85` hardcodes a `2.*` samples→ms factor (**B25**: it assumes fs = 500 Hz) and duplicates the previous RR for the last beat. | Two functions, one job, different contracts. The parity port (Stage 10, `_matlab/processing/extract_interval_features_from_fpt.py`) keeps B25 by default and offers the real-`fs` behaviour only behind `set_fidelity("fixed")` — but even the fixed arm duplicates the last RR, unlike the facade. **Do not unify them.** |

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

Revisit only if Stage 10's clinical metrics (§6.5) give a reason to. They did not: the
clinical pipeline uses the default (Butterworth) filter, never the `Smooth` branch, so the
run says nothing for or against it — the branch stays replicated-only, unflagged.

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

**Stage 6 adds two more, both narrow and both measured.**

| Gate | Tolerance | Observed | Why |
|---|---|---|---|
| `Remove_PQRS` **composition gate** | `atol=1e-9` | **2.9e-11** worst over 1849 leads | The gate routes the port's `replaced_signal` through a 20 Hz Butterworth `filtfilt` and two median baseline passes (`T_Detection.m:67-72`) before comparing. That cascade amplifies the ~2e-16 floor of MATLAB's `exp`/`linspace` by five orders. The **direct** gate on the same output (`stage6/pqrs` sweep) is held at the project tolerance and passes at 5.8e-15, so this slack buys nothing that the direct gate does not already pin — it exists so the *free* gate can run on all 1849 leads without a false red. |
| `Remove_QRST` **single-precision path** (B40) | `rtol=1e-6, atol=1e-7` | 1 float32 ULP (~3e-8) on ~8% of blanked samples | MATLAB's mixed-precision rule is the **opposite** of NumPy's: `single op double` demotes the double and computes in **single**, where `float32 op float64` promotes and computes in **double**. Demoting the ramp up front — MATLAB's *documented* behaviour — gets closest, and no operand ordering tried reproduces it exactly. The path is **unreachable from ECGdeli itself** (`P_Detection.m:93-95` only goes single if the caller's signal was single), so this is one synthetic fixture, asserted at float32 resolution and logged rather than hidden. Every one of the 1849 double-precision leads is held at `atol=1e-12` and passes at **2.2e-16**. |

`replaced_signal` is **not** bit-exact and cannot be made so: the residual is MATLAB's `exp`,
not its `linspace`. An `mlinspace` that replicates `d1 + (0:n-1).*(d2-d1)/(n-1)` was
considered and **rejected** — it does not recover exactness, and 2.2e-16 is four orders
inside the project tolerance. (`compat.mlinspace` exists, but only for the *empty-on-
non-positive-count* semantics, which is a correctness issue, not a precision one.)

### Residual gaps

* ~~**`findpeaks` with options is banked but not implemented.**~~ **Closed (Stage 11):**
  `compat.mfindpeaks_opts` ports the four-output form (prominence, half-prominence width,
  `SortStr`, `MinPeakDistance`) against `tests/goldens/compat/mfindpeaks_prom.npz` — measured
  relative error 0.0 on prominence and width. The feared MATLAB/scipy divergence did not
  materialise; the fidelity work was pipeline ordering and the X-location mapping (see Stage 11
  findings).
* ~~**`mfiltfilt` on an FIR filter is untested.**~~ **Closed (Stage 11):** the two FIR-filtered
  checkpoints (`signalLP`/`MsignalLP`) are golden-pinned in `tests/goldens/stage11/`, matching
  MATLAB to ~1e-15 (`test_filtered_checkpoint_parity`).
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
