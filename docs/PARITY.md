# PARITY register

Living record of every known ECGdeli defect, its replication status in the
Python port, and whether a fix exists behind `set_fidelity("fixed")`.

**Policy (`DESIGN.md`, D1).** Bugs are replicated **bit-for-bit by default**.
That is not deference to the original — it is what gives every stage an
objective pass/fail gate against a MATLAB golden. A "fix" applied silently would
destroy the only ground truth the port has. Every fix is therefore:

* opt-in, behind `ecgdeli.set_fidelity("fixed")`;
* individually testable, with a test asserting **both** behaviours;
* marked in the source with a `# PARITY(Bxx):` comment naming its entry here.

**Status legend.** `open` — not yet ported. `replicated` — Python reproduces the
MATLAB behaviour and a golden proves it. `fixed` — a corrected branch exists
behind the flag. `dead` — unreachable MATLAB code; documented, not ported.

Entries B1–B26 were seeded from the original bug register; B27–B48 and the corrections were found
while building the port and verified against MATLAB R2026a.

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
| B16 | `P_Detection.m:383` | **STATUS CORRECTED (Stage 8): `:382` unreachable on the 218-corpus. SUPERSEDED (R4a): the full-corpus gate found it reachable on the clinical set (`qtdb/sele0112` beat 1070), so B16 is `output-affecting`, kept switchable — see the R4a taxonomy correction.** `:383` writes column 6 (Pon) where column 7 (Poff) was meant — but the guard above it, `if p_pos(i,7) > length(signal)`, **can never be true**. Proof: `p_pos(i,7)` is set at `:370`/`:373` to `p_pos(i,1) + k`, where `k` indexes `segments_pos(i, segmint+2:end)` and is therefore at most `segmint - 1`. So `Poff <= p_pos + segmint - 1`. If `Poff > length(signal)` then `p_pos + segmint > length(sum_sig)`, which takes `:294`'s segmentation branch — and **that always throws** (`:296`'s RHS is strictly shorter than its LHS; with B18 present it falls to `:299` and throws `badsubscript` instead). Either way the beat dies *before* reaching `:382`. **Measured: `:382` fires on 0 of 4815 corpus beats**, and Gate C's `B16 repaired` row is blank across every gate. The `fixed` arm (clamp col 7 instead) is a one-token change and unambiguously what was meant. | **replicated + `fixed`** (clinical-reachable) |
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
| **B38** | `Remove_QRS_single.m:106,120` / `Remove_PQRS.m:99` | **NEW (Stage 6).** All three blanking functions write `size(replaced_signal,1)` as the right-clip interval end, and `:48`/`:50` accept a **row** vector (`isvector`, with no transpose). For a row, `size(·,1)` is **1** — an interval that ends thousands of samples before it starts. **The same defect presents in three different ways, which is what makes it worth an entry:** `Remove_PQRS` never reaches it (its own baseline block feeds `pchip` a 1-row array and throws `MATLAB:chckxy:NotEnoughPts` from `ECG_Baseline_Removal.m:92`); `Remove_QRST` never reaches it either (its first window write dies with `MATLAB:subsassigndimmismatch` at `:115`); and **`Remove_QRS_single` — the one whose baseline block is commented out — survives and returns the corrupt table.** Measured: `intervalSigmoid(4,:) == [9930, 1]`. **R4b correction:** no fidelity switch was ever wired for B38 — `matlab_rows` is written unconditionally at `remove_qrs_single.py:57,124,140`. Its only surviving presentation is in `Remove_QRS_single`, which has no caller in `src/` and is oracle-invisible, so there is nothing to keep switchable; reclassified `replicated`. | **replicated** |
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

## R4a taxonomy

Refactor stage R4a classifies every register entry by its **disposition** — orthogonal to the
`Status` column above (which records what the bug *is*). The machine-checked map lives in
`tests/register.toml [taxonomy]`; the `class` here is its human-readable twin. R4a removes the
`dead`, `inert`, and `latent` sets — each proven bit-identical against the frozen R0 oracle
(`tests/goldens/oracle/`, **both** fidelity modes) before removal — and leaves `output-affecting`
switchable (R4c owns the surviving registry). F1 holds: the default stays `"matlab"`.

| class | meaning | R4a action | bugs |
|---|---|---|---|
| `dead` | provably cannot execute under any input (guard is a contradiction or a hardcoded constant) | **deleted** | B2, B12, B14, B21, B24, B37 |
| `inert` | sabotage-only toggle; its `fixed` arm moves **0** corpus leads (synthetic / direct-call only) | **collapsed** to the single `"matlab"` path | B13, B18, B19, B20, B44 (rides B13's arm) |
| `latent` | *(empty)* the candidates below proved reachable via the public API, so they are `replicated`, not deletable | **kept** | — |
| `output-affecting` | moves corpus numbers, or repairs a crash into a value | **kept switchable** (R4c) | B3–B7b, B9, B11, B15, B16, B22, B23, B25–B27, B30, B45–B47 |
| `replicated` | reproduced bit-for-bit, no `fixed` arm | none | B1, B8, B10, B17, B29, B31–B36, B38, B39–B43, B48 |
| `open` | not a library defect | none | B28 |

The reachability proofs the `dead` deletions rest on stay in the register rows above (B2
below-throw, B12 empty-`find`, B14 `all([])==true`, B21 `quantile(·,0.15)<=max`,
B24 `size(varargin,1)==2`, B37 col-13-hardcoded-0) — they are the evidence, not narrative, and are
preserved per the frozen-vocabulary gate.

> **B16 & B17 correction (the gate earned its keep).** Both were verdicted dead on the strength of
> the 218-record corpus (B16 `:382`, 0 of 4815 beats; B17's retry loop, 0 of 3230). R4a first
> deleted both — and the full-corpus regression caught it: on the **clinical** set (`qtdb/sele0112`,
> beat 1070) B17's retry *does* run (that beat has `p == on(i)` exactly with the candidate an
> extremum, the one case where entry-`and` and continue-`xor` coincide), and the P offset it
> produces overruns the signal end, which is exactly what makes B16's clamp fire. Deleting either
> moved P onset (180410→180390). Both were restored: **B16 is `output-affecting`** (the two clamp
> arms give different onsets), **B17 is `replicated`** (its fix was retracted, so both modes run the
> same retry). A corpus-only reachability proof is not a clinical one — the R4a gate exists for
> exactly this, and it worked.

**Group C (B1, B31, B33) — kept, not deleted.** The Aggressive scope initially listed these for
deletion, but they are not dead code: each is replicated behaviour genuinely reachable through the
**public API** (a direct multi-channel call for B1's `Sync_Class` throw; a direct `Check_Small_RR`
call with a duplicate-R FPT for B31's value-based `removed_index`; a caller-supplied FPT into
`Check_R_Peaks_Multi` for B33's unclamped ±WB window). Removing any of them would *change*
public-API behaviour — inventing an undefined result (B1), or silently applying an unvalidated fix
(B31 position-based lookup, B33 clamp) — which the R0 oracle cannot verify (it only covers the
pipeline) and which breaks **F1** (bug-for-bug default) and **F3** (MException replication inside
the core under `"matlab"`). The in-source comments say so outright (B31: *"a position-based
`np.setdiff1d` here would be a behaviour change, not a cleanup"*). So R4a keeps all three and
reclassifies them `replicated`; the precondition guards that keep them latent from the *pipeline*
(`test_b31_is_unreachable_from_sync_beats`, `test_column_13_is_always_zero`, `test_b2_is_dead_code`
enumerating Sync_Channels' exits) stay in place.

---

## Full-database MATLAB parity — the port reproduces the original end to end

Whole-database comparison of the Python port (default `matlab` fidelity) against the **live MATLAB
original** — not a checkpoint golden, not the committed subset — over the complete QTDB + LUDB.
MATLAB R2026a; port at `62cabc3`. Generated once with a throwaway harness while the licence lived;
the *permanent* regression net remains the frozen Python oracle (`tests/goldens/oracle/`), per the
post-trial policy. This section is evidence, not a gate.

### Method

Both engines run the **identical** `Annotate_ExampleECG` chain end to end — `ECG_High_Low_Filter(·,
1, 40)` → `Notch_Filter(·, 50, 1)` → `Isoline_Correction` → `Annotate_ECG_Multi` — on the raw
records (MATLAB via `addpath(genpath('third_party/ECGdeli'))`, i.e. the actual source, not the
instrumented copy). Marks compared 0-based through `FPT.from_matlab`; beats paired **per lead by the
R fiducial** (±150 ms, `match_beats`) so a gained or lost beat cannot masquerade as a large
deviation. Deviation sign is **port − MATLAB**, in ms.

- **QTDB** — 105 records, 250 Hz, 2 leads → 210 single-lead delineations.
- **LUDB** — 200 records, 500 Hz, 12 leads → 2400 single-lead delineations.
- plus the multichannel consensus (`FPT_MultiChannel`) for all 305 records.

### Results

**Robustness.** 2610 single-lead delineations + 305 consensus tables, **0 crashes and 0 failures on
either side**, no NaN blow-ups.

**End-to-end bit-identity.** **2546 of 2610 leads (97.55%)** reproduce MATLAB *sample-for-sample* —
identical beat set **and** identical fiducials on every beat: LUDB **2386/2400 (99.42%)**, QTDB
**160/210 (76.19%)**. Every residual difference is a P-wave placement; nothing else moves.

**Beat detection (new / missed).** 250,332 per-lead beats. **LUDB: identical R-peak set on all 2400
leads** (0 extra, 0 missing). QTDB: **78 disagree — 34 extra, 44 missing (99.97% agreement)**,
i.e. ~17 extra and ~22 missing physical beats, at ambiguous/edge beats. Consensus (114,056 beats):
17 extra, 22 missing. QRS morphology on every *matched* beat is bit-identical, so detection never
shifts a boundary it does keep.

**Per-fiducial deviation** (port − MATLAB, matched beats, both databases pooled). Bias ≈ 0 on every
mark — no directional offset. **QRS (all six) and the entire T wave are 0-ULP exact across a quarter-
million beats**; only the P wave deviates, and there on 99.7–99.9% of beats it is still exact.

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
`p_peak` disagreements (288 beats) are **all ≥ 40 ms**, 254 of them > 100 ms — the two engines
select **different P candidates** on that beat. The extreme is 166 ms (`p_peak`, `ludb/111` lead 10).
`p_on`/`p_off` split into ~460/146 one-to-two-sample boundary snaps plus the jumps that simply
*follow* a relocated peak. The tail is concentrated: ~6 QTDB records (`sel104`, `sel102`, `sel42`,
`sel221`, `sel223`, `sel114`) carry most of it; LUDB is near-clean (a handful of beats in records
74, 95, 111).

### Root cause: single-precision P delineation, tipped by a conv-`same` ulp

The divergence is localised **entirely inside `P_Detection`**. The filter chain feeding
`Annotate_ECG_Multi` is bit-exact (the compat + filtering goldens prove it) and QRS + T detection
reproduce sample-for-sample — so `QRS_Detection`, `Sync_Beats` and `T_Detection` are all exact, and
only P placement moves. `P_Detection` runs its **own internal band-pass in single precision** and
then picks the P wave by `argmax` over candidates. Two documented ulp-scale sources feed that pick:
MATLAB's `conv(…,'same')` centre slice lands one sample off NumPy's at the even kernel length used at
fs = 500 (`src/ecgdeli/core/processing/p_detection.py:262` calls this out), and single-precision
accumulation order differs between MATLAB and SciPy. On the overwhelming majority of beats these
sub-ulp differences change nothing; on a **near-degenerate** beat — two comparable P bumps, or a flat
/ biphasic P — they tip the `argmax` to the neighbouring candidate. That is why the deviation
distribution is **bimodal: exactly 0, or a whole P-wave away, with almost nothing between**.

Verified, not inferred: on the divergent beats the two picks are genuinely distinct extrema, not
amplitude noise — e.g. `sel104` @48.8 s, the port picks a 0.20 mV point and MATLAB a 0.01 mV point
34 samples away. This is the boundary of what any Python port of a single-precision selection step
can reach across two floating-point stacks; it is unbiased and does not correlate with any lead
class, rate, or morphology.

---

## Clinical validation — the `matlab`-vs-`fixed` verdict

Full report: `docs/CLINICAL.md` (`make clinical`). The pipeline runs on all 305 QTDB + LUDB
expert-annotated records in both fidelity modes; **no MATLAB, no goldens** — the reference is
PhysioNet's cardiologists, both sides 0-based (D4). R-peak detection is essentially solved
(LUDB Se **99.78%** `matlab` / **99.95%** `fixed`, PPV 99.98%). Boundary error vs the experts
(LUDB, ms, mean ± SD):

| Fiducial (LUDB) | `matlab` | `fixed` | `fixed` verdict |
|---|---|---|---|
| QRS onset | −9.7 ± 15.2 | −3.7 ± 15.2 | **better** (mean halved) |
| QRS offset | +19.1 ± 21.6 | +13.1 ± 21.6 | **better** |
| T peak | +11.4 ± 44.3 | +4.7 ± 36.2 | **better** (mean and SD) |
| T offset | +17.5 ± 53.3 | +11.1 ± 45.5 | **better** (mean and SD) |
| P onset | −27.4 ± 38.4 | −28.1 ± 38.6 | **≈ `matlab`** (B17 fix retracted; was −79.9 ± 84.7) |
| P peak | +4.9 ± 29.7 | +4.9 ± 29.5 | **≈ `matlab`** (B17 fix retracted; was −44.9 ± 79.9) |

- **B9 / B11 are vindicated by the experts** — correcting the discarded normal-beat selection
  (B9) and the systematic T off-by-one (B11) moves *every* QRS and T fiducial toward the
  cardiologist mark and tightens the T-offset scatter. Genuine improvements, not merely different.
- **B17's P-wave fix was a net negative and is RETRACTED** (now replicate-document-do-not-guess,
  with B48/B12/B32/B41). B17 alone reproduced the whole P degradation; reverting it recovers P to
  `matlab` levels while keeping every QRS/T gain, so `fixed` is same-or-better than `matlab` on
  every fiducial by RMS error.
- Absolute errors exceed the CSE/IEC 2·SD limits for every fiducial — expected on multi-lead
  LUDB/QTDB, not a regression. Independently corroborated by Chuma et al. (KU Leuven, EMBC 2026):
  their ECGdeli boundary scatter matches ours within a few ms on a different dataset.

Gate: `tests/test_clinical_validation.py` — offline metric tests and a ±1 negative control (a
one-sample shift must move the boundary error by exactly `1000/fs` ms, the D4 tripwire) always
run; the slow LUDB-floor tests skip when `data/ann` is absent.

---

## Deviations — the facade departs from MATLAB, deliberately

These are **not** replicated bugs. They are places where `ecgdeli.fpt` (the 0-based public
API, D3/D4) intentionally does something different from the MATLAB it wraps. The faithful
behaviour still exists, in `core/`, golden-tested.

| ID | Facade | MATLAB | Why |
|---|---|---|---|
| **D-fpt-1** | `FPT.amplitudes()` returns **NaN** for an index past the end of the signal. | `ExtractAmplitudeFeaturesFromFPT.m:49` **clamps** it to the last sample (and `:50` clamps `<= 0` up to sample 1). | Clamping an out-of-range index to the last sample *is* the "silently returns a plausible number" failure D4 exists to prevent. Out-of-range indices are **routine**, not corruption — measured on 4 of the 12 committed snippets (INCART beat 7 has T-off at 1304 against 1285 samples), because the last beat's T wave runs off the end of the record. So the facade can neither raise by default nor clamp by default. `out_of_range="clamp"` reproduces MATLAB exactly for anyone who wants it. |
| **D-fpt-2** | `FPT.intervals(fs)` uses the **real** `fs`, and the last beat's RR is NaN. | `ExtractIntervalFeaturesFromFPT.m:53-85` hardcodes a `2.*` samples→ms factor (**B25**: it assumes fs = 500 Hz) and duplicates the previous RR for the last beat. | Two functions, one job, different contracts. The parity port (Stage 10, `core/processing/extract_interval_features_from_fpt.py`) keeps B25 by default and offers the real-`fs` behaviour only behind `set_fidelity("fixed")` — but even the fixed arm duplicates the last RR, unlike the facade. **Do not unify them.** |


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

### Why these hide (condensed)

- **E6 — `decimate` phase.** `decimate(x, r)` starts at `nbeg = r - (r*ceil(nd/r) - nd)`, a
  length-dependent offset, not `x[::r]`. At 1000 Hz (`r = 2`) the naive slice shifts every R peak
  one sample — and it is *intermittently* correct, so a single-length golden would miss it.
- **E7 — `filtfilt` pad length.** MATLAB strips trailing zeros before taking the order, so
  ECGdeli's order-3 Butterworth first section pads by 3, not 6. Omitting the strip is wrong by
  ~1e-1 on every filtered signal in the toolbox.
- **E9 — `zpk2sos` pairing.** SciPy's default splits an odd-order low-pass differently from
  MATLAB `zp2sos`; use `pairing='keep_odd'` (bit-exact, 2.2e-16). The high-pass agrees either way,
  which is how it hides. Latent here, lethal one call site away — any future `filtfilt` of a bare
  Butterworth that lacks ECGdeli's 10 s edge-replication.
- **E10 — `mhist` edges-first.** `hist.m` builds the edges, then derives centres; the reverse is
  one ULP off, which flips bin membership for quantised (un-resampled) samples and can shift
  `Isoline_Correction`'s DC offset by ~3e-3 across a whole lead.

Tolerance deviations: the two IIR goldens (`mfiltfilt`, `mdecimate`) are held at `atol=1e-10`;
Stage 6 adds the `Remove_PQRS` composition gate at `atol=1e-9` and the `Remove_QRST`
single-precision path (B40) at `rtol=1e-6` — each measured, each documented, all ~8 orders below
the smallest sample-index-flipping perturbation.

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
