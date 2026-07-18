# ECGdeli-py — Refactor Plan (porting → lean modern library)

The staged roadmap for turning the faithful-but-messy port into a lean, idiomatic Python library
**that keeps its output**. The porting effort (Stages 0–12, `PORTING-PLAN.md`) is done and validated;
this plan is the next arc. It does not change what the library computes — only how the code reads,
what it ships, and how it is tested.

> **Status:** planned, not started. Each `Rx` stage below is scoped to one working session and ends
> with a hard gate. The controlling invariant is **output compatibility** (see F4).

---

## Context — why this refactor

The port is **numerically complete and validated**: bit-exact to ECGdeli MATLAB R2026a across the
corpus, clinically validated against QTDB/LUDB cardiologist annotations, and (in `fixed` mode)
measurably better than the original on QRS/T boundary error. That result is banked and must be
preserved.

But the code that achieved it was written *as a translation*, on purpose, and now carries the cost:

- **9,733 LOC of source**, ~1,218 comment lines, docstrings routinely longer than their bodies,
  three overlapping citation systems (`File.m:line` refs, `# PARITY(Bxx)` tags, `Exx` errata).
- A core package literally named **`_matlab/`**, whose public functions are named 1:1 to the `.m`
  files (`QRS_Detection`, `T_Detection`, `Annotate_ECG_Multi`) with ruff naming rules disabled to
  allow it.
- A **test harness of 21 files / 8,783 LOC**, almost entirely coupled to MATLAB goldens: 205
  committed `.npz` (~14 MB) plus **~10 GB / 59 k gitignored** deep/broad goldens, `.npz` array keys
  that are raw MATLAB variable names (`Dx`, `Bound_A`, `b19_first__isopos_raw__isoPosition`), and a
  whole `tools/matlab/` rig (instrument.py, sabotage_*.py, 12 `gen_*.m` generators, checkpoint macros).
- **Docs at ~80 % historical narrative**: `PARITY.md` is 1,734 lines of which ~250 are still
  load-bearing; the D1 policy, the 0-based-sentinel rationale, and the layout tree are each retold in
  full across `README.md` ↔ `PORTING-PLAN.md` ↔ `PARITY.md`.
- A **fidelity switch spanning ~48 bugs (B1–B48)**, most of which are dead, unreachable, or inert;
  only ~a dozen actually move corpus output.

**Intended outcome:** a modern, readable, idiomatic `ecgdeli` Python package that produces the same
numbers, keeps only the switchability that matters, and sheds the MATLAB scaffolding — with a new,
lightweight validation net so we never need MATLAB again.

---

## The linchpin strategy — characterization ("golden-master") refactoring

We cannot refactor safely against MATLAB goldens tied to functions that are about to disappear. So
**before touching anything, we freeze the current, known-good Python output as the regression oracle**
and drive the entire refactor against it. Every later stage is "green against the frozen oracle" or it
does not land. This is the standard safe-refactor pattern (capture behavior → change structure → prove
behavior unchanged), and it is what lets us delete the MATLAB harness with confidence.

Two independent nets, established in stage R0:

1. **Python characterization oracle (R0a)** — the primary net. Freeze the *current* pipeline output
   over a representative record set, **both fidelity modes, explicit mode keys** (never rely on the
   default). This needs **no MATLAB** — the corpora and annotations are already in `data/`.
2. **Permanent MATLAB end-to-end oracle (R0b)** — deadline-bound insurance. Certifies the Python
   oracle equals ground truth once, before the trial dies; then the Python oracle stands alone.

---

## Locked decisions

| # | Decision | Source |
|---|---|---|
| **F1** | **Default mode stays `"matlab"`** (bug-for-bug). The switch stays; output-affecting bugs remain toggleable. Flipping the default later is a separate, reversible change. | user |
| **F2** | **Bank a permanent MATLAB oracle before 2026-08-03** — but first *audit what is actually on disk* (the Makefile records that `deep`/`broad` once threw on contact; the 10 GB tree may be stale/partial). Bank end-to-end outputs **plus the 1-based FPT intermediates of functions that will vanish** (t_detection, p_detection internals). | user |
| **F3** | **Modern surface, faithful core.** The 0-based public API validates inputs and raises clean Python exceptions; exact-MException replication is kept only *inside* the core under `"matlab"` mode. | user |
| **F4** | **Output compatibility is the ceiling.** Match current Python output (both modes) at the project tolerance — `assert_fpt_equal` exact on integer/index columns + sentinels; `assert_close` rtol=1e-9/atol=1e-12 on floats. Nothing beyond that. | user brief |
| **F5** | Keep the two genuinely load-bearing subsystems intact: **`compat.py`** (MATLAB-semantics primitives) and **`fpt.py`** (the 1-based↔0-based adapter). Tidy internals only, never their contract. | analysis |

---

## Load-bearing constraints — the "do NOT tidy" list

These are places where idiomatic-looking cleanups silently break the numbers. The plan treats them as
**frozen**; each gets a single one-line "intentional, see git" note, nothing more.

- **`t_detection.py` cascades/loops/booleans:** do not fuse the two 7-branch `_tpeak` cascades
  (`normal` inverts meaning between them), do not vectorise the prefix-mean loops (`:322/:361/:508`
  read a partially-filled vector), do not parenthesise the `:508` boolean (Python `and/or` already
  match MATLAB precedence). Header of the file documents all three.
- **Internal 1-based indexing + N×13 float64 FPT with `0`/`NaN` sentinels** stays 1-based inside the
  core. Converting to 0-based internally is **explicitly out of scope** — high risk, ~zero payoff;
  the adapter in `fpt.py` is the only boundary that shifts.
- **Deliberately duplicated code** (the QRS Q/R/S selection block, factored into `_shared.py` only
  because it was byte-identical) stays; do not "DRY" beyond what already exists.
- **`*1/sqrt(2)*` is a division** (E27) — `poincare_score()` owns it; never re-spell as multiply-by-
  reciprocal (a downstream `<=` is inclusive).
- **compat quirks are the spec:** `mround` ties-away-from-zero, `mquantile` Hazen+NaN-omit,
  `mdecimate` r==1 passthrough + length-dependent phase, `mfiltfilt` padlen with trailing zeros
  stripped, `zpk2sos` `keep_odd`. Tidy the code around them, never the behavior.

---

## Coupling hazards to clear *first* (verified by exploration)

Several tests assert **text**, not behavior — they break under the comment/doc stages unless handled:

- `tests/test_create_template.py` asserts `"PARITY(B21)" in src` and that a named private function is
  present (greps module source).
- `tests/test_qrs_detection.py` does `Path("porting/PARITY.md").read_text()` and asserts substrings
  (`"stale_rms_base"`, `"B33"`); `tests/test_sync_beats.py` references the Gate-C matrix in messages.
- `tests/test_architecture.py` hardcodes `MATLAB_PKG = SRC / "_matlab"` and the D4 import-direction
  rule; `pyproject.toml` disables ruff N801/N802/N803 for `_matlab/**`.
- Fixed-arm tests flip toggles via helpers like `_only("_b22_demean_matrix", …)` — deleting a toggle
  and its test must land in the **same commit**.

**Pre-stage gate (run once, before R1):** grep every test for `.read_text()` over a `.py`/`.md` and
for `"PARITY"`/bug-ID/`"Gate C"` substrings; treat that union as a **frozen vocabulary** that each doc/
comment stage must preserve or update atomically. Where facts are machine-checked (register IDs, Gate-C
counts), migrate them into a small structured fixture (e.g. `tests/register.toml`) so the prose can shrink.

---

## The stages (least-risk → most-radical)

Ordering: **R0 → R1 → R2 → R4a → R3a → R3b → R3c → R4b → R4c → R5 → R6a → R6b → R7.** R4a (classify +
delete provably-dead bug code) runs *before* R3 so we don't lovingly rehome tests R4 will delete. Each
stage ends green against the R0 oracle and is sized for one working session.

### Pre-flight (calendar-driven, do first — trial expires 2026-08-03)

### R0b — Audit + bank the permanent MATLAB oracle  ⏳ deadline-bound
- **Audit disk reality:** verify what `tests/goldens/full/deep` and `.../broad` actually contain
  (record count, array keys, tiers) vs. what `PORTING-PLAN §0` claims. The Makefile's own note says the
  deadline targets once threw on `corpus.toml`; do not trust the register.
- **Bank the gaps** while MATLAB lives: full **LUDB (200) + QTDB (105)** end-to-end outputs
  (`FPT_MultiChannel`, `FPT_Cell`, features) **and** the 1-based FPT intermediates of the functions that
  will vanish in R5/R6 (t_detection, p_detection stages). Store with provenance (submodule SHA, fs).
- **Gate:** every intended record has a banked `.npz`; `make goldens-audit`-style check passes; a
  written inventory of what exists. This is the last time `tools/matlab/` ever runs.
- **Risk:** none to code (generation only). Miss the window and the independent oracle is gone forever.

### R0a — Freeze the Python characterization oracle  ★ (no MATLAB)
- New `tools/freeze_oracle.py` + `tests/goldens/oracle/`: run the current pipeline (`filter_ecg` →
  `annotate` → `intervals` → `p_morphology`) over the `data/manifest.json` set **and** full LUDB+QTDB,
  under **both** `set_fidelity("matlab")` and `set_fidelity("fixed")`, storing each with an explicit
  `mode` key and provenance (git SHA, numpy version, fs, shapes, NaN pattern).
- Freeze **two layers:** (1) the public 0-based surface (the contract we promise to keep); (2) the
  1-based internal FPT + key intermediates of soon-to-vanish functions (cheap now, irreplaceable later).
- New `tests/test_regression.py`: parametrized over `(record, mode)`, loads the frozen `.npz`, runs the
  current pipeline, asserts with `assert_fpt_equal` (exact) / `assert_close` (rtol=1e-9). Add shape and
  NaN-pattern assertions (a changed sentinel policy is exactly the silent break we guard against).
- **R0b cross-check:** assert Python `"matlab"` mode == the R0b MATLAB oracle on overlapping records.
  This one check certifies the Python oracle *is* ground truth; afterward it stands alone.
- **Gate:** `test_regression.py` green on every `(record, mode)`; cross-check green. **This is the net
  every subsequent stage runs against.**
- **Risk:** near-zero (purely additive).

### R1 — Comment & docstring diet (source)
- Strip narration, `File.m:line` backtick refs, and the "why this spelling not that" essays. Collapse
  over-long docstrings to purpose + args + returns + the genuinely load-bearing warnings.
- **Keep:** the "do NOT tidy" constraint blocks (condensed), the sentinel/indexing rationale in
  `fpt.py`, and — per the frozen-vocabulary gate — any `# PARITY(Bxx)` tag a test asserts, until R4
  removes both together.
- **Gate:** `test_regression.py` + existing suite green; ruff/format clean; the frozen-vocabulary greps
  still pass. Output-neutral by construction.
- **Risk:** low (comments don't run) — *except* the text-asserting tests; handle per the pre-stage gate.

### R2 — Docs compression & restructure
- `PARITY.md` 1,734 → ~300: keep the B1–B48 register table, the compat-semantics table, the deviations
  table, the sentinel policy, the dead-code reachability proofs, and the clinical verdict. Move the
  ~1,340 lines of finished per-stage narrative out (it lives in git history) — e.g. an
  `porting/ARCHIVE/` or simply deleted with a pointer to the closing commits.
- Fold `PORTING-PLAN.md`'s still-live decisions (D1/D3/D4, §4.1) into a lean `DESIGN.md`; archive the
  rest. De-duplicate `README.md` ↔ plan ↔ parity (state the D1 policy, 0-based rationale, and layout
  once each). Rewrite `README.md` around *using the library*, not *porting it*.
- Migrate machine-checked facts (register IDs, Gate-C counts the tests read) into `tests/register.toml`;
  point `test_qrs_detection.py`/`test_sync_beats.py` at it in the same commit so prose can shrink freely.
- **Gate:** doc-asserting tests green (now reading the fixture); no dead internal links; `test_regression`
  green. **Risk:** low, but the doc↔test coupling is the whole game — atomic commits.

### R4a — Classify the bug register; delete provably-dead code
- Produce the taxonomy (grounded in the existing PARITY proofs): **dead/unreachable** (B1, B2, B13,
  B14, B16, B18, B19, B21, B24, B31, B33, B37, B48-fallback, …), **inert/no-output-change**, and
  **output-affecting** (B9, B11, B15, B22, B23, B25, B26, B27, B30, B45, B46, B47 — the ~dozen that
  move corpus numbers).
- Delete transliterated **dead** code + its sabotage-only toggles + its grep/synthetic tests, each
  proven inert against the R0 oracle (both modes) before removal. Feed this classification into R3 so
  the test rehome skips doomed tests.
- **Gate:** `test_regression` bit-identical both modes; deletions reviewed against PARITY proofs.
- **Risk:** medium — must prove inert first; the R0 oracle is the guard. Reversible via git.

### R3a — Delete the MATLAB golden harness (deletion-only)
- Remove `tools/matlab/` (generators, instrument.py, verify_inertness.py, sabotage_*.py, rig/,
  checkpoints.toml), the gitignored `tests/goldens/full/**` (local `rm`, free), the committed Tier-1
  `.npz` that are no longer referenced, `MANIFEST.json`, and the Makefile targets
  (`goldens*`, `instrument*`, `mat2npz`, `stage*-coverage`, `check-size` if goldens go). Decide the
  `porting/original` submodule's fate (keep as reference-only, or drop).
- **Gate:** `test_regression` + surviving suite green with the goldens gone; CI still passes; Makefile
  reduced to `install/lint/fmt/type/test/ci/corpus/clinical`.
- **Risk:** medium (large deletion) — safe because R0 is the net. Confirm nothing valuable lives only in
  deleted git-tracked files first.

### R3b — Rebuild `test_compat.py` on self-generated vectors
- Replace MATLAB-`.npz`-sourced expectations with **reference values computed from first principles /
  documented constants** (e.g. `mround(2.5)==3`, `mquantile(1:4,.25)==1.5` Hazen, decimate phase
  formula). Keep the adversarial "traps" as pure-Python assertions (they already compare against *raw*
  numpy, not goldens).
- **Gate:** every one of the 34 compat primitives has a self-contained test; `test_regression` green.
- **Risk:** low-medium (the primitives themselves don't change; only the oracle source does).

### R3c — Rehome the per-module tests
- Collapse checkpoint-based per-function golden tests into: (a) `test_regression`'s end-to-end
  coverage, plus (b) small **targeted unit tests with self-generated vectors** for the behaviors worth
  isolating (branch coverage of the surviving decision cascades). Drop the `Dx`/`Bound_A`-keyed golden
  comparisons and the B/G-named golden-key cryptic scheme.
- **Gate:** branch coverage on the surviving core ≥ the current gate (or a re-justified number);
  `test_regression` green; no test imports a deleted golden.
- **Risk:** medium — this is the bulk of the 8,783 test LOC; may spill to a second session (that's fine).
- **Status (2026-07-17): COMPLETE on branch `refactor/r3c-rehome-tests`.** Gate now
  enforces statement+branch coverage (`branch=true`, `fail_under=94.8`; achieved 94.90%). Reusable
  fixtures live in **`tests/_synth.py`** (`synth_ecg`, `fpt_with_r_peaks`, `real_ecg`, `base_ecg`).
  Converted, one commit each, every one green with coverage **up** rather than merely held:
  `test_qrs_detection`, `test_annotate_ecg_multi`, `test_fpt`, `test_snippets`,
  `test_processing_helpers`, `test_check_t_wave`, `test_create_template`, `test_p_morphology`,
  `test_stage10_features`, and now the three remaining heavy files — `test_sync_beats` (790→462),
  `test_remove_waves` (654→435), `test_p_detection` (1002→869).
  Full non-slow suite: **478 passed, coverage 94.99%** (from 94.75%); `sync_beats.py` and all
  three `remove_*.py` are at **100%**.
  - Rehoming has been *net additive* to coverage: it reached six branches the golden suite never
    did, because a hand-built input can be aimed at a branch in a way a corpus sweep cannot —
    e.g. `p_detection.py:474` (the fs<50 non-terminating-loop deviation) needs a sub-50 Hz rate
    **and** an `on > off` interval simultaneously, which no record and no old fixture had.
  - Two claims got *stronger* than their corpus versions. **E37** (the P peak is numerically
    undecidable) is now demonstrated on a committed oracle record — `incartdb__I01` lead 7,
    interval 4, two candidates with **bit-identical** `|amp|` 22 samples apart — rather than
    inferred from a 1849-lead sweep. **E28**'s blindness test now asserts both directions (the
    corpus version could only assert that `intervalSigmoid` held; it had to *trust* the sabotage
    bit).
  - Facts that genuinely cannot survive as tests are recorded in `tests/register.toml` and read
    by a guarding test, rather than evaporating: E27's `19 of 1849`, E37's tie counts, B40's
    float32 ULP measurement, the `85 of 1849` NaN rows — and the honest one, that
    **`Remove_QRS_single`'s arithmetic is now gated by nothing** (no caller in `src/`, so the
    oracle cannot reach it, and R3a retired its only numeric gate; its geometry is pinned, its
    sample values are not).
  - **Step 3 is complete too:** `test_filtering` (529→400, converted to frequency-domain
    contracts — a tone in, the gain read off the DFT — which covers all three filter designs
    with one threshold and no frozen vectors) and `test_goldens` (deleted; its traps were
    already in `test_compat`, its "why compat exists" negative controls moved there, its
    designfilt taps moved to `test_p_morphology` and now assert on the `_fir_taps` literals that
    actually ship rather than on a banked copy nothing compared them to).
  - **The `test_t_detection` HARD flag is retired — it rested on a false premise.** The plan
    recorded B13/B19 as needing FPT onsets "tuned to the exact 20000-sample `base_signal`
    wavelet-crossing structure — searched for, not guessed". True, and beside the point: the
    search already happened, and its answer is a five-row `uint16` table. Only the *signal* was
    missing, and it was never opaque — `base_signal.npz` is exactly
    `filter_ecg(loadmat(EXAMPLE_MAT)["signal"][:20000, 0], 1000.0)`, the bundled example from
    the `porting/original` submodule (maxdiff **2.35e-13**; recipe uniquely pinned). The drift
    cannot move a fiducial point — crossings are integer indices off sign changes — and that is
    verified, not argued: all three fixtures' `isoPosition` vectors come out bit-identical to
    MATLAB's on the regenerated signal. Now **`tests/_synth.base_ecg()`**.
  - **`test_t_detection` is rehomed and the goldens are gone.** Group C runs on `base_ecg()`
    with inlined `uint16` FPT literals (the MATLAB raw/repaired `isoPosition`, exit T-columns
    and exception identities inlined as expected values the port reproduces); the Tier-1 and
    QRST tests run on `real_ecg()` oracle leads (structural well-formedness + a frozen self-pin,
    with QRST's numeric parity delegated to `test_regression`'s `annotate(waves="all")` on the
    same 2-lead records). **Two branches turned out to be reachable by no oracle record — not
    one, as the plan assumed:** `t_detection.py:822` (`_cascade_negative` branch 5, only
    `qtdb__sel104` L1 ever hit it — the plan's `incartdb__I01` attribution was wrong) **and**
    the B15 `_b15_column` crash arm (needs fs<224 Hz; oracle floor is 250 Hz, so neither the
    crash nor its aVL negative control can be driven). Per decision, both tests were **dropped
    and recorded** in `tests/register.toml` `[coverage]` (`b15_fs200_crash`,
    `t_negative_cascade_branch5`, `b23_check_t_wave_guard_noop`), guarded by
    `test_the_oracle_invisible_branches_are_recorded`.
  - **Step 4 done:** every `tests/goldens/*` except `oracle/` git-rm'd (~13 MB); the unused
    `golden()` fixture (and its now-dead `Callable`/`pytest` imports) removed from `conftest`;
    the dead `N803` ruff ignore dropped from `test_t_detection`; `fail_under` tightened 93→94.8;
    the broken `--signal goldens/snippets/...` example reference repointed at the oracle. Final:
    **475 passed, 2 skipped, coverage 94.90%**, ruff/mypy clean, `@slow` tests still collect and
    skip on a clean clone. (Note: `tools/make_snippets.py` + its Makefile `snippets` target and
    `tests/ATTRIBUTION.md` are now orphaned — `test_snippets` reads the oracle — left for a
    separate tooling-cleanup decision.)
  Pattern & per-file log: `~/.claude/plans/continue-with-r3c-per-eager-reef.md` + memory
  `r3c-test-rehoming-approach`.

### R4b — Permanently apply output-neutral fixes; drop their toggles
- For bugs whose "fix" changes nothing observable, apply the clean version permanently and delete the
  toggle (+ its fixed-arm test) in the same commit. Verify each against R0 (both modes) — must stay
  bit-identical.
- **Gate:** `test_regression` bit-identical; fidelity call-sites reduced. **Risk:** medium (prove-inert
  discipline, per-bug).
- **Status (2026-07-17): ABSORBED BY R4a — no code change.** The as-built R4a went past its own bullet
  and already collapsed the entire inert/output-neutral set (B13, B18, B19, B20, B44) to the single
  `"matlab"` path in `a225937`, deleting their fixed arms and fixed-arm tests. Every surviving toggle is
  output-affecting (R4c's target) or a no-toggle replicated bug, so R4b's literal target set was empty.
  R4b reduces to bookkeeping, done in one output-neutral commit: (1) reconcile stale statuses in
  `tests/register.toml [bugs]` + `porting/PARITY.md` — B13/B18/B19/B20/B44 `fixed`→`replicated` (arms
  gone), B16 `dead`→`fixed` (the R4a gate found it clinical-reachable and it keeps a col-6/7 fixed arm),
  and B38 `fixed`/`output-affecting`→`replicated` (never had a switch — `matlab_rows` is written
  unconditionally, and its only presentation is the oracle-invisible `Remove_QRS_single`); (2) the one
  true residue — B17's constant-`False` `_b17_continue_matches_entry` vestige — is folded into R4c's
  named-toggle sweep (Commit 5). No `src/` logic changed; `test_regression` bit-identical both modes.

### R4c — Shrink the fidelity surface to the numbers that move
- Collapse the per-defect named-toggle scaffolding in `t_detection.py` (`_b9_use_selection`, `_b11_off`,
  `_b15_column`, …) — it existed for the now-deleted sabotage matrix. **Keep switchable only the
  output-affecting bugs** (F1: switch stays, default `"matlab"`). Give the surviving toggles a clean,
  documented `Fixes` registry instead of scattered globals.
- **Gate:** `test_regression` green in both modes; the ~dozen number-moving toggles still flip correctly
  (assert both behaviors); everything else is single-path. **Risk:** medium.
- **Status (2026-07-17): COMPLETE.** One registry replaced the 11 `_bNN_*()` helpers and 10 inline
  `strict_matlab()` branches: `_FIXES` (the 19 switchable output-affecting bugs, id → rationale),
  `fix_active(id)` (defaults to the global mode; F1 holds) and `only_fix(id)` (the per-bug measurement
  primitive) now live in `ecgdeli/_fidelity.py`. Every call-site reads `fix_active("Bxx")`; the two-arm
  value logic (B11's 0/1, B15's `lvl`/5, B16's 6/7, B26's ms) stays at the call-site. Delivered in seven
  bit-identical commits (0 = infra + `tests/test_fidelity.py`; 1–6 = one module group each), each `make ci`
  green and `test_regression` byte-identical in **both** modes. Tests flip a single bug via `only_fix`
  (replacing the `_only` monkeypatch and the `SB.strict_matlab` namespace trick); the global-mode
  `fidelity("fixed")` delta tests were untouched. **B17's retracted-fix vestige**
  (`_b17_continue_matches_entry`, constant `False`) was collapsed to its live `xor` branch — output-neutral,
  B17 stays `replicated`, no `_FIXES` row. `_b48_phantom_rows` (pure) and the `_b17_*` retry trio (live
  logic) remain; **zero `strict_matlab()` call-sites survive in `_matlab/`** — it is now only the internal
  primitive `fix_active` builds on. B4/B5 are documented in `_FIXES` as one coupled defect (never flip
  alone). Final suite: **482 passed, 2 skipped**, coverage ≥ 94.8, ruff/mypy clean.

### R5 — Rename the core: `_matlab/` → `core/`, functions → idiomatic snake_case
- Rename the package dir and the 1:1 functions (`QRS_Detection`→`detect_qrs`, `T_Detection`→`detect_t`,
  `Annotate_ECG_Multi`→`annotate_multi`, `Get_P_Morphology`→`p_morphology_core`, …). Update `api.py`,
  `__init__.py`, **`test_architecture.py`'s hardcoded `_matlab` + D4 rule**, and remove the now-
  unnecessary ruff naming exemptions for public names. Replace per-function MATLAB provenance with a
  single provenance note pointing at git history.
- **Gate:** pure rename → `test_regression` bit-identical; ruff/mypy clean; architecture test updated and
  green. **Risk:** medium-high churn, but mechanical and output-neutral.
- **Status (2026-07-18): COMPLETE.** One atomic commit. `git mv _matlab/ → core/` (git tracks all 30
  as renames) and the 26 functions renamed idiomatically: **verb-first** for the processing detectors
  (`detect_qrs`/`detect_t`/`detect_p`/`annotate_multi`/`p_morphology_core`/`check_r_peaks`/
  `check_wave_positions`/`extract_{amplitude,interval}_features`/…) and **noun-form** for the six filter
  primitives (`ecg_high_low_filter`, `isoline_correction`, `notch_filter`, …), so they stay distinct from
  the facade's `remove_baseline`/`bandpass_filter`/`correct_isoline`/`notch_filter`. The single
  facade↔core name clash (`notch_filter`) is resolved with an aliased import in `api.py`.
  - **The one non-mechanical wrinkle:** re-exporting a function under its own module's name shadows the
    submodule attribute (`from ecgdeli.core.processing import check_t_wave` now yields the *function*).
    Tests that reached those submodules were rehomed off the shadow: private-member reads use
    `from …module import _member`, `monkeypatch` uses `importlib.import_module(...)`, and a `.__file__`
    source-read uses `importlib.util.find_spec`. All three are shadow-proof at runtime **and** mypy-clean.
    Aliases whose function was renamed away from the module name (`p_detection`→`detect_p`,
    `qrs_detection`→`detect_qrs`, `get_p_morphology`→`p_morphology_core`) are not shadowed and were left.
  - ruff: dropped the moot `N801`/`N802` core ignores; kept `N803`/`N806`/`SIM300` (arguments and locals
    still mirror MATLAB 1:1). `test_architecture.py` retargeted `MATLAB_PKG`→`CORE_PKG = SRC/"core"`; the
    `FORBIDDEN_MODULES` facade set is unchanged. `core/__init__` carries the single provenance note; the
    per-module `.m` headers, the `t_detection.py` "do NOT tidy" block, and `PARITY.md`'s MATLAB-source
    register keep their MATLAB-cased references verbatim.
  - Final: **482 passed, 2 skipped**, coverage 94.97% (≥ 94.8), ruff/format/mypy --strict clean,
    `test_regression` byte-identical in **both** fidelity modes.

### R6a — Idiomatic internals, numerically neutral
- Remove the ported `disp` stdout side-effects properly (delete them from the core rather than
  suppressing at the API); modernize type hints; tidy `_errors.py` multiple-inheritance if unneeded;
  enum/dataclass cleanups. **Out of scope:** anything on the load-bearing list.
- **Gate:** `test_regression` green; mypy --strict clean. **Risk:** low-medium.
- **Status (2026-07-18): COMPLETE.** Exploration collapsed three of the four bullets to no-ops, all
  confirmed already-idiomatic: type hints (`from __future__ import annotations` in every module, zero
  legacy `typing` generics, `X | None`, `ArrayLike`/`F64`/`Idx` — already enforced by ruff `UP`/`NPY` +
  `mypy --strict`); `_errors.py` multiple inheritance is **load-bearing, kept** (three tests pin
  `isinstance(exc, IndexError)`, pairing the MATLAB `MException` id with the natural Python base); and
  the `IntEnum`/frozen-slots dataclasses are already clean. The one substantive change: **all ported
  `disp`/`fprintf` prints deleted wholesale** (user decision — no `warnings.warn` conversion; the
  library goes silent on those edge paths while every early-return/assignment behavior is preserved).
  Ten `print()` sites removed across `p_detection`, `create_template`, `check_t_wave`, `get_p_morphology`
  (its print-only `_confidence` helper deleted entirely); the pre-existing `warnings.warn(UserWarning)`
  calls in `qrs_detection`/`annotate_ecg_multi`/`check_r_peaks_multi` were already idiomatic and left
  untouched. The API's now-purposeless stdout suppression is gone: `_maybe_quiet`, the `verbose` kwarg on
  `annotate`/`p_morphology`, and the orphaned `contextlib`/`io`/`Iterator` imports. The two `capsys`
  verbosity tests were removed and the now-dead `redirect_stdout(StringIO())` chatter-suppressors stripped
  from `tests/_synth.py`, `test_p_detection.py`, `test_sync_beats.py`. One output-neutral commit;
  `test_regression` byte-identical in **both** fidelity modes. Final: **480 passed, 2 skipped**, coverage
  **95.00%** (up from 94.97%; ≥ 94.8), ruff/format/mypy --strict clean.

### R6b — Tidy `compat.py` internals (contract frozen)
- Refactor the 34 primitives for readability (dedupe the private SciPy/PyWavelets shims, shorten the
  catalog docstrings) while **guarding each primitive against the R0 oracle / its own reference test**.
  The behavior (F5) does not move. **Gate:** compat tests + `test_regression` green. **Risk:** medium
  (this file is where a silent semantic slip hurts most — change one primitive at a time).
- **Status (2026-07-18): COMPLETE.** Two output-neutral commits, each `make ci` + `make oracle-check`
  byte-identical in **both** fidelity modes.
  - **Commit 1 — coercion dedup (the only change with runtime surface).** Three typed-boundary
    helpers — `_f64`/`_intp` (confine the untyped SciPy/PyWavelets return) and `_scalar_or_array`
    (mirror MATLAB's 0-D→scalar collapse) — replaced the `x: Any = scipy.foo(...); return
    np.asarray(x, dtype=…)` dance across the seven private `_sp_*` shims and the
    `mround`/`mquantile`/`mvar` return sites, dropping ~22 scattered `: Any` locals (net −28 lines).
    `mypy --strict` guards the boundary; **no scipy/numpy primitive call changed**, so the exact
    banned-call set `test_architecture` pins is untouched. `_pywt_swt` (genuinely `list[Any]`) and
    `mmin2`/`mmax2` (12-line twins — the load-bearing list says don't DRY past what exists) left as-is;
    `mmedian` needed no change (it returns `float(...)`/arrays directly, never the collapse idiom).
  - **Commit 2 — moderate docstring trim (pure prose).** Collapsed the multi-paragraph docstrings
    (`mmean_rows`, `mhist`, `mfindpeaks_opts`, `mdecimate`, `mswt`) to purpose + the one load-bearing
    warning, moving worked numeric derivations out to the paired tests that already encode them
    (`test_mhist_builds_the_edges_first`, `test_mdecimate_phase_offset`). Every "do NOT do X" warning
    kept; `mfindpeaks_opts` keeps its 5-step ordering spec (net −22 lines). `mmedian`/`mpca_mahal` left
    as-is (already purpose+warning, no derivation); the top module catalog kept as the index.
  - Final: **480 passed, 2 skipped**, coverage **95.00%** (≥ 94.8), ruff/format/mypy --strict clean.
    `compat.py` stays a single module (the `test_architecture` exemption holds). `zpk2sos`/`keep_odd`
    is in `core/filtering/_shared.py`, out of scope — R6b touched only `compat.py`.

### R7 — Public-API errors, packaging, release
- Implement F3: validate inputs at the 0-based facade and raise clean Python exceptions; keep MException
  replication only inside the core under `"matlab"` mode (remove the now-dead crash-path synthetic
  fixtures already handled in R4a). Fix the `__version__` `0.0.0`↔`0.9.0` mismatch, write a `CHANGELOG`,
  update metadata/repo URL, confirm the example (`examples/annotate_example_ecg.py`) still reproduces its
  figures indexing the facade directly (no `±1`). Bump to **1.0.0**.
- **Gate:** `test_regression` green; `test_api` covers the new clean errors; `ruff`/`mypy --strict`
  clean; example runs from a clean `uv sync`. **Risk:** low.

---

## Sequencing summary

```
Pre-flight  R0b  audit + bank MATLAB oracle        (deadline 2026-08-03)
R0a  freeze Python characterization oracle  ★  ← the net everything else runs against
R1   comment/docstring diet
R2   docs compression  (+ migrate asserted facts to tests/register.toml)
R4a  classify bugs + delete provably-dead code   ← before R3, so R3 skips doomed tests
R3a  delete MATLAB harness (deletion-only)
R3b  rebuild test_compat on self-generated vectors
R3c  rehome per-module tests  (may take 2 sessions)
R4b  apply output-neutral fixes, drop toggles
R4c  shrink fidelity surface to number-moving bugs only
R5   rename core (_matlab→core, snake_case) + architecture test + ruff config
R6a  idiomatic internals (disp, types)
R6b  tidy compat internals (contract frozen)
R7   clean API errors + packaging + v1.0.0
```

## Verification (every stage)

1. `test_regression.py` (R0 oracle) green over `(record, mode)` — the primary output-compatibility gate.
2. `make ci` equivalent: `ruff check` + `ruff format --check` + `mypy --strict` + `pytest`.
3. For stages that touch numbers (R4/R6b): re-run both fidelity modes and assert **bit-identical** to
   the frozen oracle — do not loosen a tolerance to absorb a mismatch (that hides real drift).
4. For doc/comment stages (R1/R2): the frozen-vocabulary greps and the migrated `register.toml` fixture
   must pass.

## Open follow-ups (not blocking the plan)

- **Stale memory:** the auto-memory says deep/broad "still outstanding" while `PORTING-PLAN §0` says done
  and 10 GB exists on disk — R0b's audit resolves this; update the note afterward.
- Whether to eventually **drop the fidelity switch entirely** (ship only `fixed`) is deferred; F1 keeps it.
