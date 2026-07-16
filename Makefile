.DEFAULT_GOAL := help
SHELL := /bin/bash

UV      ?= uv
MATLAB  ?= matlab
PY      := $(UV) run python

ORIGINAL   := porting/original
BUILD      := build/matlab
GOLDENS    := tests/goldens
GOLDENS_FULL := $(GOLDENS)/full
MATDIR     := build/mat

# Committed-golden guard. PORTING-PLAN §6.3 set this at 1 MiB; that has been
# relaxed by decision -- the tier split, not the byte count, is what keeps the
# repo sane. This remains as a backstop against a full-record 12-lead golden
# landing in git by accident, which is the failure that actually hurts.
#
# Raised 10 -> 16 MiB in Stage 8. Not because Stage 8 is fat: the tree was at 9.8 MiB
# BEFORE it, i.e. 94% of the old cap, so any new stage would have blown it. Stage 8
# routes its two real-signal sweeps (the take_wt_max=0 corpus run and the end-to-end
# 'all' gate, 2.8 MB) to Tier 2 alongside the deep sweep, dedupes its shared base
# signal to one copy, and still needs 1.5 MB for 53 fixtures -- the crash identifiers,
# the clip branches, and the scalar semantics that no future MATLAB can re-bank. The
# backstop's job is to catch a 12-lead full-record golden (tens of MB); it still does.
SIZE_LIMIT_BYTES := 16777216

.PHONY: help
help:
	@grep -hE '^[a-z0-9-]+:.*?## ' $(MAKEFILE_LIST) | sort | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# ---------------------------------------------------------------- python
.PHONY: install
install: ## Create the venv and sync all dependencies
	$(UV) sync

.PHONY: lint
lint: ## ruff check + format check
	$(UV) run ruff check .
	$(UV) run ruff format --check .

.PHONY: fmt
fmt: ## Apply ruff formatting and autofixes
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

.PHONY: type
type: ## mypy --strict
	$(UV) run mypy

.PHONY: test
test: ## pytest (Tier-1 only; excludes `slow`)
	$(UV) run pytest

.PHONY: test-slow
test-slow: ## pytest including Tier-2/Tier-3 goldens
	$(UV) run pytest -m 'slow or not slow'

.PHONY: ci
ci: lint type test check-size ## The enforceable gate (mirrors .github/workflows/ci.yml)

# ---------------------------------------------------------------- matlab rig
.PHONY: instrument
instrument: ## Build the flat pristine/ + instr/ + rig/ MATLAB trees
	$(PY) tools/matlab/instrument.py build

.PHONY: instrument-verify
instrument-verify: ## G-instr-1: strip(instr) must equal pristine, byte-for-byte
	$(PY) tools/matlab/instrument.py verify

.PHONY: instrument-inert
instrument-inert: instrument ## G-instr-2: pristine / instr-off / instr-on give bit-identical FPTs
	$(PY) tools/matlab/verify_inertness.py

# ---------------------------------------------------------------- goldens
# gen_goldens takes the RESOLVED manifest -- data/manifest.json, which
# fetch_corpus.py writes and which names a .mat per record. It is NOT
# tools/corpus.toml: that is the hand-written *spec*, and gen_goldens.m:39
# jsondecode()s its argument, so passing the TOML made both deadline-bound
# targets throw on contact. They had therefore never run against the corpus.
# See PORTING-PLAN E20.
MANIFEST := data/manifest.json

.PHONY: goldens
goldens: instrument-verify ## Tier-1 + compat + FIR taps + crash paths + filtering + stages 3-5 (minutes of MATLAB)
	$(MATLAB) -batch "addpath('tools/matlab'); gen_compat_goldens"
	$(MATLAB) -batch "addpath('tools/matlab'); gen_crash_goldens"
	$(MATLAB) -batch "addpath('tools/matlab'); gen_filter_goldens"
	$(MATLAB) -batch "addpath('tools/matlab'); gen_stage3_goldens"
	$(MATLAB) -batch "addpath('tools/matlab'); gen_stage4_goldens"
	$(MATLAB) -batch "addpath('tools/matlab'); gen_stage5_goldens"
	$(MATLAB) -batch "addpath('tools/matlab'); gen_stage6_goldens"
	$(MATLAB) -batch "addpath('tools/matlab'); gen_stage7_goldens"
	$(MATLAB) -batch "addpath('tools/matlab'); gen_stage8_goldens"
	$(MATLAB) -batch "addpath('tools/matlab'); gen_stage9_goldens"
	$(MATLAB) -batch "addpath('tools/matlab'); gen_stage10_goldens"
	$(MATLAB) -batch "addpath('tools/matlab'); gen_stage11_goldens"
	$(MAKE) mat2npz

.PHONY: goldens-deep
goldens-deep: instrument ## Tier-2: full instrumented checkpoints on the curated corpus (hours)
	$(MATLAB) -batch "addpath('tools/matlab'); gen_goldens('instr','$(MANIFEST)','$(MATDIR)/deep')"
	$(MAKE) mat2npz

.PHONY: goldens-broad
goldens-broad: instrument ## Tier-3: FPT-only parity sweep on the pristine tree (sharded, resumable)
	$(MATLAB) -batch "addpath('tools/matlab'); gen_goldens('pristine','$(MANIFEST)','$(MATDIR)/broad')"
	$(MAKE) mat2npz

.PHONY: goldens-audit
goldens-audit: ## Assert every tag in checkpoints.toml fired at least once
	$(PY) tools/matlab/audit_goldens.py

.PHONY: stage4-coverage
stage4-coverage: ## Tally which Stage-4 branches the deep sweep actually reached, and commit it
	$(PY) tools/matlab/tally_stage4.py
	$(PY) tools/matlab/mat2npz.py $(MATDIR) stage4

.PHONY: mat2npz
mat2npz: ## Convert build/mat/**.mat -> compressed .npz + MANIFEST.json
	$(PY) tools/matlab/mat2npz.py $(MATDIR)

.PHONY: goldens-clinical
goldens-clinical: ## R0b: bank the full-record LUDB+QTDB MATLAB oracle (pristine, deadline 2026-08-03)
	$(PY) tools/matlab/prepare_clinical.py
	$(MATLAB) -batch "addpath('tools/matlab'); gen_goldens('pristine','data/manifest.clinical.json','$(MATDIR)/broad_clinical')"
	$(MAKE) mat2npz

# ---------------------------------------------------------------- regression oracle (R0a)
# The characterization net the refactor runs against: freeze the current Python output, then require
# every later stage to reproduce it. No MATLAB. See porting/REFACTOR-PLAN.md (R0a).
.PHONY: oracle
oracle: ## Freeze the committed Tier-1 oracle (one record per (db, fs), both modes, self-contained)
	$(PY) tools/freeze_oracle.py --tier committed --force

.PHONY: oracle-full
oracle-full: ## Freeze the full gitignored oracle (218 corpus + 305 clinical, both modes)
	$(PY) tools/freeze_oracle.py --tier full --records all --jobs $$(nproc)

.PHONY: oracle-check
oracle-check: ## Run the regression net incl. the @slow R0b MATLAB cross-check
	$(UV) run pytest tests/test_regression.py -m 'slow or not slow'

# ---------------------------------------------------------------- corpus
.PHONY: corpus
corpus: ## Download every pinned record and verify its SHA-256
	$(PY) tools/fetch_corpus.py

.PHONY: corpus-freeze
corpus-freeze: ## Download, compute SHA-256s, and rewrite corpus.toml (frozen = true)
	$(PY) tools/fetch_corpus.py --freeze

.PHONY: annotations
annotations: ## Fetch + pin the QTDB/LUDB expert annotations (clinical gate, part 3)
	$(PY) tools/fetch_annotations.py --freeze

.PHONY: clinical
clinical: ## Score delineation vs QTDB/LUDB experts -> porting/CLINICAL.md
	$(PY) tools/clinical_validation.py

.PHONY: snippets
snippets: ## Cut the Tier-1 snippets and regenerate tests/ATTRIBUTION.md
	$(PY) tools/make_snippets.py
	$(MATLAB) -batch "addpath('tools/matlab'); gen_snippet_goldens"
	$(MAKE) mat2npz

.PHONY: check-size
check-size: ## Fail if the committed Tier-1 footprint exceeds SIZE_LIMIT_BYTES (16 MiB)
	@bytes=$$(find $(GOLDENS) -type f -not -path '$(GOLDENS_FULL)/*' -printf '%s\n' 2>/dev/null | paste -sd+ | bc); \
	bytes=$${bytes:-0}; \
	if [ "$$bytes" -gt $(SIZE_LIMIT_BYTES) ]; then \
	  echo "FAIL: committed goldens are $$bytes B > $(SIZE_LIMIT_BYTES) B"; exit 1; \
	fi; \
	echo "check-size OK: $$bytes B / $(SIZE_LIMIT_BYTES) B"

.PHONY: clean
clean: ## Remove build trees and caches (leaves data/ and goldens/ alone)
	rm -rf build .mypy_cache .ruff_cache .pytest_cache
