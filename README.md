# ecgdeli-py

A faithful, numerically validated Python port of [**ECGdeli**](https://github.com/KIT-IBT/ECGdeli)
(KIT-IBT) — the open-source ECG delineation toolbox for MATLAB. It covers the
full filtering and processing pipeline: fiducial-point detection and wave
delineation for P, QRS and T.

**Status: complete (v0.9.0).** All twelve porting stages are done — the full
filtering and P/QRS/T delineation pipeline, the 0-based public API, and the
`Get_P_Morphology` feature layer. Parity is validated bit-for-bit against MATLAB
R2026a across the corpus, and the delineation is validated clinically against the
QTDB and LUDB cardiologist annotations (see
[`porting/CLINICAL.md`](porting/CLINICAL.md)). The design decisions are in
[`DESIGN.md`](DESIGN.md), the full bug register in
[`porting/PARITY.md`](porting/PARITY.md), and the porting history in
[`porting/ARCHIVE/`](porting/ARCHIVE/).

---

## What "faithful" means here

ECGdeli's MATLAB source contains dozens of real defects (B1–B48 in the register). This port
**replicates them bit-for-bit by default** — that is what gives every result an objective MATLAB
ground truth. Fixes are opt-in and individually documented:

```python
ecgdeli.set_fidelity("matlab")   # default: bug-for-bug compatible
ecgdeli.set_fidelity("fixed")    # opt-in: documented corrections applied
```

Whether `"fixed"` is genuinely *better* is answered with evidence — delineation metrics against the
QTDB and LUDB cardiologist annotations in both modes ([`porting/CLINICAL.md`](porting/CLINICAL.md)).
The rationale is decision **D1** in [`DESIGN.md`](DESIGN.md); the register is
[`porting/PARITY.md`](porting/PARITY.md).

## Indexing: the API is 0-based

`signal[fpt.r_peak]` works — that is the whole point. The subtlety is that `0` is ECGdeli's "not
detected" sentinel, so a naive `−1` shift would turn it into `-1`, which NumPy reads as the last
sample: a loud failure quietly becomes a plausible number. The public `FPT` instead carries a
validity mask and safe accessors, and `fpt.to_matlab()` returns the raw 1-based table. See **D4**
and "Indexing and the FPT sentinels" in [`DESIGN.md`](DESIGN.md).

---

## The MATLAB golden harness

Everything downstream is validated by diffing Python against MATLAB. Two facts
shape the harness:

**All three detectors return only `FPT`.** `T_Detection`'s help block advertises
ten outputs; its declaration has one. So every internal checkpoint — `Dx`,
`Bound_A/B`, `R_Cell`, `TPOS_vector`, `isoPosition`, `segments_pos` — has to be
extracted by **instrumenting** the MATLAB source.

**The instrumentation must therefore be provably harmless.** Three gates:

| Gate | Claim | How |
|---|---|---|
| **G-instr-1** | The edits are *insert-only* | Strip every `ECGDELI_CKPT` line from the instrumented tree → byte-identical to `porting/original/` |
| **G-instr-2** ★ | The edits are *inert* | `pristine` / `instrumented-disarmed` / `instrumented-armed` produce **bit-identical** `FPT_MultiChannel` and all 12 `FPT_Cell{i}` |
| **G-instr-3** | No shadowing | Every ECGdeli function resolves inside the active build tree — re-checked *after* `Annotate_ECG_Multi`, which runs its own `addpath` |

G-instr-1 alone would only show the lines are *removable*. **G-instr-2 is what
licenses every golden the rig emits.**

```bash
make instrument-verify    # G-instr-1
make instrument-inert     # G-instr-2 + G-instr-3   <- the decisive one
```

---

## Quick start

```bash
git clone --recurse-submodules <this-repo-url>
cd ecgdeli-py
uv sync

make ci                   # ruff + mypy --strict + pytest + golden budget
```

Nothing above needs MATLAB or the network: the Tier-1 goldens are committed.

### Regenerating the goldens (needs MATLAB)

```bash
make corpus               # fetch the pinned PhysioNet corpus, verify every SHA-256
make goldens              # compat primitives, FIR taps, crash paths, filtering  (minutes)
make goldens-deep         # every instrumented checkpoint, all leads             (hours)
make goldens-broad        # FPT-only parity sweep across the corpus              (hours)
make goldens-audit        # assert every declared checkpoint actually fired
```

**Tier 1 is a fast regression net, not the validation.** The real confidence
lives in the gitignored Tier 2/3 goldens. Do not mistake a green CI badge for a
validated port.

---

## Layout

The `src/ecgdeli` package layout (the faithful `_matlab/` core, `compat.py`, `fpt.py`) is
documented in [`DESIGN.md`](DESIGN.md). The rest of the tree:

```
tools/
  corpus.toml       the human-reviewed corpus SPEC (which records, and why)
  corpus.lock.toml  the machine-written evidence (resolved IDs + SHA-256s)
  matlab/
    checkpoints.toml   the instrumentation sites, SHA-256-pinned to the submodule
    instrument.py      insert-only line injector
    gen_*.m            the golden generators
porting/
  PARITY.md         the bug register (B1-B48) and deviation log
  CLINICAL.md       the clinical-validation report
  REFACTOR-PLAN.md  the plan to turn the port into a lean library
  ARCHIVE/          the finished porting narrative (staged plan, per-stage findings)
  original/         the ECGdeli MATLAB source (git submodule)
```

The original MATLAB source is tracked as a submodule:

```bash
git submodule update --init      # in an existing clone
```

`ecgdeli` depends only on **numpy**, **scipy** and **pywavelets**. `wfdb` is a
dev dependency: it fetches the corpus and is never imported by the library.

---

## License and citation

GPL-3.0-or-later, inherited from ECGdeli. The algorithms are KIT-IBT's — if you
use this in research, please cite their paper:

> Pilia N., Nagel C., Lenis G., Becker S., Dössel O., Loewe A.
> **ECGdeli — An open source ECG delineation toolbox for MATLAB.**
> *SoftwareX* 13:100639 (2021). [doi:10.1016/j.softx.2020.100639](https://doi.org/10.1016/j.softx.2020.100639)

Test data is redistributed from open-access PhysioNet databases under ODC-BY 1.0
/ CC-BY 4.0; see [`tests/ATTRIBUTION.md`](tests/ATTRIBUTION.md).
