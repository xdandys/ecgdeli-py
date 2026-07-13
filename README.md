# ecgdeli-py

A complete Python port of [ECGdeli](https://github.com/KIT-IBT/ECGdeli), a MATLAB toolbox for ECG delineation developed at the Institute of Biomedical Engineering (IBT) at Karlsruhe Institute of Technology (KIT).

## Intention

The goal of this project is to create a full, faithful Python port of the ECGdeli delineation library, covering its ECG filtering and processing pipeline (fiducial point detection / wave delineation for P, QRS, and T waves).

## Repository layout

- `porting/original/` — the original ECGdeli MATLAB source code, included as a git submodule for reference during porting.

## Getting the original sources

The original MATLAB code is tracked as a git submodule:

```bash
git clone --recurse-submodules <this-repo-url>
# or, in an existing clone:
git submodule update --init
```
