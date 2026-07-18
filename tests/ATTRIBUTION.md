# Attribution

Two pieces of committed test data are derived from open-access PhysioNet
databases, redistributed here under their original licenses (ODC-BY 1.0 /
CC-BY 4.0), which permit redistribution with attribution:

- **`tests/goldens/oracle/*/`** — the committed regression goldens. Each embeds
  a short windowed excerpt of its source record's signal (so the net is
  self-contained on a fresh clone) alongside the frozen delineation output.
- **`examples/data/s0273lre_signal.mat`** — ECGdeli's own example record, from
  the PTB Diagnostic ECG Database.

Each entry records the exact source record so any excerpt can be traced back to
the original recording.

| Golden id | Database | Record | Samples | Leads | fs |
|---|---|---|---|---|---|
| `edb__e0103` | edb | `e0103` | 2500 | 2 | 250 Hz |
| `incartdb__I01` | incartdb | `I01` | 2570 | 12 | 257 Hz |
| `ludb__data_1` | ludb | `data/1` | 5000 | 12 | 500 Hz |
| `mitdb__106` | mitdb | `106` | 3600 | 2 | 360 Hz |
| `nstdb__118e06` | nstdb | `118e06` | 3600 | 2 | 360 Hz |
| `ptbdb__patient104_s0306lre` | ptbdb | `patient104/s0306lre` | 5000 | 15 | 1000 Hz |
| `ptbxl__records500_00000_00001_hr` | ptbxl | `records500/00000/00001_hr` | 5000 | 12 | 500 Hz |
| `qtdb__sel100` | qtdb | `sel100` | 2500 | 2 | 250 Hz |
| `examples/data/s0273lre` | ptbdb | `s0273lre` | 115200 | 12 | 1000 Hz |

## Databases and citations

### edb

- **License:** ODC-BY-1.0
- **PhysioNet path:** `edb`
- **Citation:** Taddei A. et al. The European ST-T Database. Eur Heart J 13 (1992).

### incartdb

- **License:** ODC-BY-1.0
- **PhysioNet path:** `incartdb`
- **Citation:** St Petersburg INCART 12-lead Arrhythmia Database. PhysioNet.

### ludb

- **License:** CC-BY-4.0
- **PhysioNet path:** `ludb/1.0.1`
- **Citation:** Kalyakulina A. et al. LUDB: a new open-access validation set. IEEE Access 8 (2020).

### mitdb

- **License:** ODC-BY-1.0
- **PhysioNet path:** `mitdb`
- **Citation:** Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol 20(3) (2001).

### nstdb

- **License:** ODC-BY-1.0
- **PhysioNet path:** `nstdb`
- **Citation:** Moody GB, Muldrow WE, Mark RG. A noise stress test for arrhythmia detectors. Comput Cardiol 11 (1984).

### ptbdb

- **License:** ODC-BY-1.0
- **PhysioNet path:** `ptbdb`
- **Citation:** Bousseljot R. et al. Nutzung der EKG-Signaldatenbank CARDIODAT der PTB. Biomed Technik 40(S1) (1995).

### ptbxl

- **License:** CC-BY-4.0
- **PhysioNet path:** `ptb-xl/1.0.3`
- **Citation:** Wagner P. et al. PTB-XL, a large publicly available ECG dataset. Sci Data 7:154 (2020).

### qtdb

- **License:** ODC-BY-1.0
- **PhysioNet path:** `qtdb`
- **Citation:** Laguna P. et al. A database for evaluation of algorithms for measurement of QT and other waveform intervals. Comput Cardiol 24 (1997).

All databases are additionally covered by:

> Goldberger A. et al. PhysioBank, PhysioToolkit, and PhysioNet: Components of a
> New Research Resource for Complex Physiologic Signals.
> *Circulation* 101(23):e215-e220 (2000).

The ECGdeli algorithms themselves are by KIT-IBT (GPL-3.0-or-later):

> Pilia N., Nagel C., Lenis G., Becker S., Dossel O., Loewe A.
> ECGdeli - An open source ECG delineation toolbox for MATLAB.
> *SoftwareX* 13:100639 (2021). doi:10.1016/j.softx.2020.100639
