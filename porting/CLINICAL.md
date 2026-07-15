# Clinical validation — Stage 10, gate part 3

Delineation metrics for ECGdeli against the **QTDB** and **LUDB** expert cardiologist annotations, in both fidelity modes. Boundary error is signed **detected - reference** in ms (mean +/- SD); the CSE column is the CSE/IEC 60601-2-51 2*SD tolerance limit, and a fiducial's SD is flagged `OVER` when `2*SD` exceeds it. R-peak matching window +/-150 ms.

- Records scored: 305 of 305 (0 raised and were recorded as failures).
- **No MATLAB, no goldens** — the reference is PhysioNet's experts. The comparison path is 0-based on both sides, with no `+/-1` (D4).
- Pipeline: `ECG_High_Low_Filter(sig,1,40)` → `Notch_Filter(sig,50,1)` → `Isoline_Correction` → `Annotate_ECG_Multi`, exactly as `Annotate_ExampleECG.m`.
- The `matlab`-vs-`fixed` comparison is the point (§6.5). See `porting/PARITY.md` (Stage 10 clinical findings) for which bug-register entries these numbers support and which they argue against.


## LUDB — per lead (all 12 leads, per-lead expert delineation)

- R-peak, `matlab`: Se 99.78% | PPV 99.98% (TP 21917, FN 48, FP 4)
- R-peak, `fixed` : Se 99.95% | PPV 99.98% (TP 21953, FN 12, FP 4)

| fiducial | CSE 2*SD (ms) | `matlab` error (ms) | `fixed` error (ms) |
|---|---|---|---|
| p_on | 10.2 | -27.4+/-38.4 (n=16795) OVER | -79.9+/-84.7 (n=16795) OVER |
| p_peak | -- | +4.9+/-29.7 (n=16796) | -44.9+/-79.9 (n=16796) |
| p_off | 12.7 | +23.4+/-27.5 (n=16796) OVER | -5.2+/-58.5 (n=16796) OVER |
| qrs_on | 6.5 | -9.7+/-15.2 (n=21795) OVER | -3.7+/-15.2 (n=21831) OVER |
| qrs_off | 11.6 | +19.1+/-21.6 (n=21916) OVER | +13.1+/-21.6 (n=21952) OVER |
| t_on | -- | -10.9+/-44.2 (n=19628) | -15.8+/-41.0 (n=19652) |
| t_peak | -- | +11.4+/-44.3 (n=19628) | +4.7+/-36.2 (n=19652) |
| t_off | 30.6 | +17.5+/-53.3 (n=19625) OVER | +11.1+/-45.5 (n=19649) OVER |

## QTDB — annotated lead vs its per-lead `FPT_Cell`

- R-peak, `matlab`: Se 99.23% | PPV n/a (partial reference) (TP 3595, FN 28)
- R-peak, `fixed` : Se 98.98% | PPV n/a (partial reference) (TP 3586, FN 37)

| fiducial | CSE 2*SD (ms) | `matlab` error (ms) | `fixed` error (ms) |
|---|---|---|---|
| p_on | 10.2 | -13.0+/-40.6 (n=3172) OVER | -40.8+/-87.1 (n=3157) OVER |
| p_peak | -- | +6.0+/-33.0 (n=3172) | -13.5+/-84.3 (n=3157) |
| p_off | 12.7 | +14.3+/-33.2 (n=3172) OVER | +3.6+/-66.8 (n=3157) OVER |
| qrs_on | 6.5 | -10.7+/-23.7 (n=3595) OVER | -7.0+/-21.5 (n=3586) OVER |
| qrs_off | 11.6 | +5.4+/-33.3 (n=3595) OVER | +0.7+/-33.8 (n=3586) OVER |
| t_on | -- | -15.6+/-66.7 (n=1410) | -22.3+/-64.3 (n=1410) |
| t_peak | -- | -2.9+/-76.7 (n=3514) | -9.7+/-75.7 (n=3505) |
| t_off | 30.6 | -9.3+/-70.5 (n=3514) OVER | -14.7+/-68.0 (n=3505) OVER |

## QTDB — annotated lead vs multichannel consensus `FPT_MultiChannel`

- R-peak, `matlab`: Se 99.23% | PPV n/a (partial reference) (TP 3595, FN 28)
- R-peak, `fixed` : Se 98.98% | PPV n/a (partial reference) (TP 3586, FN 37)

| fiducial | CSE 2*SD (ms) | `matlab` error (ms) | `fixed` error (ms) |
|---|---|---|---|
| p_on | 10.2 | -12.8+/-34.1 (n=3172) OVER | -39.0+/-68.9 (n=3157) OVER |
| p_peak | -- | +6.7+/-28.5 (n=3172) | -12.6+/-66.7 (n=3157) |
| p_off | 12.7 | +14.3+/-27.8 (n=3172) OVER | +2.3+/-53.6 (n=3157) OVER |
| qrs_on | 6.5 | -7.1+/-21.7 (n=3595) OVER | -3.1+/-19.2 (n=3586) OVER |
| qrs_off | 11.6 | +14.5+/-27.7 (n=3595) OVER | +10.0+/-28.4 (n=3586) OVER |
| t_on | -- | -9.2+/-57.3 (n=1410) | -15.3+/-56.6 (n=1410) |
| t_peak | -- | -1.1+/-65.7 (n=3514) | -8.1+/-64.6 (n=3505) |
| t_off | 30.6 | -6.7+/-61.8 (n=3514) OVER | -11.8+/-61.4 (n=3505) OVER |

## Notes
- **PPV is reported only for LUDB.** QTDB's `.q1c` delineates a *subset* of beats (frequently two non-contiguous runs), so a detected beat with no nearby annotation is an unannotated true beat, not a false positive. Detection is scored only within +-1.5x(median RR) of an annotated beat; QTDB's sensitivity is meaningful, its PPV is not.
- The pipeline hardcodes a **50 Hz notch** (as `Annotate_ExampleECG.m` does), applied uniformly even to the 60 Hz-mains US databases; delineation is robust to residual mains so boundary metrics are not materially affected.
- QTDB `.q1c` does not mark **T onset**, so `t_on` is `n/a` for QTDB; LUDB marks it.
- `mean +/- SD` pools every matched beat across all scored records/leads.

