# Evaluation Result Files

- `five_seed_summary.json`: Per-seed and macro-average 640 px Mask AP50 and COCO Mask AP across all five paired seeds (`42`, `7`, `2026`, `101`, `2027`) and five selection methods (`Random`, `TFDP`, `CCS+AUM`, `RHO-LOSS`, `n–x`), matching Paper Table 4, Table A2, and Table A3.
- `pruning_curve_36runs.csv`: Six-rate pruning sweep across LSCD, OSCD, and STRIPES v1.1 (seed `42`, 100 epochs, 640 px `YOLO26n-seg`), matching Figure 3 and Table A4.
- `frozen_scorers_eval.json`: Held-out 640 px test evaluation of the frozen 60-epoch `(f_n, f_x)` scoring model pairs, matching Table A1.

## Note on Decimal Precision in `five_seed_summary.json`

The five paired seeds were collected across two experimental waves under the same deterministic training and evaluation protocol:

1. **Initial 3-seed batch (`42`, `7`, `2026`)**: Evaluation metrics were serialized directly as full Python IEEE-754 `float64` values from JSON receipts (typically 14–16 decimal places).
2. **Major-revision 2-seed batch (`101`, `2027`)**: The revision experiment runner explicitly formatted exported metrics using `round(val, 4)` when writing CSV/JSON logs (at most 4 decimal places).

Because all summary statistics (means, sample standard deviations, 95% paired *t*-CIs, and Holm–Bonferroni *p*-values) are computed prior to rounding to two decimal places, the $\le 5 \times 10^{-5}$ serialization precision difference has zero effect on any figure or statistical conclusion reported in the paper.
