# Chi so SlaTriage (nhan v2)

## 1. Nhan Curated (F1 chinh)

- Alert RAC: **343** / contract: **112**

| family | keep | drop | unknown | SFT curated |
| --- | ---: | ---: | ---: | ---: |
| R | 30 | 129 | 8 | 97 |
| A | 11 | 56 | 11 | 44 |
| C | 68 | 6 | 24 | 51 |
| J | - | - | - | 84 |

SFT train: R=133 A=76 C=61 J=204.

## 1b. SolidiFI (hoc phu)

- Alert RAC: **78**

| family | keep | drop | unknown |
| --- | ---: | ---: | ---: |
| R | 20 | 16 | 0 |
| A | 24 | 8 | 0 |
| C | 10 | 0 | 0 |

## 2. Coverage DASP

| hang | KEEP | DROP | ABSENT | UNKNOWN |
| --- | ---: | ---: | ---: | ---: |
| access_control | 9 | 49 | 78 | 7 |
| arithmetic | 0 | 0 | 143 | 0 |
| bad_randomness | 0 | 0 | 143 | 0 |
| denial_of_service | 0 | 0 | 143 | 0 |
| front_running | 0 | 0 | 143 | 0 |
| other | 0 | 0 | 143 | 0 |
| reentrancy | 29 | 30 | 83 | 1 |
| short_addresses | 0 | 0 | 143 | 0 |
| time_manipulation | 0 | 0 | 143 | 0 |
| unchecked_low_calls | 55 | 2 | 82 | 4 |

## 3. Hoi dong (chi tren file hold-out, khong nam trong train)

| config | precision | recall | f1 | n |
| --- | ---: | ---: | ---: | ---: |
| A | 0.315 | 1.000 | 0.479 [0.38-0.58] | 108 |
| A/R | 0.145 | 1.000 | 0.254 [0.12-0.39] | 62 |
| A/A | 0.174 | 1.000 | 0.296 [0.08-0.52] | 23 |
| A/C | 0.913 | 1.000 | 0.955 [0.88-1.00] | 23 |
| B | 0.478 | 0.971 | 0.641 [0.52-0.73] | 108 |
| B/R | 0.290 | 1.000 | 0.450 [0.25-0.64] | 62 |
| B/A | 0.188 | 0.750 | 0.300 [0.00-0.56] | 23 |
| B/C | 0.955 | 1.000 | 0.977 [0.92-1.00] | 23 |
| C | 0.371 | 0.971 | 0.537 [0.43-0.64] | 108 |
| C/R | 0.180 | 1.000 | 0.305 [0.15-0.45] | 62 |
| C/A | 0.211 | 1.000 | 0.348 [0.10-0.58] | 23 |
| C/C | 1.000 | 0.952 | 0.976 [0.92-1.00] | 23 |
| D | 0.750 | 0.971 | 0.846 [0.75-0.92] | 108 |
| D/R | 0.643 | 1.000 | 0.783 [0.57-0.95] | 62 |
| D/A | 0.375 | 0.750 | 0.500 [0.00-0.80] | 23 |
| D/C | 0.955 | 1.000 | 0.977 [0.91-1.00] | 23 |
| E | 1.000 | 0.941 | 0.970 [0.92-1.00] | 108 |
| E/R | 1.000 | 1.000 | 1.000 [1.00-1.00] | 62 |
| E/A | 1.000 | 0.500 | 0.667 [0.00-1.00] | 23 |
| E/C | 1.000 | 1.000 | 1.000 [1.00-1.00] | 23 |
| E_noR | 0.500 | 0.941 | 0.653 [0.54-0.76] | 108 |
| E_noR/R | 0.220 | 1.000 | 0.360 [0.19-0.53] | 62 |
| E_noR/A | 1.000 | 0.500 | 0.667 [0.00-1.00] | 23 |
| E_noR/C | 1.000 | 1.000 | 1.000 [1.00-1.00] | 23 |
| F | 0.463 | 0.912 | 0.614 [0.49-0.72] | 108 |
| F/R | 0.205 | 1.000 | 0.340 [0.18-0.51] | 62 |
| F/A | 0.500 | 0.250 | 0.333 [0.00-0.80] | 23 |
| F/C | 1.000 | 1.000 | 1.000 [1.00-1.00] | 23 |
| FB | 0.403 | 0.912 | 0.559 [0.44-0.67] | 108 |
| FB/R | 0.164 | 1.000 | 0.281 [0.14-0.42] | 62 |
| FB/A | 1.000 | 0.250 | 0.400 [0.00-1.00] | 23 |
| FB/C | 1.000 | 1.000 | 1.000 [1.00-1.00] | 23 |

Invent:

- C: 5
- D: 36
- E: 0
- E_noR: 0
- F: 14

Gain E vs B (hold-out): P=1.0909090909090908 F1=0.5133149678604226


## 4. Bieu do

![fig01_labels_curated](figures/fig01_labels_curated.png)

![fig02_labels_solidifi](figures/fig02_labels_solidifi.png)

![fig03_sft_train](figures/fig03_sft_train.png)

![fig04_keep_detectors](figures/fig04_keep_detectors.png)

![fig05_coverage](figures/fig05_coverage.png)

![fig06_prf_configs](figures/fig06_prf_configs.png)

![fig07_f1_by_family](figures/fig07_f1_by_family.png)

![fig08_invent](figures/fig08_invent.png)

![fig09_gain](figures/fig09_gain.png)

![fig10_ablation](figures/fig10_ablation.png)

![fig11_train_loss](figures/fig11_train_loss.png)

![fig12_tp_fp_fn](figures/fig12_tp_fp_fn.png)

![fig13_keep_rate](figures/fig13_keep_rate.png)

![fig14_confusion](figures/fig14_confusion.png)

![fig15_absent_share](figures/fig15_absent_share.png)

![fig16_holdout](figures/fig16_holdout.png)

![fig17_eval_loss](figures/fig17_eval_loss.png)

![fig18_holdout_f1](figures/fig18_holdout_f1.png)

### Cho so that (khung da ve)

- `fig17_eval_loss`: cv (or preset strict)

