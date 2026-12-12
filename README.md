# Duplicate Leakage, Class-Weighted Stacking and Safe Explanations for Maternal Risk Prediction from Vital Signs: A Reproduction Study

Code, data, notebooks and result files for the manuscript

> L. Singh, B. Bhaskar and D. Tiwari, "Duplicate Leakage, Class-Weighted Stacking and Safe Explanations for Maternal Risk Prediction from Vital Signs: A Reproduction Study", 2026 (not yet peer reviewed). Galgotias University, Greater Noida, India.
> [PDF](paper/Maternal_Risk_Reproduction_Study.pdf) · [Supplementary Information](paper/Maternal_Risk_Reproduction_Study_Supplementary_Information.pdf) · [TRIPOD+AI checklist](paper/TRIPOD_AI_checklist.docx)

We reproduce the maternal-risk ensemble of Malde *et al.* (Future Internet 2025, 17, 190) on the UCI Maternal Health Risk dataset, measure how duplicate records affect it, compare it
with class-weighted stacking, and test how stable, faithful and safe its SHAP explanations are.

**This is a methodological study, not a medical device. Do not use the models or explanation cards for clinical decisions.**

## Main results
| Question | Result |
|---|---|
| Published ensemble, 10-fold CV accuracy | 87.8% with duplicates, 65.3% on the 452 unique records |
| Test records that also occur in training (published protocol) | 85.0% |
| Class-weighted reference stack, 452 unique records | accuracy 0.726, macro-F1 0.659, medium-risk recall 0.312 (plain stacking: 0.180) in one 10-fold split |
| Primary comparison: medium-risk recall, reference minus plain stacking, 5 x 5 profile-grouped CV | +0.119 [0.023, 0.215], corrected p = 0.017 (Garg et al. protocol: +0.024, p = 0.395) |
| Clinical rule counting abnormal readings | similar medium-risk recall, but lower macro-F1 and high-risk recall than the reference |
| Internally selected stack (ISS) vs reference | medium-risk recall 0.385 in one 10-fold split, but no robust gain in repeated CV (corrected p = 0.112 row-level, 0.607 profile-grouped) |
| Related cohort, 900 records (not an independent validation) | high-risk AUC 0.879 (reference), 0.808 (ISS), 0.893 (published ensemble) |
| Internal decision curve | reference: no net benefit over referring all women up to a threshold of 0.35 (it refers all women at thresholds of 0.20 and below); neither model is recommended for referral |
| SHAP explanations | stable across folds (Kendall tau 0.93) and faithful, but a clinically normal background changes the three main reasons on 84.7% of cards |

## Quick check (no long run)
Python 3.12:
```
pip install -r requirements.txt
python tools/use_reference_results.py .
python -X utf8 revision_experiments/R6_dec4_reporting/verify_manuscript.py . manuscript/manuscript_final.docx
python -X utf8 manuscript_springer/verify_springer.py .
```
The first check compares the numbers of the 4 December version (Tables II-X and text) with the saved folds, predictions and SHAP values; expected last line: `checks passed: 313; failed: 0`.
The second recomputes the corrected tests of the current version and checks that every number in it occurs in the verified version or in the new result files; expected last line: `FAILURES: 0`.

## Notebooks
Run them from the `notebooks/` folder, or open them in Google Colab (*File > Open notebook > GitHub*); the first cell then downloads this repository and installs the library versions.
If Colab asks to restart the session after the installation, restart and run all cells again. Times are for an 8-core laptop; free Colab is 2-3 times slower.

| Notebook | Paper | Needs | Run time |
|---|---|---|---|
| 01_base_paper_original_ensemble | Sec. IV-A | - | 5-10 min |
| 02_base_paper_original_tuning (optional) | Sec. IV-A | - | 7 h |
| 03_reproduce_tables_2_3 | Table II | - | 5-10 min |
| 04_duplicate_leakage | Table III, base models in Table IV | - | 15-30 min |
| 05_proposed_model | Table IV (stacking rows); saves the reference model | - | 15-20 min |
| 06_medium_risk_and_explanations | Table IV, Sec. IV-E, Fig. 5 | 05 | 1 h |
| 07_profile_grouped_validation | Table VI (reference rows), Sec. IV-D | - | 35-45 min |
| 08_related_cohort | Table VIII (reference), Sec. IV-F | 05-07 | 10 min |
| 09_improvement_ablation | selection of the ISS, Sec. IV-F | 05, 06 | 1.5 h |
| 10_clinically_constrained_model | CCOS, Sec. IV-G | 05, 06 | 40 min |
| 11_ablation_and_grouped_iss | Tables IV (ISS), VI, IX | - | 4.5 h |
| 12_repeated_cross_validation | Table V | - | 9.5 h |
| 13_calibration_and_decision_curves | Tables VIII, X | - | 1 h |
| 14_shap_background_and_near_duplicates | Tables VII, VIII | 05 | 20 min |
| 15_implausible_records | Secs. III-A, IV-C | - | 1 h |
| 16_tables_and_figures | Figs. 1-4, 6, 7; number check | 05 | 2 min |
| 17_primary_comparison_baselines_backgrounds | Tables V-VIII, S5-S8, Fig. 3 | 12, 13 | 4.5 h |

Table, figure and section numbers in notebooks 01-16 refer to the 4 December version (`manuscript/`). In the current version (`paper/`):
Tables I-IV, VI and VIII keep their numbers; the old Table V is Table S1 (the new Table V holds the primary comparison); Table VII is condensed (full version: Table S3); Table IX is Table S2; Table X is Table S4;
Fig. 5 is Fig. 2; Fig. 7 is Fig. 3 (with bootstrap bands); Figs. 2, 3, 4 and 6 are Figs. S1-S4; the method subsections are renumbered (III-A to III-G); CCOS (IV-G) is in the Supplementary Information.

Notebooks 03-15 end by comparing your numbers with `reference_results/`. All seeds are fixed; very small differences can still come from other CPUs or library builds.

## Folders
| Folder | Content |
|---|---|
| `notebooks/` | the 17 notebooks above |
| `paper/`, `figures/` | current manuscript (IEEE format), Supplementary Information and TRIPOD+AI checklist (PDF, Word); figures |
| `manuscript/`, `manuscript_springer/` | 4 December version (checked by `verify_manuscript.py`); sources and build scripts of the current version |
| `dataset/`, `external_data/` | the two public datasets, unchanged (sources in `SOURCE.md`) |
| `analysis/`, `reproduction/`, `external_validation/`, `improvement/`, `clinical_constraints/` | scripts called by notebooks 03-10 |
| `revision_experiments/` | scripts called by notebooks 11-16 |
| `reference_results/` | our result files (folds, predictions, SHAP values, summary tables) |
| `base_paper_code/` | unmodified notebooks of Malde *et al.* (CC0) |
| `proposed/model/` | notebook 05 saves the fitted reference model here (not stored in the repository) |
| `tools/` | comparison helpers |

## Data
* UCI Maternal Health Risk dataset, M. Ahmed, doi: 10.24432/C5DP5D (CC BY 4.0).
* Maternal Health Risk Assessment Dataset, M. U. Mojumdar *et al.*, Mendeley Data, doi: 10.17632/p5w98dvbbk.1 (CC BY 4.0).

## Licence
Code: MIT (see `LICENSE`). The datasets and the base paper's code keep their original licences. The manuscript in `paper/` is not covered by the MIT licence; its copyright remains with the authors.

## Contact
Corresponding author: Dinesh Tiwari, Galgotias University (dinesh.tiwari@galgotiasuniversity.edu.in)
