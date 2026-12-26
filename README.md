# Duplicate Leakage and Explanation Instability in Maternal Health Risk Prediction: A Reproduction and Methodological Audit

Code, notebooks, both datasets and result files of the study by L. Singh, B. Bhaskar, D. Tiwari and V. C. Sharma
(Galgotias University, Greater Noida, India; 2026, not yet peer reviewed).

We reproduce the maternal-risk ensemble of Malde *et al.* (Future Internet 2025, 17, 190) on the UCI Maternal Health Risk dataset,
measure how duplicate records affect it, compare it with class-weighted stacking, and test how stable, faithful and safe its SHAP
explanations are.

**This is a methodological study, not a medical device. Do not use the models or explanation cards for clinical decisions.**

Archived release: https://doi.org/10.5281/zenodo.25651647 (Zenodo; this DOI always opens the latest archived version).

## What is in this folder
| Folder / file | Content |
|---|---|
| `paper/` | The current manuscript in two versions: `Journal_of_Medical_Systems/` (full version, Online Resource 1, TRIPOD+AI checklist) and `JBHI/` (8-page version, supplement, checklist) |
| `notebooks/` | The 17 notebooks, numbered in the order they are run (table below) |
| `dataset/` | UCI Maternal Health Risk dataset (1,014 records), unchanged; source in `SOURCE.md` |
| `external_data/` | Related cohort of Mojumdar *et al.* (Mendeley Data, 1,205 records), unchanged; source and cleaning steps in `SOURCE.md` |
| `base_paper_code/` | The original, unmodified notebooks of Malde *et al.* (CC0) |
| `reproduction/`, `analysis/`, `external_validation/`, `improvement/`, `clinical_constraints/` | Scripts called by notebooks 03-10 |
| `revision_experiments/` | Scripts called by notebooks 11-17 (one subfolder per experiment) |
| `reference_results/` | Our saved result files (folds, predictions, SHAP values, summary tables), used to compare your run and to skip the long notebooks |
| `figures/` | The figures of the papers (Figs. 1-3, Figs. S1-S4). Fig. 1 of the JBHI version was drawn in draw.io (`Fig1_JBHI_drawio.drawio`, image `.png`); Fig. 1 of the Journal of Medical Systems version is the same diagram drawn by code (`fig1_workflow_v2.png`). Fig. 2 of the JBHI version, the two explanation cards, was also drawn in draw.io (`Fig2_JBHI_drawio.drawio`, image `.png`); the card text comes from notebook 06 |
| `tools/` | Two helpers: copy the saved results into place, compare your results with them |
| `proposed/model/` | Notebook 05 saves the fitted reference model here |
| `requirements.txt` | Exact library versions (Python 3.12) |

The scripts read and write fixed folder paths, so keep this folder structure as it is.

## How to run
```
pip install -r requirements.txt
cd notebooks
jupyter notebook
```
Run the notebooks in order. Notebook 01 is a 5-minute first check. Notebooks 02, 11, 12 and 17 take hours; to skip them, run
`python tools/use_reference_results.py .` from the main folder, which puts the saved results in place, and then run notebook 16 to rebuild
the tables and figures. Notebooks 03-15 end by comparing your numbers with `reference_results/`. All seeds are fixed; very small
differences can still come from other CPUs or library builds. The notebooks also run in Google Colab (*File > Open notebook > GitHub*).

| Notebook | What it does | Needs | Run time |
|---|---|---|---|
| 01_base_paper_original_ensemble | Runs the authors' ensemble with 10-fold cross-validation; mean accuracy 87.8% (the published 87.2% on a single split is reproduced in notebook 04) | - | 5-10 min |
| 02_base_paper_original_tuning (optional) | The authors' hyper-parameter search (not used elsewhere) | - | 7 h |
| 03_reproduce_tables_2_3 | Reproduces Tables 2 and 3 of the base paper | - | 5-10 min |
| 04_duplicate_leakage | Accuracy before and after removing the 562 duplicates | - | 15-30 min |
| 05_proposed_model | Plain and class-weighted stacking on the 452 unique records; saves the reference model | - | 15-20 min |
| 06_medium_risk_and_explanations | Medium-risk detection, SHAP explanations, explanation cards and safety rule | 05 | 1 h |
| 07_profile_grouped_validation | Profile-grouped cross-validation (records with identical vital signs in one fold) | - | 35-45 min |
| 08_related_cohort | Evaluation on the 900-record related cohort | 05-07 | 10 min |
| 09_improvement_ablation | Pre-specified model search that selected the internally selected stack (ISS) | 05, 06 | 1.5 h |
| 10_clinically_constrained_model | Clinically constrained (monotonic) ordinal stack, CCOS | 05, 06 | 40 min |
| 11_ablation_and_grouped_iss | Ablation and the ISS under grouped cross-validation | - | 4.5 h |
| 12_repeated_cross_validation | 10 x 10 and 5 x 5 repeated cross-validation | - | 9.5 h |
| 13_calibration_and_decision_curves | Calibration and decision curves | - | 1 h |
| 14_shap_background_and_near_duplicates | SHAP background sensitivity; near duplicates in the related cohort | 05 | 20 min |
| 15_implausible_records | Sensitivity analysis without the 25 implausible records | - | 1 h |
| 16_tables_and_figures | Rebuilds the reporting tables, the code-drawn Fig. 1 and Figs. S1-S4 | 05 | 2 min |
| 17_primary_comparison_baselines_backgrounds | Declared primary comparison with corrected tests, baselines, tuned threshold, backgrounds; Fig. 3 | 12, 13 | 4.5 h |

Times are for an 8-core laptop; free Colab is 2-3 times slower.

## Main results
| Question | Result |
|---|---|
| Published ensemble, 10-fold CV accuracy | 87.8% with duplicates, 65.3% on the 452 unique records |
| Test records that also occur in training (published protocol) | 85.0% |
| Primary comparison: medium-risk recall, class-weighted minus plain stacking, 5 x 5 profile-grouped CV | +0.119 [0.023, 0.215], corrected p = 0.017 (Garg et al. protocol: +0.024, p = 0.395) |
| Tuned decision threshold | similar medium-risk recall, lower high-risk recall |
| Related cohort, 900 records (not an independent validation) | high-risk AUC 0.879 (reference), 0.808 (ISS), 0.893 (published ensemble) |
| SHAP explanations | stable and faithful for a random background, but a clinically normal background changes the three reasons on 84.7% of cards |

## Data
* UCI Maternal Health Risk dataset, M. Ahmed, doi: 10.24432/C5DP5D (CC BY 4.0).
* Maternal Health Risk Assessment Dataset, M. U. Mojumdar *et al.*, Mendeley Data, doi: 10.17632/p5w98dvbbk.1 (CC BY 4.0).

## Licence
Code: MIT (see `LICENSE`). The datasets and the base paper's code keep their original licences. The manuscripts in `paper/` are not
covered by the MIT licence; their copyright remains with the authors.

## Contact
Corresponding authors: Dinesh Tiwari (dineshtiwarimnnit@gmail.com) and Vikash Chandra Sharma (Vikash.cse.iu@gmail.com),
School of Artificial Intelligence, Galgotias University.
