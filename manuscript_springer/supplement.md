% Supplementary Information. Built by build_springer.py.
@title Supplementary Information for: Duplicate Leakage, Class-Weighted Stacking and Safe Explanations for Maternal Risk Prediction from Vital Signs: A Reproduction Study
@authors Lakshya Singh, Bhuwan Bhaskar, Dinesh Tiwari*
@corr *Corresponding author: dinesh.tiwari@galgotiasuniversity.edu.in

# Notes on methods

## Order of the analyses

The analyses were run in this order. (1) Reproduction of the published results and the duplicate audit. (2) The initial leakage-safe 10-fold analysis of the class-weighted reference, which was specified as the analysis model at this stage, and its evaluation on the related cohort. (3) The pre-specified model search (Supplementary Table {supp:ablation}), whose selection rule used only the initial split and no related-cohort data; it selected the ISS. (4) Evaluation of the ISS on the related cohort, where it discriminated less well than the reference. (5) Profile-grouped validation, repeated cross-validation with corrected tests, calibration, decision curves and the explanation analyses. (6) In response to review, the declared primary comparison against plain stacking, the published ensemble, logistic regression and clinical threshold rules on the same repeated folds, the stability analysis under the clinically normal background, uncertainty for the decision curves and the recalibration of the related-cohort predictions. No model, seed, split or selection rule was changed after step (3).

## Change in the tuning order of the ISS

The ISS combines nested tuning with removal of conflicting profiles from the training folds. In the first fit of the final ISS for the related cohort (step 4 above), hyperparameters were tuned after conflicting records had been removed. In the cross-validation of the model search, and in all later analyses, tuning is carried out before conflict removal, in the order used inside each outer training fold. The final related-cohort ISS was therefore refitted in the same order, so that the model evaluated on the cohort is the one evaluated by cross-validation. The earlier fit gave a high-risk AUC of 0.805 and a sensitivity of 0.633 (refitted model: 0.808 and 0.651), so the change does not affect the conclusion that the ISS discriminated less well than the reference (AUC 0.879).

## Random forest settings in the reproduction

In Table 2 of the main text, the random forest uses 179 trees with log2 features per split for the stratified split (the authors' notebook for that table) and the settings of the authors' base code for the random split. With the other setting the accuracies are 85.2% and 80.8%.

## Records with implausible values

Twenty-five of the 452 unique records have physiologically implausible values (one heart rate of 7 bpm, 24 ages of 10–12 years). Excluding them from training and testing while keeping the original folds gives the reference accuracy 0.729, macro-F1 0.668 and medium-risk recall 0.352 (all records: 0.726, 0.659 and 0.312); a new stratified split of the remaining 427 records gives 0.729, 0.668 and 0.343.

## Clinically constrained ordinal stacking

Clinically constrained ordinal stacking (CCOS) was an explanatory sensitivity analysis of how monotonicity constraints affect model scores and baseline-relative SHAP attributions. Age is represented by its distance from 20–34 years. Two cumulative tasks, y > low and y > medium [@frank2001], are modelled with XGBoost, CatBoost and histogram gradient boosting under monotonic-increase constraints; the logistic meta-learner has non-negative weights and class-balanced sample weights. The rule fixed before it was run was that CCOS would replace the reference only if at least 90% of clinically abnormal readings, and more than for the reference, received a positive P(high) attribution, and neither medium- nor high-risk recall was significantly lower under grouped cross-validation. CCOS raised the share of abnormal readings that push toward high risk from 57.3% to 82.7%, below the required 90%, and its medium-risk recall under grouped cross-validation was lower than that of the reference (0.268 versus 0.391), so it was not adopted. SHAP attribution signs remain baseline-dependent; a negative contribution can occur when an observation is below the chosen background, even for a clinically monotonic feature [@sundararajan2020].

## Pooled McNemar counts

Supplementary Table {supp:iss} also gives pooled McNemar counts [@dietterich1998] over all repeated test decisions. Because the same records are tested in every repetition, these counts are not independent and the p-values are descriptive only; inference uses the corrected tests [@nadeau2003].

# Supplementary tables

{{TABLE:iss}}

{{TABLE:ablation}}

{{TABLE:xai_full}}

{{TABLE:calib}}

{{TABLE:dca}}

{{TABLE:recal}}

{{TABLE:alltests}}

{{TABLE:normal}}

# Supplementary figures

{{FIG:dup}}

{{FIG:midfolds}}

{{FIG:faith}}

{{FIG:related}}

#* References
