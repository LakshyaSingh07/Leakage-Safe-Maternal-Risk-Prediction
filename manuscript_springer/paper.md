% Source of the Springer-format manuscript. Built by build_springer.py; {v:key} values come from the result files.
@title Duplicate Leakage, Class-Weighted Stacking and Safe Explanations for Maternal Risk Prediction from Vital Signs: A Reproduction Study
@authors Lakshya Singh^1^, Bhuwan Bhaskar^1^, Dinesh Tiwari^1*^
@affil ^1^Department of Computer Science and Engineering, Galgotias University, Greater Noida, Uttar Pradesh, India
@corr *Corresponding author: Dinesh Tiwari, dinesh.tiwari@galgotiasuniversity.edu.in
@emails Contributing authors: lakshya.23scse1180209@galgotiasuniversity.ac.in; bhuwan.23scse1180459@galgotiasuniversity.ac.in
@abstract Background|The UCI Maternal Health Risk dataset is widely used to predict maternal risk from six vital signs, and published accuracies of 84–90% are common. An independent audit has reported duplicate records and conflicting labels in this benchmark.
@abstract Methods|We reproduced a published random forest–XGBoost–CatBoost ensemble, quantified duplicate leakage, and compared the published probability average, plain stacking, a class-weighted stacking reference, logistic regression and two clinical threshold rules on the 452 unique records with repeated row-level and profile-grouped cross-validation and Nadeau–Bengio corrected tests. We also assessed calibration, decision curves, a related 900-record cohort and the stability, faithfulness and background dependence of SHAP explanations for patient-facing cards.
@abstract Results|The published 87.2% accuracy was reproduced. Removing duplicates lowered 10-fold ensemble accuracy from {v:acc_orig_ens}% to {v:acc_dedup_ens}% and medium-risk recall from {v:mid_orig_ens} to {v:mid_dedup_ens}. Under repeated profile-grouped cross-validation, the primary endpoint, class weighting raised medium-risk recall over plain stacking by {v:abs_c1_g_plain_mid}; under the protocol of the independent audit the gain was {v:abs_c1_garg_plain_mid}. A tuned decision threshold matched this gain but lowered high-risk recall. An internally selected stack showed no robust advantage. SHAP explanations were stable and faithful for a fixed random background, but a clinically normal background changed the three reported reasons on {v:bg_normal_share}% of cards.
@abstract Conclusions|Duplicate leakage explains most of the reported performance on this benchmark. Leakage-aware evaluation and background-aware testing of explanations should precede any claim of clinical usefulness; neither model is ready for deployment.
@keywords Maternal health; Data leakage; Stacking ensemble; Class imbalance; Explainable artificial intelligence; Reproducibility

# Introduction

Maternal mortality remains a major global health problem. The World Health Organization estimates that about 260,000 women died from pregnancy-related causes in 2023, most of them in low- and middle-income countries and from preventable conditions [@who2025]. Routine visits in rural clinics often record only a few measurements, such as blood pressure, blood glucose, body temperature and heart rate [@malde2025]. Hypertension in pregnancy is defined as systolic pressure ≥140 mmHg or diastolic pressure ≥90 mmHg on two occasions at least 4 hours apart after 20 weeks of gestation [@acog2020]. Machine-learning (ML) models that turn such measurements into a risk category could support screening and mobile-health tools.

The public UCI Maternal Health Risk dataset [@uci], collected in rural Bangladesh through an IoT-based monitoring system [@ahmed2020], is the usual benchmark for this task, and studies on it typically report accuracies of 84–90% [@malde2025; @mondal2023; @pavagada2025; @verma2026; @uddin2025]. Malde et al. [@malde2025] compared seven classifiers and reported 87.2% accuracy for an ensemble of random forest, XGBoost and CatBoost. Because their data and code are public [@maldecode], their study can be reproduced in full.

An independent duplicate-aware re-evaluation has reported 562 duplicates and 35 conflicting vital-sign profiles in this dataset [@garg2026]. We therefore ask three audit questions: how much duplicate leakage contributes to the published result, whether the reported weighted probability average is true stacking [@wolpert1992], and whether a class-weighted decision layer improves the identification of records assigned to the medium-risk category when it is tested with the corrected repeated cross-validation that such claims require.

The contributions of this reproduction study are:

- an exact reproduction of the published implementation, with the duplicate leakage of the published protocol quantified;
- a comparison of the published probability average, plain stacking and a class-weighted stacking reference, which was specified as the analysis model before any further model search, against logistic regression and two clinical threshold rules, under repeated row-level and profile-grouped cross-validation with corrected tests;
- an evaluation of the stability, faithfulness and background dependence of SHAP explanations for patient-facing cards, with a communication-safety rule that does not alter model predictions;
- secondary, exploratory analyses: an internally selected stack (ISS) from a pre-specified model search, a related-cohort comparison, calibration and decision curves, all reported with their limitations.

# Related work

## Maternal risk prediction from vital signs

Ahmed et al. [@ahmed2020] collected the Maternal Health Risk data from hospitals, community clinics and maternal health-care centres and classified risk with a logistic model tree. Mondal et al. [@mondal2023] embedded an ML risk model in an Internet of Medical Things (IoMT) framework, Pavagada and Vemuri [@pavagada2025] compared several classical algorithms, and Verma et al. [@verma2026] addressed class imbalance with oversampling. Uddin and Karim [@uddin2025] evaluated nine models with 5-fold cross-validation and reported 89.1% accuracy for random forest, with blood sugar as the strongest predictor. Malde et al. [@malde2025] compared logistic regression/naive Bayes, support vector machines, gradient boosting, decision trees, random forest [@breiman2001], XGBoost [@chen2016] and CatBoost [@prokhorenkova2018] under random and stratified 80/20 splits.

Studies with richer clinical data show that repeated measurements improve the prediction of hypertensive disorders. Examples are longitudinal models updated during pregnancy [@sandstrom2021; @li2022], interpretable models at several gestational time points [@eberhard2025], models built on multiple visits of nulliparous women [@lin2024], and ML on routine electronic health records [@maric2020]. These approaches need hospital records that are not available in the low-resource settings considered here.

## Explainable prediction

SHAP [@lundberg2017] attributes a prediction to the input features with Shapley values, and LIME [@ribeiro2016] fits a local surrogate model. A systematic review found that most preeclampsia prediction models offer little explanation [@ranjbar2024]. Saleh et al. [@saleh2024] combined IoMT monitoring with an explainable deep-learning model, and Yesmin et al. [@yesmin2026], in a preprint, combined fuzzy rules with XGBoost and SHAP on the UCI data and asked 14 healthcare professionals to rate the explanations. Those explanations were designed for clinicians, not patients. Post-hoc explanations can also mislead in high-stakes use [@rudin2019], so their faithfulness should be tested [@hooker2019].

## Evaluation practice

Data leakage from the training set to the test set [@kaufman2012] contributes to irreproducibility in ML research [@kapoor2023]. Model selection on the same data used for assessment creates optimistic bias [@varma2006; @cawley2010], and repeated cross-validation requires dependence-aware inference [@nadeau2003]. Reporting guidance for clinical prediction models [@collins2024] and for ML-based science [@kapoor2024] asks for transparent data handling, and prediction models often lose performance in new populations [@snell2020]. Garg et al. [@garg2026] audited this dataset, identified 562 duplicate rows and 35 conflicting vital-sign profiles, and showed that duplicate-aware validation changes results. Table @tab:comp compares our study with the closest work; we use [@garg2026] and the preprint [@yesmin2026] only for the points listed there.

{{TABLE:comp}}

# Materials and methods

Fig. @fig:workflow gives an overview of the study.

{{FIG:workflow}}

## Datasets

**Development data.** The UCI Maternal Health Risk dataset [@uci] contains 1,014 records with six inputs: age (years), systolic and diastolic blood pressure (mmHg), blood sugar (mmol/L; multiply by 18 for mg/dL), body temperature (°F; °C = (°F − 32)/1.8) and heart rate (bpm). The target is an assigned low- (406), medium- (336) or high-risk (272) category; it is not a verified clinical outcome. The dataset documentation describes the label as a predicted risk level based on the recorded variables and does not state who assigned it or by what rule [@uci]; the label may therefore depend partly on the same six inputs. Gestational age is not recorded, and each record is a single visit. Of the records, 562 are exact duplicates, leaving 452 unique rows (234 low, 106 medium and 112 high). Among these, 71 records form 35 groups with identical vital signs but different assigned categories; no model can classify every member of such a group correctly. Screening for physiologically implausible values (heart rate below 40 bpm or age below 13 years) flagged 25 of the 452 unique records: one with a heart rate of 7 bpm and 24 aged 10–12 years. They were kept in all main analyses; a sensitivity analysis without them is reported in Section 4.3.

**Related-cohort data.** The Maternal Health Risk Assessment Dataset of Mojumdar et al. [@mojumdar2024; @mojumdar2025] was collected at General Hospital, Kurigram, Bangladesh. After documented cleaning and removal of 163 exact vital-sign matches to UCI, 900 binary-labelled records remained (398 high and 502 low). A tolerance screen (age ±1 year, systolic and diastolic pressure ±2 mmHg, blood sugar ±1 mmol/L, body temperature ±1 °F and heart rate ±2 bpm) found 70 near duplicates of UCI records. We report results before and after their removal; this cohort is not an independent external population.

## Reproduction of the base paper

The authors' notebooks [@maldecode] were run unchanged except for two compatibility fixes (a renamed plotting argument and the column names). All models in Tables 2 (random 80/20 split) and 3 (stratified 80/20 split) of [@malde2025] were re-run with the authors' settings; models whose code was not released used scikit-learn defaults. The stratified split uses the authors' seed. For the random split, a search over seeds showed that only random_state = 42 reproduces the published values of the deterministic models.

## Validation protocols

All exact duplicate rows were removed before the principal analyses on the 452 unique records. The initial analysis used one stratified 10-fold cross-validation; stacking meta-learners used five-fold out-of-fold probabilities within each outer training fold. Because one split is not enough for inference, all comparisons were repeated with 10 × 10 row-level stratified cross-validation and 5 × 5 profile-grouped stratified cross-validation, in which all records with identical vital signs stay in the same fold, including inside the inner folds. We also used the grouped protocol of Garg et al. [@garg2026] on all 1,014 rows (five folds, three seeds). The original 1,014-row row-level analysis is used only to reproduce the published protocol.

## Models

**Base learners and published ensemble.** The three base learners keep the settings of the authors' ensemble notebook: CatBoost (1,111 iterations, learning rate 0.02778, depth 10), XGBoost (maximum depth 10) and random forest (205 trees, at most 8 leaf nodes, depth 14, √d features per split). The published ensemble averages the class probabilities p~m~(x) of the three models with weights proportional to their training accuracy a~m~:

{{EQ:1}}

Because the deep CatBoost and XGBoost models fit the training folds almost perfectly, these weights are nearly equal and carry little information about generalisation.

**Plain stacking and the class-weighted reference.** In true stacking [@wolpert1992], the nine out-of-fold class probabilities of the three base models form a meta-feature vector z(x), on which a multinomial logistic-regression meta-learner is trained. Plain stacking uses no class weights. The class-weighted reference counters under-detection of the medium-risk category [@he2009] by weighting each class k inversely to its training-fold frequency,

{{EQ:2}}

where n is the number of training records, K = 3 and n~k~ the number of records of class k, and minimises the weighted cross-entropy

{{EQ:3}}

No weighting is applied to the base models, so that the effect of the decision layer is isolated. The class-weighted reference was specified as the analysis model before any further model search; all explanations are computed for it.

**Simple baselines.** Because the labels may be derived from the same six inputs, we added multinomial logistic regression on standardised inputs, with and without balanced class weights, and two clinical threshold rules that need no fitting. Rule A assigns high risk if systolic pressure ≥140 mmHg, diastolic pressure ≥90 mmHg, blood sugar ≥7.8 mmol/L or temperature ≥100.4 °F, and low risk otherwise. Rule B counts these four criteria and assigns low (none), medium (one) or high risk (two or more). To test whether class weighting does more than move the decision threshold, plain stacking was also given a tuned medium-risk threshold: P(medium) was multiplied by a factor chosen inside each outer training fold, on out-of-fold meta predictions over the same inner folds, to maximise macro-F1 (grid 0.8–3.0 in steps of 0.1).

**Internally selected stack (secondary).** A pre-specified model search asked whether nested tuning, engineered clinical features, a six-model stack, sigmoid calibration [@platt1999] or removal of conflicting profiles from training folds could improve the reference. The rule fixed before the search selected the variant with the highest mean macro-F1 among those whose mean high-risk recall was not lower than the reference in the initial split. The selected variant, the ISS, combines tuning, engineered features, six base models and conflict removal; it is reported as an exploratory secondary analysis, and the full ablation is given in Supplementary Table {supp:ablation}.

## Explanations and safety rule

For the class-weighted reference, exact interventional SHAP values [@lundberg2017] for P(high) were computed from all 2^6^ = 64 feature subsets using a background of 50 randomly sampled records. The three largest absolute contributions were turned into plain-language statements with the observed value, a configurable clinical reference range and the direction of the attribution. The hypertension limits follow [@acog2020]; the limits for blood sugar (7.8 mmol/L), temperature (100.4 °F), heart rate (100 bpm) and age (under 20 or 35 and over) are configurable defaults, not diagnostic criteria. When an abnormal reading has a negative attribution, the mother-facing card replaces the directional sentence with a prompt to discuss the reading with a clinician and keeps the attribution for clinician review; predictions and attributions are not changed. Cards show assigned-risk categories only; uncalibrated percentages are not shown (Fig. @fig:cards).

**Evaluation of the explanations.** Stability was assessed across the ten outer-fold models of the initial split (global-ranking Kendall τ, top-three Jaccard similarity, agreement on the first reason). Background sensitivity compared the 50-record background with 100 random records, all 452 records, and a clinically normal background: all 40 unique records with age 20–34 years, systolic pressure <120 mmHg, diastolic pressure <80 mmHg, blood sugar <7.8 mmol/L, temperature <100.4 °F and heart rate ≤100 bpm. Stability was computed for the random and the clinically normal backgrounds. To separate the effect of the number of reference profiles from that of their composition, the clinically normal background was also enlarged with the 194 related-cohort records that meet the same criteria (234 records), and 40 records were drawn at random from this enlarged set. Faithfulness masked the top 1, 2 or 3 features and compared the change in P(high) with 50 random-feature draws per record [@hooker2019].

## Related cohort, calibration and decision curves

All models were trained on UCI data only. For the binary related cohort, P(high) was used for the AUC and a record was counted as high when that class had the largest probability. We report the Brier score and the intercept and slope of logistic recalibration of P(high) [@vancalster2019; @steyerberg2019], and, because the cohort has a much higher prevalence of high risk, the results after intercept-only recalibration to its prevalence; this update uses the cohort's own outcomes and is therefore optimistic. For referral of medium- or high-risk women (score P(medium) + P(high)), decision curves [@vickers2006] report the net benefit TP/n − (FP/n)·t/(1 − t) for thresholds t from 0.05 to 0.40, with 95% bootstrap intervals [@efron1993] (2,000 record resamples) for the initial split and the range over repetitions for 10 × 10 cross-validation, together with the number of referrals per 100 women. The order of events was as follows. The reference had been evaluated on the related cohort before the model search; the ISS was then selected by the internal rule, performed worse on the cohort and was not adopted; the repeated cross-validation reported here was run afterwards.

## Statistical analysis

The primary comparison was declared before the repeated analyses were run: medium-risk recall of the class-weighted reference versus plain stacking under 5 × 5 profile-grouped cross-validation. All other comparisons are secondary; their p-values are not adjusted for multiplicity and are interpreted descriptively, so only the primary comparison is confirmatory. For repeated cross-validation, differences are tested with the Nadeau–Bengio corrected resampled t-test [@nadeau2003] and reported with 95% confidence intervals; per-fold summaries of the initial split are descriptive. The error rate of safety-rule cards was compared with that of the other cards with Fisher's exact test, and faithfulness with the Wilcoxon signed-rank test [@wilcoxon1945]. Pooled McNemar counts [@dietterich1998] are given only in the Supplementary Information. Analyses used Python 3.12, scikit-learn 1.9.1 [@pedregosa2011], XGBoost 3.4.1, CatBoost 1.2.10 and SHAP 0.53.0. Reporting follows TRIPOD+AI [@collins2024]; the checklist is provided as supplementary material.

# Results

## Reproduction of the published results

The reproduction is close to exact (Table @tab:repro). For the random split, all nine per-class precision, recall and F1 values of naive Bayes, SVM, gradient boosting and random forest match the published values; the remaining differences come from models without a fixed seed and from the CatBoost row of Table 2 in [@malde2025], which repeats its Table 3 row. The weighted ensemble, with the configuration of the authors' ensemble notebook, achieves the published 87.2%. The authors' separate tuning notebook selects learning rate 0.0367 and depth 14, the values quoted in the text of [@malde2025]; we reproduced that search but use this configuration in no other analysis. In 10-fold cross-validation on the original data the ensemble reaches {v:acc_orig_ens} ± {v:acc_orig_ens_sd}%, and the corrected test gives no evidence that it exceeds XGBoost (difference {v:ens_xgb_diff} points, p = {v:ens_xgb_p}) or CatBoost ({v:ens_cat_diff} points, p = {v:ens_cat_p}).

{{TABLE:repro}}

## Effect of duplicate records

Under the published 10-fold protocol, {v:overlap_orig}% of the records in each test fold also occur in the corresponding training fold. After de-duplication the overlap falls to {v:overlap_dedup}%, all of it from records with identical vital signs and different labels. Ensemble accuracy falls from {v:acc_orig_ens}% to {v:acc_dedup_ens}% and medium-risk recall from {v:mid_orig_ens} to {v:mid_dedup_ens} (Table @tab:dup; Supplementary Fig. {supp:dup}). CatBoost and XGBoost, which reach about 93% training accuracy, lose more than 22 points, whereas the shallow random forest changes little ({v:acc_orig_rf}% to {v:acc_dedup_rf}%).

{{TABLE:dup}}

## Class-weighted stacking and medium-risk detection

In the initial split (Table @tab:single), the class-weighted reference raised medium-risk recall over plain stacking from {v:mid_plain} to {v:mid_ref} with unchanged high-risk recall (Supplementary Fig. {supp:midfolds}). Macro-AUC was almost the same ({v:auc_plain} and {v:auc_ref}) and low-risk recall fell from {v:low_plain} to {v:low_ref}, so the gain reflects a shift of the decision boundary toward the medium category, not better separation of the classes.

{{TABLE:single}}

Table @tab:corrected tests this result with corrected repeated cross-validation. For the primary comparison, 5 × 5 profile-grouped cross-validation, the reference had higher medium-risk recall than plain stacking ({v:c1_g_plain_mid}) with no loss of macro-F1 ({v:c1_g_plain_f1}) or high-risk recall ({v:c1_g_plain_high}). The gain was also present under 10 × 10 row-level cross-validation ({v:c1_r_plain_mid}) but not under the protocol of Garg et al. on all 1,014 rows ({v:c1_garg_plain_mid}). Against the published ensemble, the medium-risk-recall difference was {v:c1_g_pub_mid} under grouped and {v:c1_garg_pub_mid} under the Garg protocol.

A tuned threshold reproduced the medium-risk gain. Plain stacking with a medium-risk factor chosen inside each training fold (median {v:tuned_factor_g}, range {v:tuned_factor_range_g}, under grouped cross-validation) reached a medium-risk recall of {v:tuned_mid_g}, not significantly different from the reference ({v:c1_g_tuned_mid}; row-level {v:c1_r_tuned_mid}), with similar macro-F1 ({v:c1_g_tuned_f1}). The reference, however, kept a higher high-risk recall ({v:c1_g_tuned_high} under grouped and {v:c1_r_tuned_high} under row-level cross-validation). For medium-risk detection, class weighting is therefore largely equivalent to a tuned decision threshold; its advantage is that it obtains the gain without lowering high-risk recall.

{{TABLE:corrected}}

The simple baselines show what the stacked model adds. Rule B, which only counts abnormal readings, reached a similar medium-risk recall ({v:ruleB_mid_g} versus {v:ref_mid_g}; {v:c1_g_ruleB_mid}), but its macro-F1 ({v:c1_g_ruleB_f1}) and high-risk recall ({v:c1_g_ruleB_high}) were significantly lower. Class-weighted logistic regression behaved similarly ({v:c1_g_lrw_mid} for medium-risk recall; {v:c1_g_lrw_f1} for macro-F1). Rule A had a high-risk recall of {v:ruleA_high_g} but, by construction, a medium-risk recall of zero (Supplementary Table {supp:alltests}).

The ISS did not improve on the reference. In the initial split its medium-risk recall was {v:iss_mid_single} (Table @tab:single), but the corrected difference (reference minus ISS) was {v:c1_g_iss_mid} under grouped and {v:c1_r_iss_mid} under row-level repetition. Medium-risk recall remains moderate: of the 106 medium-risk records, 30 (28%) belong to profiles with identical vital signs and different labels, which limits the accuracy of any model to at most 92.0%. Excluding the 25 records with implausible values while keeping the original folds gives the reference accuracy {v:impl_acc}, macro-F1 {v:impl_f1} and medium-risk recall {v:impl_mid}.

## Robustness to profile-grouped validation

Table @tab:grouped separates the initial row-level result from the grouped evaluations. Under row-level splitting, the published ensemble is less accurate than the reference ({v:pub_acc_single} versus {v:ref_acc_single}), partly because a model that has memorised a training record misclassifies a test record with identical vital signs but a different assigned category. When such records stay in the same fold, the two have similar accuracy ({v:pub_acc_gu} versus {v:ref_acc_gu}), and the corrected tests in Table @tab:corrected decide the comparison. Model ranking is therefore sensitive to duplicate handling and to the validation unit.

{{TABLE:grouped}}

## Quality of the explanations

For a fixed random background, the explanations were stable (Table @tab:xai): blood sugar was the top-ranked feature in all ten fold models, the global rankings agreed closely (Kendall τ = {v:tau_rand}) and the first reason was the same in all ten models for {v:same1_rand}% of the records. They were also faithful: masking the top-ranked feature changed P(high) {v:faith_ratio} times as much as masking a random feature (Supplementary Fig. {supp:faith}). The choice of background, however, mattered: a clinically normal background changed the three reported reasons on {v:bg_normal_share}% of cards, compared with {v:bg_100_share}% for 100 random records and {v:bg_all_share}% for all 452 records. Under the clinically normal background the global ranking was as stable across folds as before (τ = {v:tau_norm}, blood sugar first in all ten models), but the reasons for individual records were less stable: the mean top-3 Jaccard similarity fell from {v:jac_rand} to {v:jac_norm}, and the first reason was the same in all ten models for only {v:same1_norm}% of records, compared with {v:same1_rand}% (Supplementary Table {supp:normal}). Enlarging the clinically normal background to 234 records did not restore this stability (first reason identical in all models for {v:same1_enl}% of records; top-3 Jaccard {v:jac_enl}), and 40 records drawn at random from the enlarged set behaved alike ({v:same1_d40}%; {v:jac_d40}). The lower stability therefore reflects the normal reference point, not the number of reference profiles, consistent with the dependence of Shapley attributions on the chosen baseline [@sundararajan2020]. With the enlarged background, {v:enl_abn}% of abnormal readings pushed toward high risk, and the three reasons differed from those of the random-background card on {v:enl_changed}% of cards.

{{TABLE:xai}}

The explanations agree with clinical knowledge only in part. Every reading of systolic hypertension (43 records) and fever (80 records) pushes toward high risk, but high blood sugar does so in only 62% of the affected records, diastolic hypertension in 43% and a higher-risk age in 41%, because many such readings belong to records assigned to the low- or medium-risk category. With the clinically normal background these shares rise to 81%, 74% and 54%. Without the safety rule, 69 of 1,356 sentences on 68 of the 452 cards (15.0%) would tell a mother that an abnormal value lowered her risk: 55 concern blood sugar, 12 age and 2 diastolic blood pressure. Cards changed by the rule were misclassified in 24 of 68 cases (35.3%), compared with 27.4% overall (Fisher's exact test against the other cards, p = 0.14), so the rule does not detect errors. Fig. @fig:cards shows two cards.

{{FIG:cards}}

## Related cohort, calibration and decision curves

On the related cohort (Table @tab:related), the reference had higher high-risk AUC than the ISS ({v:rel_auc_ref} versus {v:rel_auc_iss}), and the order persisted after removal of 70 near duplicates ({v:rel_auc_ref_nd} versus {v:rel_auc_iss_nd}). The published ensemble, trained as in [@malde2025], had a similar AUC ({v:rel_auc_pub}) and lower sensitivity ({v:rel_sens_pub}). Both stacked models underestimated high risk on this cohort: the mean P(high) was {v:rel_meanp_ref} against an observed proportion of {v:rel_prev} (calibration intercept {v:rel_int_ref} for the reference). After intercept-only recalibration, the reference's sensitivity at P(high) ≥ 0.5 rose from {v:rel_sens05_ref} to {v:recal_sens_ref}, while specificity fell from {v:rel_spec05_ref} to {v:recal_spec_ref} and the Brier score improved from 0.151 to {v:recal_brier_ref}; because this update uses the cohort's own outcomes, it is optimistic. Because the cohort result influenced which model was adopted, these values are not an unbiased external estimate.

{{TABLE:related}}

Internally, both models were reasonably calibrated for high risk (Fig. @fig:dca; Supplementary Table {supp:calib}). In the decision curve for referral, the reference gave no net benefit over referring all women at any threshold up to 0.35. At thresholds of 0.20 and below it referred {v:dca_ref_refer20} of every 100 women, that is, it acted like referring everyone. At 0.30, the ISS referred {v:dca_iss_refer30} per 100 and had a net benefit {v:dca_iss_gain30} above the best default strategy, but this came from one split. In 10 × 10 repeated cross-validation (Supplementary Table {supp:dca}), the reference again matched referring all women up to a threshold of 0.30, at which it still referred {v:rcv_ref_refer30} of every 100 women. Plain stacking, whose probabilities are not shifted toward the medium category, exceeded both default strategies from a threshold of 0.25: at 0.30 its net benefit was {v:rcv_plain_nb30} against {v:rcv_all30} for referring all, with {v:rcv_plain_refer30} referrals per 100. Class weighting therefore improves medium-risk recall at the default decision rule but makes the score less useful for threshold-based referral.

{{FIG:dca}}

# Discussion

The principal finding is that duplicate leakage explains most of the high performance reported under the published protocol, consistent with the independent audit of Garg et al. [@garg2026]. After exact-duplicate removal, the published ensemble falls from {v:acc_orig_ens}% to {v:acc_dedup_ens}% accuracy, and the medium-risk category remains hard to identify.

The class-weighted reference was specified first as the analysis model, and its advantage over plain stacking in medium-risk recall survives the declared primary test under repeated profile-grouped cross-validation. The advantage is modest, comes from moving the decision boundary toward the medium category rather than from better separation, and was not significant under the protocol of Garg et al. on the 1,014-row data, possibly because the many duplicate profiles change the class balance of each fold. A rule that simply counts abnormal readings reaches a similar medium-risk recall, and so does plain stacking with a decision threshold tuned for the medium category. The value of class weighting thus lies in a better balance of the three categories rather than in medium-risk detection alone: it matches the tuned threshold on medium-risk recall and macro-F1 while keeping a significantly higher high-risk recall, and it is clearly better than the counting rule on macro-F1 and high-risk recall. The ISS from the model search showed no robust advantage, which illustrates the optimism of internal selection.

Neither model is recommended for referral. In the decision curve, the reference behaves like referring every woman at low thresholds, which a service that weighs missed cases heavily would choose; the ISS shows some net benefit at thresholds near 0.30 in one split only. In repeated cross-validation, plain stacking had a higher net benefit than the reference at thresholds of 0.25 and above, because class weighting raises the predicted probability of medium risk for most women; the decision layer that best identifies the medium category is thus not the best referral score. A useful referral tool would need verified outcomes and a threshold chosen with clinicians.

The explanation analysis shows why background choice must be reported [@sundararajan2020]. The three reasons shown to a mother changed on {v:bg_normal_share}% of cards when the random background was replaced by clinically normal profiles. A clinically normal background answers the question a mother is likely to ask, namely how her readings differ from those of a healthy pregnancy, and it raises the share of abnormal readings that push toward high risk. It has a cost, however: the reasons for individual records varied more between refitted models (first reason identical in all models for {v:same1_norm}% of records, against {v:same1_rand}% with the random background), and enlarging the reference set from 40 to 234 records did not change this ({v:same1_enl}%). Measured against a healthy reference, several readings of the same woman deviate at once and their contributions are close, so their order is easily reversed by a refitted model. A clinically normal background is therefore the better choice in principle for mother-facing cards, but only in a form that does not depend on an unstable order. Possible forms, not tested here, are averaging the attributions over several refitted models or listing all abnormal readings without ranking them. The reference profiles should be chosen with clinicians, and until such a form has been shown to be stable, the cards are not deployable. The safety rule does not detect errors. Its first value is that a card never tells a mother that a hypertensive, febrile or hyperglycaemic reading lowered her risk; its second is that it marks the cards on which the model's reasoning contradicts clinical knowledge, which gives clinicians a short list of cases for audit of the model. It involves an ethical trade-off, because the withheld sentence is faithful to the model and reveals a weakness of it, so the attribution is kept for clinician review. Until clinicians have rated them, the cards remain a design illustration.

**Limitations.** The target is an assigned risk category of uncertain provenance, not a verified clinical outcome, and contradictory labels make label noise the main limitation. The data contain no gestational age and only one visit per woman, so they cannot capture the gestation-specific definition of hypertensive disorders or trends over pregnancy. Development data come from one region and include implausible measurements. The related cohort is binary, comes from the same country, contains near duplicates and influenced the adoption decision; it cannot validate medium-risk classification. Calibration and decision curves are internal or related-cohort checks, not evidence of clinical utility. The primary comparison was declared before the repeated analyses but after the initial split had been seen, and the study was not preregistered. The explanation cards were not evaluated by clinicians or patients; a rating study with obstetricians or midwives is future work. The system is a research prototype, is not ready for deployment and is not a medical device.

# Conclusion

We reproduced a published maternal-risk ensemble and confirmed that duplicate leakage materially inflates its reported performance. A class-weighted stacking reference improved medium-risk recall over plain stacking under the declared primary analysis, repeated profile-grouped cross-validation, but the gain is modest and not consistent across protocols. A tuned decision threshold reaches the same medium-risk recall at the cost of high-risk recall, and a simple counting rule reaches it at the cost of overall balance. SHAP explanations were stable and faithful for a fixed random background but depended strongly on the background chosen, and a clinically normal background gave less stable reasons for individual records, whatever its size. These findings support leakage-aware evaluation and background-aware testing of explanations; they do not establish the clinical readiness of either model.

#* Statements and declarations

**Funding.** The authors received no external funding for this research.

**Competing interests.** The authors declare no competing interests.

**Ethics approval and consent to participate.** This study used only publicly available, de-identified datasets and involved no new data collection or interaction with human participants. Ethical approval and informed consent were therefore not required.

**Data availability.** Both datasets are public [@uci; @mojumdar2024]. The base-paper code is available from its authors [@maldecode].

**Code availability.** Version-pinned requirements, notebooks, experiment scripts, result files and figures needed to reproduce this manuscript are available at https://github.com/LakshyaSingh07/Leakage-Safe-Maternal-Risk-Prediction. An archived release with a DOI will be deposited on Zenodo before publication.

**Author contributions (CRediT).** Lakshya Singh: Conceptualization, Methodology, Software, Formal analysis, Investigation, Data curation, Visualization, Writing – original draft. Bhuwan Bhaskar: Methodology, Software, Validation, Investigation, Data curation, Writing – review and editing. Dinesh Tiwari: Conceptualization, Methodology, Supervision, Project administration, Writing – review and editing. All authors read and approved the final manuscript.

**Use of generative AI.** Generative AI tools, including Claude (Anthropic), were used to support the design and implementation of the analysis code and the drafting and language editing of the manuscript. The authors reviewed and edited all output, re-ran and verified the analyses, and take full responsibility for the content of this work.

#* References
