# IEEE-style report scaffold (complete before submission)

> Replace every bracketed item with verified information from your own work. Do not invent scores, sample counts, citations, or claims. Transfer this content into the official IEEE conference template required by your department.

## Title
Explainable Fake Job Posting Detection with Duplicate-Aware Evaluation

## Authors and affiliations
[Student name(s), department, institution, contact]

## Abstract
[Problem and motivation.] [Dataset source/version and post-deduplication sample counts.] [Split and models.] [Report measured fake-class precision, recall, F1, and limitations.] [Do not write this until experiments are complete.]

## Index Terms
Employment scam detection, text classification, TF-IDF, class imbalance, explainable machine learning

## I. Introduction
[Context, harms, problem statement, objectives, and bounded contributions. Avoid novelty claims until literature review verifies them.]

## II. Related Work
[Summarize verified primary papers, datasets, methods, and results. Distinguish results that use different splits or preprocessing. Add numbered IEEE citations only after checking the original sources.]

## III. Dataset and Method
### A. Dataset
[Exact dataset release, source URL, retrieval date, license/terms, schema, original counts, class counts.]
### B. Preprocessing and leakage controls
[Text fields, cleaning, duplicate definition, conflicting labels, counts removed, split seed and proportions.]
### C. Features and classifiers
[TF-IDF settings; Logistic Regression; Multinomial Naive Bayes; Random Forest; version details.]
### D. Imbalance experiments
[Unbalanced baseline, class weights, training-only random oversampling. Explain why the held-out sets remain untouched.]
### E. Decision threshold and warning rules
[Validation threshold selection and explicitly separate rule-based indicators. Multilingual phrase rules are not language understanding.]

## IV. Results
[Insert measured results table from reports/generated/evaluation.json. Include fake precision/recall/F1, average precision, confusion matrices, and counts. Discuss false positives and false negatives. Do not use accuracy alone.]

## V. Discussion and Limitations
[Interpret results without causal overclaiming. EMSCAD is historical and English-language; in-domain scores do not validate current scams, Indian scams, or multilingual model capability. Rule-based warnings can miss paraphrases and may flag legitimate text.]

## VI. Conclusion and Future Work
[Conclusions supported by results. Future work may include carefully collected consented current examples, external validation, richer multilingual data, and calibration.]

## References
[Add only sources verified from the original publication or authoritative publisher record; format to IEEE style. The EMSCAD source paper must be verified and cited here.]
