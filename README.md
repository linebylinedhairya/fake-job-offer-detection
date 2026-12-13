# Fake Job Offer Detection

An explainable, leakage-aware end-semester project using the Employment Scam Aegean Dataset (EMSCAD). The English detector is a TF-IDF + scikit-learn model. Hindi, Marathi, and Hinglish checks are separate phrase rules and do not produce ML predictions.

## Current status

- EMSCAD v1 was downloaded from the linked public Kaggle release and is kept locally at `data/raw/fake_job_postings.csv`; the raw CSV is not committed.
- After normalized exact-text duplicate removal, 17,472 of 17,880 rows remained (16,617 real, 855 fake; 408 removed, no conflicting-text groups).
- The Streamlit demo is deployed at https://fake-job-offer-detection-jshr8elbdniumzu4imoryw.streamlit.app/ .
- The saved model is selected by validation fake-class F1; test metrics below are held-out results and were not used to select the saved model.
- The public repo contains the trained 7.7 MB model artifact and evaluation summary, but not the raw CSV.

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Python 3.12 is recommended for broad package compatibility. Python 3.14 is installed on the original machine; if a dependency wheel is unavailable, use Python 3.12 rather than claiming setup succeeded.

## Dataset

Obtain EMSCAD from the source linked in `data/raw/README.md`, check the dataset license/terms, then put `fake_job_postings.csv` in `data/raw/`. Never commit the dataset unless its terms explicitly allow redistribution.

## Train and evaluate

```powershell
python -m src.train --data data/raw/fake_job_postings.csv
```

The pipeline canonicalizes and removes exact duplicate postings before a stratified holdout split, fits TF-IDF only on training data, and evaluates Logistic Regression, Multinomial Naive Bayes, and Random Forest. It compares ordinary training, class-weighted Logistic Regression, and random oversampling of the training partition only. The test partition remains untouched. Outputs are saved under `artifacts/` and `reports/generated/`.

### Generated synthetic job-posting experiment

`src/generate_synthetic.py` creates a reproducible, balanced set of fictional job postings with scam and legitimate scenarios. These examples are supplementary and template-generated; they are not real-world evidence and do not replace EMSCAD. Generate them with:

```powershell
python -m src.generate_synthetic --per-class 800
```

To train with generated examples, use `src.tune` with `--synthetic-data data/synthetic/job_postings.csv`. The script first makes the fixed stratified EMSCAD train/validation/test split, then appends a capped number of generated examples to training only. Validation and test remain EMSCAD-only. Exact generated duplicates of any EMSCAD row are filtered. Compare the report's held-out metrics with the non-augmented run; keep the augmented model only if validation selection and held-out results justify it.

```powershell
python -m src.tune --synthetic-data data/synthetic/job_postings.csv `
  --synthetic-per-class 400 --word-iterations 32 --char-iterations 16 `
  --folds 4 --reports reports/generated/synthetic
```

Metrics include fake-class precision, recall, F1, average precision, and confusion matrices. A validation-selected threshold is reported separately from the default 0.5 threshold; threshold selection never uses the test set.

### Measured held-out results

After de-duplication, the fixed stratified split used 11,181 training, 2,796 validation, and 3,495 test rows. The table reports fake-class metrics at each model's validation-selected threshold. Confusion matrices use `[[true real, false fake], [missed fake, detected fake]]`.

| Experiment | Fake precision | Fake recall | Fake F1 | Average precision | Confusion matrix |
|---|---:|---:|---:|---:|---|
| Logistic Regression | 0.818 | 0.813 | 0.815 | 0.879 | `[[3293, 31], [32, 139]]` |
| Naive Bayes | 0.425 | 0.480 | 0.451 | 0.404 | `[[3213, 111], [89, 82]]` |
| Random Forest | 0.835 | 0.708 | 0.766 | 0.842 | `[[3300, 24], [50, 121]]` |
| Logistic Regression (class weights) | 0.931 | 0.784 | 0.851 | 0.897 | `[[3314, 10], [37, 134]]` |
| Logistic Regression (random oversampling) | 0.856 | 0.836 | 0.846 | 0.901 | `[[3300, 24], [28, 143]]` |

Validation selected the random-oversampling Logistic Regression model for the saved artifact. Its held-out test result is 0.856 precision, 0.836 recall, and 0.846 F1 for the fake class. This is one EMSCAD split, not evidence of current or multilingual scam detection. Reproduce the run with the command above; the full output is in `reports/evaluation.json`.

## Run the app

```powershell
streamlit run app.py
```

The English ML page is enabled only after a trained artifact exists. The multilingual phrase checker is labelled as rules-only. The practice simulation uses fictional scenarios and fixed choices; it does not send messages or collect personal information.

## Tests

```powershell
python -m pytest
```

## Project structure

See `docs/IEEE_REPORT_SCAFFOLD.md` for the IEEE-style paper outline and `docs/METHODOLOGY.md` for methodological notes. Complete citations and all result tables from your own run before submission.

## Limitations

EMSCAD is historical English-language data. In-domain test performance does not establish current scam detection or Hindi/Marathi language understanding. Rule hits are signals for user awareness, not proof of fraud; no rule hits do not mean an offer is safe.

