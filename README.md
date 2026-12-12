# Fake Job Offer Detection

An explainable, leakage-aware end-semester project using the Employment Scam Aegean Dataset (EMSCAD). The English detector is a TF-IDF + scikit-learn model. Hindi, Marathi, and Hinglish checks are separate phrase rules and do not produce ML predictions.

## Current status

- The project code and tests are present.
- EMSCAD is not included. Download the public `fake_job_postings.csv` dataset and place it in `data/raw/` (see `data/raw/README.md`).
- No model metrics are claimed until `python -m src.train` completes on that dataset.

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

Metrics include fake-class precision, recall, F1, average precision, and confusion matrices. A validation-selected threshold is reported separately from the default 0.5 threshold; threshold selection never uses the test set.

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
