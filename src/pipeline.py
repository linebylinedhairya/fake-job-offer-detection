"""Leakage-aware EMSCAD preparation, training, and evaluation."""
from __future__ import annotations

import html
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, precision_recall_curve)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

TARGET_CANDIDATES = ("fraudulent", "label", "is_fake", "fake")
TEXT_FIELDS = ("title", "location", "department", "company_profile", "description",
               "requirements", "benefits", "employment_type", "required_experience",
               "required_education", "industry", "function")


def clean_text(value: object) -> str:
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URLTOKEN ", text, flags=re.I)
    text = re.sub(r"[\r\n\t]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_dataset(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    raw_rows = len(df)
    target = next((c for c in TARGET_CANDIDATES if c in df.columns), None)
    if target is None:
        raise ValueError(f"No target column found. Expected one of {TARGET_CANDIDATES}; got {list(df.columns)}")
    if target != "fraudulent":
        df = df.rename(columns={target: "fraudulent"})
    df["fraudulent"] = pd.to_numeric(df["fraudulent"], errors="coerce")
    df = df[df["fraudulent"].isin([0, 1])].copy()
    df["fraudulent"] = df["fraudulent"].astype(int)
    if not set(TEXT_FIELDS).intersection(df.columns):
        raise ValueError(f"No known EMSCAD text fields found. Columns: {list(df.columns)}")
    available = [c for c in TEXT_FIELDS if c in df]
    df["text"] = df[available].fillna("").astype(str).agg(" ".join, axis=1).map(clean_text)
    df = df[df["text"].str.len() > 0].copy()
    # Deduplicate by normalized concatenated text. If conflicting labels exist,
    # discard that text group rather than silently choosing a class.
    df["_key"] = df["text"].str.casefold().str.replace(r"\W+", " ", regex=True).str.strip()
    conflict = df.groupby("_key")["fraudulent"].nunique()
    conflicted_keys = set(conflict[conflict > 1].index)
    df = df[~df["_key"].isin(conflicted_keys)].drop_duplicates("_key", keep="first")
    result = df[["text", "fraudulent"]].reset_index(drop=True)
    result.attrs["raw_rows"] = raw_rows
    result.attrs["removed_rows"] = raw_rows - len(result)
    result.attrs["conflicting_text_groups"] = len(conflicted_keys)
    return result


def make_models() -> dict[str, Pipeline]:
    # Vectorizer is inside each pipeline, so each fit sees training text only.
    def model(estimator):
        return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                                    max_features=150_000,
                                                    sublinear_tf=True)),
                         ("model", estimator)])
    return {
        "Logistic Regression": model(LogisticRegression(max_iter=2000, random_state=42)),
        "Naive Bayes": model(MultinomialNB()),
        "Random Forest": model(RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                        n_jobs=-1, random_state=42,
                                                        min_samples_leaf=2)),
        "Logistic Regression (class weights)": model(LogisticRegression(max_iter=2000,
                                                    class_weight="balanced", random_state=42)),
    }


def _evaluate(name, estimator, x_train, y_train, x_test, y_test, x_val, y_val):
    estimator.fit(x_train, y_train)
    probs = estimator.predict_proba(x_test)[:, 1]
    val_probs = estimator.predict_proba(x_val)[:, 1]
    p, r, thresholds = precision_recall_curve(y_val, val_probs)
    f1 = 2 * p * r / (p + r + 1e-12)
    idx = int(f1[:-1].argmax()) if len(thresholds) else 0
    threshold = float(thresholds[idx]) if len(thresholds) else 0.5
    validation_f1 = float(f1[idx]) if len(f1) else 0.0
    predictions = probs >= threshold
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    report = classification_report(y_test, predictions, labels=[0, 1],
                                   target_names=["real", "fake"], output_dict=True,
                                   zero_division=0)
    return {"name": name, "estimator": estimator, "threshold": threshold,
            "validation_fake_f1": validation_f1,
            "fake_precision": report["fake"]["precision"],
            "fake_recall": report["fake"]["recall"],
            "fake_f1": report["fake"]["f1-score"],
            "average_precision": average_precision_score(y_test, probs),
            "confusion_matrix": cm.tolist(), "classification_report": report,
            "threshold_0_5_confusion_matrix": confusion_matrix(y_test, probs >= .5, labels=[0, 1]).tolist()}


def train_and_evaluate(csv_path: str | Path, artifact_dir: str | Path = "artifacts",
                       report_dir: str | Path = "reports/generated") -> dict:
    df = load_dataset(csv_path)
    if df["fraudulent"].nunique() != 2 or df["fraudulent"].value_counts().min() < 4:
        raise ValueError("Need at least four examples of each class after deduplication for stratified train/validation/test splits.")
    x_trainval, x_test, y_trainval, y_test = train_test_split(
        df.text, df.fraudulent, test_size=.20, random_state=42, stratify=df.fraudulent)
    x_train, x_val, y_train, y_val = train_test_split(
        x_trainval, y_trainval, test_size=.20, random_state=42, stratify=y_trainval)
    models = make_models()
    results = []
    for name, estimator in models.items():
        results.append(_evaluate(name, estimator, x_train, y_train, x_test, y_test, x_val, y_val))
    # Oversampling is limited to the training partition. Sparse text data uses
    # random duplication (rather than synthetic SMOTE vectors) for interpretability.
    train = pd.DataFrame({"text": x_train, "label": y_train}).reset_index(drop=True)
    counts = train.label.value_counts()
    majority = counts.idxmax()
    minority = counts.idxmin()
    extra = train[train.label == minority].sample(n=int(counts[majority] - counts[minority]),
                                                 replace=True, random_state=42)
    balanced = pd.concat([train, extra], ignore_index=True).sample(frac=1, random_state=42)
    over_model = clone(models["Logistic Regression"])
    results.append(_evaluate("Logistic Regression (random oversampling)", over_model,
                             balanced.text, balanced.label, x_test, y_test, x_val, y_val))
    out = Path(artifact_dir); out.mkdir(parents=True, exist_ok=True)
    rep = Path(report_dir); rep.mkdir(parents=True, exist_ok=True)
    # Select model using validation only; test metrics are reported for the
    # predeclared candidates, not used to choose the deployed artifact.
    best = max(results, key=lambda r: r["validation_fake_f1"])
    joblib.dump({"pipeline": best["estimator"], "threshold": best["threshold"],
                 "model_name": best["name"], "language": "English", "dataset": "EMSCAD"},
                out / "best_model.joblib")
    serial = [{k: v for k, v in r.items() if k != "estimator"} for r in results]
    # Include provenance and split counts; no row-level user or dataset text.
    summary = {"raw_rows": int(df.attrs.get("raw_rows", len(df))),
               "rows_after_deduplication": len(df),
               "rows_removed_invalid_empty_conflicting_or_duplicate": int(df.attrs.get("removed_rows", 0)),
               "conflicting_text_groups_removed": int(df.attrs.get("conflicting_text_groups", 0)),
               "class_counts_after_deduplication": {str(k): int(v) for k, v in df.fraudulent.value_counts().items()},
               "test_rows": len(x_test), "validation_rows": len(x_val), "results": serial,
               "selected_model_by_validation_fake_f1": best["name"],
               "warning": "Test metrics are shown for each predeclared experiment. The saved model is selected using validation fake F1, never test results."}
    import json
    (rep / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
