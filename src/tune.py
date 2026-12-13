"""Longer, leakage-safe TF-IDF tuning for the EMSCAD offer-screening model.

All hyperparameter search and cross-validation run on the training partition.
The validation partition selects the final threshold/model; the test partition
is evaluated only once after that selection and never feeds model selection.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import FeatureUnion, Pipeline

from .pipeline import load_dataset


def make_pipeline(with_characters: bool) -> Pipeline:
    features = [
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                 max_features=150_000, sublinear_tf=True))
    ]
    if with_characters:
        features.append(
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                     min_df=3, max_features=120_000,
                                     sublinear_tf=True))
        )
    return Pipeline([
        ("features", FeatureUnion(features, n_jobs=1)),
        ("model", LogisticRegression(max_iter=2500, solver="liblinear",
                                      random_state=42)),
    ])


def parameter_space(with_characters: bool) -> dict:
    params = {
        "features__word__ngram_range": [(1, 1), (1, 2), (1, 3)],
        "features__word__min_df": [1, 2, 3, 5],
        "features__word__max_features": [100_000, 150_000, 200_000],
        "features__word__sublinear_tf": [True, False],
        "model__C": loguniform(0.04, 30),
        "model__class_weight": [None, "balanced"],
    }
    if with_characters:
        params.update({
            "features__word__ngram_range": [(1, 1), (1, 2)],
            "features__word__min_df": [2, 3, 5],
            "features__word__max_features": [100_000, 180_000],
            "features__char__ngram_range": [(2, 5), (3, 5), (3, 6)],
            "features__char__min_df": [2, 3, 5],
            "features__char__max_features": [80_000, 120_000, 180_000],
        })
    return params


def tuned_threshold(y_true, probabilities) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if not len(thresholds):
        threshold = .5
        return threshold, float(f1_score(y_true, probabilities >= threshold, zero_division=0))
    scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best = int(np.argmax(scores))
    return float(thresholds[best]), float(scores[best])


def augment_training_data(x_train, y_train, synthetic, all_emscad, per_class, seed):
    """Append balanced generated examples to training after filtering EMSCAD overlaps."""
    counts = {"real": 0, "fake": 0, "filtered_as_emscad_duplicates": 0}
    if per_class <= 0:
        return x_train.copy(), y_train.copy(), counts
    base_keys = set(all_emscad.text.str.casefold().str.replace(r"\W+", " ", regex=True).str.strip())
    synthetic_keys = synthetic.text.str.casefold().str.replace(r"\W+", " ", regex=True).str.strip()
    overlap = synthetic_keys.isin(base_keys)
    counts["filtered_as_emscad_duplicates"] = int(overlap.sum())
    clean_synthetic = synthetic.loc[~overlap]
    pieces = []
    for label, class_name in ((0, "real"), (1, "fake")):
        class_rows = clean_synthetic[clean_synthetic.fraudulent == label]
        selected = class_rows.sample(n=min(per_class, len(class_rows)), random_state=seed + label)
        counts[class_name] = len(selected)
        pieces.append(selected)
    selected_synthetic = pd.concat(pieces, ignore_index=True)
    x_aug = pd.concat([x_train.reset_index(drop=True), selected_synthetic.text], ignore_index=True)
    y_aug = pd.concat([y_train.reset_index(drop=True), selected_synthetic.fraudulent], ignore_index=True)
    return x_aug, y_aug, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/fake_job_postings.csv")
    parser.add_argument("--synthetic-data", default=None,
                        help="Optional generated job-posting CSV; appended only to training rows after the EMSCAD split.")
    parser.add_argument("--synthetic-per-class", type=int, default=400,
                        help="Maximum generated fake and legitimate rows added to training (0 disables augmentation).")
    parser.add_argument("--word-iterations", type=int, default=72)
    parser.add_argument("--char-iterations", type=int, default=28)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--reports", default="reports/generated")
    args = parser.parse_args()
    if min(args.word_iterations, args.char_iterations, args.folds) < 1 or args.synthetic_per_class < 0:
        parser.error("iterations and folds must be positive; synthetic-per-class cannot be negative")

    data_path = Path(args.data)
    artifact_path = Path(args.artifacts) / "best_model.joblib"
    report_dir = Path(args.reports)
    report_dir.mkdir(parents=True, exist_ok=True)
    progress_path = report_dir / "tuning_progress.json"

    print(f"Loading and de-duplicating {data_path}…", flush=True)
    df = load_dataset(data_path)
    x_trainval, x_test, y_trainval, y_test = train_test_split(
        df.text, df.fraudulent, test_size=.20, random_state=args.seed,
        stratify=df.fraudulent)
    x_train, x_val, y_train, y_val = train_test_split(
        x_trainval, y_trainval, test_size=.20, random_state=args.seed,
        stratify=y_trainval)
    x_search, y_search = x_train.copy(), y_train.copy()
    synthetic_counts = {"real": 0, "fake": 0, "filtered_as_emscad_duplicates": 0}
    if args.synthetic_data and args.synthetic_per_class:
        synthetic = load_dataset(args.synthetic_data)
        # Remove any exact normalized text overlap against all EMSCAD rows,
        # including validation and test, before augmentation.
        x_search, y_search, synthetic_counts = augment_training_data(
            x_train, y_train, synthetic, df, args.synthetic_per_class, args.seed)
    if y_search.value_counts().min() < args.folds:
        parser.error("Each training class must have at least as many rows as CV folds")
    cv = StratifiedKFold(n_splits=args.folds, shuffle=True,
                         random_state=args.seed)
    print(f"Rows: EMSCAD train={len(x_train)}; search train={len(x_search)} "
          f"(synthetic real={synthetic_counts['real']}, fake={synthetic_counts['fake']}); "
          f"validation={len(x_val)}, test={len(x_test)}. "
          f"Search budget: {(args.word_iterations + args.char_iterations) * args.folds} CV fits.", flush=True)

    progress = {
        "status": "running", "folds": args.folds,
        "word_iterations": args.word_iterations,
        "character_iterations": args.char_iterations,
        "synthetic_data": args.synthetic_data,
        "synthetic_counts_added_to_train": synthetic_counts,
        "seed": args.seed, "cv_uses": "training partition only",
    }
    progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    candidates = []
    for stage, with_characters, iterations in (
        ("word TF-IDF", False, args.word_iterations),
        ("word + character TF-IDF", True, args.char_iterations),
    ):
        print(f"\nStarting {stage} search: {iterations} settings × {args.folds} folds…", flush=True)
        search = RandomizedSearchCV(
            estimator=make_pipeline(with_characters),
            param_distributions=parameter_space(with_characters),
            n_iter=iterations, scoring="f1", cv=cv, refit=True,
            random_state=args.seed + (1 if with_characters else 0),
            n_jobs=1, pre_dispatch=1, verbose=2, return_train_score=False,
            error_score="raise",
        )
        search.fit(x_search, y_search)
        probabilities = search.best_estimator_.predict_proba(x_val)[:, 1]
        threshold, val_f1 = tuned_threshold(y_val, probabilities)
        entry = {
            "stage": stage, "cv_best_fake_f1_at_0_5": float(search.best_score_),
            "best_params": search.best_params_, "validation_threshold": threshold,
            "validation_fake_f1": val_f1,
            "pipeline": search.best_estimator_,
        }
        candidates.append(entry)
        print(f"{stage}: CV fake F1={search.best_score_:.4f}; "
              f"validation fake F1={val_f1:.4f} at threshold={threshold:.4f}", flush=True)
        progress["completed_stage"] = stage
        progress["best_cv_fake_f1"] = float(search.best_score_)
        progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")

    previous = joblib.load(artifact_path) if artifact_path.exists() else None
    previous_val_f1 = None
    if previous is not None:
        previous_probs = previous["pipeline"].predict_proba(x_val)[:, 1]
        previous_val_f1 = float(f1_score(
            y_val, previous_probs >= float(previous.get("threshold", .5)),
            zero_division=0))
    best = max(candidates, key=lambda item: item["validation_fake_f1"])
    improves = previous is None or best["validation_fake_f1"] > (previous_val_f1 or 0) + .002

    summary = {
        "dataset": "EMSCAD", "raw_rows": int(df.attrs.get("raw_rows", len(df))),
        "rows_after_deduplication": len(df), "seed": args.seed,
        "split_rows": {"train": len(x_train), "validation": len(x_val), "test": len(x_test)},
        "synthetic_data": {"path": args.synthetic_data,
                           "added_to_training_only": synthetic_counts,
                           "validation_and_test_unchanged": True},
        "cross_validation": {"folds": args.folds, "word_search_settings": args.word_iterations,
                             "word_character_search_settings": args.char_iterations,
                             "scoring": "fake-class F1 at default 0.5 within training folds"},
        "candidates": [{k: v for k, v in item.items() if k != "pipeline"} for item in candidates],
        "previous_artifact_validation_fake_f1": previous_val_f1,
        "selected_stage_by_validation_fake_f1": best["stage"],
        "selected_validation_fake_f1": best["validation_fake_f1"],
        "selected_threshold": best["validation_threshold"],
        "artifact_replaced": bool(improves),
        "note": "Test data is untouched until validation-based selection is complete.",
    }

    if improves:
        print("\nValidation improved the existing artifact; evaluating the selected candidate on test once…", flush=True)
        final_probs = best["pipeline"].predict_proba(x_test)[:, 1]
        final_preds = final_probs >= best["validation_threshold"]
        summary["test_metrics"] = {
            "fake_precision": float(precision_score(y_test, final_preds, zero_division=0)),
            "fake_recall": float(recall_score(y_test, final_preds, zero_division=0)),
            "fake_f1": float(f1_score(y_test, final_preds, zero_division=0)),
            "average_precision": float(average_precision_score(y_test, final_probs)),
            "confusion_matrix_real_fake": confusion_matrix(y_test, final_preds, labels=[0, 1]).tolist(),
            "fake_support": int((y_test == 1).sum()),
        }
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"pipeline": best["pipeline"], "threshold": best["validation_threshold"],
                   "model_name": f"Logistic Regression ({best['stage']} tuned)",
                   "language": "English", "dataset": "EMSCAD" if not args.synthetic_data else "EMSCAD + train-only synthetic examples",
                   "tuning_cv_fake_f1": next(c["cv_best_fake_f1_at_0_5"] for c in candidates if c["stage"] == best["stage"])}
        with tempfile.NamedTemporaryFile(dir=artifact_path.parent, suffix=".joblib", delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            joblib.dump(payload, temp_path)
            os.replace(temp_path, artifact_path)
        finally:
            temp_path.unlink(missing_ok=True)
    else:
        summary["reason_kept_existing_artifact"] = (
            "The tuning run did not improve validation fake F1 by at least 0.002; "
            "the existing deployed model was retained. The test set was not evaluated for this run.")

    progress["status"] = "complete"
    progress["selected_stage"] = best["stage"]
    progress["artifact_replaced"] = bool(improves)
    progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    report_dir.joinpath("tuning_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print("\nTuning summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

