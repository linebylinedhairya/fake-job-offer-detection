"""Command line training entry point."""
import argparse
import json
from .pipeline import train_and_evaluate

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate EMSCAD fraud classifiers")
    parser.add_argument("--data", default="data/raw/fake_job_postings.csv")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--reports", default="reports/generated")
    args = parser.parse_args()
    result = train_and_evaluate(args.data, args.artifacts, args.reports)
    print(json.dumps({"rows": result["rows_after_deduplication"],
                      "classes": result["class_counts_after_deduplication"],
                      "selected_model": result["selected_model_by_validation_fake_f1"]}, indent=2))

if __name__ == "__main__":
    main()
