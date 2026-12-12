import pandas as pd
from src.pipeline import clean_text, load_dataset

def test_clean_text_removes_markup_and_normalizes():
    assert clean_text("<b>Hello</b>\nworld") == "Hello world"

def test_loader_deduplicates_normalized_text_and_drops_conflicts(tmp_path):
    path = tmp_path / "sample.csv"
    pd.DataFrame({"title": ["A", "A", "B", "B"], "description": ["same", "same", "conflict", "conflict"], "fraudulent": [0, 0, 0, 1]}).to_csv(path, index=False)
    loaded = load_dataset(path)
    assert len(loaded) == 1
    assert loaded.iloc[0].fraudulent == 0
