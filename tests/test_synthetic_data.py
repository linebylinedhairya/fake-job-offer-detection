import pandas as pd

from src.generate_synthetic import generate_examples
from src.tune import augment_training_data


def test_generated_job_examples_are_balanced_unique_and_reproducible():
    first = generate_examples(per_class=40, seed=23)
    second = generate_examples(per_class=40, seed=23)
    assert first.equals(second)
    assert first["fraudulent"].value_counts().to_dict() == {0: 40, 1: 40}
    assert not first.duplicated(["title", "description"]).any()
    assert set(first["source"]) == {"synthetic_template_v1"}


def test_augmentation_filters_emscad_overlap_and_balances_added_classes():
    emscad = pd.DataFrame({"text": ["existing exact sample"]})
    x_train = pd.Series(["real train", "fake train"])
    y_train = pd.Series([0, 1])
    synthetic = pd.DataFrame({
        "text": ["existing exact sample", "new real a", "new real b", "new fake a", "new fake b"],
        "fraudulent": [0, 0, 0, 1, 1],
    })
    x_aug, y_aug, counts = augment_training_data(
        x_train, y_train, synthetic, emscad, per_class=1, seed=11
    )
    assert counts == {"real": 1, "fake": 1, "filtered_as_emscad_duplicates": 1}
    assert len(x_aug) == 4
    assert y_aug.value_counts().to_dict() == {0: 2, 1: 2}
    assert "existing exact sample" not in set(x_aug)

