import click
import numpy as np
import pandas as pd
import pytest

from src.validate_data import (
    CATEGORY_LEVELS,
    NUMERIC_RANGES,
    TARGET_LEVELS,
    validate_training_data,
    validate_values,
)


@pytest.fixture
def valid_values():
    numeric_values = {
        name: np.linspace(low, high, 4)[1:3]
        for name, (low, high) in NUMERIC_RANGES.items()
    }
    category_values = {
        name: list(levels[:2]) for name, levels in CATEGORY_LEVELS.items()
    }
    return pd.DataFrame(
        {**numeric_values, **category_values, "Height": [1.6, 1.8], "Weight": [60, 80]}
    )


def training_data_for_counts(counts):
    """Make a training DataFrame with the requested count for each class."""
    classes = np.repeat(TARGET_LEVELS, counts)
    rng = np.random.default_rng(522)
    features = {
        name: rng.permutation(np.linspace(low, high, len(classes)))
        for name, (low, high) in NUMERIC_RANGES.items()
    }
    return pd.DataFrame({**features, "NObeyesdad": classes})


def test_validate_values_accepts_values_in_range(valid_values):
    assert validate_values(valid_values) is None


def test_validate_values_accepts_other_allowed_categories(valid_values):
    valid_values["CAEC"] = ["Frequently", "Always"]
    valid_values["MTRANS"] = ["Bike", "Walking"]

    assert validate_values(valid_values) is None


def test_validate_values_accepts_numeric_endpoints(valid_values):
    valid_values["Age"] = [14, 61]
    valid_values["FAF"] = [0, 3]

    assert validate_values(valid_values) is None


def test_validate_values_rejects_out_of_range_age(valid_values):
    valid_values.loc[0, "Age"] = 62

    with pytest.raises(click.ClickException, match=r"Column 'Age'.*in_range"):
        validate_values(valid_values)


def test_validate_values_accepts_body_range_endpoints(valid_values):
    valid_values["Height"] = [1.0, 2.5]
    valid_values["Weight"] = [20, 300]

    assert validate_values(valid_values) is None


def test_validate_values_rejects_height_in_centimetres(valid_values):
    valid_values.loc[0, "Height"] = 170

    with pytest.raises(click.ClickException, match=r"Column 'Height'.*in_range"):
        validate_values(valid_values)


@pytest.mark.parametrize("weight", [0, 500])
def test_validate_values_rejects_impossible_weight(valid_values, weight):
    valid_values.loc[0, "Weight"] = weight

    with pytest.raises(click.ClickException, match=r"Column 'Weight'.*in_range"):
        validate_values(valid_values)


def test_validate_values_rejects_unknown_category(valid_values):
    valid_values.loc[0, "Gender"] = "Unknown"

    with pytest.raises(click.ClickException, match=r"Column 'Gender'.*isin"):
        validate_values(valid_values)


def test_validate_training_data_accepts_equal_class_counts():
    train = training_data_for_counts([3] * 7)

    assert validate_training_data(train) is None


def test_validate_training_data_accepts_unequal_counts_within_limits():
    train = training_data_for_counts([4, 3, 3, 3, 3, 3, 3])

    assert validate_training_data(train) is None


def test_validate_training_data_accepts_class_proportion_endpoints():
    # Two and four observations out of 20 give the 10% and 20% limits.
    train = training_data_for_counts([2, 4, 3, 3, 3, 3, 2])

    assert validate_training_data(train) is None


def test_validate_training_data_rejects_an_overrepresented_class():
    train = training_data_for_counts([1, 3, 1, 1, 1, 1, 1])

    with pytest.raises(click.ClickException, match="Each weight-status class"):
        validate_training_data(train)
