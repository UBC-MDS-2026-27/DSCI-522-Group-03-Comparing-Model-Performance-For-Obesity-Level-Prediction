import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.build_preprocessor import build_preprocessor

LEVELS = ["no", "Sometimes", "Frequently", "Always"]


@pytest.fixture
def data():
    return pd.DataFrame(
        {
            "Age": [20.0, 30.0, 40.0, 50.0],
            "FAF": [0.0, 1.0, 2.0, 3.0],
            "Gender": ["Female", "Male", "Male", "Female"],
            "CALC": ["no", "Sometimes", "Frequently", "Always"],
            "MTRANS": ["Walking", "Automobile", "Walking", "Bike"],
            "NObeyesdad": [
                "Normal_Weight",
                "Obesity_Type_I",
                "Normal_Weight",
                "Obesity_Type_I",
            ],
        }
    )


@pytest.fixture
def preprocessor():
    return build_preprocessor(["Age", "FAF"], ["Gender"], {"CALC": LEVELS}, ["MTRANS"])


# Normal cases


def test_returns_unfitted_column_transformer(preprocessor):
    assert isinstance(preprocessor, ColumnTransformer)
    with pytest.raises(NotFittedError):
        check_is_fitted(preprocessor)


def test_output_has_one_column_per_encoded_value(preprocessor, data):
    # 2 numeric + 1 binary + 1 ordinal + 3 MTRANS levels (Automobile, Bike, Walking)
    assert preprocessor.fit_transform(data).shape == (4, 7)


def test_numeric_features_are_standardized(preprocessor, data):
    numeric = preprocessor.fit_transform(data)[:, :2]
    assert np.allclose(numeric.mean(axis=0), 0)
    assert np.allclose(numeric.std(axis=0), 1)


def test_binary_feature_becomes_one_zero_one_column(preprocessor, data):
    gender = preprocessor.fit_transform(data)[:, 2]
    assert set(gender) == {0, 1}


def test_ordinal_feature_follows_the_given_level_order(preprocessor, data):
    calc = preprocessor.fit_transform(data)[:, 3]
    assert list(calc) == [0, 1, 2, 3]


def test_does_not_change_the_data(preprocessor, data):
    before = data.copy()
    preprocessor.fit_transform(data)
    pd.testing.assert_frame_equal(data, before)


# Edge cases


def test_unseen_category_is_encoded_as_zeros(preprocessor, data):
    preprocessor.fit(data)
    new = data.head(1).assign(MTRANS="Motorbike")
    mtrans = preprocessor.transform(new)[:, 4:]
    assert (mtrans == 0).all()


def test_empty_groups_are_allowed(data):
    only_numeric = build_preprocessor(["Age"], [], {}, [])
    assert only_numeric.fit_transform(data).shape == (4, 1)


def test_columns_in_no_group_are_dropped(preprocessor, data):
    # NObeyesdad (the target) is not in any group, so it is not in the output
    with_extra = data.assign(extra=[1, 2, 3, 4])
    assert preprocessor.fit_transform(with_extra).shape == (4, 7)


def test_each_call_returns_a_new_transformer():
    first = build_preprocessor(["Age"], [], {}, [])
    second = build_preprocessor(["Age"], [], {}, [])
    assert first is not second


# Errors


def test_string_instead_of_list_raises_error():
    with pytest.raises(TypeError, match="numeric_features must be a list"):
        build_preprocessor("Age", [], {}, [])


def test_ordinal_levels_not_a_dict_raises_error():
    with pytest.raises(TypeError, match="ordinal_levels must be a dict"):
        build_preprocessor(["Age"], [], ["CALC"], [])


def test_no_features_raises_error():
    with pytest.raises(ValueError, match="No features"):
        build_preprocessor([], [], {}, [])


def test_column_in_two_groups_raises_error():
    with pytest.raises(ValueError, match="more than one feature group"):
        build_preprocessor(["Age"], ["Age"], {}, [])


def test_ordinal_column_without_levels_raises_error():
    with pytest.raises(ValueError, match="no ordinal levels"):
        build_preprocessor([], [], {"CALC": []}, [])
