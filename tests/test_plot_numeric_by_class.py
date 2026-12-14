import altair as alt
import pandas as pd
import pytest

from src.plot_numeric_by_class import plot_numeric_by_class

LABELS = {"Age": "Age (years)", "FAF": "Physical activity frequency"}


@pytest.fixture
def data():
    return pd.DataFrame(
        {
            "NObeyesdad": [
                "Normal_Weight",
                "Obesity_Type_I",
                "Normal_Weight",
                "Obesity_Type_I",
            ],
            "Age": [21.0, 35.0, 23.0, 40.0],
            "FAF": [2.0, 0.5, 1.5, 0.0],
            "Gender": ["Female", "Male", "Male", "Female"],
        }
    )


# Normal cases


def test_returns_facet_chart_with_one_panel_per_feature(data):
    chart = plot_numeric_by_class(data, "NObeyesdad", LABELS)
    assert isinstance(chart, alt.FacetChart)
    assert chart.facet.shorthand == "feature:N"
    assert chart.columns == 2


def test_features_get_readable_names(data):
    chart = plot_numeric_by_class(data, "NObeyesdad", LABELS)
    assert set(chart.data["feature"]) == {"Age (years)", "Physical activity frequency"}
    # one row per value of each feature
    assert len(chart.data) == 2 * len(data)


def test_class_order_is_used(data):
    order = ["Obesity_Type_I", "Normal_Weight"]
    chart = plot_numeric_by_class(data, "NObeyesdad", LABELS, class_order=order)
    assert chart.to_dict()["spec"]["encoding"]["y"]["sort"] == order


def test_does_not_change_the_data(data):
    before = data.copy()
    plot_numeric_by_class(data, "NObeyesdad", LABELS)
    pd.testing.assert_frame_equal(data, before)


def test_number_of_columns_can_change(data):
    chart = plot_numeric_by_class(data, "NObeyesdad", LABELS, columns=3)
    assert chart.columns == 3


# Edge cases


def test_one_feature_gives_one_panel(data):
    chart = plot_numeric_by_class(data, "NObeyesdad", {"Age": "Age (years)"})
    assert set(chart.data["feature"]) == {"Age (years)"}


def test_one_class_only(data):
    normal = data[data["NObeyesdad"] == "Normal_Weight"]
    chart = plot_numeric_by_class(normal, "NObeyesdad", LABELS)
    assert set(chart.data["NObeyesdad"]) == {"Normal_Weight"}


# Errors


def test_not_a_data_frame_raises_error():
    with pytest.raises(TypeError, match="DataFrame"):
        plot_numeric_by_class({"NObeyesdad": ["a"]}, "NObeyesdad", LABELS)


def test_empty_data_raises_error(data):
    with pytest.raises(ValueError, match="no rows"):
        plot_numeric_by_class(data.iloc[0:0], "NObeyesdad", LABELS)


def test_missing_target_raises_error(data):
    with pytest.raises(ValueError, match="target is not a column"):
        plot_numeric_by_class(data, "target", LABELS)


def test_missing_feature_raises_error(data):
    with pytest.raises(ValueError, match="not columns of data"):
        plot_numeric_by_class(data, "NObeyesdad", {"Height": "Height (m)"})


def test_non_numeric_feature_raises_error(data):
    with pytest.raises(ValueError, match="not numeric"):
        plot_numeric_by_class(data, "NObeyesdad", {"Gender": "Gender"})


def test_empty_feature_labels_raises_error(data):
    with pytest.raises(ValueError, match="empty"):
        plot_numeric_by_class(data, "NObeyesdad", {})
