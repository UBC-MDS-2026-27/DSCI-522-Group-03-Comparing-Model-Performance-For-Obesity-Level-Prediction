import pytest

from src.validate_csv_header import validate_csv_header


def test_accepts_matching_columns():
    header = ["Age", "Gender"]

    assert validate_csv_header(header, {"Age", "Gender"}) == ["Age", "Gender"]


def test_accepts_columns_in_a_different_order():
    header = ["Gender", "Age"]

    assert validate_csv_header(header, {"Age", "Gender"}) == ["Gender", "Age"]


def test_accepts_single_column_header():
    assert validate_csv_header(["Age"], {"Age"}) == ["Age"]


def test_rejects_a_duplicate_column():
    with pytest.raises(
        ValueError, match="Each expected column must appear exactly once"
    ):
        validate_csv_header(["Age", "Gender", "Age"], {"Age", "Gender"})
