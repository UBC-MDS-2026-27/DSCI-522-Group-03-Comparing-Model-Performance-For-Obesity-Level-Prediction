"""Validate values and training data for the obesity analysis."""

import click
import numpy as np
import pandera.pandas as pa
from pandera.errors import SchemaError

NUMERIC_RANGES = {
    "Age": (14, 61),
    "FCVC": (1, 3),
    "NCP": (1, 4),
    "CH2O": (1, 3),
    "FAF": (0, 3),
    "TUE": (0, 2),
}

# Height (metres) and weight (kilograms) must be physically plausible for the
# survey's participants, aged 14 to 61. The bounds allow any real person of
# that age, but reject impossible values and unit mistakes, such as a height
# of 170 entered in centimetres instead of 1.70 m. They are kept apart from
# NUMERIC_RANGES because they define the target, so they are not features.
BODY_RANGES = {
    "Height": (1.0, 2.5),
    "Weight": (20, 300),
}

YES_NO = ("yes", "no")
FREQUENCY_LEVELS = ("no", "Sometimes", "Frequently", "Always")
TARGET_LEVELS = (
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
)

CATEGORY_LEVELS = {
    "Gender": ("Female", "Male"),
    "family_history_with_overweight": YES_NO,
    "FAVC": YES_NO,
    "CAEC": FREQUENCY_LEVELS,
    "SMOKE": YES_NO,
    "SCC": YES_NO,
    "CALC": FREQUENCY_LEVELS,
    "MTRANS": (
        "Automobile",
        "Bike",
        "Motorbike",
        "Public_Transportation",
        "Walking",
    ),
    "NObeyesdad": TARGET_LEVELS,
}

NUMERIC_COLUMNS = (*NUMERIC_RANGES, *BODY_RANGES)
MIN_CLASS_PROP, MAX_CLASS_PROP = 0.10, 0.20
MAX_ABS_CORR = 0.9


def validate_values(data):
    """Check numeric ranges and allowed categories in the raw DataFrame.

    Returns None if validation passes. Raises click.ClickException if a
    numeric value is out of range or a categorical column fails validation.
    """
    # Check 7: Numeric values fall within the expected ranges.
    columns = {
        name: pa.Column(checks=pa.Check.in_range(low, high))
        for name, (low, high) in NUMERIC_RANGES.items()
    }

    for name, (low, high) in BODY_RANGES.items():
        columns[name] = pa.Column(checks=pa.Check.in_range(low, high))

    # Check 8: Categories are allowed and each column has at least two levels.
    for name, levels in CATEGORY_LEVELS.items():
        columns[name] = pa.Column(
            checks=[
                pa.Check.isin(levels),
                pa.Check(
                    lambda values: values.nunique() >= 2,
                    error="Expected at least two distinct category levels.",
                ),
            ]
        )

    try:
        pa.DataFrameSchema(columns).validate(data)
    except SchemaError as error:
        raise click.ClickException(f"Invalid data values: {error}") from error


def validate_training_data(train):
    """Check class balance and correlations in the training DataFrame.

    Returns None if validation passes. Raises click.ClickException if the
    class distribution or a correlation fails validation.
    """
    features = list(NUMERIC_RANGES)
    target_rank = train["NObeyesdad"].map(
        {level: i for i, level in enumerate(TARGET_LEVELS)}
    )

    def target_distribution_ok(df):
        props = df["NObeyesdad"].value_counts(normalize=True)
        return set(props.index) == set(TARGET_LEVELS) and bool(
            props.between(MIN_CLASS_PROP, MAX_CLASS_PROP).all()
        )

    def target_feature_corr_ok(df):
        corrs = df[features].corrwith(target_rank, method="spearman")
        return bool((corrs.abs() < MAX_ABS_CORR).all())

    def feature_feature_corr_ok(df):
        corr = df[features].corr(method="spearman").abs()
        off_diagonal = corr.where(~np.eye(len(corr), dtype=bool)).fillna(0)
        return bool((off_diagonal < MAX_ABS_CORR).all().all())

    schema = pa.DataFrameSchema(
        checks=[
            # Check 9: Every class is present within the expected proportions.
            pa.Check(
                target_distribution_ok,
                error=(
                    "Each weight-status class should make up 10-20% "
                    "of the training data."
                ),
            ),
            # Check 10: No feature is too strongly correlated with the target.
            pa.Check(
                target_feature_corr_ok,
                error=(
                    "A feature is too strongly correlated with the target "
                    "(possible leakage)."
                ),
            ),
            # Check 11: No two features are too strongly correlated.
            pa.Check(
                feature_feature_corr_ok,
                error="Two features are too strongly correlated with each other.",
            ),
        ]
    )

    try:
        schema.validate(train)
    except SchemaError as error:
        raise click.ClickException(f"Invalid training data: {error}") from error
