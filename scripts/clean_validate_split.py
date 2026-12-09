"""Clean, validate, and split the raw obesity dataset.

Checks the raw data's format, columns, missing values, types, duplicates,
value ranges and category levels, then splits it and checks the training
data's target distribution and correlations before writing both files.
"""
import numpy as np
import csv
from pathlib import Path

import click
import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError
from sklearn.model_selection import train_test_split


# Age follows the source study's cohort. The other ranges are questionnaire codes.
NUMERIC_RANGES = {
    "Age": (14, 61),
    "FCVC": (1, 3),
    "NCP": (1, 4),
    "CH2O": (1, 3),
    "FAF": (0, 3),
    "TUE": (0, 2),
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


NUMERIC_COLUMNS = (*NUMERIC_RANGES, "Height", "Weight")
# Thresholds for the training-data checks (Check List 9-11)
MIN_CLASS_PROP, MAX_CLASS_PROP = 0.10, 0.20  # 7 balanced classes, about 0.14 each
MAX_ABS_CORR = 0.9  # stronger suggests leakage or redundant features

def read_and_validate_structure(input_path):
    """Read the CSV and check its columns, rows, and data types."""
    expected_columns = set(NUMERIC_COLUMNS) | set(CATEGORY_LEVELS)

    try:
        with input_path.open(encoding="utf-8-sig", newline="") as source:
            # Check List 1: Correct data file format.
            reader = csv.reader(source, strict=True)
            header = next(reader, [])
            if input_path.suffix.lower() != '.csv':
                raise click.ClickException(f"Expected a .csv input file, got {input_path.name}.")
            
            # Check List 2: Correct column names
            missing = expected_columns - set(header)
            unexpected = set(header) - expected_columns
            if missing or unexpected or len(header) != len(expected_columns):
                raise click.ClickException(
                    f"Invalid CSV header. Missing: {sorted(missing)}. "
                    f"Unexpected: {sorted(unexpected)}. "
                    "Each expected column must appear exactly once."
                )

            # Check List 3: No empty observations
            for row in reader:
                if not any(value.strip() for value in row):
                    raise click.ClickException(f"Empty row at line {reader.line_num}.")
                
        data = pd.read_csv(input_path, encoding="utf-8-sig")
    except (OSError, UnicodeError, csv.Error, pd.errors.ParserError) as error:
        raise click.ClickException(f"Could not read CSV: {error}") from error

    if data.empty:
        raise click.ClickException("The CSV has a header but no data rows.")

    for name in data.columns:
        column = data[name]
        # Check List 4: Missingness not beyond expected threshold
        blank = column.astype("string").str.strip().eq("")
        if column.isna().any() or blank.any():
            raise click.ClickException(f"Missing values in column {name}.")

        # Check List 5: Correct data types in each column
        if name in NUMERIC_COLUMNS and (
            not pd.api.types.is_numeric_dtype(column)
            or pd.api.types.is_bool_dtype(column)
        ):
            raise click.ClickException(f"Column {name} must be numeric.")
        if name in CATEGORY_LEVELS and not pd.api.types.is_string_dtype(column):
            raise click.ClickException(f"Column {name} must contain text.")

    return data


def validate_values(data):
    """Reject out-of-range numeric values and invalid categories."""
    # Check List 7: No outlier or anomalous values
    columns = {
        name: pa.Column(checks=pa.Check.in_range(low, high))
        for name, (low, high) in NUMERIC_RANGES.items()
    }
    for name in ("Height", "Weight"):
        columns[name] = pa.Column(
            checks=pa.Check.in_range(
                0, float("inf"), include_min=False, include_max=False
            )
        )

    # Check List 8: Correct category levels (i.e., no string mismatches or single values)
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
    """Check the target distribution and correlations on the training data only."""
    features = list(NUMERIC_RANGES)  # Age, FCVC, NCP, CH2O, FAF, TUE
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
            # Check List 9: Target/response variable follows expected distribution
            pa.Check(
                target_distribution_ok,
                error="Each weight-status class should make up 10-20% of the training data.",
            ),
            # Check List 10: No anomalous correlations between target and features
            pa.Check(
                target_feature_corr_ok,
                error="A feature is too strongly correlated with the target (possible leakage).",
            ),
            # Check List 11: No anomalous correlations between features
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

@click.command()
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to the raw obesity CSV.",
)
@click.option(
    "--train-out",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Path to write the training CSV.",
)
@click.option(
    "--test-out",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Path to write the test CSV.",
)
@click.option("--seed", type=int, default=522, show_default=True, help="Random seed.")
def main(input_path, train_out, test_out, seed):
    """Prepare training and test data from the raw CSV."""
    obesity = read_and_validate_structure(input_path)
    validate_values(obesity)
    # Check List 6: No duplicate observations
    duplicate_count = int(obesity.duplicated().sum())
    if duplicate_count:
        click.echo(
            f"Warning: Removed {duplicate_count} duplicate rows from the raw CSV.",
            err=True,
        )
        obesity = obesity.drop_duplicates()
    obesity = obesity.drop(columns=["Height", "Weight"])

    train, test = train_test_split(
        obesity,
        train_size=0.70,
        stratify=obesity["NObeyesdad"],
        random_state=seed,
    )
    validate_training_data(train) 

    train_out.parent.mkdir(parents=True, exist_ok=True)
    test_out.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(train_out, index=False)
    test.to_csv(test_out, index=False)

    click.echo(f"Training: {len(train)} rows written to {train_out}")
    click.echo(f"Test: {len(test)} rows written to {test_out}")


if __name__ == "__main__":
    main()