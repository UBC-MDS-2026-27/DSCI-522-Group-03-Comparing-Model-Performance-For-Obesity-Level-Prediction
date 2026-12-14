"""Clean, validate, and split the raw obesity dataset.

Checks the raw data's format, columns, missing values, types, duplicates,
value ranges and category levels, then splits it and checks the training
data's target distribution and correlations before writing both files.
"""

import numpy as np
import csv
import os
import sys
from pathlib import Path

import click
import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError
from sklearn.model_selection import train_test_split

# Allow direct execution from scripts/ to import the project's src modules.
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.validate_csv_header import validate_csv_header
from src.validate_data import (
    CATEGORY_LEVELS,
    NUMERIC_COLUMNS,
    validate_training_data,
    validate_values,
)


def read_and_validate_structure(input_path):
    """Read the CSV and check its columns, rows, and data types."""
    expected_columns = set(NUMERIC_COLUMNS) | set(CATEGORY_LEVELS)

    try:
        with input_path.open(encoding="utf-8-sig", newline="") as source:
            # Check List 1: Correct data file format.
            reader = csv.reader(source, strict=True)
            header = next(reader, [])
            if input_path.suffix.lower() != ".csv":
                raise click.ClickException(
                    f"Expected a .csv input file, got {input_path.name}."
                )

            # Check List 2: Correct column names.
            try:
                validate_csv_header(header, expected_columns)
            except ValueError as error:
                raise click.ClickException(str(error)) from error

            # Check List 3: No empty observations.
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
        # Check List 4: Missingness not beyond expected threshold.
        blank = column.astype("string").str.strip().eq("")
        if column.isna().any() or blank.any():
            raise click.ClickException(f"Missing values in column {name}.")

        # Check List 5: Correct data types in each column.
        if name in NUMERIC_COLUMNS and (
            not pd.api.types.is_numeric_dtype(column)
            or pd.api.types.is_bool_dtype(column)
        ):
            raise click.ClickException(f"Column {name} must be numeric.")
        if name in CATEGORY_LEVELS and not pd.api.types.is_string_dtype(column):
            raise click.ClickException(f"Column {name} must contain text.")

    return data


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

    # Check List 6: No duplicate observations.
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
