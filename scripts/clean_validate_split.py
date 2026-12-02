"""Clean and split the raw obesity dataset."""

from pathlib import Path

import click
import pandas as pd
from sklearn.model_selection import train_test_split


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
    obesity = pd.read_csv(input_path)
    obesity = obesity.drop(columns=["Height", "Weight"])

    train, test = train_test_split(
        obesity,
        train_size=0.70,
        stratify=obesity["NObeyesdad"],
        random_state=seed,
    )

    train_out.parent.mkdir(parents=True, exist_ok=True)
    test_out.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(train_out, index=False)
    test.to_csv(test_out, index=False)

    click.echo(f"Training: {len(train)} rows written to {train_out}")
    click.echo(f"Test: {len(test)} rows written to {test_out}")


if __name__ == "__main__":
    main()
