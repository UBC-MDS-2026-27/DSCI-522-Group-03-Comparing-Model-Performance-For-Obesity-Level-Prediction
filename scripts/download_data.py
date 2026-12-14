"""Download the UCI Obesity Levels dataset and save the raw data as a CSV file.

The UCI Machine Learning Repository distributes this dataset as a zip archive.
This script downloads the archive, extracts the single CSV file inside it, and
writes that file unchanged to the path given by --write-to.
"""

import io
import zipfile
from pathlib import Path

import click
import requests


@click.command()
@click.option(
    "--url",
    type=str,
    required=True,
    help="URL of the zip archive that contains the raw data.",
)
@click.option(
    "--write-to",
    type=click.Path(dir_okay=False),
    required=True,
    help="Path of the CSV file to write, e.g. data/raw/obesity_raw.csv.",
)
def main(url, write_to):
    """Download the zipped dataset from URL and save its CSV file to WRITE_TO."""
    # Stop with an error if the download failed (e.g., a wrong URL or no connection)
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.exceptions.RequestException as error:
        raise click.ClickException(f"Could not download {url}: {error}")

    # Stop if --write-to is not a .csv file path
    if Path(write_to).suffix != ".csv":
        raise click.ClickException(
            f"--write-to must be a path ending in .csv, but got {write_to}."
        )

    # extract the single CSV file from the zip archive and write it to disk
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        csv_files = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(csv_files) != 1:
            raise ValueError(
                "Expected exactly one CSV file in the archive, "
                f"found {len(csv_files)}: {csv_files}"
            )
        raw_data = archive.read(csv_files[0])

    output_path = Path(write_to)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(raw_data)

    click.echo(f"Saved {csv_files[0]} from {url} to {output_path}")


if __name__ == "__main__":
    main()
