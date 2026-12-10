# Changelog

All notable changes to this project are listed in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [3.0.0] - 2026-12-09

### Fixes from earlier feedback (Milestone 4)


-   **Peer review (reviewer: @ivantse08):** 3. References and formatting
    Fixed the format by changing to references.bib. ([#23](https://github.com/UBC-MDS-2026-27/data-analysis-review-2026/issues/23#issuecomment-7566561114))
    (the `import` and `pd.read_csv()` cells above each table).
-   **TA, Milestone 2:** the README didn't say how to pull the image. #sample
    Added the `docker compose pull` step. ([#41](https://github.com/<org>/<repo>/pull/41))
-   **Peer review (reviewer: @their-username):** figure 2 had no axis labels. #sample
    Labelled both axes in `scripts/eda.py`. ([#45](https://github.com/<org>/<repo>/pull/45))

### Added

-   A `Makefile` that runs the whole analysis, renders the report and publishes it with `make all`,
    and deletes what it made with `make clean`.
-   Five functions in `src/`, one per team member, used by the scripts,
    with pytest tests in `tests/`.
-   `pytest` and `tabulate` in the environment.

### Changed

-   The `README` explains how to run the analysis with `make all`, start again with `make clean`,
    and run the tests, instead of listing every script.
-   `CONTRIBUTING.md` explains how to add a function and publish the report with Make.

## [2.0.0] - 2026-11-30

Milestone 3: the analysis split into four scripts with command-line arguments,
data validation, and the environment in a Docker container.

## [1.0.0] - 2026-11-22

Milestone 2: the analysis in a Docker container, and the report on GitHub Pages.