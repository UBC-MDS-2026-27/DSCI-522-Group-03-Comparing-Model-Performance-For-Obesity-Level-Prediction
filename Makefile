# Makefile for the obesity-level prediction analysis.
#
# Run it inside the container, from the root of this repository:
#   docker compose run --rm analysis-env make all
# and start again from scratch with:
#   docker compose run --rm analysis-env make clean
#
# Each rule names the file(s) it makes (the target), the files it needs
# (the input data, the script and the functions in src/ that the script uses),
# and the command that makes it. Make only reruns a command when the target
# is missing, or older than one of the files it needs.
# The commands start with `uv run`, because our Dockerfile doesn't put the
# uv environment (/opt/venv) first on the PATH.

# These targets are names for groups of steps, not files
.PHONY : all clean publish

# Run the whole analysis, render the report and publish it to docs/.
# It is the first target, so plain `make` runs it too.
all : publish

# 1. Download the zipped dataset from the UCI Machine Learning Repository
# and save the CSV file inside it to data/raw/.
data/raw/obesity_raw.csv : scripts/download_data.py
	uv run python scripts/download_data.py \
		--url https://archive.ics.uci.edu/static/public/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition.zip \
		--write-to data/raw/obesity_raw.csv

# 2. Validate the raw data, remove duplicates, drop height and weight, and
# split it into a training set (70%) and a test set (30%).
# One command makes both files, so both are targets.
data/processed/obesity_train.csv data/processed/obesity_test.csv : data/raw/obesity_raw.csv \
		scripts/clean_validate_split.py src/validate_csv_header.py src/validate_data.py
	uv run python scripts/clean_validate_split.py \
		--input data/raw/obesity_raw.csv \
		--train-out data/processed/obesity_train.csv \
		--test-out data/processed/obesity_test.csv \
		--seed 522

# 3. Exploratory data analysis of the training data: two tables (summary of
# the numeric features, class balance) and three figures.
results/tables/eda_numeric_summary.csv results/tables/eda_class_balance.csv \
results/figures/eda_class_balance.png results/figures/eda_numeric_by_class.png \
results/figures/eda_categorical_by_class.png : data/processed/obesity_train.csv \
		scripts/eda.py src/plot_numeric_by_class.py
	uv run python scripts/eda.py \
		--training-data data/processed/obesity_train.csv \
		--results-to results

# 4. Compare the classifiers with cross-validation, fit the best one on the
# training data and evaluate it once on the test data. Saves the tables,
# the confusion-matrix figure and the fitted model.
results/tables/cv_results.csv results/tables/model_summary.csv \
results/tables/test_report.csv results/tables/confusion_matrix.csv \
results/tables/error_summary.csv \
results/figures/confusion_matrix.png results/models/final_model.pickle : data/processed/obesity_train.csv \
		data/processed/obesity_test.csv \
		scripts/model.py src/build_preprocessor.py src/extract_best_scores.py
	uv run python scripts/model.py \
		--train-data data/processed/obesity_train.csv \
		--test-data data/processed/obesity_test.csv \
		--results-dir results \
		--seed 522

# 5. Render the report to HTML and PDF (the formats in _quarto.yml).
# It depends on everything it reads: its source, the Quarto settings,
# the figures and tables, and the training data (for the numeric summary).
reports/obesity-prediction.html reports/obesity-prediction.pdf : reports/obesity-prediction.qmd \
		reports/references.bib \
		_quarto.yml \
		results/figures/eda_class_balance.png \
		results/figures/eda_numeric_by_class.png \
		results/figures/eda_categorical_by_class.png \
		results/figures/confusion_matrix.png \
		results/tables/eda_class_balance.csv \
		results/tables/cv_results.csv \
		results/tables/model_summary.csv \
		results/tables/test_report.csv \
		results/tables/confusion_matrix.csv \
		results/tables/error_summary.csv \
		results/tables/eda_numeric_summary.csv
	uv run quarto render reports/obesity-prediction.qmd

# 6. Publish the report on GitHub Pages, which serves the docs/ folder:
# copy the rendered report to docs/index.html, and the PDF next to it.
# The .nojekyll file tells GitHub Pages to serve the files as they are.
# Commit and push docs/ after this runs.
publish : docs/index.html docs/obesity-prediction.pdf

docs/index.html : reports/obesity-prediction.html
	mkdir -p docs
	cp reports/obesity-prediction.html docs/index.html
	touch docs/.nojekyll

docs/obesity-prediction.pdf : reports/obesity-prediction.pdf
	mkdir -p docs
	cp reports/obesity-prediction.pdf docs/obesity-prediction.pdf

# Delete everything the pipeline made, so `make all` starts from scratch.
# It keeps docs/, because GitHub Pages serves the published report from it:
# `make all` replaces the files there.
clean :
	rm -rf data/raw data/processed
	rm -rf results
	rm -f reports/obesity-prediction.html
	rm -f reports/obesity-prediction.pdf
	rm -rf reports/obesity-prediction_files
