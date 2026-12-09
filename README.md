# Comparing model performances for predicting obesity levels

**Authors:** Sebastian Tenorio, Anuoluwapo Akinkunmi, Raghav Haralalka, and Han Bao

A data analysis project for DSCI 522 (Data Science Workflows) in the Master of Data Science program at the University of British Columbia.

## About

We compared a dummy classifier, logistic regression, and a support vector classifier with a radial basis function kernel (RBF SVC) to predict seven weight-status categories from demographic, family history, and lifestyle features. We excluded height and weight because the dataset authors used those measurements to calculate the body mass index (BMI) that defined the target labels (Mendoza Palechor and de la Hoz Manotas 2019). The RBF SVC performed best in five-fold cross-validation. On the held-out test set, it achieved a macro F1 score of 0.788, compared with 0.041 for the dummy classifier, and correctly classified 494 of 627 records (78.8%). The model tended to overpredict normal weight. Of the 123 records it assigned to that category, 60 were actually labelled normal weight. Because about 77% of the dataset is synthetic, performance on independently collected survey data remains uncertain.

We use the [UCI Obesity Levels dataset](https://doi.org/10.24432/C5H31Z), which contains 2,111 records based on survey data from Mexico, Peru, and Colombia. Each row represents an individual-level record collected through the survey or generated synthetically. The variables include age, gender, family history of overweight, eating habits, and physical activity. The response is the recorded weight-status category, ranging from insufficient weight to obesity type III.

## Report

The final report can be found [here](https://ubc-mds-2026-27.github.io/DSCI-522-Group-03-Comparing-Model-Performance-For-Obesity-Level-Prediction/) (HTML), or as a [PDF](reports/obesity-prediction.pdf)

## Usage

The analysis runs in a Docker container so everyone uses the same software and package versions. The image is available on [Docker Hub](https://hub.docker.com/r/humphreybao/dsci-522-group-03-comparing-model-performance-for-obesity-level-prediction).


### Setup

The first time you run the project, install and launch [Docker](https://www.docker.com/get-started/), then clone this repository and move into it:

```bash
git clone https://github.com/UBC-MDS-2026-27/DSCI-522-Group-03-Comparing-Model-Performance-For-Obesity-Level-Prediction.git
cd DSCI-522-Group-03-Comparing-Model-Performance-For-Obesity-Level-Prediction
```

Run all the commands below from the root of this repository.

### 1. Make an SSH key and set up Git

If you don't have an SSH key yet, make one and press Enter at each question:

```bash
ssh-keygen -t ed25519
```

The container lets you log in with this key. If you skip this step, Docker makes a *folder* named `~/.ssh/id_ed25519.pub` instead, and connecting to the container over SSH fails until you delete that folder and make the key.

The container also uses your Git settings, so that commits you make inside it are credited to you. Check that Git knows your name:

```bash
git config --global user.name
```

If it prints nothing, set your name and email:

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

If you skip this step and have no Git settings yet, Docker makes a *folder* named `~/.gitconfig` instead, and Git can't save your settings until you delete that folder.

### 2. Download the image

```bash
docker compose pull
```
If you get an error like `failed to connect to the docker API`, Docker isn't running. Open Docker Desktop, wait until it says it's running, and try again.

### 3. Run the analysis

The analysis is split into four scripts. Run them in this order, because each script reads the files that the previous one wrote. Each command is written on one line, so it works in any terminal on Mac, Windows and Linux. Because of `--rm`, the container is removed automatically when a command finishes, so there is nothing to stop afterwards.

First, download the raw data from the UCI Machine Learning Repository (you need an internet connection):

```bash
docker compose run --rm analysis-env uv run python scripts/download_data.py --url https://archive.ics.uci.edu/static/public/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition.zip --write-to data/raw/obesity_raw.csv
```

Next, clean and validate the data, and split them into training and test sets. If the data fail a validation check, this script stops with an error:

```bash
docker compose run --rm analysis-env uv run python scripts/clean_validate_split.py --input data/raw/obesity_raw.csv --train-out data/processed/obesity_train.csv --test-out data/processed/obesity_test.csv
```

Then create the tables and figures for the exploratory data analysis:

```bash
docker compose run --rm analysis-env uv run python scripts/eda.py --training-data data/processed/obesity_train.csv --results-to results
```

Finally, compare the classifiers with cross-validation, fit the best one on the training data, and evaluate it on the test data:

```bash
docker compose run --rm analysis-env uv run python scripts/model.py --train-data data/processed/obesity_train.csv --test-data data/processed/obesity_test.csv --results-dir results
```

The scripts replace the files in `data/` and `results/`. To see what the arguments of a script mean, run it with `--help`.

### 4. Render the report

```bash
docker compose run --rm analysis-env uv run quarto render
```

The report shows the figures and tables saved in `results/`, and computes nothing itself. It is written to `reports/obesity-prediction.html` and `reports/obesity-prediction.pdf`, replacing the versions in this repository.

## Contributing

To develop inside the container, add a package, or update the published report, see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Dependencies

- [Docker](https://www.docker.com/)
- The image is built from the [`Dockerfile`](Dockerfile) in this repository.
  It installs Quarto, uv,
  and Python with the packages listed in [`pyproject.toml`](pyproject.toml)
  (exact versions are locked in [`uv.lock`](uv.lock)).

## AI use statement

We used **ChatGPT** and **Claude (Anthropic)** to double-check our project files against the Milestone 3 requirements, debug code and workflow issues, and get hints when we got stuck. We asked AI to act as a tutor by guiding us step by step, explaining the reasoning behind its suggestions, and giving candid feedback on our work.

The authors reviewed, tested, and edited all AI-generated changes and take full responsibility for the contents of this repository.

**Example prompts**

- "Are there any remaining issues with the YAML header, Python setup chunk, or citations?"
- "What does `git pull --ff-only` do, and when should I use it?"
- "I have started my work, I already created a branch locally and i have editted the code of conduct .md file. However, i did a merging on the comment regarding the report. Do i need to pull again since there might be changes when i want to push, What do you advice just to avoid merge conflicts."
- "Instead of me saying almost always 3, can i use proportion, then the 2 charts in the middle of my plot is shifted, anything wrong with my code?"

## License

The project code is licensed under the MIT License. The analysis report is licensed under Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0). See [`LICENSE.md`](LICENSE.md).

The [UCI dataset](https://doi.org/10.24432/C5H31Z) is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## References

- [Estimation of Obesity Levels Based on Eating Habits and Physical Condition](https://doi.org/10.24432/C5H31Z). (2019). UCI Machine Learning Repository.
- Kaur, R., Kumar, R., & Gupta, M. (2022). [Predicting risk of obesity and meal planning to reduce the obese in adulthood using artificial intelligence](https://doi.org/10.1007/s12020-022-03215-4). *Endocrine, 78*(3), 458–469.
- Mendoza Palechor, F., & de la Hoz Manotas, A. (2019). [Dataset for estimation of obesity levels based on eating habits and physical condition in individuals from Colombia, Peru and Mexico](https://doi.org/10.1016/j.dib.2019.104344). *Data in Brief, 25*, 104344.
- Solomon, D. D., Khan, S., Garg, S., Gupta, G., Almjally, A., Alabduallah, B. I., Alsagri, H. S., Ibrahim, M. M., & Abdallah, A. M. A. (2023). [Hybrid majority voting: Prediction and classification model for obesity](https://doi.org/10.3390/diagnostics13152610). *Diagnostics, 13*(15), 2610.
- Zhang, J. (2025). [Machine learning analysis of obesity levels based on lifestyle and physical features](https://doi.org/10.54254/2753-8818/2025.AU27039). *Theoretical and Natural Science, 135*, 90–98.
- Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). [Array programming with NumPy](https://doi.org/10.1038/s41586-020-2649-2). *Nature, 585*, 357–362.
- McKinney, W. (2010). [Data structures for statistical computing in Python](https://doi.org/10.25080/Majora-92bf1922-00a). In *Proceedings of the 9th Python in Science Conference* (pp. 56–61).
- Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Reitz, K. (2011). [Requests: HTTP for humans](https://requests.readthedocs.io/). https://requests.readthedocs.io/
- Van Rossum, G., & Drake, F. L. (2009). *Python 3 reference manual*. Scotts Valley, CA: CreateSpace.
- VanderPlas, J., Granger, B. E., Heer, J., et al. (2018). [Altair: Interactive statistical visualizations for Python](https://doi.org/10.21105/joss.01057). *Journal of Open Source Software, 3*(32), 1057.
