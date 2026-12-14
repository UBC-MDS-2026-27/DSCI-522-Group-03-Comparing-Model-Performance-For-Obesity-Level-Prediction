"""Fit and evaluate the obesity-level classifiers.

Cross-validates a baseline, tunes two models with random search, picks the best
one by macro F1, fits it on the training data and evaluates it once on the test
data. Tables, a confusion-matrix figure and the fitted model are saved to the
results folder.
"""

import os
import sys
from pathlib import Path

import altair as alt
import click
import pickle
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

# let Python find the src folder, one level up from this script
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.build_preprocessor import build_preprocessor
from src.extract_best_scores import extract_best_scores

TARGET = "NObeyesdad"
SCORING = {"f1_macro": "f1_macro", "accuracy": "accuracy"}  # selection uses f1_macro

# Group features by how they should be transformed
NUMERIC_FEATURES = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
BINARY_FEATURES = ["Gender", "family_history_with_overweight", "FAVC", "SMOKE", "SCC"]
CATEGORICAL_FEATURES = ["MTRANS"]

# Order of the frequency categories (least to most), for the ordinal features
FREQUENCY_LEVELS = ["no", "Sometimes", "Frequently", "Always"]
ORDINAL_LEVELS = {"CAEC": FREQUENCY_LEVELS, "CALC": FREQUENCY_LEVELS}

# Weight-status categories, from lowest to highest weight status
CLASS_ORDER = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]

# Readable names for figures (the saved CSV tables keep the raw names)
CLASS_LABELS = {
    "Insufficient_Weight": "Insufficient weight",
    "Normal_Weight": "Normal weight",
    "Overweight_Level_I": "Overweight level I",
    "Overweight_Level_II": "Overweight level II",
    "Obesity_Type_I": "Obesity type I",
    "Obesity_Type_II": "Obesity type II",
    "Obesity_Type_III": "Obesity type III",
}


@click.command()
@click.option(
    "--train-data",
    type=click.Path(exists=True),
    required=True,
    help="Path to the processed training CSV.",
)
@click.option(
    "--test-data",
    type=click.Path(exists=True),
    required=True,
    help="Path to the processed test CSV.",
)
@click.option(
    "--results-dir",
    type=click.Path(),
    required=True,
    help="Folder where the figures, models and tables subfolders are created.",
)
@click.option(
    "--seed",
    type=int,
    default=522,
    show_default=True,
    help="Random seed for the cross-validation folds and the random search.",
)
def main(train_data, test_data, results_dir, seed):
    """Select, fit and evaluate the best model."""
    results = Path(results_dir)
    figures_dir = results / "figures"
    models_dir = results / "models"
    tables_dir = results / "tables"
    for folder in (figures_dir, models_dir, tables_dir):
        folder.mkdir(parents=True, exist_ok=True)

    obesity_train = pd.read_csv(train_data)
    obesity_test = pd.read_csv(test_data)
    X_train = obesity_train.drop(columns=TARGET)
    y_train = obesity_train[TARGET]
    X_test = obesity_test.drop(columns=TARGET)
    y_test = obesity_test[TARGET]

    # Apply the appropriate transformation to each group of features
    obesity_preprocessor = build_preprocessor(
        NUMERIC_FEATURES, BINARY_FEATURES, ORDINAL_LEVELS, CATEGORICAL_FEATURES
    )

    # Defining the models
    models = {
        "Dummy": DummyClassifier(random_state=seed),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=seed),
        "RBF SVC": SVC(random_state=seed),
    }

    # clone() gives each pipeline its own unfitted copy of the preprocessor
    pipelines = {
        name: make_pipeline(clone(obesity_preprocessor), model)
        for name, model in models.items()
    }

    # Same shuffled, stratified folds for every model
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    CV_KWARGS = dict(cv=cv, scoring=SCORING, return_train_score=True)

    # Baseline: cross-validated directly
    dummy_cv = cross_validate(pipelines["Dummy"], X_train, y_train, **CV_KWARGS)

    # Search spaces (pipeline step name + "__" + parameter name)
    param_dists = {
        "Logistic Regression": {"logisticregression__C": loguniform(1e-3, 1e2)},
        "RBF SVC": {
            "svc__C": loguniform(1e-2, 1e3),
            "svc__gamma": loguniform(1e-3, 1e1),
        },
    }

    searches = {}
    for name, dist in param_dists.items():
        searches[name] = RandomizedSearchCV(
            pipelines[name],
            dist,
            n_iter=20,
            refit="f1_macro",
            random_state=seed,
            **CV_KWARGS,
        )
        searches[name].fit(X_train, y_train)

    # Table: cross-validation results, one row per model
    rows = {
        "Dummy": {
            "Validation macro F1 (mean)": dummy_cv["test_f1_macro"].mean(),
            "Validation macro F1 (SD)": dummy_cv["test_f1_macro"].std(),
            "Training macro F1 (mean)": dummy_cv["train_f1_macro"].mean(),
            "Validation accuracy (mean)": dummy_cv["test_accuracy"].mean(),
            "Best hyperparameters": "none",
        }
    }
    for name, s in searches.items():
        scores = extract_best_scores(s)
        rows[name] = {
            "Validation macro F1 (mean)": scores["val_f1_mean"],
            "Validation macro F1 (SD)": scores["val_f1_sd"],
            "Training macro F1 (mean)": scores["train_f1_mean"],
            "Validation accuracy (mean)": scores["val_accuracy_mean"],
            "Best hyperparameters": str(scores["best_params"]),
        }
    comparison = pd.DataFrame(rows).T.rename_axis("model")
    comparison.to_csv(tables_dir / "cv_results.csv")

    # Select the tuned model with the highest mean validation macro F1
    # (the dummy is excluded because it is only a baseline)
    best_name = max(searches, key=lambda n: searches[n].best_score_)
    best_search = searches[best_name]
    best_scores = extract_best_scores(best_search)

    best_cv_f1 = best_scores["val_f1_mean"]
    best_cv_sd = best_scores["val_f1_sd"]
    best_train_f1 = best_scores["train_f1_mean"]
    best_params = best_scores["best_params"]
    dummy_f1 = dummy_cv["test_f1_macro"].mean()

    # Final fit: best pipeline + best hyperparameters, fitted on all training data
    final_model = clone(pipelines[best_name]).set_params(**best_search.best_params_)
    final_model.fit(X_train, y_train)

    # One-time evaluation on the held-out test set
    y_pred = final_model.predict(X_test)
    test_f1 = f1_score(y_test, y_pred, average="macro")
    test_acc = accuracy_score(y_test, y_pred)

    # Baseline on the same test set, for context only (not used for selection)
    dummy_test_f1 = f1_score(
        y_test,
        clone(pipelines["Dummy"]).fit(X_train, y_train).predict(X_test),
        average="macro",
    )

    # Table: one row with the numbers the report quotes in its text
    summary = pd.DataFrame(
        [
            {
                "best_model": best_name,
                "best_hyperparameters": str(best_params),
                "cv_macro_f1_mean": best_cv_f1,
                "cv_macro_f1_sd": best_cv_sd,
                "train_macro_f1_mean": best_train_f1,
                "dummy_cv_macro_f1_mean": dummy_f1,
                "test_macro_f1": test_f1,
                "test_accuracy": test_acc,
                "n_test": len(y_test),
                "n_test_correct": int(accuracy_score(y_test, y_pred, normalize=False)),
                "dummy_test_macro_f1": dummy_test_f1,
            }
        ]
    )
    summary.to_csv(tables_dir / "model_summary.csv", index=False)

    # Table: per-class precision, recall and F1 on the test set
    report = pd.DataFrame(
        classification_report(
            y_test, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0
        )
    ).T
    report = report.loc[
        CLASS_ORDER + ["macro avg"], ["precision", "recall", "f1-score", "support"]
    ].rename_axis("class")
    report.to_csv(tables_dir / "test_report.csv")

    # Table: confusion matrix (rows observed, columns predicted)
    cm = pd.crosstab(
        y_test, y_pred, rownames=["observed"], colnames=["predicted"]
    ).reindex(index=CLASS_ORDER, columns=CLASS_ORDER, fill_value=0)
    cm.to_csv(tables_dir / "confusion_matrix.csv")

    # Table: how far off the errors are (distance = categories apart)
    n_classes = len(CLASS_ORDER)
    distance = pd.DataFrame(
        [[abs(i - j) for j in range(n_classes)] for i in range(n_classes)],
        index=cm.index,
        columns=cm.columns,
    )
    n_errors = int(cm.sum().sum() - sum(cm.loc[c, c] for c in CLASS_ORDER))
    n_one_step = int(cm.where(distance == 1).sum().sum())
    normal, ow2 = "Normal_Weight", "Overweight_Level_II"
    error_summary = pd.DataFrame(
        [
            {
                "n_errors": n_errors,
                "n_one_step": n_one_step,
                "n_skip": n_errors - n_one_step,
                "share_one_step": n_one_step / n_errors,
                "share_skip": (n_errors - n_one_step) / n_errors,
                "n_into_normal": int(cm[normal].sum() - cm.loc[normal, normal]),
                "n_skip_into_normal": int(
                    cm[normal].where(distance[normal] >= 2).sum()
                ),
                "ow2_total": int(cm.loc[ow2].sum()),
                "ow2_to_normal": int(cm.loc[ow2, normal]),
            }
        ]
    )
    error_summary.to_csv(tables_dir / "error_summary.csv", index=False)

    # Figure: confusion matrix heatmap, with readable class names
    display_order = [CLASS_LABELS[c] for c in CLASS_ORDER]
    cm_long = (
        cm.rename(index=CLASS_LABELS, columns=CLASS_LABELS)
        .reset_index()
        .melt(id_vars="observed", var_name="predicted", value_name="count")
    )
    base = alt.Chart(cm_long).encode(
        x=alt.X("predicted:N", sort=display_order, title="Predicted class"),
        y=alt.Y("observed:N", sort=display_order, title="Observed class"),
    )
    heatmap = base.mark_rect().encode(color=alt.Color("count:Q", title="Count"))
    labels = base.mark_text().encode(
        text="count:Q",
        color=alt.condition(
            alt.datum.count > cm.values.max() / 2,
            alt.value("white"),
            alt.value("black"),
        ),
    )
    (heatmap + labels).properties(width=200, height=200).save(
        figures_dir / "confusion_matrix.png", scale_factor=2
    )

    with open(models_dir / "final_model.pickle", "wb") as f:
        pickle.dump(final_model, f)
    click.echo(
        f"{best_name}: test macro F1 = {test_f1:.3f}, test accuracy = {test_acc:.3f}"
    )


if __name__ == "__main__":
    main()
