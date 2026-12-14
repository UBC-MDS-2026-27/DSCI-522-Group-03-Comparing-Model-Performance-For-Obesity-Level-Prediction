"""Tests for src/extract_best_scores.py.

Test plan (the data is built in the fixtures below):

Normal cases
1. RandomizedSearchCV with two hyperparameters: all keys are returned, the
   scores equal the best row of cv_results_, and the names lose their prefix.
2. GridSearchCV where the best candidate is the middle one of three: the
   scores come from that row, not from the first or the last row.
3. The returned mean validation F1 equals search.best_score_.

Edge cases
4. A search with a single candidate still returns the full dictionary.
5. A bare estimator (no "__" in the name) keeps its parameter name.
6. Values that need rounding are rounded to 3 significant digits.

Error cases
7. A wrong type (not a search) raises TypeError.
8. A search that was never fitted raises NotFittedError.
9. A search scored on f1_macro only (no accuracy) raises ValueError.
10. A search without training scores raises ValueError.
"""

import os
import sys

import numpy as np
import pytest
from scipy.stats import loguniform
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# let Python find the src folder, one level up from this file
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.extract_best_scores import extract_best_scores

# The same scoring the project script uses
SCORING = {"f1_macro": "f1_macro", "accuracy": "accuracy"}
EXPECTED_KEYS = {
    "val_f1_mean",
    "val_f1_sd",
    "train_f1_mean",
    "val_accuracy_mean",
    "best_params",
}


# ---------- test data ----------
@pytest.fixture(scope="module")
def toy_data():
    """10 rows of class 0 and 10 rows of class 1, with 2 numeric columns.

    Class 1 is shifted by 1.5 on the first column, so the classes overlap a
    little. With seed 10, a grid over C = 1e-4, 1, 1e4 has one clear winner:
    the middle value.
    """
    rng = np.random.default_rng(10)
    y = np.array([0] * 10 + [1] * 10)
    X = rng.normal(size=(20, 2))
    X[:, 0] += 1.5 * y
    return X, y


@pytest.fixture(scope="module")
def cv():
    """The same 2 stratified folds for every search."""
    return StratifiedKFold(n_splits=2, shuffle=True, random_state=0)


def make_search(cv, grid, estimator=None, scoring=SCORING, train_score=True):
    """An unfitted GridSearchCV; refit on macro F1 as in the project script."""
    if estimator is None:
        estimator = make_pipeline(StandardScaler(), LogisticRegression())
    return GridSearchCV(
        estimator,
        grid,
        cv=cv,
        scoring=scoring,
        refit="f1_macro",
        return_train_score=train_score,
    )


@pytest.fixture(scope="module")
def random_search(toy_data, cv):
    """Fitted RandomizedSearchCV with two hyperparameters (SVC C and gamma)."""
    X, y = toy_data
    return RandomizedSearchCV(
        make_pipeline(StandardScaler(), SVC()),
        {"svc__C": loguniform(1e-2, 1e3), "svc__gamma": loguniform(1e-3, 1e1)},
        n_iter=5,
        cv=cv,
        scoring=SCORING,
        refit="f1_macro",
        return_train_score=True,
        random_state=0,
    ).fit(X, y)


@pytest.fixture(scope="module")
def grid_search_middle_best(toy_data, cv):
    """Fitted GridSearchCV whose best C is the middle of three values."""
    X, y = toy_data
    grid = {"logisticregression__C": [1e-4, 1, 1e4]}
    return make_search(cv, grid).fit(X, y)


# ---------- normal cases ----------
def test_random_search_returns_scores_and_clean_names(random_search):
    result = extract_best_scores(random_search)
    r = random_search.cv_results_
    i = random_search.best_index_

    assert set(result) == EXPECTED_KEYS
    assert result["val_f1_mean"] == pytest.approx(r["mean_test_f1_macro"][i])
    assert result["val_f1_sd"] == pytest.approx(r["std_test_f1_macro"][i])
    assert result["train_f1_mean"] == pytest.approx(r["mean_train_f1_macro"][i])
    assert result["val_accuracy_mean"] == pytest.approx(r["mean_test_accuracy"][i])
    assert set(result["best_params"]) == {"C", "gamma"}
    assert result["best_params"]["C"] == float(
        f"{random_search.best_params_['svc__C']:.3g}"
    )


def test_grid_search_returns_the_middle_candidate(grid_search_middle_best):
    search = grid_search_middle_best
    means = search.cv_results_["mean_test_f1_macro"]
    assert search.best_index_ == 1  # the data was chosen so that this holds

    result = extract_best_scores(search)

    assert result["val_f1_mean"] == pytest.approx(means[1])
    assert result["val_f1_mean"] != pytest.approx(means[0])
    assert result["val_f1_mean"] != pytest.approx(means[2])
    assert result["best_params"] == {"C": 1.0}


def test_validation_f1_matches_best_score(random_search):
    result = extract_best_scores(random_search)
    assert result["val_f1_mean"] == pytest.approx(random_search.best_score_)


# ---------- edge cases ----------
def test_single_candidate_search(toy_data, cv):
    X, y = toy_data
    search = make_search(cv, {"logisticregression__C": [1.0]}).fit(X, y)

    result = extract_best_scores(search)

    assert set(result) == EXPECTED_KEYS
    assert result["best_params"] == {"C": 1.0}


def test_bare_estimator_keeps_parameter_name(toy_data, cv):
    X, y = toy_data
    search = make_search(cv, {"C": [0.5]}, estimator=LogisticRegression()).fit(X, y)

    assert extract_best_scores(search)["best_params"] == {"C": 0.5}


@pytest.mark.parametrize(
    "value, expected", [(1234.5678, 1230.0), (0.000123456, 0.000123)]
)
def test_values_are_rounded_to_three_significant_digits(toy_data, cv, value, expected):
    X, y = toy_data
    search = make_search(cv, {"logisticregression__C": [value]}).fit(X, y)

    assert extract_best_scores(search)["best_params"] == {"C": expected}


# ---------- error cases ----------
@pytest.mark.parametrize("not_a_search", ["a string", 42, None])
def test_wrong_type_raises_type_error(not_a_search):
    with pytest.raises(TypeError):
        extract_best_scores(not_a_search)


def test_unfitted_search_raises_not_fitted_error(cv):
    search = make_search(cv, {"logisticregression__C": [1]})
    with pytest.raises(NotFittedError):
        extract_best_scores(search)


def test_missing_accuracy_scoring_raises_value_error(toy_data, cv):
    X, y = toy_data
    search = make_search(cv, {"logisticregression__C": [1]}, scoring="f1_macro")
    with pytest.raises(ValueError, match="mean_test_accuracy"):
        extract_best_scores(search.fit(X, y))


def test_missing_train_scores_raises_value_error(toy_data, cv):
    X, y = toy_data
    search = make_search(cv, {"logisticregression__C": [1]}, train_score=False)
    with pytest.raises(ValueError, match="mean_train_f1_macro"):
        extract_best_scores(search.fit(X, y))
