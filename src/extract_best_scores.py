"""Summarise the best candidate of a fitted hyperparameter search."""

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.utils.validation import check_is_fitted

REQUIRED_SCORES = [
    "mean_test_f1_macro",
    "std_test_f1_macro",
    "mean_train_f1_macro",
    "mean_test_accuracy",
]


def extract_best_scores(search):
    """Collect the scores and hyperparameters of the best candidate in a search.

    Reads the best row of ``search.cv_results_`` (the candidate chosen by the
    search) and returns its cross-validation scores and its hyperparameters
    with readable names and values rounded to 3 significant digits.

    Parameters
    ----------
    search : sklearn.model_selection.RandomizedSearchCV or GridSearchCV
        A search that has already been fitted with ``refit`` set. It must have
        been created with ``scoring`` containing both ``"f1_macro"`` and
        ``"accuracy"`` and with ``return_train_score=True``.

    Returns
    -------
    dict
        A dictionary with these keys:

        - ``"val_f1_mean"``: mean validation macro F1 of the best candidate
        - ``"val_f1_sd"``: standard deviation of the validation macro F1
        - ``"train_f1_mean"``: mean training macro F1
        - ``"val_accuracy_mean"``: mean validation accuracy
        - ``"best_params"``: dict of the best hyperparameters, with the
          pipeline prefix removed from each name and each value rounded to
          3 significant digits, e.g. ``{"C": 247.0, "gamma": 0.00777}``

    Raises
    ------
    TypeError
        If ``search`` is not a GridSearchCV or RandomizedSearchCV.
    sklearn.exceptions.NotFittedError
        If ``search`` has not been fitted yet.
    ValueError
        If ``search`` was not run with ``refit`` set, or without the scoring
        or train scores listed above.

    Examples
    --------
    >>> scores = extract_best_scores(fitted_search)
    >>> scores["best_params"]
    {'C': 247.0, 'gamma': 0.00777}
    """
    if not isinstance(search, (GridSearchCV, RandomizedSearchCV)):
        raise TypeError(
            "search must be a GridSearchCV or RandomizedSearchCV, "
            f"not {type(search).__name__}."
        )
    check_is_fitted(search, "cv_results_")  # raises NotFittedError

    missing = [name for name in REQUIRED_SCORES if name not in search.cv_results_]
    if missing:
        raise ValueError(
            f"search.cv_results_ is missing {missing}. Use scoring with "
            "'f1_macro' and 'accuracy', and return_train_score=True."
        )
    if not hasattr(search, "best_index_"):
        raise ValueError("search has no best candidate: set refit when creating it.")

    results = search.cv_results_
    i = search.best_index_
    return {
        "val_f1_mean": float(results["mean_test_f1_macro"][i]),
        "val_f1_sd": float(results["std_test_f1_macro"][i]),
        "train_f1_mean": float(results["mean_train_f1_macro"][i]),
        "val_accuracy_mean": float(results["mean_test_accuracy"][i]),
        "best_params": {
            name.split("__")[-1]: float(f"{value:.3g}")
            for name, value in search.best_params_.items()
        },
    }
