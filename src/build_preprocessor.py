from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def build_preprocessor(
    numeric_features, binary_features, ordinal_levels, categorical_features
):
    """Build an unfitted column transformer for the obesity features.

    Each group of features gets its own transformation: numeric features are
    standardized, binary features become one 0/1 column, ordinal features are
    encoded as 0, 1, 2, ... in the order of their levels, and categorical
    features are one-hot encoded. Columns not named in any group are dropped.

    Parameters
    ----------
    numeric_features : list of str
        Numeric columns to standardize (mean 0, standard deviation 1).
    binary_features : list of str
        Columns with two levels, each encoded as a single 0/1 column.
    ordinal_levels : dict
        Maps each ordinal column to its levels, from lowest to highest,
        for example {"CALC": ["no", "Sometimes", "Frequently", "Always"]}.
    categorical_features : list of str
        Columns to one-hot encode. A level not seen during fitting is
        encoded as all zeros instead of raising an error.

    Returns
    -------
    sklearn.compose.ColumnTransformer
        The unfitted transformer, ready to use as the first step of a pipeline.

    Raises
    ------
    TypeError
        If a feature group is not a list, or `ordinal_levels` is not a dict.
    ValueError
        If no features are given, a column appears in more than one group,
        or an ordinal column has no levels.

    Examples
    --------
    >>> preprocessor = build_preprocessor(
    ...     ["Age", "FAF"],
    ...     ["Gender"],
    ...     {"CALC": ["no", "Sometimes", "Frequently", "Always"]},
    ...     ["MTRANS"],
    ... )
    >>> pipeline = make_pipeline(preprocessor, SVC())
    """

    groups = {
        "numeric_features": numeric_features,
        "binary_features": binary_features,
        "categorical_features": categorical_features,
    }
    for name, group in groups.items():
        if not isinstance(group, list):
            raise TypeError(f"{name} must be a list of column names.")
    if not isinstance(ordinal_levels, dict):
        raise TypeError("ordinal_levels must be a dict of column names to levels.")

    all_features = [*numeric_features, *binary_features, *ordinal_levels]
    all_features += categorical_features
    if not all_features:
        raise ValueError("No features were given.")
    repeated = sorted({col for col in all_features if all_features.count(col) > 1})
    if repeated:
        raise ValueError(f"{repeated} appear in more than one feature group.")
    no_levels = [col for col, levels in ordinal_levels.items() if not levels]
    if no_levels:
        raise ValueError(f"{no_levels} have no ordinal levels.")

    return make_column_transformer(
        (StandardScaler(), numeric_features),
        (
            OneHotEncoder(drop="if_binary", dtype=int, sparse_output=False),
            binary_features,
        ),
        (
            OrdinalEncoder(categories=[list(v) for v in ordinal_levels.values()]),
            list(ordinal_levels),
        ),
        (
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_features,
        ),
        remainder="drop",
    )
