import altair as alt
import pandas as pd


def plot_numeric_by_class(data, target, feature_labels, class_order=None, columns=2):
    """Plot a boxplot of each numeric feature by class, one panel per feature.

    The features are reshaped to long format (one row per value) and given
    readable names, so each feature gets its own panel with its own x-axis.

    Parameters
    ----------
    data : pandas.DataFrame
        The data: one column for the class, plus the features to plot.
    target : str
        The name of the column with the class of each row.
    feature_labels : dict
        Maps each numeric column to plot to its readable name,
        for example {"FAF": "Physical activity frequency"}.
    class_order : list of str, optional
        The order of the classes on the y-axis (default: no fixed order).
    columns : int, optional
        The number of panels in each row of the figure (default 2).

    Returns
    -------
    altair.FacetChart
        One boxplot per feature, each with its own x-axis scale.

    Raises
    ------
    TypeError
        If `data` is not a pandas DataFrame.
    ValueError
        If `data` has no rows, `feature_labels` is empty, `target` or a
        feature is not a column of `data`, or a feature is not numeric.

    Examples
    --------
    >>> chart = plot_numeric_by_class(
    ...     obesity_train, "NObeyesdad", {"Age": "Age (years)"}
    ... )
    >>> chart.save("results/figures/eda_numeric_by_class.png")
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    if data.empty:
        raise ValueError("data has no rows.")
    if not feature_labels:
        raise ValueError("feature_labels is empty.")
    if target not in data.columns:
        raise ValueError(f"{target} is not a column of data.")
    missing = [col for col in feature_labels if col not in data.columns]
    if missing:
        raise ValueError(f"{missing} are not columns of data.")
    not_numeric = [
        col for col in feature_labels if not pd.api.types.is_numeric_dtype(data[col])
    ]
    if not_numeric:
        raise ValueError(f"{not_numeric} are not numeric.")

    # one row per value, so that each feature can get its own panel
    long = data.melt(
        id_vars=[target],
        value_vars=list(feature_labels),
        var_name="feature",
        value_name="value",
    )
    long["feature"] = long["feature"].map(feature_labels)

    y = alt.Y(f"{target}:N", title="Weight-status category")
    if class_order is not None:
        y = y.sort(class_order)

    return (
        alt.Chart(long, width=250, height=180)
        .mark_boxplot()
        .encode(x=alt.X("value:Q", title="Feature value"), y=y)
        .facet(facet=alt.Facet("feature:N", title=None), columns=columns)
        .resolve_scale(x="independent")
        .properties(
            title=alt.TitleParams(
                "Distributions of numeric features by weight-status category",
                anchor="middle",
            )
        )
    )
