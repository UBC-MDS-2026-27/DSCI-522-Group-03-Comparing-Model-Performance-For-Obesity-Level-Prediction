# eda.py
# author: Anuoluwapo Akinkunmi
# date: 2026-12-01

"""Create exploratory data analysis tables and figures from the training data.

Reads the training set written by the split script and saves the table to
results/tables/ and the figures to results/figures/folder: a summary table
of the numeric features (.csv) and three figures (.png): class balance, numeric
features by weight-status category, and the share of Obesity Type III across
the levels of each categorical feature.
"""

import os

import altair as alt
import click
import pandas as pd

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
CLASS_ORDER_LABELS = [CLASS_LABELS[c] for c in CLASS_ORDER]

NUMERIC_LABELS = {
    "Age": "Age (years)",
    "FCVC": "Vegetable consumption frequency",
    "NCP": "Number of main meals per day",
    "CH2O": "Daily water intake",
    "FAF": "Physical activity frequency",
    "TUE": "Time using technology devices",
}

CATEGORICAL_LABELS = {
    "Gender": "Gender",
    "family_history_with_overweight": "Family history of overweight",
    "FAVC": "Frequent high-calorie food",
    "CAEC": "Eating between meals",
    "SMOKE": "Smokes",
    "SCC": "Monitors calorie intake",
    "CALC": "Alcohol consumption",
    "MTRANS": "Usual transportation",
}


@click.command()
@click.option(
    "--training-data",
    type=str,
    required=True,
    help="Path to the training data CSV (e.g. data/processed/obesity_train.csv).",
)
@click.option(
    "--results-to",
    type=str,
    required=True,
    help="Folder to save results in: tables go to <folder>/tables/ and figures to <folder>/figures/ (e.g. results).",
)
def main(training_data, results_to):
    """Create and save the EDA table and figures for the training data."""
    figures_dir = os.path.join(results_to, "figures")
    tables_dir = os.path.join(results_to, "tables")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    # The melted data has more than 5,000 rows, so Altair needs VegaFusion
    alt.data_transformers.enable("vegafusion")

    obesity_train = pd.read_csv(training_data)

    # Table: summary statistics of the numeric features
    numeric_summary = obesity_train.describe().T.round(2)
    numeric_summary.to_csv(
        os.path.join(tables_dir, "eda_numeric_summary.csv"), index_label="feature"
    )

    # Table: proportion of each weight-status class (the report quotes min and max)
    class_proportions = (
        obesity_train["NObeyesdad"]
        .value_counts(normalize=True)
        .rename("proportion")
        .to_frame()
    )
    class_proportions.to_csv(
        os.path.join(tables_dir, "eda_class_balance.csv"), index_label="class"
    )

    # Copy of the data with readable class names, for the figures only
    plot_train = obesity_train.assign(
        NObeyesdad=obesity_train["NObeyesdad"].map(CLASS_LABELS)
    )

    # Figure: class balance of the target
    class_balance = (
        alt.Chart(plot_train)
        .mark_bar()
        .encode(
            x=alt.X("count():Q", title="Number of observations"),
            y=alt.Y("NObeyesdad:N", sort="-x", title="Weight-status category"),
        )
        .properties(
            width=500,
            title=alt.TitleParams(
                "Class balance of weight-status category", anchor="middle"
            ),
        )
    )
    class_balance.save(
        os.path.join(figures_dir, "eda_class_balance.png"), scale_factor=2
    )

    # Figure: numeric features by weight-status category
    numeric_melted = plot_train.melt(
        id_vars=["NObeyesdad"],
        value_vars=list(NUMERIC_LABELS.keys()),
        var_name="feature",
        value_name="value",
    )
    numeric_melted["feature"] = numeric_melted["feature"].map(NUMERIC_LABELS)

    numeric_by_class = (
        alt.Chart(numeric_melted, width=250, height=180)
        .mark_boxplot()
        .encode(
            x=alt.X("value:Q", title="Feature value"),
            y=alt.Y(
                "NObeyesdad:N", sort=CLASS_ORDER_LABELS, title="Weight-status category"
            ),
        )
        .facet(facet=alt.Facet("feature:N", title=None), columns=2)
        .resolve_scale(x="independent")
        .properties(
            title=alt.TitleParams(
                "Distributions of numeric features by weight-status category",
                anchor="middle",
            )
        )
    )
    numeric_by_class.save(
        os.path.join(figures_dir, "eda_numeric_by_class.png"), scale_factor=2
    )

    # Figure: share of Obesity Type III across categorical feature levels
    categorical_melted = plot_train.melt(
        id_vars=["NObeyesdad"],
        value_vars=list(CATEGORICAL_LABELS.keys()),
        var_name="feature",
        value_name="level",
    )
    categorical_melted["feature"] = categorical_melted["feature"].map(
        CATEGORICAL_LABELS
    )

    # Readable level names (for example "Public Transportation")
    categorical_melted["level"] = categorical_melted["level"].str.replace("_", " ")

    focus_label = CLASS_LABELS["Obesity_Type_III"]
    focus_class = focus_label

    categorical_by_class = (
        alt.Chart(categorical_melted, width=250, height=120)
        .transform_calculate(
            group=f"datum.NObeyesdad == '{focus_class}' ? '{focus_label}' : 'Other categories'",
            group_order=f"datum.NObeyesdad == '{focus_class}' ? 0 : 1",
        )
        .mark_bar()
        .encode(
            y=alt.Y("level:N", title=None),
            x=alt.X(
                "count():Q",
                stack="normalize",
                title="Proportion of observations",
                axis=alt.Axis(format="%"),
            ),
            color=alt.Color(
                "group:N",
                scale=alt.Scale(
                    domain=[focus_label, "Other categories"],
                    range=["steelblue", "lightgray"],
                ),
                title="Weight-status category",
            ),
            order=alt.Order("group_order:Q"),
        )
        .facet(facet=alt.Facet("feature:N", title=None), columns=2)
        .resolve_scale(y="independent")
        .resolve_axis(x="independent")
        .properties(
            title=alt.TitleParams(
                f"Share of {focus_label} by categorical feature", anchor="middle"
            )
        )
    )
    categorical_by_class.save(
        os.path.join(figures_dir, "eda_categorical_by_class.png"), scale_factor=2
    )


if __name__ == "__main__":
    main()