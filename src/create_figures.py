from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RESULTS_FOLDER = Path("analysis/proposal_results")
FIGURE_FOLDER = RESULTS_FOLDER / "figures"


SCORING_NAMES = {
    "balanced_accuracy_score": "Balanced Accuracy",
    "roc_auc_score": "ROC AUC",
}


MODEL_NAMES = {
    "DecisionTreeClassifier": "Decision tree",
    "KNeighborsClassifier": "k-NN",
    "LogisticRegression": "Logistic regression",
}


ENCODER_NAMES = {
    "OrdinalEncoder()": "Ordinal",
    "CV5TargetEncoder": "CV5 Target",
    "SumEncoder()": "Sum",
    "OneHotEncoder()": "One-Hot",
    "TargetEncoder()": "Target",
    "WOEEncoder()": "WoE",
    "BinaryEncoder()": "Binary",
    "DropEncoder()": "Drop",
}


def clean_encoder_names(data):
    data = data.copy()
    data["encoder"] = data["encoder"].replace(ENCODER_NAMES)
    return data


def add_bar_labels(axis, containers):
    for container in containers:
        axis.bar_label(
            container,
            fmt="%.2f",
            padding=3,
            fontsize=9,
        )


def create_mean_rank_chart():
    data = pd.read_csv(
        RESULTS_FOLDER / "mean_rank.csv"
    )
    data = clean_encoder_names(data)

    models = data["model"].unique()
    scorings = data["scoring"].unique()

    figure, axes = plt.subplots(
        len(models),
        len(scorings),
        figsize=(14, 12),
        sharex=True,
    )

    for row, model in enumerate(models):
        for column, scoring in enumerate(scorings):
            selected = data[
                (data["model"] == model)
                & (data["scoring"] == scoring)
            ].sort_values("mean_rank")

            axis = axes[row, column]

            bars = axis.barh(
                selected["encoder"],
                selected["mean_rank"],
                color="steelblue",
            )

            axis.invert_yaxis()
            axis.set_xlim(1, 8)
            axis.set_title(
                f"{MODEL_NAMES[model]}\n"
                f"{SCORING_NAMES[scoring]}"
            )
            axis.set_xlabel("Mean rank")
            axis.set_ylabel("Encoder")
            axis.grid(
                axis="x",
                linestyle="--",
                alpha=0.4,
            )

            for position, value in enumerate(
                selected["mean_rank"]
            ):
                axis.text(
                    value + 0.08,
                    position,
                    f"{value:.2f}",
                    va="center",
                )

    figure.suptitle(
        "Mean Encoder Ranks Across Datasets",
        fontsize=16,
    )
    figure.tight_layout()

    figure.savefig(
        FIGURE_FOLDER / "mean_rank_bar_chart.pdf",
        bbox_inches="tight",
    )
    figure.savefig(
        FIGURE_FOLDER / "mean_rank_bar_chart.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)


def create_stability_chart():
    data = pd.read_csv(
        RESULTS_FOLDER / "stability_results.csv"
    )

    data["model"] = data["model"].replace(MODEL_NAMES)
    data["metric"] = data["scoring"].map(SCORING_NAMES)

    table = data.pivot(
        index="model",
        columns="metric",
        values="mean_spearman",
    )

    table = table.reindex(
    [
        "Decision tree",
        "k-NN",
        "Logistic regression",
    ]
    )

    axis = table.plot(
        kind="bar",
        figsize=(10, 6),
        color=[
            "steelblue",
            "darkorange",
        ],
    )

    axis.set_title(
        "Ranking Stability Across Random Dataset Halves"
    )
    axis.set_xlabel("Model")
    axis.set_ylabel("Mean Spearman correlation")
    axis.set_ylim(0, 1)
    axis.legend(title="Metric")
    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.4,
    )

    plt.xticks(rotation=0)
    add_bar_labels(axis, axis.containers)
    plt.tight_layout()

    figure = axis.get_figure()

    figure.savefig(
        FIGURE_FOLDER / "stability_bar_chart.pdf",
        bbox_inches="tight",
    )
    figure.savefig(
        FIGURE_FOLDER / "stability_bar_chart.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)


def create_aggregation_chart():
    copeland_and_wilcoxon = pd.read_csv(
        RESULTS_FOLDER / "aggregation_comparisons.csv"
    )

    copeland_and_wilcoxon["method"] = (
        copeland_and_wilcoxon["method"].replace(
            {
                "copeland": "Copeland",
                "wilcoxon_holm": "Wilcoxon-Holm",
            }
        )
    )

    nemenyi = pd.read_csv(
        RESULTS_FOLDER
        / "friedman_nemenyi_comparisons.csv"
    )
    nemenyi["method"] = "Friedman-Nemenyi"

    columns = [
        "model",
        "scoring",
        "method",
        "spearman_rho",
    ]

    data = pd.concat(
        [
            copeland_and_wilcoxon[columns],
            nemenyi[columns],
        ],
        ignore_index=True,
    )

    data["model"] = data["model"].replace(MODEL_NAMES)
    data["metric"] = data["scoring"].map(SCORING_NAMES)

    data["setting"] = (
        data["model"] + "\n" + data["metric"]
    )

    table = data.pivot(
        index="setting",
        columns="method",
        values="spearman_rho",
    )

    setting_order = [
        "Decision tree\nBalanced Accuracy",
        "Decision tree\nROC AUC",
        "k-NN\nBalanced Accuracy",
        "k-NN\nROC AUC",
        "Logistic regression\nBalanced Accuracy",
        "Logistic regression\nROC AUC",
    ]

    method_order = [
        "Copeland",
        "Wilcoxon-Holm",
        "Friedman-Nemenyi",
    ]

    table = table.reindex(
        index=setting_order,
        columns=method_order,
    )

    axis = table.plot(
        kind="barh",
        figsize=(11, 7),
        color=[
            "steelblue",
            "seagreen",
            "darkorange",
        ],
    )

    axis.invert_yaxis()
    axis.set_title(
        "Agreement with Mean-Rank Aggregation",
        pad=15,
    )
    axis.set_xlabel("Spearman correlation")
    axis.set_ylabel("Model and metric")
    axis.set_xlim(0, 1.12)

    axis.legend(
        title="Aggregation method",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
    )

    axis.grid(
        axis="x",
        linestyle="--",
        alpha=0.4,
    )

    for container in axis.containers:
        axis.bar_label(
            container,
            fmt="%.2f",
            padding=3,
            fontsize=8,
        )

    figure = axis.get_figure()
    figure.tight_layout(
        rect=[0, 0, 0.84, 1]
    )

    figure.savefig(
        FIGURE_FOLDER / "aggregation_agreement.pdf",
        bbox_inches="tight",
    )
    figure.savefig(
        FIGURE_FOLDER / "aggregation_agreement.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)


def create_best_encoder_chart():
    data = pd.read_csv(
        RESULTS_FOLDER / "mean_rank.csv"
    )
    data = clean_encoder_names(data)

    best = data[
        data["mean_rank"]
        == data.groupby(
            ["model", "scoring"]
        )["mean_rank"].transform("min")
    ].copy()

    best["model"] = best["model"].replace(
        MODEL_NAMES
    )
    best["scoring"] = best["scoring"].map(
        SCORING_NAMES
    )

    summary = (
        best.groupby(
            ["model", "scoring"],
            as_index=False,
        )["encoder"]
        .apply(", ".join)
        .rename(columns={"encoder": "Best encoder"})
    )

    summary = summary.rename(
        columns={
            "model": "Model",
            "scoring": "Metric",
        }
    )

    figure, axis = plt.subplots(
        figsize=(8, 4)
    )

    axis.axis("off")
    axis.set_title(
        "Best Encoder by Model and Metric",
        fontsize=16,
        pad=12,
    )

    table = axis.table(
        cellText=summary.values,
        colLabels=summary.columns,
        colWidths=[
            0.30,
            0.30,
            0.40,
        ],
        loc="center",
        cellLoc="center",
        bbox=[
            0.05,
            0.15,
            0.90,
            0.70,
        ],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)

    for cell in table.get_celld().values():
        cell.set_linewidth(0.8)

    figure.savefig(
        FIGURE_FOLDER / "best_encoder_summary.pdf",
        bbox_inches="tight",
    )
    figure.savefig(
        FIGURE_FOLDER / "best_encoder_summary.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)


def main():
    FIGURE_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    create_mean_rank_chart()
    create_stability_chart()
    create_aggregation_chart()
    create_best_encoder_chart()

    print(
        "Figures saved to:",
        FIGURE_FOLDER,
    )


if __name__ == "__main__":
    main()