from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RESULTS_FILE = Path("analysis/proposal_results/fold_means.csv")
OUTPUT_FOLDER = Path("analysis/proposal_results")

NUMBER_OF_SPLITS = 100
RANDOM_SEED = 42


def average_encoder_ranks(scores):
    ranks = scores.rank(
        axis=1,
        ascending=False,
        method="average",
    )
    averages = ranks.mean()
    return averages


def compare_halves(scores, random_generator):
    """Compare rankings from two random halves of the datasets."""
    datasets = np.array(scores.index)
    shuffled_datasets = random_generator.permutation(datasets)

    middle = len(shuffled_datasets) // 2

    first_half = scores.loc[shuffled_datasets[:middle]]
    second_half = scores.loc[shuffled_datasets[middle:]]

    first_ranks = average_encoder_ranks(first_half)
    second_ranks = average_encoder_ranks(second_half)

    second_ranks = second_ranks.reindex(first_ranks.index)

    spearman_result = spearmanr(
        first_ranks,
        second_ranks,
    )
    correlation = spearman_result[0]

    return correlation


def analyze_group(scores, random_generator):
    correlations = []

    for _split_number in range(NUMBER_OF_SPLITS):
        correlation = compare_halves(
            scores,
            random_generator,
        )
        correlations.append(correlation)

    mean_spearman = np.mean(correlations)
    std_spearman = np.std(correlations, ddof=1)
    min_spearman = np.min(correlations)
    max_spearman = np.max(correlations)

    summary = {
        "repetitions": NUMBER_OF_SPLITS,
        "mean_spearman": mean_spearman,
        "std_spearman": std_spearman,
        "min_spearman": min_spearman,
        "max_spearman": max_spearman,
    }
    return summary


def main():
    OUTPUT_FOLDER.mkdir(parents=True,exist_ok=True,)

    results = pd.read_csv(RESULTS_FILE)
    random_generator = np.random.default_rng(RANDOM_SEED)
    stability_rows = []
    groups = results.groupby(["model", "scoring"])

    for group_key, group in groups:
        model, scoring = group_key

        pivoted_scores = group.pivot(
            index="dataset",
            columns="encoder",
            values="cv_score",
        )
        scores = pivoted_scores.dropna()

        stability = analyze_group(
            scores,
            random_generator,
        )

        stability["model"] = model
        stability["scoring"] = scoring
        stability_rows.append(stability)

    raw_stability_results = pd.DataFrame(
        stability_rows
    )

    output_columns = [
        "model",
        "scoring",
        "repetitions",
        "mean_spearman",
        "std_spearman",
        "min_spearman",
        "max_spearman",
    ]
    stability_results = raw_stability_results[output_columns]

    stability_results_path = OUTPUT_FOLDER / "stability_results.csv"
    stability_results.to_csv(
        stability_results_path,
        index=False,
    )

    grouped_means = stability_results.groupby(
        "model",
        as_index=False,
    )["mean_spearman"].mean()

    renamed_columns = {
        "mean_spearman": "average_across_metrics"
    }
    summary = grouped_means.rename(columns=renamed_columns)

    stability_summary_path = OUTPUT_FOLDER / "stability_summary.csv"
    summary.to_csv(
        stability_summary_path,
        index=False,
    )

    results_text = stability_results.to_string(index=False)
    summary_text = summary.to_string(index=False)

    print(results_text)
    print("\nAverage across metrics:")
    print(summary_text)


if __name__ == "__main__":
    main()