from pathlib import Path

import pandas as pd


RESULTS_FILE = Path("analysis/experimental_results/no tuning/_concatenated.csv")
OUTPUT_FOLDER = Path("analysis/proposal_results")


def main():
    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = pd.read_csv(RESULTS_FILE)

    # Average the five cross-validation folds.
    fold_col = ["dataset", "encoder", "model", "scoring"]
    grouped_folds = results.groupby(
        fold_col,
        as_index=False,
    )
    fold_means = grouped_folds["cv_score"].mean()

    fold_means_path = OUTPUT_FOLDER / "fold_means.csv"
    fold_means.to_csv(
        fold_means_path,
        index=False,
    )

    # Rank encoders within each dataset.
    dataset_col = ["dataset", "model", "scoring"]
    grouped_datasets = fold_means.groupby(dataset_col)
    dataset_ranks = grouped_datasets["cv_score"].rank(
        ascending=False,
        method="average",
    )
    fold_means["dataset_rank"] = dataset_ranks

    # Average ranks across datasets.
    rank_col = ["model", "scoring", "encoder"]
    grouped_ranks = fold_means.groupby(
        rank_col,
        as_index=False,
    )
    averaged_ranks = grouped_ranks["dataset_rank"].mean()

    renamed_col = {"dataset_rank": "mean_rank"}
    renamed_ranks = averaged_ranks.rename(columns=renamed_col)

    sort_col = ["model", "scoring", "mean_rank"]
    mean_ranks = renamed_ranks.sort_values(sort_col)

    mean_ranks_path = OUTPUT_FOLDER / "mean_rank.csv"
    mean_ranks.to_csv(
        mean_ranks_path,
        index=False,
    )

    mean_ranks_text = mean_ranks.to_string(index=False)

    print("Saved fold means to:", fold_means_path)
    print("Saved mean ranks to:", mean_ranks_path)
    print(mean_ranks_text)


if __name__ == "__main__":
    main()