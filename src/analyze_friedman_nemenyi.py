from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr
from scikit_posthocs import posthoc_nemenyi_friedman


RESULTS_FILE = Path(
    "analysis/proposal_results/fold_means.csv"
)
OUTPUT_FOLDER = Path("analysis/proposal_results")


def mean_ranks(scores):
    ranks = scores.rank(axis=1, ascending=False, method="average")
    averages = ranks.mean()
    sorted_averages = averages.sort_values()
    return sorted_averages

def nemenyi_ranks(scores, model, scoring):
    encoders = list(scores.columns)

    encoder_arrays = []
    for encoder in encoders:
        column_values = scores[encoder].to_numpy()
        encoder_arrays.append(column_values)

    friedman_result = friedmanchisquare(*encoder_arrays)
    friedman_statistic = friedman_result[0]
    friedman_p_value = friedman_result[1]

    rank_matrix = scores.rank(
        axis=1,
        ascending=False,
        method="average",
    )
    reset_ranks = rank_matrix.reset_index(drop=True)
    p_values = posthoc_nemenyi_friedman(reset_ranks)

    average_ranks = mean_ranks(scores)
    significant_scores = {}
    for encoder in encoders:
        significant_scores[encoder] = 0

    pair_rows = []

    for left, right in combinations(encoders, 2):
        raw_p_value = p_values.loc[left, right]
        p_value = float(raw_p_value)

        # A lower mean rank is better.
        right_mean_rank = average_ranks[right]
        left_mean_rank = average_ranks[left]
        mean_rank_diff= right_mean_rank - left_mean_rank

        significant = p_value < 0.05

        if significant:
            if mean_rank_diff> 0:
                significant_scores[left] += 1
                significant_scores[right] -= 1
            elif mean_rank_diff< 0:
                significant_scores[left] -= 1
                significant_scores[right] += 1

        row = {
            "model": model,
            "scoring": scoring,
            "left_encoder": left,
            "right_encoder": right,
            "friedman_statistic": friedman_statistic,
            "friedman_p_value":friedman_p_value,
            "nemenyi_p_value":p_value,
            "significant": significant,
            "mean_rank_diff": mean_rank_diff,
        }
        pair_rows.append(row)

    final_scores = pd.Series(significant_scores)
    ranks = final_scores.rank(
        ascending=False,
        method="average",
    )

    return (
        final_scores,
        ranks,
        pair_rows,
        friedman_statistic,
        friedman_p_value,
    )


def best_encoders(ranks):
    best_rank = ranks.min()
    winners = set()

    for encoder, rank in ranks.items():
        if rank == best_rank:
            winners.add(encoder)

    return winners


def jaccard(first_set, second_set):
    union = first_set.union(second_set)
    total_unique = len(union)

    if total_unique == 0:
        return 1.0

    intersection = first_set.intersection(second_set)

    similarity = len(intersection) / total_unique
    return similarity


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    results = pd.read_csv(RESULTS_FILE)

    ranking_rows = []
    pair_rows = []
    comparison_rows = []

    groups = results.groupby(["model", "scoring"])

    for group_key, group in groups:
        model, scoring = group_key

        scores = group.pivot(
            index="dataset",
            columns="encoder",
            values="cv_score",
        )

        baseline_ranks = mean_ranks(scores)

        nemenyi_output = nemenyi_ranks(
            scores,
            model,
            scoring,
        )
        nemenyi_scores = nemenyi_output[0]
        nemenyi_rank_values = nemenyi_output[1]
        current_pairs = nemenyi_output[2]
        friedman_statistic = nemenyi_output[3]
        friedman_p_value = nemenyi_output[4]

        pair_rows.extend(current_pairs)

        for encoder in scores.columns:
            rank_row = {
                "model": model,
                "scoring": scoring,
                "encoder": encoder,
                "mean_rank": baseline_ranks[encoder],
                "nemenyi_score": nemenyi_scores[encoder],
                "nemenyi_rank": nemenyi_rank_values[encoder],
                "friedman_statistic": friedman_statistic,
                "friedman_p_value": friedman_p_value,
            }
            ranking_rows.append(rank_row)

        aligned_baseline = baseline_ranks.reindex(scores.columns)
        aligned_nemenyi = nemenyi_rank_values.reindex(scores.columns)

        rho, rho_p = spearmanr(
            aligned_baseline,
            aligned_nemenyi,
        )

        baseline_best = best_encoders(aligned_baseline)
        nemenyi_best = best_encoders(aligned_nemenyi)

        overlap = jaccard(baseline_best, nemenyi_best)
        sorted_baseline_best = sorted(baseline_best)
        sorted_nemenyi_best = sorted(nemenyi_best)
        mean_rank_best_text = "; ".join(sorted_baseline_best)
        nemenyi_best_text = "; ".join(sorted_nemenyi_best)

        comparison_row = {
            "model": model,
            "scoring": scoring,
            "spearman_rho": rho,
            "spearman_p_value": rho_p,
            "jaccard_best": overlap,
            "mean_rank_best": mean_rank_best_text,
            "nemenyi_best": nemenyi_best_text,
        }
        comparison_rows.append(comparison_row)

    rankings_df = pd.DataFrame(ranking_rows)
    rankings_path = OUTPUT_FOLDER / "friedman_nemenyi_rankings.csv"
    rankings_df.to_csv(rankings_path, index=False)
    print("Saved Friedman-Nemenyi rankings.")

    pairs_df = pd.DataFrame(pair_rows)
    pairs_path = OUTPUT_FOLDER / "friedman_nemenyi_pairs.csv"
    pairs_df.to_csv(pairs_path, index=False)
    print("Saved Friedman-Nemenyi pairwise tests.")

    comparisons_df = pd.DataFrame(comparison_rows)
    comparisons_path = OUTPUT_FOLDER / "friedman_nemenyi_comparisons.csv"
    comparisons_df.to_csv(comparisons_path, index=False)
    print("Saved Friedman-Nemenyi comparisons.")


if __name__ == "__main__":
    main()