from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests


RESULTS_FILE = Path(
    "analysis/proposal_results/fold_means.csv"
)
OUTPUT_FOLDER = Path("analysis/proposal_results")


def mean_ranks(scores):
    ranks = scores.rank(axis=1, ascending=False, method="average")
    averages = ranks.mean()
    sorted_averages = averages.sort_values()
    return sorted_averages


def copeland_ranks(scores):
    encoders = list(scores.columns)
    copeland_scores = {}
    for encoder in encoders:
        copeland_scores[encoder] = 0
    pair_rows = []

    for left, right in combinations(encoders, 2):
        diff = scores[left] - scores[right]

        left_only_wins = int((diff > 0).sum())
        right_only_wins = int((diff < 0).sum())
        ties = int((diff == 0).sum())

        left_wins = left_only_wins + 0.5 * ties
        right_wins = right_only_wins + 0.5 * ties

        if left_wins > right_wins:
            copeland_scores[left] += 1
            copeland_scores[right] -= 1
        elif right_wins > left_wins:
            copeland_scores[right] += 1
            copeland_scores[left] -= 1

        row = {
            "method": "copeland",
            "left_encoder": left,
            "right_encoder": right,
            "left_wins": left_wins,
            "right_wins": right_wins,
            "ties": ties,
        }
        pair_rows.append(row)

    final_scores = pd.Series(copeland_scores)
    ranks = final_scores.rank(ascending=False, method="average")

    return final_scores, ranks, pair_rows


def wilcoxon_holm_ranks(scores):
    encoders = list(scores.columns)
    pairs = []
    p_values = []

    for left, right in combinations(encoders, 2):
        raw_diff = scores[left] - scores[right]
        diff = raw_diff.dropna()

        try:
            statistic, p_value = wilcoxon(
                diff,
                zero_method="wilcox",
                alternative="two-sided",
            )
        except ValueError:
            p_value = 1.0

        mean_diff = diff.mean()
        pairs.append((left, right, mean_diff))
        p_values.append(p_value)

    test_results = multipletests(
        p_values,
        alpha=0.05,
        method="holm",
    )
    rejected = test_results[0]
    corrected_p_values = test_results[1]

    wilcoxon_scores = {}
    for encoder in encoders:
        wilcoxon_scores[encoder] = 0


    pair_rows = []
    num_pairs = len(pairs)


    for i in range(num_pairs):
        left, right, mean_diff = pairs[i]
        significant = bool(rejected[i])
        corrected_p = corrected_p_values[i]

        if significant:
            if mean_diff > 0:
                wilcoxon_scores[left] += 1
                wilcoxon_scores[right] -= 1
            elif mean_diff < 0:
                wilcoxon_scores[left] -= 1
                wilcoxon_scores[right] += 1

        row = {
            "method": "wilcoxon_holm",
            "left_encoder": left,
            "right_encoder": right,
            "mean_difference": mean_diff,
            "holm_p_value": corrected_p,
            "significant": significant,
        }
        pair_rows.append(row)

    final_scores = pd.Series(wilcoxon_scores)
    ranks = final_scores.rank(ascending=False, method="average")

    return final_scores, ranks, pair_rows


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


def add_rank_rows(rows, model, scoring, method, scores, ranks,):
    """Add one method's rankings to the output table."""
    for encoder in scores.index:
        row = {
            "model": model,
            "scoring": scoring,
            "method": method,
            "encoder": encoder,
            "score": scores[encoder],
            "rank": ranks[encoder],
        }
        rows.append(row)


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    results = pd.read_csv(RESULTS_FILE)

    ranking_rows = []
    pairwise_rows = []
    comparison_rows = []

    groups = results.groupby(["model", "scoring"])

    for group_key, group in groups:
        model, scoring = group_key
        scores = group.pivot(
            index="dataset",
            columns="encoder",
            values="cv_score",
        )

        # Calculate the rankings
        mean_rank_values = mean_ranks(scores)

        copeland_scores, copeland_rank_values, copeland_pairs = (
            copeland_ranks(scores)
        )

        wilcoxon_scores, wilcoxon_rank_values, wilcoxon_pairs = (
            wilcoxon_holm_ranks(scores)
        )

        # Pairwise test
        all_pairs = copeland_pairs + wilcoxon_pairs
        for row in all_pairs:
            row["model"] = model
            row["scoring"] = scoring
            pairwise_rows.append(row)

        # Per-encoder ranking
        add_rank_rows(
            ranking_rows,
            model,
            scoring,
            "mean_rank",
            mean_rank_values,
            mean_rank_values,
        )
        add_rank_rows(
            ranking_rows,
            model,
            scoring,
            "copeland",
            copeland_scores,
            copeland_rank_values,
        )
        add_rank_rows(
            ranking_rows,
            model,
            scoring,
            "wilcoxon_holm",
            wilcoxon_scores,
            wilcoxon_rank_values,
        )

        # Comparing Copeland and Wilcoxon-Holm vs mean rank
        mean_rank_best = best_encoders(mean_rank_values)
        mean_rank_best_text = "; ".join(sorted(mean_rank_best))

        methods_to_compare = [
            ("copeland", copeland_rank_values),
            ("wilcoxon_holm", wilcoxon_rank_values),
        ]

        for method, method_ranks in methods_to_compare:
            method_best = best_encoders(method_ranks)
            method_best_text = "; ".join(sorted(method_best))

            aligned_mean_ranks = mean_rank_values.reindex(scores.columns)
            aligned_method_ranks = method_ranks.reindex(scores.columns)

            rho, rho_p = spearmanr(
                aligned_mean_ranks,
                aligned_method_ranks,
            )
            overlap = jaccard(mean_rank_best, method_best)

            row = {
                "model": model,
                "scoring": scoring,
                "method": method,
                "spearman_rho": rho,
                "spearman_p_value": rho_p,
                "jaccard_best": overlap,
                "mean_rank_best": mean_rank_best_text,
                "method_best": method_best_text,
            }
            comparison_rows.append(row)

    # Save to CSV
    rankings_df = pd.DataFrame(ranking_rows)
    rankings_path = OUTPUT_FOLDER / "aggregation_rankings.csv"
    rankings_df.to_csv(rankings_path, index=False)
    print("Saved aggregation rankings.")

    pairwise_df = pd.DataFrame(pairwise_rows)
    pairwise_path = OUTPUT_FOLDER / "pairwise_tests.csv"
    pairwise_df.to_csv(pairwise_path, index=False)
    print("Saved pairwise test results.")

    comparisons_df = pd.DataFrame(comparison_rows)
    comparisons_path = OUTPUT_FOLDER / "aggregation_comparisons.csv"
    comparisons_df.to_csv(comparisons_path, index=False)
    print("Saved aggregation comparisons.")


if __name__ == "__main__":
    main()