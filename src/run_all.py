from pathlib import Path

from src.main_no_tuning import main as run_experiment
from src.results_concatenator import concatenate_results
from src.analyze_baseline import main as analyze_baseline
from src.analyze_aggregations import main as analyze_aggregations
from src.analyze_friedman_nemenyi import main as analyze_friedman
from src.analyze_stability import main as analyze_stability


def main():
    print("Running E1...")
    run_experiment()

    failed_logs = list(
        Path(
            "analysis/experimental_results/no tuning/logs"
        ).glob("2_*.json")
    )

    if failed_logs:
        raise RuntimeError(
            f"{len(failed_logs)} experiment runs failed."
        )

    print("Combining results...")
    concatenate_results(
        "no tuning",
        force=True,
        ignore_concatenated=True,
    )

    print("Running baseline analysis...")
    analyze_baseline()

    print("Running aggregation analysis...")
    analyze_aggregations()

    print("Running Friedman-Nemenyi analysis...")
    analyze_friedman()

    print("Running stability analysis...")
    analyze_stability()

    print("Everything completed successfully.")


if __name__ == "__main__":
    main()