# A Benchmark of Categorical Encoders for Binary Classification

This repository contains a replication and extension of the experimental study:

> [A benchmark of categorical encoders for binary classification](https://neurips.cc/virtual/2023/poster/73555)

This project reproduces the original benchmarking workflow and adds a focused analysis of encoder performance across models, metrics, aggregation methods, and random dataset halves.

## Project scope

The replication evaluates categorical encoders for binary classification using:

- 14 OpenML binary-classification datasets
- 8 categorical encoders
- 3 classification models:
  - Decision tree
  - k-nearest neighbors
  - Logistic regression
- 2 evaluation metrics:
  - Balanced accuracy
  - ROC AUC
- 5-fold stratified cross-validation
- Fixed random seed: `42`
- No hyperparameter tuning

The final no-tuning experiment produced:

- 112 encoder–dataset evaluations
- 3,360 fold-level results
- 0 failed runs

## Main findings

The best encoder depended on the model and metric:

| Model | Balanced accuracy | ROC AUC |
|---|---|---|
| Decision tree | Ordinal | Ordinal |
| Logistic regression | One-Hot | One-Hot |
| k-NN | WoE | WoE |

The mean-rank analysis also showed that `Drop` consistently performed worst across the evaluated settings.

## Repository structure

```text
.
├── analysis/
│   └── proposal_results/
├── src/
│   ├── config.py
│   ├── main_no_tuning.py
│   ├── analyze_baseline.py
│   ├── analyze_aggregations.py
│   ├── analyze_friedman_nemenyi.py
│   ├── analyze_stability.py
│   ├── create_figures.py
│   ├── results_concatenator.py
│   └── run_all.py
├── requirements-no-rpy2.txt
└── README.md
```

The experiment outputs in `analysis/proposal_results/` are generated locally and excluded from version control.

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
uv pip install --python .venv/bin/python -r requirements-no-rpy2.txt
```

## Running the experiments

Run the complete analysis pipeline with:

```bash
python -m src.run_all
```

Individual analysis scripts can also be run separately:

```bash
python src/analyze_baseline.py
python src/analyze_aggregations.py
python src/analyze_friedman_nemenyi.py
python src/analyze_stability.py
python src/create_figures.py
```

## Generated figures

The main figures are stored in:

```text
analysis/proposal_results/
```

The figures summarize:

- Encoder mean ranks
- Best encoders by model and metric
- Agreement between aggregation methods
- Ranking stability across random dataset halves

## Reproducing the original project

The original experiment and analysis code are available in the upstream repository:

[DrCohomology/EncoderBenchmarking](https://github.com/DrCohomology/EncoderBenchmarking)

The original project includes additional models, encoders, aggregation strategies, and optional dependencies that are not required for the focused replication reported here.

## Optional dependencies

Some original encoders require R and `rpy2`.

For Kemeny aggregation, the original project requires Gurobi and its Python API.

These dependencies are not required for the final no-tuning replication described above.