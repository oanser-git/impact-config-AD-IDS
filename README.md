# Impact of Configuration on AD IDS — Reproducibility Package

This repository contains the core codebase for reproducing the experiments from *"An Empirical Study on Configuration Robustness of Unsupervised IDS"* (NOMS 2026).

## Installation

```bash
uv venv
uv pip install -r requirements.txt
```

## Data

Place day-level CSV files into:
- `data/ids2017/day_0.csv` … `day_3.csv`
- `data/ids2018/day_4.csv` … `day_13.csv`

Each CSV must contain the 14 features listed in `config/experiments.yaml` plus a `"Label"` column. `"BENIGN"` denotes benign traffic; any other string is treated as an attack family.

## Running Experiments

### Full pipeline (recommended)
```bash
uv run python scripts/run_all_experiments.py --bo-iterations 200
```

### Individual experiments
```bash
# Oracle: per-day Bayesian optimization
uv run python scripts/run_oracle.py

# Low-budget strategies: Default, Overall, 10% Sample
uv run python scripts/run_low_budget.py --strategies all

# Day-to-day configuration transfer
uv run python scripts/run_transfer.py

# Cross-year attack-family transfer
uv run python scripts/run_cross_year_transfer.py
```

### Generate figures
```bash
uv run python scripts/generate_all_figures.py
```

## Paper Correspondence

| Code module | Paper section |
|-------------|--------------|
| `config/model.yaml` | Table 2: 7 IF hyperparameters |
| `config/experiments.yaml` | Table 1: 14 features |
| `src/data/splitter.py` | Sec. IV-B: Nested 5×4 CV protocol |
| `src/tuning/bayesian_opt.py` | Sec. IV-B: BO with 200 iterations, 5 seed points |
| `src/experiments/oracle.py` | Sec. V-A: Per-day oracle θ*_i = BO(D_i) |
| `src/experiments/low_budget.py` | Sec. V-A: Default, Overall, 10% Sample |
| `src/experiments/transfer.py` | Sec. V-B: Day-to-day PPD + cross-year attack transfer |
| `src/visualization/main_results.py` | Fig. 3a: Daily results overlays |
| `src/visualization/transfer_plots.py` | Fig. 3b, 3c: Transferability plots |

## Configuration

- Edit `config/model.yaml` to change BO budget or hyperparameter ranges.
- Edit `config/experiments.yaml` to change feature lists, fold counts, or label column.
