# Volatility-Adaptive Online Learning for Non-Stationary Time Series (VAOL)

A research-quality Python implementation for the ICML-style paper:
**"Online Learning with Volatility-Adaptive Step Sizes for Non-Stationary Time Series"**

## Overview

This repository implements online convex forecasting algorithms (OGD/OMD variants) that adapt learning rates using detected volatility. It provides reproducible experiments on synthetic drift and real datasets, generating publication-ready plots and tables.

**Key Features:**
- Volatility-Adaptive Online Mirror Descent (VA-OMD)
- Multiple baseline algorithms (OGD, AdaGrad, RMSProp)
- Drift detection with automatic restarts (Page-Hinkley, CUSUM)
- Synthetic data generators (piecewise AR, smooth drift, volatility shocks)
- Real data loaders for temperature and finance datasets
- Comprehensive evaluation with rolling oracle regret proxy
- Publication-ready plots and summary tables

## Installation

```bash
# Clone or navigate to the repository
cd repo

# Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## Quick Start

### Run a Single Experiment

```bash
# Run synthetic piecewise experiment
python -m vaol.experiments.run_experiment --config configs/synthetic_piecewise.yaml

# Run synthetic smooth drift experiment
python -m vaol.experiments.run_experiment --config configs/synthetic_smooth.yaml

# Run real temperature experiment (requires data/temperature.csv)
# Note: You must provide your own CSV file with 'date' and 'temperature' columns
python -m vaol.experiments.run_experiment --config configs/real_temperature.yaml

# Run real finance experiment (requires data/finance.csv)
# Note: You must provide your own CSV file with 'date' and 'close' columns
python -m vaol.experiments.run_experiment --config configs/real_finance.yaml
```

### Output Location

All outputs are saved to:
```
outputs/<exp_name>/<timestamp>/
├── logs_<method>.csv      # Per-step logs for each method
├── summary.json           # Summary metrics
├── cumulative_loss.png    # Cumulative loss plot
├── cumulative_loss.pdf
├── step_sizes.png         # Learning rate evolution
├── volatility_signal.png  # Volatility signal with drift markers
├── regret_proxy.png       # Regret proxy plot
└── summary_table.csv      # Summary table
```

### Run Parameter Sweep

```bash
python -m vaol.experiments.sweep --config configs/synthetic_piecewise.yaml
```

### Run Tests

```bash
pytest tests/ -v
```

## Adding a New Dataset

1. Place your CSV file in the `data/` folder
2. The CSV should have at least two columns:
   - A date column (e.g., `date`, `Date`, `timestamp`)
   - A value column (e.g., `value`, `close`, `temperature`)
3. Create a new config file in `configs/`:

```yaml
experiment:
  name: "my_dataset"
  seed: 42

data:
  type: "real"
  source: "custom"
  path: "data/my_dataset.csv"
  date_col: "date"
  value_col: "value"
  standardize: true
  handle_missing: "ffill"  # or "drop"

# ... rest of config
```

## Configuration

All experiments are driven by YAML configuration files. Key sections:

- **experiment**: Name, seed, output settings
- **data**: Dataset type (synthetic/real), parameters
- **model**: Feature extraction settings (lag order p)
- **learners**: List of algorithms with hyperparameters
- **evaluation**: Protocol settings, oracle window size
- **plots**: Plot generation settings

See `configs/` for example configurations.

## Project Structure

```
repo/
├── README.md
├── requirements.txt
├── pyproject.toml
├── src/
│   └── vaol/
│       ├── __init__.py
│       ├── config.py           # Configuration dataclasses
│       ├── utils/              # Utilities (seed, logging, metrics, math)
│       ├── data/               # Data generators and loaders
│       ├── models/             # Feature extraction, linear models
│       ├── losses/             # Loss functions
│       ├── online/             # Online learning algorithms
│       ├── eval/               # Evaluation protocol
│       └── experiments/        # Experiment runners
├── configs/                    # YAML configuration files
├── tests/                      # Unit tests
├── data/                       # Place real datasets here
└── outputs/                    # Generated outputs
```

## Algorithms

### Baselines
- **OGD**: Online Gradient Descent with fixed step size
- **AdaGrad**: Adaptive gradient with accumulated squared gradients
- **RMSProp**: Exponential moving average of squared gradients

### Proposed
- **VA-OMD**: Volatility-Adaptive Online Mirror Descent
  - Residual volatility mode
  - Gradient volatility mode
  - Optional drift-triggered restarts

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{vaol2026,
  title={Online Learning with Volatility-Adaptive Step Sizes for Non-Stationary Time Series},
  author={...},
  booktitle={International Conference on Machine Learning},
  year={2026}
}
```

## License

MIT License
