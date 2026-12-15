# SynthCommerce

## Synthetic Data Generation for E-Business

Academic research project - P13
Technical University of Cluj-Napoca

## Overview

SynthCommerce is an experimental framework for generating
and evaluating synthetic tabular e-commerce data.

The project investigates three research questions:

1. Can synthetic data reproduce the statistical properties
   of real e-commerce data?
2. Can synthetic data be used to train machine learning models?
3. Can synthetic data reduce empirical record disclosure risks?

## Implemented Generators

- Independent Sampling Baseline
- CTGAN - Conditional Tabular Generative Adversarial Network
- TVAE - Tabular Variational Autoencoder

## Technologies

- Python 3.12
- PyTorch and NVIDIA CUDA
- Synthetic Data Vault (SDV)
- Pandas and NumPy
- Scikit-learn
- Streamlit and Plotly
- Matplotlib
- Pytest

## Dataset

The project uses the Online Retail II dataset from the
UCI Machine Learning Repository.

Source:
https://archive.ics.uci.edu/dataset/502/online+retail+ii

Citation:
Chen, D. (2012). Online Retail II. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D

Dataset license: CC BY 4.0.

The original dataset contains 1,067,371 transaction records.
After preprocessing, 1,003,211 valid records remain.

The final experimental representation contains seven attributes:

- StockCode
- Quantity
- Price
- Country
- Month
- DayOfWeek
- Hour

Invoice identifiers are used for independent dataset splitting
but are excluded from the generative models.

## Architecture

    Online Retail II
          |
    Data Preprocessing
          |
    Invoice-based Data Splitting
          |
    Real Training Dataset
          |
    +-----+--------+------+
    |              |      |
    Baseline     CTGAN   TVAE
    |              |      |
    +--------------+------+
          |
    Synthetic Datasets
          |
    Evaluation Framework
          |
    +-- Statistical Fidelity
    +-- Machine Learning Utility
    +-- Privacy Indicators
    +-- Computational Performance
          |
    Streamlit Dashboard

## Experimental Design

| Experiment | Selected rows | Product categories | Epochs |
|---|---:|---:|---:|
| E1 | 19,948 | 201 | 30 |
| E2 | 19,948 | 201 | 100 |
| E3 | 19,948 | 201 | 300 |
| E4 | 99,991 | 201 | 300 |
| E5 | 99,991 | 1,001 | 300 |

The category count includes the OTHER category.

The selected configuration was evaluated using three generator
seeds: 42, 123 and 2026.

### Final Configuration

| Parameter | Value |
|---|---:|
| Training records | 80,128 |
| Validation records | 19,863 |
| Independent holdout records | 193,903 |
| Synthetic records per generator | 80,128 |
| Product categories | 1,001 |
| Epochs | 300 |
| Batch size | 500 |
| Generator seeds | 42, 123, 2026 |
| Evaluation seed | 42 |

## Evaluation Methodology

### Statistical Fidelity

- Descriptive statistics
- Kolmogorov-Smirnov statistic
- Total Variation Distance
- Spearman correlation differences
- Product category coverage
- Product-level median price error

### Machine Learning Utility

Classification:
Prediction of high-value transaction records.

Regression:
Prediction of product prices.

Evaluation protocols:

- TRTR: Train on Real, Test on Real
- TSTR: Train on Synthetic, Test on Real

Classification metrics:

- Accuracy
- Balanced accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average precision

Regression metrics:

- MAE
- RMSE
- R-squared

### Privacy Indicators

- Exact Match Percentage
- Distance to Closest Record (DCR)
- Nearest Neighbor Distance Ratio (NNDR)
- Min-max scaling
- Robust quantile-based scaling

These empirical indicators do not provide formal privacy guarantees.

## Experimental Results

### Statistical Fidelity - Three Seeds

Mean +/- sample standard deviation.

| Metric | Baseline | CTGAN | TVAE |
|---|---:|---:|---:|
| Mean KS | 0.0347 +/- 0.0002 | 0.1959 +/- 0.0511 | 0.0731 +/- 0.0107 |
| Mean TVD | 0.0101 +/- 0.0005 | 0.2481 +/- 0.0358 | 0.2168 +/- 0.0183 |
| Correlation error | 0.2665 | 0.0929 | 0.0895 |
| Product price error | 1.1317 | 1.2005 | 0.2570 |
| Valid rows | 100% | 100% | 100% |

### Independent Holdout - Classification

| Model | F1 | ROC-AUC | Balanced accuracy |
|---|---:|---:|---:|
| Dummy | 0.0000 | 0.5000 | 0.5000 |
| Real | 0.3982 | 0.6287 | 0.5942 |
| Baseline | 0.2502 | 0.4833 | 0.4905 |
| CTGAN | 0.2269 | 0.5304 | 0.5214 |
| TVAE | 0.3597 | 0.5774 | 0.5575 |

![Holdout classification](docs/figures/19_validation_holdout_f1.png)

TVAE preserves approximately 90.33% of the real-data F1-score
on the independent holdout dataset.

### Independent Holdout - Regression

| Model | MAE | RMSE | R-squared |
|---|---:|---:|---:|
| Dummy | 2.1542 | 4.5643 | -0.0818 |
| Real | 1.7370 | 4.2712 | 0.0527 |
| Baseline | 2.4741 | 4.5691 | -0.0842 |
| CTGAN | 2.5703 | 4.5918 | -0.0959 |
| TVAE | 1.7738 | 4.1044 | 0.1250 |

![Holdout regression](docs/figures/20_validation_holdout_mae.png)

### Privacy Results

| Model | Exact match (%) | Median robust DCR |
|---|---:|---:|
| Real Holdout | 6.4326 | 0.1567 |
| Baseline | 2.4985 | 0.1615 |
| CTGAN | 0.0154 | 0.2045 |
| TVAE | 0.3170 | 0.1554 |

![Exact matches](docs/figures/15_exact_match.png)

### Computational Performance

| Generator | Mean training time (seconds) |
|---|---:|
| Baseline | 0 |
| CTGAN | 2737.59 |
| TVAE | 901.57 |

Experiments were performed on an NVIDIA GeForce RTX 3050
Laptop GPU with 6 GB VRAM.

![Performance](docs/figures/18_performance.png)

## Main Findings

- Independent sampling preserves marginal distributions but
  fails to preserve important dependencies.
- CTGAN achieves complete product category coverage and the
  lowest exact match percentage.
- TVAE provides the strongest overall machine learning utility
  among the evaluated synthetic generators.
- Increasing the training dataset size substantially improved
  TVAE categorical diversity in the evaluated configurations.
- TVAE requires less average training time than CTGAN.

## Limitations

- Experiments use a single historical e-commerce dataset.
- Only three generator seeds were evaluated.
- Rare categories remain difficult to model.
- Extreme transaction values are underrepresented by neural
  generators.
- Absolute predictive performance remains modest.
- Privacy metrics do not establish differential privacy
  or formal anonymization.
- Runtime depends on hardware and execution conditions.

## Repository Structure

    SynthCommerce/
    |-- src/
    |   |-- preprocessing.py
    |   |-- preprocessing_v2.py
    |   |-- run_experiment.py
    |   |-- evaluate_holdout.py
    |   |-- generate_figures.py
    |   |-- generators/
    |   |-- evaluation/
    |-- dashboard/
    |   |-- app.py
    |-- experiments/
    |-- results_v2/
    |-- results_final/
    |-- results_holdout/
    |-- archives/
    |-- tests/
    |   |-- test_pipeline.py
    |-- docs/
    |   |-- figures/
    |-- requirements.txt
    |-- README.md

## Installation

Windows PowerShell:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

Verify CUDA:

    python -c "import torch; print(torch.cuda.is_available())"

A CUDA-compatible PyTorch installation is required to reproduce
the original GPU training environment.

## Reproduction

Download Online Retail II from UCI and place the extracted
Excel file at:

    data/raw/online_retail_II.xlsx

Inspect preprocessing options:

    python -m src.preprocessing --help
    python -m src.preprocessing_v2 --help

The V2 preprocessing pipeline requires the original development
split artifacts. Restore or reconstruct these before running:

    python -m src.preprocessing_v2 --max-rows 100000 --top-products 200 1000

The complete historical experiment artifacts are not included
in the public repository. Existing aggregate results are provided,
but full reproduction requires rebuilding the development splits
and regenerating the excluded artifacts.

Train the selected configuration:

    python -m src.run_experiment train --experiment rows_100000_top_1000_seed_42 --model all --epochs 300 --seed 42

Evaluate:

    python -m src.run_experiment evaluate --experiment rows_100000_top_1000_seed_42 --epochs 300 --seed 42

Repeat with generator seeds 123 and 2026 using copies of the
same preprocessed datasets in separate experiment directories.

Existing results must be preserved or archived before rerunning
commands that refuse to overwrite previous outputs.

Independent holdout evaluation:

    python -m src.evaluate_holdout --seed 42
    python -m src.evaluate_holdout --seed 123
    python -m src.evaluate_holdout --seed 2026
    python -m src.evaluate_holdout --aggregate

## Interactive Dashboard

Run:

    python -m streamlit run dashboard/app.py

Open:

    http://localhost:8501

The dashboard provides:

- Project overview
- Live synthetic data generation
- Dataset exploration
- Experiment comparison
- Statistical fidelity
- Machine learning utility
- Privacy analysis
- Computational performance
- Independent holdout results

Live generation and dataset exploration require the locally
generated datasets and trained models.

## Testing

Run:

    python -m pytest tests -v

Generate XML test report:

    python -m pytest tests -v --junitxml=docs/test_report.xml

The original local experiment passed all 48 integrity and
consistency tests.

These tests require the local experimental artifacts.

## Figures

Twenty research figures are available in PNG and PDF formats
under docs/figures/.

Regenerate after restoring all required experiment artifacts:

    python -m src.generate_figures

## Data and Artifact Availability

Raw data, processed real data, invoice identifiers, synthetic
datasets and serialized trained models are excluded from the
public repository.

Aggregate results, experimental configurations, source code,
tests and research figures are included.

## Project Status

Experimental evaluation and pipeline integrity testing completed.
Interactive dashboard implemented; full interface testing pending.

## Disclaimer

This project is intended for academic and research purposes.
Synthetic data should not be assumed to be anonymous solely
because it was generated by a machine learning model.
