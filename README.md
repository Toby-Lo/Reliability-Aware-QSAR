# Reliability-Aware QSAR for NSD2 Inhibitor Prioritization

A computational workflow for developing and evaluating machine-learning QSAR models for NSD2 and applying them to virtual screening, candidate prioritization, molecular docking, and molecular dynamics (MD) analysis.

## Workflow

![Computational workflow](figures/main/workflow.png)

The workflow combines ligand-based and structure-based computational approaches. QSAR predictions are used to prioritize compounds from a large screening library, while applicability-domain and ADMET assessments provide additional information for evaluating candidate reliability and developability. Selected compounds can then undergo molecular docking and MD analysis for further structural evaluation.

## Overview

This repository contains the data, configuration files, analysis scripts, and computational results associated with a reliability-aware QSAR and virtual-screening workflow targeting NSD2.

The workflow is designed to go beyond ranking compounds by predicted activity. It incorporates model validation, probability calibration, applicability-domain (AD) assessment, and ADMET-based prioritization to help evaluate the reliability and practical relevance of virtual-screening predictions.

The main computational stages are:

1. **Dataset preparation and exploratory analysis** — curate NSD2 bioactivity data, generate molecular features, and examine chemical-space characteristics.
2. **QSAR model development** — train and compare machine-learning classifiers using scaffold-aware data partitioning and hyperparameter optimization.
3. **Model reliability assessment** — evaluate predictive performance, calibrate predicted probabilities, assess applicability domains, and investigate model interpretation and robustness.
4. **Virtual screening** — prepare a screening library, apply molecular-property filters, generate model features, and perform QSAR-based inference.
5. **Candidate prioritization** — integrate predicted activity, applicability-domain support, and ADMET-related scores to prioritize compounds.
6. **Structure-based evaluation** — perform molecular docking and subsequent MD-based analyses on selected candidates.



## Repository Structure

```text
.
├── configs/
│   └── qsar/
│       └── nsd2_ml.yaml
│
├── data/
│   ├── raw/
│   │   └── nsd2/
│   │       ├── NSD2_chembl_act_2124.csv
│   │       └── NSD2_chembl_com_1265.csv
│   │
│   └── processed/
│       ├── nsd2/
│       │   ├── nsd2_final_dataset.csv
│       │   └── nsd2_final_dataset_feature_fingerprint.csv
│       │
│       └── docking/
│           └── 9CVD/
│               ├── docking_queue_priority_ADMET_TOP100.csv
│               └── docking_queue_priority_ADMET_TOP1000.csv
│
├── environments/
│   └── env.yaml
│
├── figures/
│   └── main/
│       └── workflow.png
│
├── results/
│   ├── qsar/
│   │   ├── exploration/
│   │   ├── qsar_ml_20260412_162829/
│   │   └── validation/
│   │
│   ├── screening/
│   │   └── virtual_screening/
│   │
│   └── docking/
│       └── prioritization/
│
├── scripts/
│   ├── qsar/
│   ├── screening/
│   ├── extended/
│   └── md/
│
├── utils/
│   ├── __init__.py
│   └── calibration_integration.py
│
└── README.md
```

### Directory Description

| Directory | Description |
|---|---|
| `configs/` | Configuration files for QSAR model development and analysis. |
| `data/raw/` | Raw NSD2 bioactivity and compound records. |
| `data/processed/` | Curated datasets, molecular features, and docking-priority compound lists. |
| `environments/` | Conda environment specification. |
| `figures/` | Workflow figures and other project illustrations. |
| `scripts/qsar/` | Dataset processing, model training, calibration, applicability-domain assessment, and model interpretation. |
| `scripts/screening/` | Virtual-screening preparation, inference, filtering, ADMET scoring, and ranking sensitivity analysis. |
| `scripts/extended/` | Additional validation, decoy benchmarking, sensitivity analyses, docking utilities, and supplementary analyses. |
| `scripts/md/` | Molecular dynamics input files and trajectory-analysis scripts. |
| `utils/` | Shared utility functions. |
| `results/` | Generated QSAR, virtual-screening, docking, and validation outputs. |

## Computational Workflow

### 1. Dataset Preparation and Exploratory Analysis

The initial stage processes NSD2 bioactivity records and compound information.

Relevant scripts:

- `scripts/qsar/step01_data_cleaning.py`
- `scripts/qsar/step02_data_analysis_cluster.py`

Input data:

- `data/raw/nsd2/NSD2_chembl_act_2124.csv`
- `data/raw/nsd2/NSD2_chembl_com_1265.csv`

Processed datasets:

- `data/processed/nsd2/nsd2_final_dataset.csv`
- `data/processed/nsd2/nsd2_final_dataset_feature_fingerprint.csv`

This stage prepares the curated dataset and molecular representations for subsequent QSAR model development.

### 2. QSAR Model Development

Relevant scripts:

- `scripts/qsar/step10_qsar_ml.py`
- `scripts/qsar/step11_training_summary.py`

Configuration:

- `configs/qsar/nsd2_ml.yaml`

The model-development workflow includes model training, hyperparameter optimization, cross-validation, and external evaluation. The configuration file defines the corresponding model and workflow settings.

Results are organized under:

```text
results/qsar/qsar_ml_20260412_162829/
```

This directory contains split-specific outputs, model evaluation summaries, predictions, and supporting analysis results.

### 3. Model Calibration, Reliability, and Interpretation

Relevant scripts:

| Script | Purpose |
|---|---|
| `step20_calibration.py` | Probability calibration |
| `step21_model_robustness.py` | Model robustness evaluation |
| `step22_applicability_domain.py` | Applicability-domain assessment |
| `step23_interpretations_tree.py` | Interpretation of tree-based models |
| `step24_interpretations_linear.py` | Interpretation of linear models |
| `step25_interpretations_kernel.py` | Interpretation of kernel-based models |

Additional analyses are available in `scripts/extended/`, including:

- Model comparison and statistical testing
- Applicability-domain weight and threshold sensitivity
- Scaffold novelty and chemical-space analysis
- Learning-curve analysis
- Decoy generation and benchmarking
- SHAP stability analysis
- External calibration and consistency checks

The corresponding outputs are primarily stored in the QSAR results directory.

### 4. Virtual Screening

Relevant scripts:

| Script | Purpose |
|---|---|
| `step30_vs_preparation.py` | Screening-library preparation |
| `step31_vs_druglike_filter.py` | Drug-like compound filtering |
| `step32_vs_features.py` | Molecular feature generation |
| `step33_vs_inference.py` | QSAR inference |
| `step34_ad_aware_filter.py` | Applicability-domain-aware filtering |
| `step35_admet_score.py` | ADMET scoring |
| `step36_weight_sensitivity_test.py` | Prioritization-weight sensitivity analysis |

All scripts are located in `scripts/screening/`.

The virtual-screening outputs are organized under:

```text
results/screening/virtual_screening/
```

This directory contains screening summaries, inference logs, filtered compound lists, ADMET-scored compounds, and ranking-sensitivity analyses.

### 5. Molecular Docking

Docking-related scripts and supporting analyses are available in:

```text
scripts/extended/
results/docking/prioritization/
data/processed/docking/9CVD/
```

The tracked docking-prioritization files include the NSD2 structure (`9CVD.pdb`), a reference ligand structure (`a1a0m.pdb`), selected candidate structures, and compound-prioritization tables.

The `9CVD` docking queue files provide candidate lists for subsequent structure-based evaluation.

### 6. Molecular Dynamics and Trajectory Analysis

MD input files and analysis scripts are located in:

```text
scripts/md/
```

The directory includes input files for system preparation, minimization, heating, equilibration, production MD, and several trajectory-analysis procedures.

Available analysis categories include:

- RMSD and RMSF
- Radius of gyration (RoG)
- Solvent-accessible surface area (SASA)
- Hydrogen-bond analysis
- Principal component analysis (PCA)
- Ligand RMSD
- MM/GBSA and MM/PBSA-related analyses
- Eigenvector and eigenvalue analysis

The repository contains MD input and analysis scripts; the complete simulation trajectories and all associated topology and restart files are not represented in the tracked file inventory.

## Installation

The repository provides a Conda environment specification:

```text
environments/env.yaml
```

Clone the repository:

```bash
git clone https://github.com/Toby-Lo/Reliability-Aware-QSAR.git
cd Reliability-Aware-QSAR
```

Create the Conda environment:

```bash
conda env create -f environments/env.yaml
```

Activate the environment:

```bash
conda activate <environment-name>
```

The environment name should be checked in `environments/env.yaml`.

Some stages may require additional external software or resources, particularly large-scale virtual screening, molecular docking, and molecular dynamics. Check the relevant scripts and input requirements before running these stages.

## Running the Workflow

The scripts are organized by computational stage and use numbered filenames to indicate their intended workflow order.

For example, the QSAR workflow includes:

```bash
python scripts/qsar/step01_data_cleaning.py
python scripts/qsar/step02_data_analysis_cluster.py
python scripts/qsar/step10_qsar_ml.py
python scripts/qsar/step11_training_summary.py
```

The subsequent calibration, reliability, and interpretation analyses are implemented in `step20`–`step25`.

The virtual-screening scripts are organized as `step30`–`step36`:

```bash
python scripts/screening/step30_vs_preparation.py
python scripts/screening/step31_vs_druglike_filter.py
python scripts/screening/step32_vs_features.py
python scripts/screening/step33_vs_inference.py
python scripts/screening/step34_ad_aware_filter.py
python scripts/screening/step35_admet_score.py
python scripts/screening/step36_weight_sensitivity_test.py
```

**Important:** These commands illustrate the script organization, not a guarantee that each script can be executed independently with default arguments. Before execution, inspect the configuration and script-level input paths, command-line arguments, and expected intermediate files. Some stages depend on outputs from earlier stages or on external datasets and software.

## Results and Reproducibility

The `results/` directory preserves intermediate and final outputs from model development, validation, virtual screening, and candidate prioritization.

Important result categories include:

- Cross-validation and external-test performance summaries
- Hyperparameter optimization results
- External prediction tables
- Probability-calibration metrics and curves
- Applicability-domain predictions and summaries
- Model interpretation and feature-importance outputs
- Decoy benchmarking and supplementary validation
- Virtual-screening and ADMET-prioritization results
- Docking structures and candidate summaries

The QSAR results are organized by split seed, allowing analyses from different data partitions to be examined separately.

## Limitations and Scope

This repository provides computational predictions and prioritization results. QSAR classification, applicability-domain assessment, ADMET scoring, docking, and MD simulations do not independently establish experimental binding affinity, inhibitory activity, selectivity, or biological efficacy.

In particular:

- Predictions should be interpreted in the context of the training data and applicability domain.
- Probability calibration does not eliminate uncertainty arising from dataset composition or distribution shifts.
- Docking scores and MD-derived quantities provide computational evidence, not experimental confirmation.
- Prioritized compounds require appropriate experimental validation.

## Citation

If you use this repository in academic work, please cite the associated manuscript publication *Reliability-aware and attribution-supported machine learning framework for NSD2 inhibitor prioritization with scaffold-disjoint validation and molecular dynamics assessment*  when available.
