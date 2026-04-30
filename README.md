# LLM-Guided Genetic Programming for Out-of-Distribution Detection

This project uses LLM-guided Genetic Programming (GP) to identify out-of-distribution (OOD) samples and predict performance degradation on distribution-shifted data.

## Overview

The pipeline consists of three main stages:
1. **Create OOD Splits**: Generate train/test splits with maximum performance gaps
2. **Run LLM-GP**: Evolve formulas to predict target or identify OOD samples

## Environment Setup

### Prerequisites
- Python 3.9+
- Virtual environment with DEAP library
- **OpenRouter API key** (for LLM-guided GP)

### Installation

```bash
# Navigate to project directory
cd "/Users/sara/Downloads/Spring-2026/CSE 851/Final Project"

# Activate virtual environment
source deap-env/bin/activate

# Install dependencies (if needed)
pip install deap scikit-learn pandas numpy matplotlib scipy requests
```

### API Key Setup

**IMPORTANT:** Before running LLM-GP with the `--use-llm` flag, you must add your OpenRouter API key.

**To set up the API key:**

1. Get an API key from [OpenRouter](https://openrouter.ai/)
2. Set it as an environment variable:
   ```bash
   export OPENROUTER_API_KEY="your-api-key-here"
   ```
3. **Do not commit or share** your API key

**Note:** If you don't have an OpenRouter API key, you can still run GP without LLM guidance by omitting the `--use-llm` flag.

## Quick Start

### 1. Create OOD Splits

Generate out-of-distribution train/test splits by finding feature-based splits that maximize performance degradation:

```bash
python3 create_ood_splits.py
```

**What it does:**
- Tries 20 different feature-based split strategies per dataset
- Finds the split with the largest train-test performance gap
- Saves best OOD splits to `Data/<dataset>/<dataset>_train_ood_best.csv` and `Data/<dataset>/<dataset>_test_ood_best.csv`
- Creates summary in `ood_performance_summary.csv`

**Output files:**
- `Data/<dataset>/<dataset>_train_ood_best.csv` - Training set (low/high feature values)
- `Data/<dataset>/<dataset>_test_ood_best.csv` - Test set (opposite distribution)
- `ood_performance_summary.csv` - Performance metrics for all datasets

**Runtime:** ~30-60 minutes for all 12 datasets

### 2. Run LLM-GP on Single Dataset

Run LLM-guided Genetic Programming to evolve formulas:

**For IID (standard) splits:**
```bash
python3 LLM-GP.py <dataset_name> --use-llm
```

**For OOD splits:**
```bash
python3 LLM-GP.py <dataset_name> --use-llm --ood
```

**Examples:**
```bash
# Run on adult dataset with IID split
python3 LLM-GP.py adult --use-llm

# Run on adult dataset with OOD split
python3 LLM-GP.py adult --use-llm --ood

# Run on openml_diabetes with OOD split
python3 LLM-GP.py openml_diabetes --use-llm --ood
```

**Output files:**
- `auc_progression_<dataset>_llm_iid.csv` - Performance progression over generations (IID)
- `auc_progression_<dataset>_llm_ood.csv` - Performance progression over generations (OOD)
- Best evolved formula is printed to console

**Runtime:** ~5-15 minutes per dataset

### 3. Run LLM-GP on All Datasets

Run on multiple datasets automatically:

**For IID splits:**
```bash
bash run_llm_gp_all.sh
```

**For OOD splits** (modify the script or run individually):
```bash
# You'll need to run each dataset individually with --ood flag
for dataset in adult breast_cancer_diagnostic openml_diabetes; do
    python3 LLM-GP.py $dataset --use-llm --ood
done
```

## Available Datasets

### Classification Datasets
1. **adult** - Income prediction (>50K or <=50K)
2. **breast_cancer_diagnostic** - Breast cancer diagnosis (benign/malignant)
3. **cervical_cancer** - Cervical cancer risk factors
4. **chronic_kidney_disease** - Kidney disease diagnosis
5. **hepatitis** - Hepatitis outcome prediction
6. **mammographic_mass** - Mammographic mass severity
7. **bank_marketing** - Bank marketing campaign success
8. **openml_diabetes** - Diabetes diagnosis
9. **german_credit** - Credit risk assessment

### Regression Datasets
10. **bike_sharing** - Bike rental demand prediction
11. **airfoil_noise** - Airfoil self-noise prediction
12. **communities_crime** - Crime rate prediction

### Key Files

| File | Description |
|------|-------------|
| `create_ood_splits.py` | Creates OOD train/test splits |
| `LLM-GP.py` | Main LLM-guided GP training script |
| `measure_agreement.py` | Measures agreement between GP and LLM predictions |
| `ood_performance_summary.csv` | Summary of all results |

## Example Workflow

Complete workflow for running experiments:

```bash
# 1. Activate environment
source deap-env/bin/activate

# 2. Create OOD splits for all datasets
python3 create_ood_splits.py

# 3. Run LLM-GP on specific dataset with OOD split
python3 LLM-GP.py adult --use-llm --ood

# 4. Visualize results
python3 plot_formula_vs_data.py
python3 plot_formula_vs_split_feature.py

# 5. Check results
cat ood_performance_summary.csv
ls -la formula_vs_data_plots/
```

## Interpreting Results

### Good Formula Example: `openml_diabetes`
- **Formula:** `mul(plas, -0.0970277172177405)`
- **Cohen's d:** 1.1068 (excellent class separation)
- **Interpretation:** Formula successfully separates diabetic vs non-diabetic patients by scaling plasma glucose levels

### Poor Formula Example: `adult`
- **Formula:** `cos(hours_per_week)`
- **Cohen's d:** 0.0736 (very poor separation)
- **Interpretation:** Formula does not separate income classes effectively

## Troubleshooting

### Missing Data Files
If you get "File not found" errors, ensure:
- Data files exist in `Data/<dataset>/` directory
- Files are named correctly (e.g., `adult_prep.csv`, not `adult.csv`)

### Import Errors
```bash
# Make sure virtual environment is activated
source deap-env/bin/activate

# Install missing packages
pip install deap scikit-learn pandas numpy matplotlib scipy
```

### Memory Issues
If you run out of memory with large datasets:
- Reduce population size in GP settings
- Process datasets individually instead of batch processing

## Notes

- **Runtime:** Creating OOD splits is the slowest step (~1-2 minutes per dataset)
- **LLM Integration:** The `--use-llm` flag enables LLM-guided feature selection
- **Reproducibility:** Random seed is set to 42 for reproducible results
- **GPU:** Not required (all computation is CPU-based)