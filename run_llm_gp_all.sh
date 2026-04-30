#!/bin/bash
# Run LLM-GP on all datasets (IID splits only)

cd "/Users/sara/Downloads/Spring-2026/CSE 851/Final Project"
source deap-env/bin/activate

echo "Running LLM-GP on all datasets (IID splits)..."
echo "=============================================="

datasets=("adult" "breast_cancer_diagnostic" "chronic_kidney_disease" "hepatitis" "mammographic_mass")

for dataset in "${datasets[@]}"; do
    echo ""
    echo "Dataset: $dataset"
    echo "--------------------"
    python3 LLM-GP.py "$dataset" --use-llm
    echo ""
done

echo "=============================================="
echo "All LLM-GP runs complete!"
echo "Check auc_progression_*_llm_iid.csv files"
