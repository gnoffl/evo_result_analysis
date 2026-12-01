#!/bin/bash
# Commands that produced the files in this folder (2026-12-01), run from the repo root on the local machine (CPU).
# 1. re-score every Pareto front with all 12 MSR_models_M0X0.75 models (reevaluate.py)
# 2. compare single-model vs ensemble runs (ensemble_comparison.py)
set -euo pipefail
cd /home/gernot/Code/PhD_Code/evo_result_analysis

R=/home/gernot/ARCitect/ARCs/dream/assays/Evolution_runs/dataset/GOF_LOF

# GOF_single / LOF_single (unconstrained, A. thaliana) were re-scored earlier (2026-08-27, see their input.csv)
# with the reevaluate.py defaults, i.e. without --run-folders:
# conda run -n deepCREshap python src/workflows/adversarial/reevaluate.py

# test / timing run on the smallest ensemble run
conda run -n deepCREshap python src/workflows/adversarial/reevaluate.py --run-folders \
  $R/ensemble/GOF_single_mutation_ensemble_half_261104_154219_974868

# remaining 9 runs (~10 min on CPU)
conda run -n deepCREshap python src/workflows/adversarial/reevaluate.py --run-folders \
  $R/GOF/GOF_single_natural_260311_122228_299093 $R/LOF/LOF_single_natural_260311_122613_033117 \
  $R/ensemble/GOF_single_mutation_ensemble_261104_125902_809782 $R/ensemble/GOF_single_natural_ensemble_261104_125902_777835 \
  $R/ensemble/GOF_single_natural_ensemble_half_261104_161549_987267 $R/ensemble/LOF_single_mutation_ensemble_261104_125902_796675 \
  $R/ensemble/LOF_single_natural_ensemble_261104_133154_540090 $R/ensemble/LOF_single_mutation_ensemble_half_261104_171020_002225 \
  $R/ensemble/LOF_single_natural_ensemble_half_261104_173249_961688

# comparison: writes basic_stats, model_spread, held_out_gap(_tests) into this folder
conda run -n deepCREshap python src/workflows/adversarial/ensemble_comparison.py
