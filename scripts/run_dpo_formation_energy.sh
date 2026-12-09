#!/bin/bash
# Local (non-SLURM) launcher for formation-energy Diffusion-DPO training.
# Runs in the background with nohup; override any variable from the shell.

set -euo pipefail

PROJ_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${PROJ_DIR}"

export HYDRA_FULL_ERROR=${HYDRA_FULL_ERROR:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-8}

EXPNAME=${EXPNAME:-dpo_eform}
PIPELINE=${PIPELINE:-dpo_formation_energy}
RL_EPOCH=${RL_EPOCH:-120}
START_LOOP=${START_LOOP:-0}
SAVE_FREQ=${SAVE_FREQ:-20}
DEVICE=${DEVICE:-cuda:0}

MODEL_PATH=${MODEL_PATH:-}
PRIOR_MODEL_PATH=${PRIOR_MODEL_PATH:-}
MATTERSIM_MODEL=${MATTERSIM_MODEL:-${PROJ_DIR}/MatterSim-v1.0.0-5M.pth}
REFERENCE_DATA=${REFERENCE_DATA:-}

if [ ! -s "${MATTERSIM_MODEL}" ]; then
    echo "ERROR: MatterSim checkpoint not found at ${MATTERSIM_MODEL}" >&2
    echo "  Download MatterSim-v1.0.0-5M.pth or set: export MATTERSIM_MODEL=/path/to/model.pth" >&2
    exit 1
fi
ALIGNN_ZIP="${PROJ_DIR}/rewards/calculators/alignn/mp_e_form_alignn.zip"
if [ ! -s "${ALIGNN_ZIP}" ]; then
    echo "NOTE: ALIGNN formation-energy weights are not cached yet;" >&2
    echo "      they will be downloaded to ${ALIGNN_ZIP} on the first scoring call." >&2
fi

if [ -z "${PYTHON:-}" ]; then
    if [ -x "${PROJ_DIR}/.venv/bin/python" ]; then
        PYTHON="${PROJ_DIR}/.venv/bin/python"
    elif command -v python >/dev/null 2>&1; then
        PYTHON="python"
    else
        PYTHON="python3"
    fi
fi

mkdir -p exp_res

OVERRIDES=(
    "expname=${EXPNAME}"
    "rl_epoch=${RL_EPOCH}"
    "pipeline=${PIPELINE}"
    "pipeline.start_loop=${START_LOOP}"
    "pipeline.save_freq=${SAVE_FREQ}"
    "model=mattergen"
    "reward=formation_energy"
    "logger=csv"
    "device=${DEVICE}"
    "potential_load_path=${MATTERSIM_MODEL}"
)
if [ -n "${MODEL_PATH}" ]; then
    OVERRIDES+=("model.model_path=${MODEL_PATH}")
fi
if [ -n "${PRIOR_MODEL_PATH}" ]; then
    OVERRIDES+=("model.prior_model_path=${PRIOR_MODEL_PATH}")
fi
if [ -n "${REFERENCE_DATA}" ]; then
    OVERRIDES+=("reference_path=${REFERENCE_DATA}")
fi

nohup "${PYTHON}" -u main.py "${OVERRIDES[@]}" \
    > "exp_res/${EXPNAME}.log" 2>&1 &

echo "Started, PID=$!, log=exp_res/${EXPNAME}.log"
