#!/bin/bash
#SBATCH --job-name=opal_dpo_eform
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=3
#SBATCH --time=168:00:00
#SBATCH --output=slurm-%x-%j.out

# Formation-energy Diffusion-DPO training (SLURM submission script).
# Every path below can be overridden through the environment, e.g.
#   MODEL_PATH=/path/to/checkpoints/loop_0029 sbatch scripts/slurm_dpo_formation_energy.sh

set -euo pipefail

PROJ_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${PROJ_DIR}"

# ===== environment =====
# module load gcc/9.3.0
if [ -d "${PROJ_DIR}/.venv" ]; then
    # shellcheck disable=SC1091
    source "${PROJ_DIR}/.venv/bin/activate"
fi

export HYDRA_FULL_ERROR=${HYDRA_FULL_ERROR:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-3}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-3}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-3}

# ===== experiment =====
EXPNAME=${EXPNAME:-dpo_eform_t35_pb075_kl002_e15_online_eval_t50_n2}
PIPELINE=${PIPELINE:-dpo_formation_energy_online_eval}
RL_EPOCH=${RL_EPOCH:-200}
START_LOOP=${START_LOOP:-0}
SAVE_FREQ=${SAVE_FREQ:-10}
OUT_DIR=${OUT_DIR:-dpo_form/${EXPNAME}}

# ===== checkpoints / data =====
# FP32 "last" checkpoint holding both last.ckpt and config.yaml.
# null -> download mattergen_base from the HuggingFace Hub for the initial run.
MODEL_PATH=${MODEL_PATH:-}
# Frozen DPO reference policy. Empty -> same checkpoint as MODEL_PATH, which is
# only correct for a fresh run. When resuming, point it at the untrained baseline.
PRIOR_MODEL_PATH=${PRIOR_MODEL_PATH:-}
MATTERSIM_MODEL=${MATTERSIM_MODEL:-${PROJ_DIR}/MatterSim-v1.0.0-5M.pth}
REFERENCE_DATA=${REFERENCE_DATA:-}
# Fixed evaluation pool, only used by the *_online_eval* pipelines.
EVAL_STRUCTURES=${EVAL_STRUCTURES:-${PROJ_DIR}/data/eval/generated_crystals.extxyz}
EVAL_PAIR_MANIFEST=${EVAL_PAIR_MANIFEST:-${PROJ_DIR}/data/eval/pair_manifest.csv}

test -s "${MATTERSIM_MODEL}" || { echo "MatterSim checkpoint not found: ${MATTERSIM_MODEL}" >&2; exit 1; }
if [ -n "${MODEL_PATH}" ]; then
    test -s "${MODEL_PATH}/config.yaml" || { echo "Missing ${MODEL_PATH}/config.yaml" >&2; exit 1; }
    if [[ ! -s "${MODEL_PATH}/last.ckpt" && ! -s "${MODEL_PATH}/checkpoints/last.ckpt" ]]; then
        echo "Missing agent checkpoint under ${MODEL_PATH}" >&2; exit 1
    fi
fi
if [ -n "${PRIOR_MODEL_PATH}" ]; then
    test -s "${PRIOR_MODEL_PATH}/config.yaml" || { echo "Missing prior config under ${PRIOR_MODEL_PATH}" >&2; exit 1; }
fi
if [[ "${PIPELINE}" == *online_eval* ]]; then
    test -s "${EVAL_STRUCTURES}" || { echo "Missing eval structures: ${EVAL_STRUCTURES}" >&2; exit 1; }
    test -s "${EVAL_PAIR_MANIFEST}" || { echo "Missing eval pair manifest: ${EVAL_PAIR_MANIFEST}" >&2; exit 1; }
fi

mkdir -p "${OUT_DIR}"

OVERRIDES=(
    "expname=${EXPNAME}"
    "results_dir=dpo_form"
    "rl_epoch=${RL_EPOCH}"
    "pipeline=${PIPELINE}"
    "pipeline.start_loop=${START_LOOP}"
    "pipeline.save_freq=${SAVE_FREQ}"
    "model=mattergen"
    "model.model_name=mattergen_base"
    "reward=formation_energy"
    "logger=csv"
    "device=cuda"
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
if [[ "${PIPELINE}" == *online_eval* ]]; then
    OVERRIDES+=(
        "pipeline.eval_cfg.structures=${EVAL_STRUCTURES}"
        "pipeline.eval_cfg.pair_manifest=${EVAL_PAIR_MANIFEST}"
    )
fi

python -u main.py "${OVERRIDES[@]}" > "${OUT_DIR}/${EXPNAME}.log" 2>&1
