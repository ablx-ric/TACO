#!/bin/bash
#SBATCH --job-name=waste-yolo26
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# =============================================================================
# Job Slurm para UNTRM-DataScience (GPU NVIDIA L4 24 GB, CUDA 12.8)
#
# Uso prueba rápida (por defecto: yolo26s, 15 épocas, det + seg):
#   sbatch ~/waste-det-seg/scripts/train.slurm
#
# Uso entrenamiento final (ejemplo: 300 épocas, early stopping 30, 6 horas):
#   sbatch --time=06:00:00 \
#     --export=ALL,EPOCHS=300,PATIENCE=30,MODEL_SIZE=s,RUN_TAG=final_yolo26s \
#     ~/waste-det-seg/scripts/train.slurm
# =============================================================================

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/waste-det-seg}"
MODEL_SIZE="${MODEL_SIZE:-s}"
TASKS="${TASKS:-det seg}"
EPOCHS="${EPOCHS:-15}"
PATIENCE="${PATIENCE:-30}"
IMGSZ="${IMGSZ:-1024}"
BATCH="${BATCH:-8}"
CACHE="${CACHE:-ram}"
EVAL_SPLIT="${EVAL_SPLIT:-val}"
SEED="${SEED:-42}"
RUN_TAG="${RUN_TAG:-smoke_yolo26${MODEL_SIZE}_e${EPOCHS}_job${SLURM_JOB_ID:-local}}"

# TMPDIR corto en /tmp local del nodo de cómputo: Python multiprocessing crea sockets
# AF_UNIX en TMPDIR (límite de Linux: 108 bytes; las rutas largas en /home fallan con
# "OSError: AF_UNIX path too long") y esos sockets ocupan 0 bytes.
# Las cachés grandes siguen en /home.
export TMPDIR="/tmp/w_${USER}_${SLURM_JOB_ID:-$$}"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
export TORCH_HOME="${PROJECT_DIR}/.cache/torch"
export YOLO_CONFIG_DIR="${PROJECT_DIR}/.cache/ultralytics"
export MPLCONFIGDIR="${PROJECT_DIR}/.cache/matplotlib"
export MPLBACKEND="Agg"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="1"
export PYTHONUNBUFFERED="1"

mkdir -p "${TMPDIR}" "${TORCH_HOME}" "${YOLO_CONFIG_DIR}" "${MPLCONFIGDIR}" "${PROJECT_DIR}/logs" "${PROJECT_DIR}/runs"
trap 'rm -rf "${TMPDIR}"' EXIT

module purge
module load Python/3.12.7
module load cuda/12.8

if [ ! -f "${PROJECT_DIR}/.venv/bin/activate" ]; then
    echo "ERROR: No existe el entorno virtual ${PROJECT_DIR}/.venv" >&2
    echo "Ejecuta primero en el nodo de login: bash ${PROJECT_DIR}/scripts/setup_hpc.sh" >&2
    exit 1
fi

# shellcheck disable=SC1091
source "${PROJECT_DIR}/.venv/bin/activate"

echo "=============================================================================="
echo " SLURM_JOB_ID        : ${SLURM_JOB_ID:-local}"
echo " Nodo                : $(hostname)"
echo " Fecha inicio        : $(date -Iseconds)"
echo " CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo " SLURM_CPUS_PER_TASK : ${SLURM_CPUS_PER_TASK:-unset}"
echo " Python              : $(which python) ($(python --version))"
echo " RUN_TAG             : ${RUN_TAG}"
echo "=============================================================================="
nvidia-smi || true

# shellcheck disable=SC2086
python "${PROJECT_DIR}/scripts/train.py" \
    --data "${PROJECT_DIR}/data/taco_yolo" \
    --archive "${PROJECT_DIR}/data/taco_yolo.tar.gz" \
    --weights-dir "${PROJECT_DIR}/weights" \
    --runs "${PROJECT_DIR}/runs" \
    --run-tag "${RUN_TAG}" \
    --tasks ${TASKS} \
    --model-size "${MODEL_SIZE}" \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --imgsz "${IMGSZ}" \
    --batch "${BATCH}" \
    --cache "${CACHE}" \
    --eval-split "${EVAL_SPLIT}" \
    --seed "${SEED}"

echo "=============================================================================="
echo " Job finalizado correctamente: $(date -Iseconds)"
echo " Resultados en: ${PROJECT_DIR}/runs/${RUN_TAG}"
echo "=============================================================================="
