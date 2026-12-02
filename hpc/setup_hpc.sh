#!/bin/bash
# =============================================================================
# Instalación única del entorno en el nodo de login de UNTRM-DataScience.
#
# - Usa el módulo Python/3.12.7 y cuda/12.8 del HPC.
# - Redirige TMPDIR y todas las cachés a ~/waste-det-seg (en /home, 58 TB libres)
#   para evitar llenar / (98% usado, solo 2.5 GB libres).
# - Instala PyTorch (cu128, compatible con Driver 570 + NVIDIA L4) y Ultralytics.
# - Pre-descarga los pesos yolo26s/yolo26n (.pt) en ~/waste-det-seg/weights/
#   por si los nodos de cómputo g001/g002 no tienen acceso a internet.
#
# Uso (en el nodo de login del HPC):
#   bash ~/waste-det-seg/scripts/setup_hpc.sh
# =============================================================================

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/waste-det-seg}"

mkdir -p \
    "${PROJECT_DIR}/scripts" \
    "${PROJECT_DIR}/data" \
    "${PROJECT_DIR}/weights" \
    "${PROJECT_DIR}/logs" \
    "${PROJECT_DIR}/runs" \
    "${PROJECT_DIR}/.tmp/setup" \
    "${PROJECT_DIR}/.cache/pip" \
    "${PROJECT_DIR}/.cache/torch" \
    "${PROJECT_DIR}/.cache/ultralytics" \
    "${PROJECT_DIR}/.cache/matplotlib"

# Redirigir temporales y cachés fuera de /tmp
export TMPDIR="${PROJECT_DIR}/.tmp/setup"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
export PIP_CACHE_DIR="${PROJECT_DIR}/.cache/pip"
export TORCH_HOME="${PROJECT_DIR}/.cache/torch"
export YOLO_CONFIG_DIR="${PROJECT_DIR}/.cache/ultralytics"
export MPLCONFIGDIR="${PROJECT_DIR}/.cache/matplotlib"
export MPLBACKEND="Agg"

trap 'rm -rf "${TMPDIR}"' EXIT

echo "==> Cargando módulos Python/3.12.7 y cuda/12.8 ..."
module purge
module load Python/3.12.7
module load cuda/12.8

PY312="$(command -v python3.12 || command -v python3)"
echo "Usando intérprete: ${PY312} ($(${PY312} --version))"

# Si existe un .venv viejo creado con otra versión (p. ej. 3.9), recrearlo
if [ -x "${PROJECT_DIR}/.venv/bin/python" ]; then
    VENV_VER="$("${PROJECT_DIR}/.venv/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    if [ "${VENV_VER}" != "3.12" ]; then
        echo "==> Eliminando .venv anterior (Python ${VENV_VER}) para recrearlo con 3.12 ..."
        rm -rf "${PROJECT_DIR}/.venv"
    fi
fi

if [ ! -d "${PROJECT_DIR}/.venv" ]; then
    echo "==> Creando entorno virtual en ${PROJECT_DIR}/.venv ..."
    "${PY312}" -m venv "${PROJECT_DIR}/.venv"
fi

# shellcheck disable=SC1091
source "${PROJECT_DIR}/.venv/bin/activate"

echo "==> Instalando PyTorch (cu128, compatible con Driver 570 / CUDA 12.8) y Ultralytics (TMPDIR=${TMPDIR}) ..."
python -m pip install --upgrade pip
python -m pip install --retries 10 --timeout 60 torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install --retries 10 --timeout 60 ultralytics

echo "==> Verificando versiones instaladas ..."
python -c "
import sys, torch, ultralytics
print('Python     :', sys.version.split()[0])
print('PyTorch    :', torch.__version__, '| CUDA build:', torch.version.cuda)
print('Ultralytics:', ultralytics.__version__)
assert torch.version.cuda and torch.version.cuda.startswith('12.'), (
    f'ERROR: se esperaba PyTorch CUDA 12.x para Driver 570, pero se instaló {torch.version.cuda}'
)
"

echo "==> Pre-descargando pesos YOLO26 en ${PROJECT_DIR}/weights ..."
cd "${PROJECT_DIR}/weights"
python -c "
from ultralytics import YOLO
for w in ['yolo26s.pt', 'yolo26s-seg.pt', 'yolo26n.pt', 'yolo26n-seg.pt']:
    print('  descargando / verificando:', w)
    YOLO(w)
"

echo "==> Instalación completada."
ls -lh "${PROJECT_DIR}/weights"
echo ""
echo "Siguiente paso: asegúrate de subir taco_yolo.tar.gz a ${PROJECT_DIR}/data/ y ejecuta:"
echo "  sbatch ${PROJECT_DIR}/scripts/train.slurm"
