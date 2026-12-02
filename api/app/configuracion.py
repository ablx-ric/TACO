"""Configuración central de la API de inferencia de residuos (bottle, can, cup)."""

from __future__ import annotations

import os
from pathlib import Path

# Raíz de la carpeta api/
API_DIR = Path(__file__).resolve().parent.parent
APP_DIR = API_DIR / "app"
STATIC_DIR = APP_DIR / "static"

# Almacenamiento físico de modelos, imágenes recibidas y resultados anotados
ALMACENAMIENTO_DIR = Path(os.environ.get("API_ALMACENAMIENTO_DIR", API_DIR / "almacenamiento"))
MODELOS_DIR = ALMACENAMIENTO_DIR / "modelos"
REGISTRO_MODELOS_PATH = MODELOS_DIR / "registro.json"
IMAGENES_DIR = ALMACENAMIENTO_DIR / "imagenes"
RESULTADOS_DIR = ALMACENAMIENTO_DIR / "resultados"

# Base de datos SQLite
DATOS_DIR = Path(os.environ.get("API_DATOS_DIR", API_DIR / "datos"))
DB_PATH = Path(os.environ.get("API_DB_PATH", DATOS_DIR / "proyecto.db"))

# Parámetros por defecto de inferencia y validación
APP_TITULO = "API de Detección y Segmentación de Residuos (TACO - YOLO26)"
APP_VERSION = "1.0.0"
CLASES_PROYECTO = ("bottle", "can", "cup")
ETIQUETAS_ES = {"bottle": "Botella", "can": "Lata", "cup": "Vaso"}

IMGSZ_DEFECTO = int(os.environ.get("API_IMGSZ", "1024"))
CONF_DEFECTO = float(os.environ.get("API_CONF", "0.25"))
CONF_BAJA_ALERTA = float(os.environ.get("API_CONF_BAJA_ALERTA", "0.45"))
DISPOSITIVO_DEFECTO = os.environ.get("API_DEVICE", "auto")  # "auto", "cpu", "0"

EXTENSIONES_PERMITIDAS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_TAMANO_MB = int(os.environ.get("API_MAX_MB", "20"))
MAX_TAMANO_BYTES = MAX_TAMANO_MB * 1024 * 1024

HOST = os.environ.get("API_HOST", "0.0.0.0")
PORT = int(os.environ.get("API_PORT", "8000"))


def asegurar_directorios() -> None:
    """Crea las carpetas requeridas por la API si aún no existen."""
    for d in (MODELOS_DIR, IMAGENES_DIR, RESULTADOS_DIR, DATOS_DIR):
        d.mkdir(parents=True, exist_ok=True)
