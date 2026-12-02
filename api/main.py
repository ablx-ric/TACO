"""Punto de inicio local de la API de inferencia.

Uso desde la raíz de TACO:
    uv run python api/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

API_DIR = Path(__file__).resolve().parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.configuracion import HOST, PORT

import uvicorn

from app.configuracion import HOST, PORT


if __name__ == "__main__":
    uvicorn.run("app.main:app", host=HOST, port=PORT, reload=True, reload_dirs=[str(API_DIR / "app")])
