"""Entidades y definición SQL para la persistencia de predicciones en SQLite."""

from __future__ import annotations

from dataclasses import dataclass

SQL_CREAR_TABLA_PREDICCIONES = """
CREATE TABLE IF NOT EXISTS predicciones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fecha_utc TEXT NOT NULL,
    nombre_archivo TEXT NOT NULL,
    modelo_id TEXT NOT NULL,
    tarea TEXT NOT NULL,
    conf_umbral REAL NOT NULL,
    imgsz INTEGER NOT NULL,
    ancho_imagen INTEGER NOT NULL,
    alto_imagen INTEGER NOT NULL,
    tiempo_inferencia_ms REAL NOT NULL,
    estado TEXT NOT NULL,
    total_residuos INTEGER NOT NULL,
    conteo_json TEXT NOT NULL,
    decision_json TEXT NOT NULL,
    detecciones_json TEXT NOT NULL,
    ruta_imagen_original TEXT NOT NULL,
    ruta_imagen_resultado TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predicciones_fecha ON predicciones (fecha_utc DESC);
CREATE INDEX IF NOT EXISTS idx_predicciones_modelo ON predicciones (modelo_id);
"""


@dataclass
class PrediccionEntidad:
    fecha_utc: str
    nombre_archivo: str
    modelo_id: str
    tarea: str
    conf_umbral: float
    imgsz: int
    ancho_imagen: int
    alto_imagen: int
    tiempo_inferencia_ms: float
    estado: str
    total_residuos: int
    conteo_json: str
    decision_json: str
    detecciones_json: str
    ruta_imagen_original: str
    ruta_imagen_resultado: str
    id: int | None = None
