"""Esquemas Pydantic de solicitudes y respuestas de la API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class InfoModelo(BaseModel):
    id: str
    nombre: str
    tarea: Literal["det", "seg"]
    arquitectura: str
    archivo: str
    ruta_esperada: str
    disponible: bool
    predeterminado: bool = False
    imgsz: int = 1024
    conf_defecto: float = 0.25
    clases: list[str] = Field(default_factory=lambda: ["bottle", "can", "cup"])
    descripcion: str = ""


class CajaDelimitadora(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DeteccionItem(BaseModel):
    clase_id: int
    clase: str
    clase_es: str
    confianza: float
    caja: CajaDelimitadora
    poligono_norm: list[list[float]] | None = None


class DecisionResumen(BaseModel):
    estado: Literal["sin_residuos", "residuos_detectados"]
    total_residuos: int
    conteo_por_clase: dict[str, int]
    confianza_promedio: float | None = None
    confianza_minima: float | None = None
    alerta_baja_confianza: bool = False
    recomendaciones: list[str] = Field(default_factory=list)


class RespuestaPrediccion(BaseModel):
    id: int
    fecha_utc: str
    modelo_id: str
    tarea: Literal["det", "seg"]
    conf_umbral: float
    imgsz: int
    ancho_imagen: int
    alto_imagen: int
    tiempo_inferencia_ms: float
    decision: DecisionResumen
    detecciones: list[DeteccionItem]
    url_imagen_resultado: str
    url_imagen_original: str


class ItemHistorial(BaseModel):
    id: int
    fecha_utc: str
    nombre_archivo: str
    modelo_id: str
    tarea: str
    conf_umbral: float
    total_residuos: int
    conteo_por_clase: dict[str, int]
    estado: str
    tiempo_inferencia_ms: float
    url_imagen_resultado: str


class DetalleHistorial(RespuestaPrediccion):
    nombre_archivo: str


class EstadoSalud(BaseModel):
    estado: str
    version: str
    modelos_registrados: int
    modelos_disponibles: int
    base_datos: str
    total_predicciones: int
