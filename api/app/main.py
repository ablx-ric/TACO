"""Aplicación principal FastAPI para inferencia de residuos sólidos (YOLO26)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.configuracion import (
    APP_TITULO,
    APP_VERSION,
    DB_PATH,
    STATIC_DIR,
    asegurar_directorios,
)
from app.controladores import historial, modelos, predicciones
from app.esquemas.solicitudes_respuestas import EstadoSalud
from app.persistencia.conexion import inicializar_bd
from app.persistencia.repositorios import PrediccionRepositorio
from app.servicios.inferencia import gestor_inferencia


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    asegurar_directorios()
    inicializar_bd()
    yield


app = FastAPI(
    title=APP_TITULO,
    version=APP_VERSION,
    description=(
        "Servicio REST para detección (cajas) y segmentación de instancias (máscaras) "
        "de botellas, latas y vasos entrenado sobre el dataset TACO con Ultralytics YOLO26."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(modelos.router)
app.include_router(predicciones.router)
app.include_router(historial.router)


@app.get("/", include_in_schema=False)
def pagina_inicio():
    index_html = STATIC_DIR / "index.html"
    if index_html.is_file():
        return FileResponse(index_html, media_type="text/html")
    return JSONResponse({"mensaje": APP_TITULO, "docs": "/docs", "salud": "/salud"})


@app.get("/salud", response_model=EstadoSalud, tags=["Sistema"], summary="Estado de la API")
@app.get("/health", response_model=EstadoSalud, include_in_schema=False)
def verificar_salud() -> EstadoSalud:
    lista = gestor_inferencia.listar_modelos()
    repo = PrediccionRepositorio()
    return EstadoSalud(
        estado="ok",
        version=APP_VERSION,
        modelos_registrados=len(lista),
        modelos_disponibles=sum(1 for m in lista if m.disponible),
        base_datos=str(DB_PATH),
        total_predicciones=repo.contar(),
    )
