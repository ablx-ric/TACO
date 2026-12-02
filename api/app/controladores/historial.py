"""Controlador de consulta y gestión del historial de inferencias."""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from app.esquemas.solicitudes_respuestas import (
    DecisionResumen,
    DetalleHistorial,
    DeteccionItem,
    ItemHistorial,
)
from app.persistencia.repositorios import PrediccionRepositorio
from app.servicios.almacenamiento import (
    eliminar_archivos_silencioso,
    resolver_ruta_almacenamiento,
)

router = APIRouter(prefix="/historial", tags=["Historial"])
repositorio = PrediccionRepositorio()


@router.get("", response_model=list[ItemHistorial], summary="Listar predicciones recientes")
def listar_historial(
    limite: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    modelo_id: str | None = Query(default=None),
) -> list[ItemHistorial]:
    registros = repositorio.listar(limite=limite, offset=offset, modelo_id=modelo_id)
    return [
        ItemHistorial(
            id=r.id,  # type: ignore[arg-type]
            fecha_utc=r.fecha_utc,
            nombre_archivo=r.nombre_archivo,
            modelo_id=r.modelo_id,
            tarea=r.tarea,
            conf_umbral=r.conf_umbral,
            total_residuos=r.total_residuos,
            conteo_por_clase=json.loads(r.conteo_json),
            estado=r.estado,
            tiempo_inferencia_ms=r.tiempo_inferencia_ms,
            url_imagen_resultado=f"/historial/{r.id}/imagen",
        )
        for r in registros
    ]


@router.get("/{prediccion_id}", response_model=DetalleHistorial, summary="Obtener detalle de una predicción")
def obtener_detalle(prediccion_id: int) -> DetalleHistorial:
    r = repositorio.obtener_por_id(prediccion_id)
    if r is None:
        raise HTTPException(status_code=404, detail=f"Predicción #{prediccion_id} no encontrada.")
    return DetalleHistorial(
        id=r.id,  # type: ignore[arg-type]
        fecha_utc=r.fecha_utc,
        nombre_archivo=r.nombre_archivo,
        modelo_id=r.modelo_id,
        tarea=r.tarea,  # type: ignore[arg-type]
        conf_umbral=r.conf_umbral,
        imgsz=r.imgsz,
        ancho_imagen=r.ancho_imagen,
        alto_imagen=r.alto_imagen,
        tiempo_inferencia_ms=r.tiempo_inferencia_ms,
        decision=DecisionResumen.model_validate_json(r.decision_json),
        detecciones=[DeteccionItem.model_validate(d) for d in json.loads(r.detecciones_json)],
        url_imagen_resultado=f"/historial/{r.id}/imagen",
        url_imagen_original=f"/historial/{r.id}/original",
    )


@router.get("/{prediccion_id}/imagen", summary="Descargar imagen anotada (cajas/máscaras)")
def obtener_imagen_resultado(prediccion_id: int) -> FileResponse:
    r = repositorio.obtener_por_id(prediccion_id)
    if r is None:
        raise HTTPException(status_code=404, detail=f"Predicción #{prediccion_id} no encontrada.")
    ruta = resolver_ruta_almacenamiento(r.ruta_imagen_resultado)
    if ruta is None:
        raise HTTPException(status_code=404, detail="Imagen resultado no disponible en disco.")
    return FileResponse(ruta, media_type="image/jpeg")


@router.get("/{prediccion_id}/original", summary="Descargar imagen original recibida")
def obtener_imagen_original(prediccion_id: int) -> FileResponse:
    r = repositorio.obtener_por_id(prediccion_id)
    if r is None:
        raise HTTPException(status_code=404, detail=f"Predicción #{prediccion_id} no encontrada.")
    ruta = resolver_ruta_almacenamiento(r.ruta_imagen_original)
    if ruta is None:
        raise HTTPException(status_code=404, detail="Imagen original no disponible en disco.")
    return FileResponse(ruta, media_type="image/jpeg")


@router.delete("/{prediccion_id}", summary="Eliminar registro e imágenes del historial")
def eliminar_prediccion(prediccion_id: int) -> dict:
    eliminado = repositorio.eliminar(prediccion_id)
    if eliminado is None:
        raise HTTPException(status_code=404, detail=f"Predicción #{prediccion_id} no encontrada.")
    eliminar_archivos_silencioso(
        [eliminado.ruta_imagen_original, eliminado.ruta_imagen_resultado]
    )
    return {"eliminado": True, "id": prediccion_id}
