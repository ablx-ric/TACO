"""Controlador de inferencia sobre imágenes subidas."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.esquemas.solicitudes_respuestas import RespuestaPrediccion
from app.persistencia.entidades import PrediccionEntidad
from app.persistencia.repositorios import PrediccionRepositorio
from app.servicios.almacenamiento import guardar_imagenes
from app.servicios.decisiones import evaluar_decisiones
from app.servicios.inferencia import (
    ModeloNoDisponibleError,
    ModeloNoEncontradoError,
    gestor_inferencia,
)
from app.servicios.preprocesamiento import ErrorPreprocesamiento, validar_y_preprocesar

router = APIRouter(prefix="/predicciones", tags=["Predicciones"])
repositorio = PrediccionRepositorio()


@router.post(
    "",
    response_model=RespuestaPrediccion,
    summary="Ejecutar detección o segmentación sobre una imagen",
)
async def crear_prediccion(
    archivo: UploadFile = File(..., description="Imagen JPG, PNG o WEBP a analizar"),
    modelo_id: str | None = Form(
        default=None,
        description="ID del modelo en registro.json (si se omite, usa el predeterminado)",
    ),
    conf: float | None = Form(
        default=None,
        ge=0.01,
        le=0.99,
        description="Umbral mínimo de confianza (ej. 0.25)",
    ),
    imgsz: int | None = Form(
        default=None,
        ge=320,
        le=2048,
        description="Resolución de inferencia (por defecto la del modelo, 1024)",
    ),
) -> RespuestaPrediccion:
    contenido = await archivo.read()
    try:
        prep = validar_y_preprocesar(contenido, archivo.filename)
    except ErrorPreprocesamiento as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        resultado = gestor_inferencia.predecir(
            imagen=prep.imagen,
            modelo_id=modelo_id or None,
            conf=conf,
            imgsz=imgsz,
        )
    except ModeloNoEncontradoError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModeloNoDisponibleError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    decision = evaluar_decisiones(resultado.detecciones)
    ruta_orig, ruta_res = guardar_imagenes(prep.imagen, resultado.imagen_anotada)

    fecha_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    entidad = repositorio.crear(
        PrediccionEntidad(
            fecha_utc=fecha_utc,
            nombre_archivo=prep.nombre_seguro,
            modelo_id=resultado.modelo.id,
            tarea=resultado.modelo.tarea,
            conf_umbral=resultado.conf_usado,
            imgsz=resultado.imgsz_usado,
            ancho_imagen=prep.ancho,
            alto_imagen=prep.alto,
            tiempo_inferencia_ms=resultado.tiempo_ms,
            estado=decision.estado,
            total_residuos=decision.total_residuos,
            conteo_json=json.dumps(decision.conteo_por_clase, ensure_ascii=False),
            decision_json=decision.model_dump_json(),
            detecciones_json=json.dumps(
                [d.model_dump() for d in resultado.detecciones], ensure_ascii=False
            ),
            ruta_imagen_original=ruta_orig,
            ruta_imagen_resultado=ruta_res,
        )
    )

    assert entidad.id is not None
    return RespuestaPrediccion(
        id=entidad.id,
        fecha_utc=fecha_utc,
        modelo_id=resultado.modelo.id,
        tarea=resultado.modelo.tarea,
        conf_umbral=resultado.conf_usado,
        imgsz=resultado.imgsz_usado,
        ancho_imagen=prep.ancho,
        alto_imagen=prep.alto,
        tiempo_inferencia_ms=resultado.tiempo_ms,
        decision=decision,
        detecciones=resultado.detecciones,
        url_imagen_resultado=f"/historial/{entidad.id}/imagen",
        url_imagen_original=f"/historial/{entidad.id}/original",
    )
