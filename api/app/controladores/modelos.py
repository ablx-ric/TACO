"""Controlador de consulta de modelos registrados."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.esquemas.solicitudes_respuestas import InfoModelo
from app.servicios.inferencia import ModeloNoEncontradoError, gestor_inferencia

router = APIRouter(prefix="/modelos", tags=["Modelos"])


@router.get("", response_model=list[InfoModelo], summary="Listar modelos registrados")
def listar_modelos() -> list[InfoModelo]:
    return gestor_inferencia.listar_modelos()


@router.get("/{modelo_id}", response_model=InfoModelo, summary="Consultar detalle de un modelo")
def obtener_modelo(modelo_id: str) -> InfoModelo:
    try:
        return gestor_inferencia.obtener_info_modelo(modelo_id)
    except ModeloNoEncontradoError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
