"""Reglas de decisión y resumen de negocio sobre las detecciones de residuos."""

from __future__ import annotations

from app.configuracion import CLASES_PROYECTO, CONF_BAJA_ALERTA
from app.esquemas.solicitudes_respuestas import DecisionResumen, DeteccionItem

RECOMENDACIONES_POR_CLASE = {
    "bottle": "Botellas detectadas: segregar en contenedor de envases reciclables (PET/vidrio), retirar tapón si aplica.",
    "can": "Latas detectadas: segregar en contenedor de metales/aluminio reciclable.",
    "cup": "Vasos detectados: verificar si es plástico/papel limpio para reciclaje o residuo general si está contaminado.",
}


def evaluar_decisiones(detecciones: list[DeteccionItem]) -> DecisionResumen:
    conteo = {clase: 0 for clase in CLASES_PROYECTO}
    for det in detecciones:
        conteo[det.clase] = conteo.get(det.clase, 0) + 1

    total = len(detecciones)
    if total == 0:
        return DecisionResumen(
            estado="sin_residuos",
            total_residuos=0,
            conteo_por_clase=conteo,
            confianza_promedio=None,
            confianza_minima=None,
            alerta_baja_confianza=False,
            recomendaciones=[
                "No se detectaron botellas, latas ni vasos sobre el umbral configurado."
            ],
        )

    confianzas = [d.confianza for d in detecciones]
    conf_prom = round(sum(confianzas) / len(confianzas), 4)
    conf_min = round(min(confianzas), 4)
    baja_conf = conf_min < CONF_BAJA_ALERTA

    recomendaciones = [
        RECOMENDACIONES_POR_CLASE[clase]
        for clase in CLASES_PROYECTO
        if conteo.get(clase, 0) > 0 and clase in RECOMENDACIONES_POR_CLASE
    ]
    if baja_conf:
        recomendaciones.append(
            f"Atención: existe al menos una detección con confianza baja ({conf_min:.2f} < {CONF_BAJA_ALERTA:.2f}); "
            "conviene revisión visual (posible objeto pequeño, ocluido o botella transparente)."
        )

    return DecisionResumen(
        estado="residuos_detectados",
        total_residuos=total,
        conteo_por_clase=conteo,
        confianza_promedio=conf_prom,
        confianza_minima=conf_min,
        alerta_baja_confianza=baja_conf,
        recomendaciones=recomendaciones,
    )
