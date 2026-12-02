"""Preprocesamiento y validación de imágenes recibidas por la API.

Replica el criterio validado en el proyecto TACO:
- Verifica formato, extensión y tamaño máximo.
- Valida integridad binaria con PIL.Image.verify().
- Fija la orientación física con ImageOps.exif_transpose() (fotos de móviles).
- Convierte a RGB sin aplicar filtros de suavizado ni recortes destructivos.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from app.configuracion import EXTENSIONES_PERMITIDAS, MAX_TAMANO_BYTES, MAX_TAMANO_MB


class ErrorPreprocesamiento(ValueError):
    """Error de validación de imagen enviada por el cliente."""


@dataclass
class ImagenPreprocesada:
    imagen: Image.Image
    ancho: int
    alto: int
    nombre_seguro: str


def validar_y_preprocesar(contenido: bytes, nombre_archivo: str | None) -> ImagenPreprocesada:
    if not contenido:
        raise ErrorPreprocesamiento("El archivo enviado está vacío.")
    if len(contenido) > MAX_TAMANO_BYTES:
        raise ErrorPreprocesamiento(
            f"La imagen supera el límite permitido de {MAX_TAMANO_MB} MB."
        )

    nombre_limpio = Path(nombre_archivo or "imagen.jpg").name
    ext = Path(nombre_limpio).suffix.lower()
    if ext and ext not in EXTENSIONES_PERMITIDAS:
        permitidas = ", ".join(sorted(EXTENSIONES_PERMITIDAS))
        raise ErrorPreprocesamiento(
            f"Extensión '{ext}' no soportada. Formatos permitidos: {permitidas}."
        )

    # 1) Verificación de integridad sin decodificar dos veces con estado corrupto
    try:
        with Image.open(io.BytesIO(contenido)) as img_check:
            img_check.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise ErrorPreprocesamiento(f"El archivo no es una imagen válida: {exc}") from exc

    # 2) Apertura real, corrección de orientación EXIF y conversión a RGB
    try:
        with Image.open(io.BytesIO(contenido)) as img_raw:
            img_upright = ImageOps.exif_transpose(img_raw)
            img_rgb = img_upright.convert("RGB")
    except OSError as exc:
        raise ErrorPreprocesamiento(f"No se pudo decodificar la imagen: {exc}") from exc

    ancho, alto = img_rgb.size
    if ancho < 16 or alto < 16:
        raise ErrorPreprocesamiento(f"Resolución demasiado pequeña ({ancho}x{alto} px).")

    return ImagenPreprocesada(
        imagen=img_rgb,
        ancho=ancho,
        alto=alto,
        nombre_seguro=nombre_limpio,
    )
