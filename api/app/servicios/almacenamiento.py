"""Gestión del almacenamiento en disco de imágenes recibidas y resultados anotados."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from app.configuracion import ALMACENAMIENTO_DIR, IMAGENES_DIR, RESULTADOS_DIR


def guardar_imagenes(
    imagen_original: Image.Image,
    imagen_resultado: Image.Image,
) -> tuple[str, str]:
    """Guarda imagen original y anotada en JPEG y devuelve sus rutas relativas a almacenamiento/."""
    IMAGENES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    marca = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:8]
    nombre = f"{marca}_{uid}.jpg"

    ruta_orig = IMAGENES_DIR / nombre
    ruta_res = RESULTADOS_DIR / nombre

    imagen_original.convert("RGB").save(ruta_orig, format="JPEG", quality=92)
    imagen_resultado.convert("RGB").save(ruta_res, format="JPEG", quality=92)

    return (
        str(ruta_orig.relative_to(ALMACENAMIENTO_DIR)),
        str(ruta_res.relative_to(ALMACENAMIENTO_DIR)),
    )


def resolver_ruta_almacenamiento(ruta_relativa: str) -> Path | None:
    """Resuelve una ruta relativa dentro de almacenamiento/ evitando path traversal."""
    base = ALMACENAMIENTO_DIR.resolve()
    candidata = (base / ruta_relativa).resolve()
    if not candidata.is_relative_to(base) or not candidata.is_file():
        return None
    return candidata


def eliminar_archivos_silencioso(rutas_relativas: list[str]) -> None:
    for rel in rutas_relativas:
        ruta = resolver_ruta_almacenamiento(rel)
        if ruta is not None:
            try:
                ruta.unlink()
            except OSError:
                pass
