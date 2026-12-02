"""Servicio de registro de modelos e inferencia con Ultralytics YOLO26 (.pt)."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

from PIL import Image

from app.configuracion import (
    CLASES_PROYECTO,
    CONF_DEFECTO,
    DISPOSITIVO_DEFECTO,
    ETIQUETAS_ES,
    IMGSZ_DEFECTO,
    MODELOS_DIR,
    REGISTRO_MODELOS_PATH,
)
from app.esquemas.solicitudes_respuestas import CajaDelimitadora, DeteccionItem, InfoModelo


class ModeloNoEncontradoError(KeyError):
    """El modelo_id solicitado no existe en registro.json."""


class ModeloNoDisponibleError(FileNotFoundError):
    """El modelo está registrado pero su archivo .pt aún no ha sido colocado en disco."""


@dataclass
class ResultadoInferencia:
    modelo: InfoModelo
    detecciones: list[DeteccionItem]
    imagen_anotada: Image.Image
    tiempo_ms: float
    conf_usado: float
    imgsz_usado: int


class GestorInferencia:
    """Administra el registro JSON y la caché en memoria de modelos YOLO (.pt)."""

    def __init__(self, registro_path: Path | None = None, modelos_dir: Path | None = None) -> None:
        self.registro_path = registro_path or REGISTRO_MODELOS_PATH
        self.modelos_dir = modelos_dir or MODELOS_DIR
        self._cache: dict[str, tuple[float, object]] = {}
        self._lock = threading.Lock()

    def _leer_registro_crudo(self) -> list[dict]:
        if not self.registro_path.is_file():
            return []
        data = json.loads(self.registro_path.read_text(encoding="utf-8"))
        return data.get("modelos", []) if isinstance(data, dict) else data

    def listar_modelos(self) -> list[InfoModelo]:
        salida: list[InfoModelo] = []
        for item in self._leer_registro_crudo():
            archivo = item["archivo"]
            ruta = self.modelos_dir / archivo
            salida.append(
                InfoModelo(
                    id=item["id"],
                    nombre=item.get("nombre", item["id"]),
                    tarea=item.get("tarea", "det"),
                    arquitectura=item.get("arquitectura", "YOLO26s"),
                    archivo=archivo,
                    ruta_esperada=str(ruta),
                    disponible=ruta.is_file(),
                    predeterminado=bool(item.get("predeterminado", False)),
                    imgsz=int(item.get("imgsz", IMGSZ_DEFECTO)),
                    conf_defecto=float(item.get("conf_defecto", CONF_DEFECTO)),
                    clases=list(item.get("clases", CLASES_PROYECTO)),
                    descripcion=item.get("descripcion", ""),
                )
            )
        return salida

    def obtener_info_modelo(self, modelo_id: str | None = None) -> InfoModelo:
        modelos = self.listar_modelos()
        if not modelos:
            raise ModeloNoEncontradoError("No hay modelos registrados en registro.json.")
        if modelo_id is None:
            for m in modelos:
                if m.predeterminado:
                    return m
            return modelos[0]
        for m in modelos:
            if m.id == modelo_id:
                return m
        ids = ", ".join(m.id for m in modelos)
        raise ModeloNoEncontradoError(f"Modelo '{modelo_id}' no registrado. Disponibles: {ids}")

    def _cargar_modelo(self, info: InfoModelo):
        ruta = Path(info.ruta_esperada)
        if not ruta.is_file():
            raise ModeloNoDisponibleError(
                f"El archivo de pesos '{info.archivo}' aún no existe en {self.modelos_dir}. "
                "Copia tu best.pt entrenado en el HPC a esa ruta e intenta de nuevo."
            )
        mtime = ruta.stat().st_mtime
        with self._lock:
            cached = self._cache.get(info.id)
            if cached is not None and cached[0] == mtime:
                return cached[1]
            from ultralytics import YOLO

            modelo = YOLO(str(ruta))
            self._cache[info.id] = (mtime, modelo)
            return modelo

    @staticmethod
    def _resolver_dispositivo() -> str:
        if DISPOSITIVO_DEFECTO != "auto":
            return DISPOSITIVO_DEFECTO
        try:
            import torch

            return "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def predecir(
        self,
        imagen: Image.Image,
        modelo_id: str | None = None,
        conf: float | None = None,
        imgsz: int | None = None,
    ) -> ResultadoInferencia:
        info = self.obtener_info_modelo(modelo_id)
        modelo = self._cargar_modelo(info)
        conf_usado = float(conf if conf is not None else info.conf_defecto)
        imgsz_usado = int(imgsz if imgsz is not None else info.imgsz)
        dispositivo = self._resolver_dispositivo()

        t0 = time.perf_counter()
        resultados = modelo.predict(
            source=imagen,
            imgsz=imgsz_usado,
            conf=conf_usado,
            device=dispositivo,
            verbose=False,
        )
        tiempo_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        res = resultados[0]
        names = getattr(res, "names", None) or {i: c for i, c in enumerate(info.clases)}
        detecciones: list[DeteccionItem] = []

        boxes = getattr(res, "boxes", None)
        masks = getattr(res, "masks", None)
        xyn_list = getattr(masks, "xyn", None) if masks is not None else None

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.tolist()
            confs = boxes.conf.tolist()
            clss = boxes.cls.tolist()
            for idx, (coords, score, cls_raw) in enumerate(zip(xyxy, confs, clss)):
                cls_id = int(cls_raw)
                clase = str(names.get(cls_id, f"clase_{cls_id}"))
                poligono = None
                if xyn_list is not None and idx < len(xyn_list):
                    pts = xyn_list[idx]
                    poligono = [[round(float(x), 4), round(float(y), 4)] for x, y in pts]
                detecciones.append(
                    DeteccionItem(
                        clase_id=cls_id,
                        clase=clase,
                        clase_es=ETIQUETAS_ES.get(clase, clase),
                        confianza=round(float(score), 4),
                        caja=CajaDelimitadora(
                            x1=round(float(coords[0]), 2),
                            y1=round(float(coords[1]), 2),
                            x2=round(float(coords[2]), 2),
                            y2=round(float(coords[3]), 2),
                        ),
                        poligono_norm=poligono,
                    )
                )

        # Renderizar imagen anotada (res.plot() devuelve ndarray BGR)
        plot_bgr = res.plot()
        plot_rgb = plot_bgr[:, :, ::-1]
        imagen_anotada = Image.fromarray(plot_rgb)

        return ResultadoInferencia(
            modelo=info,
            detecciones=detecciones,
            imagen_anotada=imagen_anotada,
            tiempo_ms=tiempo_ms,
            conf_usado=conf_usado,
            imgsz_usado=imgsz_usado,
        )


gestor_inferencia = GestorInferencia()
