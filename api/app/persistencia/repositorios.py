"""Repositorio CRUD de predicciones sobre SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from app.persistencia.conexion import obtener_conexion
from app.persistencia.entidades import PrediccionEntidad


class PrediccionRepositorio:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path

    @staticmethod
    def _fila_a_entidad(row: sqlite3.Row) -> PrediccionEntidad:
        return PrediccionEntidad(
            id=row["id"],
            fecha_utc=row["fecha_utc"],
            nombre_archivo=row["nombre_archivo"],
            modelo_id=row["modelo_id"],
            tarea=row["tarea"],
            conf_umbral=row["conf_umbral"],
            imgsz=row["imgsz"],
            ancho_imagen=row["ancho_imagen"],
            alto_imagen=row["alto_imagen"],
            tiempo_inferencia_ms=row["tiempo_inferencia_ms"],
            estado=row["estado"],
            total_residuos=row["total_residuos"],
            conteo_json=row["conteo_json"],
            decision_json=row["decision_json"],
            detecciones_json=row["detecciones_json"],
            ruta_imagen_original=row["ruta_imagen_original"],
            ruta_imagen_resultado=row["ruta_imagen_resultado"],
        )

    def crear(self, entidad: PrediccionEntidad) -> PrediccionEntidad:
        with obtener_conexion(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO predicciones (
                    fecha_utc, nombre_archivo, modelo_id, tarea, conf_umbral, imgsz,
                    ancho_imagen, alto_imagen, tiempo_inferencia_ms, estado, total_residuos,
                    conteo_json, decision_json, detecciones_json,
                    ruta_imagen_original, ruta_imagen_resultado
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entidad.fecha_utc,
                    entidad.nombre_archivo,
                    entidad.modelo_id,
                    entidad.tarea,
                    entidad.conf_umbral,
                    entidad.imgsz,
                    entidad.ancho_imagen,
                    entidad.alto_imagen,
                    entidad.tiempo_inferencia_ms,
                    entidad.estado,
                    entidad.total_residuos,
                    entidad.conteo_json,
                    entidad.decision_json,
                    entidad.detecciones_json,
                    entidad.ruta_imagen_original,
                    entidad.ruta_imagen_resultado,
                ),
            )
            entidad.id = int(cur.lastrowid)
        return entidad

    def listar(
        self,
        limite: int = 20,
        offset: int = 0,
        modelo_id: str | None = None,
    ) -> list[PrediccionEntidad]:
        with obtener_conexion(self.db_path) as conn:
            if modelo_id:
                rows = conn.execute(
                    """
                    SELECT * FROM predicciones
                    WHERE modelo_id = ?
                    ORDER BY id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (modelo_id, limite, offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM predicciones
                    ORDER BY id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limite, offset),
                ).fetchall()
        return [self._fila_a_entidad(r) for r in rows]

    def obtener_por_id(self, prediccion_id: int) -> PrediccionEntidad | None:
        with obtener_conexion(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM predicciones WHERE id = ?",
                (prediccion_id,),
            ).fetchone()
        return self._fila_a_entidad(row) if row else None

    def eliminar(self, prediccion_id: int) -> PrediccionEntidad | None:
        entidad = self.obtener_por_id(prediccion_id)
        if entidad is None:
            return None
        with obtener_conexion(self.db_path) as conn:
            conn.execute("DELETE FROM predicciones WHERE id = ?", (prediccion_id,))
        return entidad

    def contar(self) -> int:
        with obtener_conexion(self.db_path) as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM predicciones").fetchone()
        return int(row["n"]) if row else 0
