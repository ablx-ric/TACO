"""Conexión e inicialización de la base de datos SQLite."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from app.configuracion import DB_PATH
from app.persistencia.entidades import SQL_CREAR_TABLA_PREDICCIONES


def _abrir_conexion(db_path: Path | None = None) -> sqlite3.Connection:
    ruta = db_path or DB_PATH
    ruta.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(ruta), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def obtener_conexion(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = _abrir_conexion(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def inicializar_bd(db_path: Path | None = None) -> None:
    """Crea las tablas necesarias si aún no existen."""
    with obtener_conexion(db_path) as conn:
        conn.executescript(SQL_CREAR_TABLA_PREDICCIONES)
