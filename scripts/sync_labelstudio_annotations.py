"""Sincroniza cajas y polígonos faltantes en las anotaciones de Label Studio.

Operaciones (idempotentes, sobre la última anotación enviada de cada tarea):
1. Bloque solo cajas (p. ej. IDs 52-235): empareja cada caja manual con los
   polígonos de TACO (`label_studio/taco_predictions.json`) mediante IoU:
   - Mismo tipo (IoU >= 0.35): agrega el polígono TACO (incluyendo partes
     hermanas si un objeto de TACO está partido en 2 polígonos).
   - Clase corregida por el anotador (IoU >= 0.45 con otra clase): usa la
     geometría del polígono TACO aplicando la clase corregida de la caja manual.
   - Polígonos de TACO sin caja coincidente: se ignoran (respetan descartes).
   - Cajas sin polígono en TACO: se listan al final para dibujar a mano.

2. Bloque solo polígonos (p. ej. IDs 236-536): deriva las cajas envolventes
   exactas (min/max en X e Y, coordenadas 0-100 %) desde los polígonos existentes,
   agrupando partes hermanas de un mismo objeto TACO (`tacoXXXX_0`, `tacoXXXX_1`)
   en una sola caja.

Seguridad:
- Siempre admite `--dry-run` (incluso offline con `--export-file`).
- En modo en vivo (sin `--dry-run`), guarda un respaldo JSON automático en
  `label_studio/backups/` antes de enviar cualquier PATCH a la API.
- Permite probar en 1-2 tareas con `--only-ids 52 236` antes del lote completo.
- Permite revertir cualquier cambio con `--restore label_studio/export_actual.json`.

Ejemplos:
  # 1) Simulación offline sobre el export local (no requiere token)
  uv run python scripts/sync_labelstudio_annotations.py --export-file label_studio/export_actual.json --dry-run

  # 2) Prueba en vivo solo en 2 tareas (ID 52 y ID 236)
  LS_TOKEN="..." uv run python scripts/sync_labelstudio_annotations.py --project 2 --only-ids 52 236

  # 3) Aplicar a todo el proyecto en vivo
  LS_TOKEN="..." uv run python scripts/sync_labelstudio_annotations.py --project 2

  # 4) Revertir desde respaldo si hiciera falta
  LS_TOKEN="..." uv run python scripts/sync_labelstudio_annotations.py --project 2 --restore label_studio/export_actual.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from taco_common import ROOT
from taco_to_labelstudio import session_for, task_image_name


def fetch_full_tasks(session, url: str, project: int) -> list[dict]:
    """Obtiene todas las tareas con sus anotaciones completas vía el endpoint de exportación."""
    r = session.get(
        f"{url}/api/projects/{project}/export",
        params={"exportType": "JSON", "download_all_tasks": "true"},
        timeout=120,
    )
    r.raise_for_status()
    tasks = r.json()
    if tasks and "annotations" not in tasks[0]:
        sys.exit("ERROR: La respuesta del servidor no incluyó el campo 'annotations'.")
    return tasks

TACO_PREDS_JSON = ROOT / "label_studio" / "taco_predictions.json"
BACKUP_DIR = ROOT / "label_studio" / "backups"
SEG_SUFFIX = "-seg"


def poly_bbox(points: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def rect_bbox(val: dict) -> tuple[float, float, float, float]:
    x, y, w, h = val["x"], val["y"], val["width"], val["height"]
    return x, y, x + w, y + h


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0.0 else 0.0


def ioa_poly_in_box(pbox: tuple[float, float, float, float], rbox: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(pbox[0], rbox[0]), max(pbox[1], rbox[1])
    ix2, iy2 = min(pbox[2], rbox[2]), min(pbox[3], rbox[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    parea = (pbox[2] - pbox[0]) * (pbox[3] - pbox[1])
    return inter / parea if parea > 0.0 else 0.0


def taco_group_key(region_id: str | None) -> str | None:
    """Extrae el prefijo 'tacoNNNN' si el ID viene de taco_to_labelstudio.py."""
    if region_id and region_id.startswith("taco") and "_" in region_id:
        return region_id.split("_", 1)[0]
    return None


def latest_active_annotation(task: dict) -> dict | None:
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not anns:
        return None
    return max(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or "")


def make_unique_id(base: str, existing_ids: set[str]) -> str:
    cand = base
    n = 1
    while cand in existing_ids:
        cand = f"{base}_{n}"
        n += 1
    existing_ids.add(cand)
    return cand


def match_taco_polygons_for_boxes(
    boxes: list[dict],
    taco_polys: list[dict],
    existing_ids: set[str],
) -> tuple[list[dict], dict]:
    """Empareja cajas manuales 1-a-1 con grupos de polígonos TACO por IoU."""
    # Agrupar partes hermanas de TACO (ej. taco123_0 + taco123_1) como un solo objeto candidato
    groups: list[dict] = []
    by_base: dict[str, list[dict]] = defaultdict(list)
    singles: list[dict] = []
    for p in taco_polys:
        base = taco_group_key(p.get("id"))
        if base:
            by_base[base].append(p)
        else:
            singles.append(p)

    for base, parts in by_base.items():
        all_pts = [pt for part in parts for pt in part["value"]["points"]]
        cls = parts[0]["value"]["polygonlabels"][0].removesuffix(SEG_SUFFIX)
        groups.append({"key": base, "cls": cls, "bbox": poly_bbox(all_pts), "parts": parts})
    for idx, part in enumerate(singles):
        cls = part["value"]["polygonlabels"][0].removesuffix(SEG_SUFFIX)
        groups.append({"key": f"single_{idx}", "cls": cls, "bbox": poly_bbox(part["value"]["points"]), "parts": [part]})

    # Fase 1: emparejamiento greedy por IoU de la misma clase
    same_pairs: list[tuple[float, int, int]] = []
    for bi, b in enumerate(boxes):
        bcls = b["value"]["rectanglelabels"][0]
        bb = rect_bbox(b["value"])
        for gi, g in enumerate(groups):
            if g["cls"] != bcls:
                continue
            iv = bbox_iou(bb, g["bbox"])
            ia = ioa_poly_in_box(g["bbox"], bb)
            if iv >= 0.35 or (ia >= 0.75 and iv >= 0.15):
                same_pairs.append((iv, bi, gi))
    same_pairs.sort(key=lambda x: x[0], reverse=True)

    used_boxes: set[int] = set()
    used_groups: set[int] = set()
    matched: list[tuple[int, int, str, float]] = []  # (bi, gi, kind, iou)

    for iv, bi, gi in same_pairs:
        if bi in used_boxes or gi in used_groups:
            continue
        used_boxes.add(bi)
        used_groups.add(gi)
        kind = "multi_part" if len(groups[gi]["parts"]) > 1 else "same_cls"
        matched.append((bi, gi, kind, iv))

    # Fase 2: emparejamiento greedy cross-class (cuando el anotador corrigió la clase de TACO)
    cross_pairs: list[tuple[float, int, int]] = []
    for bi, b in enumerate(boxes):
        if bi in used_boxes:
            continue
        bb = rect_bbox(b["value"])
        for gi, g in enumerate(groups):
            if gi in used_groups:
                continue
            iv = bbox_iou(bb, g["bbox"])
            if iv >= 0.45:
                cross_pairs.append((iv, bi, gi))
    cross_pairs.sort(key=lambda x: x[0], reverse=True)

    for iv, bi, gi in cross_pairs:
        if bi in used_boxes or gi in used_groups:
            continue
        used_boxes.add(bi)
        used_groups.add(gi)
        matched.append((bi, gi, "cross_cls", iv))

    new_polys: list[dict] = []
    info = {
        "same_cls": 0,
        "multi_part": 0,
        "cross_cls": [],
        "unmatched_boxes": len(boxes) - len(used_boxes),
        "discarded_taco_groups": len(groups) - len(used_groups),
    }

    for bi, gi, kind, iv in matched:
        user_cls = boxes[bi]["value"]["rectanglelabels"][0]
        g = groups[gi]
        if kind == "same_cls":
            info["same_cls"] += 1
        elif kind == "multi_part":
            info["multi_part"] += 1
        else:
            info["cross_cls"].append((user_cls, g["cls"], round(iv, 2)))

        for part in g["parts"]:
            reg = copy.deepcopy(part)
            reg["id"] = make_unique_id(reg.get("id", f"poly_{bi}"), existing_ids)
            reg["origin"] = "prediction"
            reg["value"]["polygonlabels"] = [f"{user_cls}{SEG_SUFFIX}"]
            if kind == "cross_cls":
                meta_txt = reg.setdefault("meta", {}).setdefault("text", [])
                meta_txt.append(f"Clase corregida manualmente: {g['cls']} -> {user_cls}")
            new_polys.append(reg)

    return new_polys, info


def derive_boxes_from_polygons(polys: list[dict], existing_ids: set[str]) -> tuple[list[dict], int]:
    """Deriva cajas rectanglelabels exactas desde los polígonos (agrupando partes TACO)."""
    grouped: list[tuple[str, list[dict]]] = []
    taco_buckets: dict[str, list[dict]] = {}

    for idx, p in enumerate(polys):
        base = taco_group_key(p.get("id"))
        if base:
            if base not in taco_buckets:
                taco_buckets[base] = []
                grouped.append((base, taco_buckets[base]))
            taco_buckets[base].append(p)
        else:
            grouped.append((p.get("id") or f"p{idx}", [p]))

    new_boxes: list[dict] = []
    merged_groups = 0
    for key, parts in grouped:
        if len(parts) > 1:
            merged_groups += 1
        all_pts = [pt for part in parts for pt in part["value"]["points"]]
        x1, y1, x2, y2 = poly_bbox(all_pts)
        x1, y1 = min(max(x1, 0.0), 100.0), min(max(y1, 0.0), 100.0)
        x2, y2 = min(max(x2, 0.0), 100.0), min(max(y2, 0.0), 100.0)
        w, h = x2 - x1, y2 - y1
        if w <= 0.0 or h <= 0.0:
            continue

        ref = parts[0]
        cls = ref["value"]["polygonlabels"][0].removesuffix(SEG_SUFFIX)
        box_reg = {
            "original_width": ref["original_width"],
            "original_height": ref["original_height"],
            "image_rotation": ref.get("image_rotation", 0),
            "value": {
                "x": round(x1, 4),
                "y": round(y1, 4),
                "width": round(w, 4),
                "height": round(h, 4),
                "rotation": 0,
                "rectanglelabels": [cls],
            },
            "id": make_unique_id(f"box_{key}", existing_ids),
            "from_name": "label",
            "to_name": "image",
            "type": "rectanglelabels",
            "origin": "manual",
        }
        new_boxes.append(box_reg)

    return new_boxes, merged_groups


def restore_from_backup(
    session,
    url: str,
    backup_path: Path,
    only_ids: set[int] | None,
    dry_run: bool,
) -> None:
    tasks = json.loads(backup_path.read_text())
    restored = 0
    for t in sorted(tasks, key=lambda x: x["id"]):
        if only_ids is not None and t["id"] not in only_ids:
            continue
        ann = latest_active_annotation(t)
        if ann is None:
            continue
        if not dry_run:
            r = session.patch(
                f"{url}/api/annotations/{ann['id']}/",
                json={"result": ann["result"]},
                timeout=60,
            )
            r.raise_for_status()
        restored += 1
    prefix = "[DRY-RUN] " if dry_run else ""
    print(f"{prefix}Anotaciones restauradas desde {backup_path}: {restored}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Sincroniza polígonos (52-235) y cajas (236+) en Label Studio")
    ap.add_argument("--project", type=int, default=2, help="ID del proyecto en Label Studio (default: 2)")
    ap.add_argument("--url", default="http://localhost:8080", help="URL de Label Studio")
    ap.add_argument(
        "--mode",
        choices=["both", "fill-polygons", "fill-boxes"],
        default="both",
        help="Operación a realizar (default: both)",
    )
    ap.add_argument(
        "--only-ids",
        type=int,
        nargs="+",
        default=None,
        help="Limitar a una lista de task IDs (ej. --only-ids 52 236)",
    )
    ap.add_argument(
        "--export-file",
        type=Path,
        default=None,
        help="JSON exportado para ejecutar --dry-run offline sin conectarse a la API",
    )
    ap.add_argument(
        "--restore",
        type=Path,
        default=None,
        help="Restaurar anotaciones exactamente desde un JSON de respaldo (ej. label_studio/export_actual.json)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Simular sin escribir cambios en Label Studio")
    args = ap.parse_args()

    url = args.url.rstrip("/")
    only_ids = set(args.only_ids) if args.only_ids else None

    if args.restore is not None:
        if not args.restore.is_file():
            sys.exit(f"ERROR: No existe el archivo de respaldo {args.restore}")
        session = None
        if not args.dry_run:
            token = os.environ.get("LS_TOKEN")
            if not token:
                sys.exit("ERROR: Define LS_TOKEN para restaurar en Label Studio.")
            session = session_for(url, token)
        restore_from_backup(session, url, args.restore, only_ids, args.dry_run)
        return

    if not TACO_PREDS_JSON.is_file():
        sys.exit(f"ERROR: No se encontró {TACO_PREDS_JSON}")
    taco_preds = json.loads(TACO_PREDS_JSON.read_text())

    session = None
    if args.export_file is not None:
        if not args.dry_run:
            sys.exit("ERROR: --export-file solo se usa junto con --dry-run (modo offline).")
        tasks = json.loads(args.export_file.read_text())
        print(f"[OFFLINE DRY-RUN] Leyendo {len(tasks)} tareas desde {args.export_file}")
    else:
        token = os.environ.get("LS_TOKEN")
        if not token:
            sys.exit("ERROR: Define LS_TOKEN con tu Personal Access Token de Label Studio.")
        session = session_for(url, token)
        tasks = fetch_full_tasks(session, url, args.project)
        print(f"Conectado a {url} | proyecto {args.project} | tareas: {len(tasks)}")
        if not args.dry_run:
            BACKUP_DIR.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            bkp_path = BACKUP_DIR / f"project_{args.project}_{ts}.json"
            bkp_path.write_text(json.dumps(tasks, indent=2, ensure_ascii=False))
            print(f"Backup automático guardado en: {bkp_path.relative_to(ROOT)}")

    summary = Counter()
    poly_match_totals = Counter()
    manual_poly_needed = []
    cross_class_log = []
    multi_part_log = []
    merged_box_log = []

    for task in sorted(tasks, key=lambda x: x["id"]):
        tid = task["id"]
        if only_ids is not None and tid not in only_ids:
            continue
        ann = latest_active_annotation(task)
        if ann is None:
            summary["sin_anotacion"] += 1
            continue

        result = ann.get("result", [])
        boxes = [r for r in result if r.get("type") == "rectanglelabels"]
        polys = [r for r in result if r.get("type") == "polygonlabels"]
        existing_ids = {r["id"] for r in result if r.get("id")}
        name = task_image_name(task)

        new_items: list[dict] = []
        action = None

        if boxes and not polys and args.mode in ("both", "fill-polygons"):
            tpolys = taco_preds.get(name, [])
            new_items, info = match_taco_polygons_for_boxes(boxes, tpolys, existing_ids)
            poly_match_totals["same_cls"] += info["same_cls"]
            poly_match_totals["multi_part"] += info["multi_part"]
            poly_match_totals["cross_cls"] += len(info["cross_cls"])
            poly_match_totals["unmatched_boxes"] += info["unmatched_boxes"]
            poly_match_totals["discarded_taco_groups"] += info["discarded_taco_groups"]
            if info["unmatched_boxes"]:
                manual_poly_needed.append((tid, name, info["unmatched_boxes"], len(boxes)))
            if info["cross_cls"]:
                cross_class_log.append((tid, name, info["cross_cls"]))
            if info["multi_part"]:
                multi_part_log.append((tid, name, info["multi_part"]))
            if new_items:
                action = "fill_polygons"
            else:
                summary["boxes_only_sin_match"] += 1

        elif polys and not boxes and args.mode in ("both", "fill-boxes"):
            new_items, merged_groups = derive_boxes_from_polygons(polys, existing_ids)
            if merged_groups:
                merged_box_log.append((tid, name, merged_groups))
            if new_items:
                action = "fill_boxes"
        else:
            summary["sin_cambios"] += 1
            continue

        if action and new_items:
            updated_result = result + new_items
            if not args.dry_run:
                r = session.patch(
                    f"{url}/api/annotations/{ann['id']}/",
                    json={"result": updated_result},
                    timeout=60,
                )
                r.raise_for_status()
            summary[f"tareas_{action}"] += 1
            summary[f"regiones_{action}"] += len(new_items)
            if only_ids is not None:
                print(
                    f"  {'[DRY-RUN] ' if args.dry_run else ''}Task ID {tid} ({name}, ann={ann['id']}): "
                    f"{action} (+{len(new_items)} regiones; total ahora {len(updated_result)})"
                )

    prefix = "[DRY-RUN] " if args.dry_run else ""
    print("\n" + "=" * 72)
    print(f" {prefix}RESUMEN DE SINCRONIZACIÓN")
    print("=" * 72)
    print(f"  Tareas actualizadas con polígonos (52-235): {summary['tareas_fill_polygons']} (+{summary['regiones_fill_polygons']} polígonos)")
    print(f"  Tareas actualizadas con cajas    (236+)   : {summary['tareas_fill_boxes']} (+{summary['regiones_fill_boxes']} cajas)")
    print(f"  Tareas sin cambios (ya completas o fondo) : {summary['sin_cambios']}")
    if summary["sin_anotacion"]:
        print(f"  Tareas sin anotación activa               : {summary['sin_anotacion']}")

    if poly_match_totals:
        print("\n  Detalle de emparejamiento de polígonos (bloque solo cajas):")
        print(f"    Misma clase (1-a-1)      : {poly_match_totals['same_cls']}")
        print(f"    Multi-parte TACO         : {poly_match_totals['multi_part']}")
        print(f"    Clase corregida (tu cls) : {poly_match_totals['cross_cls']}")
        print(f"    Cajas sin polígono TACO  : {poly_match_totals['unmatched_boxes']}")
        print(f"    Polígonos TACO ignorados : {poly_match_totals['discarded_taco_groups']} (respetando tus descartes)")

    if manual_poly_needed:
        print("\n  Requieren dibujar polígono a mano en Label Studio:")
        for tid, name, miss, tot in manual_poly_needed:
            print(f"    - ID {tid} ({name}): {miss}/{tot} caja(s) sin polígono TACO")
    if cross_class_log:
        print("\n  Polígonos con clase corregida a tu etiqueta manual:")
        for tid, name, items in cross_class_log:
            print(f"    - ID {tid} ({name}): {items}")
    if multi_part_log:
        print("\n  Cajas que recibieron múltiples partes de polígono TACO (revisar):")
        for tid, name, cnt in multi_part_log:
            print(f"    - ID {tid} ({name}): {cnt} caja(s) multi-parte")
    if merged_box_log:
        print("\n  Objetos multi-parte agrupados en 1 caja envolvente (bloque 236+):")
        for tid, name, cnt in merged_box_log:
            print(f"    - ID {tid} ({name}): {cnt} objeto(s) agrupado(s)")


if __name__ == "__main__":
    main()
