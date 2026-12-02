"""Entrenamiento y validación de YOLO26 (detección y segmentación) en HPC con Slurm.

Diseñado para ejecutarse en el clúster UNTRM-DataScience (GPU NVIDIA L4) dentro de
~/waste-det-seg/, tanto para pruebas cortas (smoke test) como para el entrenamiento final.

Soporta:
- Dataset ya descomprimido (--data) o empaquetado en .tar.gz / .zip (--archive).
- Pesos pre-descargados localmente (--weights-dir) para nodos de cómputo sin internet.
- Detección automática de CPUs asignados por Slurm (SLURM_CPUS_PER_TASK).
- Guardado de métricas completas en consola y en summary.json.
"""

from __future__ import annotations

import os

# Forzar backend no interactivo antes de importar ultralytics/matplotlib
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import json
import sys
import tarfile
import time
import zipfile
from datetime import datetime
from pathlib import Path

NAMES = ["bottle", "can", "cup"]


def default_workers() -> int:
    """Usa SLURM_CPUS_PER_TASK si está presente; evita saturar nodos compartidos."""
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus and slurm_cpus.isdigit():
        n = int(slurm_cpus)
        return max(1, min(8, n - 1 if n > 2 else n))
    return min(4, os.cpu_count() or 2)


def default_base_dir() -> Path:
    here = Path(__file__).resolve().parent
    return here.parent if here.name == "scripts" else here


def parse_args() -> argparse.Namespace:
    base = default_base_dir()
    ap = argparse.ArgumentParser(description="Entrenamiento YOLO26 det/seg en HPC (Slurm)")
    ap.add_argument(
        "--data",
        type=Path,
        default=base / "data" / "taco_yolo",
        help="Directorio del dataset YOLO (contiene det/ y seg/)",
    )
    ap.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Archivo .tar.gz o .zip a descomprimir si --data no existe",
    )
    ap.add_argument(
        "--runs",
        type=Path,
        default=base / "runs",
        help="Directorio raíz donde guardar salidas de entrenamiento",
    )
    ap.add_argument(
        "--run-tag",
        type=str,
        default="",
        help="Subcarpeta opcional dentro de --runs (p. ej. smoke_s_e15 o final_s)",
    )
    ap.add_argument(
        "--weights-dir",
        type=Path,
        default=base / "weights",
        help="Carpeta con pesos .pt pre-descargados (evita descargas en nodos sin internet)",
    )
    ap.add_argument(
        "--tasks",
        nargs="+",
        choices=["det", "seg"],
        default=["det", "seg"],
        help="Tareas a ejecutar (por defecto: det seg)",
    )
    ap.add_argument(
        "--model-size",
        type=str,
        default="s",
        choices=["n", "s", "m", "l", "x"],
        help="Tamaño de YOLO26 por defecto si no se especifica --model-det/--model-seg",
    )
    ap.add_argument("--model-det", type=str, default=None, help="Override de pesos para detección")
    ap.add_argument("--model-seg", type=str, default=None, help="Override de pesos para segmentación")
    ap.add_argument("--epochs", type=int, default=15, help="Número máximo de épocas (default 15 para prueba)")
    ap.add_argument("--patience", type=int, default=30, help="Épocas sin mejora para early stopping")
    ap.add_argument("--imgsz", type=int, default=1024, help="Resolución de entrada (px)")
    ap.add_argument("--batch", type=int, default=8, help="Tamaño de batch")
    ap.add_argument("--seed", type=int, default=42, help="Semilla aleatoria")
    ap.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="Workers del DataLoader (por defecto lee SLURM_CPUS_PER_TASK)",
    )
    ap.add_argument(
        "--cache",
        type=str,
        default="ram",
        choices=["ram", "disk", "none"],
        help="Caché de imágenes en Ultralytics",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="",
        help="Dispositivo CUDA (ej. '0') o 'cpu'; vacío = autodetectar",
    )
    ap.add_argument(
        "--eval-split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="Split sobre el cual evaluar best.pt al finalizar cada tarea",
    )
    ap.add_argument("--no-plots", action="store_true", help="Desactivar generación de gráficas")
    ap.add_argument("--dry-run", action="store_true", help="Solo validar rutas, dataset y entorno sin entrenar")
    return ap.parse_args()


def extract_archive_if_needed(data_dir: Path, archive_arg: Path | None) -> None:
    if data_dir.exists() and (data_dir / "det").exists():
        return

    candidates = []
    if archive_arg is not None:
        candidates.append(archive_arg)
    candidates.extend([
        data_dir.parent / f"{data_dir.name}.tar.gz",
        data_dir.parent / f"{data_dir.name}.tgz",
        data_dir.parent / f"{data_dir.name}.zip",
    ])
    archive = next((p for p in candidates if p.is_file()), None)
    if archive is None:
        checked = ", ".join(str(p) for p in candidates)
        sys.exit(f"ERROR: No existe el dataset en {data_dir} ni archivo comprimido ({checked}).")

    data_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"Descomprimiendo {archive} ...")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive, "r") as zf:
            top_levels = {Path(name).parts[0] for name in zf.namelist() if name and not name.startswith("__MACOSX")}
            target = data_dir.parent if top_levels == {data_dir.name} else data_dir
            target.mkdir(parents=True, exist_ok=True)
            zf.extractall(target)
    elif archive.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.name and m.name != "."]
            top_levels = {Path(m.name).parts[0] for m in members}
            target = data_dir.parent if top_levels == {data_dir.name} else data_dir
            target.mkdir(parents=True, exist_ok=True)
            tf.extractall(target, filter="data")
    else:
        sys.exit(f"ERROR: Formato de archivo no soportado: {archive}")

    if not (data_dir / "det").exists():
        sys.exit(f"ERROR: Tras descomprimir {archive}, no se encontró {data_dir / 'det'}.")


def resolve_weights(model_spec: str, weights_dir: Path | None) -> str:
    direct = Path(model_spec)
    if direct.is_file():
        return str(direct.resolve())
    if weights_dir is not None:
        local_candidate = weights_dir / model_spec
        if local_candidate.is_file():
            return str(local_candidate.resolve())
    return model_spec


def contar_etiquetas(data_path: Path, task: str, split: str) -> tuple[int, int, list[int]]:
    """Devuelve (num_imagenes, imagenes_fondo, instancias_por_clase)."""
    label_dir = data_path / task / "labels" / split
    if not label_dir.is_dir():
        return 0, 0, [0] * len(NAMES)
    labels = list(label_dir.glob("*.txt"))
    inst = [0] * len(NAMES)
    fondo = 0
    for f in labels:
        lines = [line.strip() for line in f.read_text().splitlines() if line.strip()]
        if not lines:
            fondo += 1
        for line in lines:
            cls_id = int(line.split()[0])
            if 0 <= cls_id < len(inst):
                inst[cls_id] += 1
    return len(labels), fondo, inst


def write_hpc_yaml(task_dir: Path) -> Path:
    orig_yaml = task_dir / "data.yaml"
    if not orig_yaml.is_file():
        sys.exit(f"ERROR: No se encontró {orig_yaml}")
    lines = [
        line for line in orig_yaml.read_text().splitlines()
        if not line.lstrip().startswith("path:")
    ]
    hpc_yaml = task_dir / "data_hpc.yaml"
    hpc_yaml.write_text(f"path: {task_dir.resolve()}\n" + "\n".join(lines) + "\n")
    return hpc_yaml


def extract_metrics_dict(m, names: dict[int, str], inst_eval: list[int]) -> dict:
    per_class = {}
    for j, c in enumerate(m.ap_class_index):
        cls_name = names[int(c)]
        per_class[cls_name] = {
            "instances": int(inst_eval[int(c)]),
            "precision": round(float(m.p[j]), 4),
            "recall": round(float(m.r[j]), 4),
            "mAP50": round(float(m.ap50[j]), 4),
            "mAP50_95": round(float(m.ap[j]), 4),
        }
    return {
        "overall": {
            "instances": int(sum(inst_eval)),
            "precision": round(float(m.mp), 4),
            "recall": round(float(m.mr), 4),
            "mAP50": round(float(m.map50), 4),
            "mAP50_95": round(float(m.map), 4),
        },
        "per_class": per_class,
    }


def tabla_metricas(titulo: str, m, names: dict[int, str], inst_eval: list[int]) -> None:
    print(f"\n  {titulo}")
    print(f"  {'clase':<8}{'inst.':>7}{'P':>8}{'R':>8}{'mAP50':>9}{'mAP50-95':>10}")
    for j, c in enumerate(m.ap_class_index):
        c_idx = int(c)
        print(
            f"  {names[c_idx]:<8}{inst_eval[c_idx]:>7}"
            f"{m.p[j]:>8.3f}{m.r[j]:>8.3f}{m.ap50[j]:>9.3f}{m.ap[j]:>10.3f}"
        )
    print(
        f"  {'todas':<8}{sum(inst_eval):>7}"
        f"{m.mp:>8.3f}{m.mr:>8.3f}{m.map50:>9.3f}{m.map:>10.3f}"
    )


def main() -> None:
    args = parse_args()
    data_dir = args.data.resolve()
    extract_archive_if_needed(data_dir, args.archive.resolve() if args.archive else None)

    models_spec = {
        "det": args.model_det or f"yolo26{args.model_size}.pt",
        "seg": args.model_seg or f"yolo26{args.model_size}-seg.pt",
    }
    models = {
        t: resolve_weights(models_spec[t], args.weights_dir.resolve() if args.weights_dir else None)
        for t in args.tasks
    }

    run_root = (args.runs / args.run_tag).resolve() if args.run_tag else args.runs.resolve()
    cache_val = False if args.cache == "none" else args.cache

    print("=" * 78)
    print(" CONFIGURACIÓN DEL EXPERIMENTO")
    print("=" * 78)
    print(f" fecha        : {datetime.now().isoformat(timespec='seconds')}")
    print(f" slurm_job_id : {os.environ.get('SLURM_JOB_ID', 'local')}")
    print(f" nodo         : {os.uname().nodename}")
    print(f" data_dir     : {data_dir}")
    print(f" run_root     : {run_root}")
    print(f" tareas       : {', '.join(args.tasks)}")
    print(f" modelos      : {models}")
    print(
        f" hiperparams  : epochs={args.epochs} | patience={args.patience} | "
        f"imgsz={args.imgsz} | batch={args.batch} | workers={args.workers} | "
        f"cache={cache_val} | seed={args.seed} | eval_split={args.eval_split}"
    )

    dataset_summary = {}
    splits_to_report = ("train", "val", "test") if args.eval_split == "test" else ("train", "val")
    for task in args.tasks:
        dataset_summary[task] = {}
        print()
        for sp in splits_to_report:
            n_sp, f_sp, i_sp = contar_etiquetas(data_dir, task, sp)
            if sp == "test" and n_sp == 0:
                sys.exit(
                    f"ERROR: Se pidió --eval-split test pero no existen imágenes/etiquetas en "
                    f"{data_dir / task / 'labels' / 'test'}. Genera el dataset con --test 0.15 o usa --eval-split val."
                )
            dataset_summary[task][sp] = {
                "images": n_sp,
                "background": f_sp,
                "instances": dict(zip(NAMES, i_sp)),
            }
            print(f" [{task.upper()}] {sp:<5}={n_sp:>3} imgs ({f_sp} fondo) {dict(zip(NAMES, i_sp))}")
            if sp == args.eval_split:
                missing_cls = [NAMES[i] for i, cnt in enumerate(i_sp) if cnt == 0]
                if missing_cls:
                    print(
                        f" AVISO [{task}]: sin instancias en '{sp}' para: {', '.join(missing_cls)} "
                        "(esperable en pruebas parciales)."
                    )
        if dataset_summary[task]["train"]["images"] < 50:
            print(f" AVISO [{task}]: solo {dataset_summary[task]['train']['images']} imágenes en train; usar solo como prueba técnica.")

    if args.dry_run:
        for task in args.tasks:
            yaml_path = write_hpc_yaml(data_dir / task)
            print(f" [dry-run] YAML generado: {yaml_path}")
        print("\nDry-run completado correctamente (no se ejecutó entrenamiento).")
        return

    import torch
    from ultralytics import YOLO
    from ultralytics import __version__ as ULTRA_VERSION

    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        gpu_names = [torch.cuda.get_device_name(i) for i in range(num_gpus)]
        gpu_info = f"{num_gpus}x GPU ({', '.join(gpu_names)})"
        device = args.device or "0"
    else:
        gpu_info = "SIN GPU (CPU)"
        device = args.device or "cpu"
        print("AVISO: No se detectó GPU con soporte CUDA. El entrenamiento en CPU será muy lento.")

    print(f"\nEntorno: ultralytics {ULTRA_VERSION} | torch {torch.__version__} | "
          f"cuda {torch.version.cuda} | {gpu_info} | device={device}")

    run_root.mkdir(parents=True, exist_ok=True)
    resumen_consola = {}
    summary_payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "node": os.uname().nodename,
        "env": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "ultralytics": ULTRA_VERSION,
            "gpu": gpu_info,
            "device": device,
        },
        "config": {
            "data_dir": str(data_dir),
            "run_root": str(run_root),
            "tasks": args.tasks,
            "models": models,
            "epochs": args.epochs,
            "patience": args.patience,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "cache": cache_val,
            "seed": args.seed,
            "eval_split": args.eval_split,
        },
        "dataset": dataset_summary,
        "results": {},
    }

    for task in args.tasks:
        pesos = models[task]
        yaml_hpc = write_hpc_yaml(data_dir / task)
        _, _, i_ev = contar_etiquetas(data_dir, task, args.eval_split)

        print("\n" + "=" * 78)
        print(f" ENTRENANDO {task.upper()} | modelo {Path(pesos).name} | imgsz {args.imgsz} | "
              f"épocas {args.epochs} (paciencia {args.patience})")
        print("=" * 78)

        model = YOLO(pesos)
        t0 = time.time()
        model.train(
            data=str(yaml_hpc),
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            seed=args.seed,
            deterministic=True,
            workers=args.workers,
            cache=cache_val,
            project=str(run_root),
            name=task,
            exist_ok=True,
            plots=not args.no_plots,
            verbose=True,
        )
        minutos = (time.time() - t0) / 60
        best = Path(model.trainer.best)
        epocas = int(model.trainer.epoch) + 1
        stopper = getattr(model.trainer, "stopper", None)
        mejor_epoca = int(stopper.best_epoch) + 1 if stopper is not None else epocas
        parada = (
            f"early stopping en la época {epocas} (sin mejora en {args.patience} épocas)"
            if epocas < args.epochs
            else f"completó el tope de {args.epochs} épocas"
        )

        eval_splits = ["val", "test"] if args.eval_split == "test" else ["val"]
        eval_metrics = {}
        for sp in eval_splits:
            _, _, i_sp = contar_etiquetas(data_dir, task, sp)
            m_sp = YOLO(str(best)).val(
                data=str(yaml_hpc),
                split=sp,
                imgsz=args.imgsz,
                batch=args.batch,
                device=device,
                workers=args.workers,
                plots=not args.no_plots,
                verbose=False,
                project=str(run_root),
                name=f"{task}_{sp}",
                exist_ok=True,
            )
            eval_metrics[sp] = (m_sp, i_sp)
            print(f"\n RESULTADOS {task.upper()} (mejor época, split={sp})")
            if sp == eval_splits[0]:
                print(f"  entrenamiento: {epocas} épocas en {minutos:.1f} min | {parada}")
            print(f"  mejor época: {mejor_epoca} | inferencia: {m_sp.speed['inference']:.1f} ms/imagen")
            tabla_metricas("Cajas (box)", m_sp.box, m_sp.names, i_sp)
            if task == "seg":
                tabla_metricas("Máscaras (mask)", m_sp.seg, m_sp.names, i_sp)

        m, i_ev = eval_metrics[args.eval_split]
        resumen_consola[task] = {
            "label": Path(pesos).name,
            "box": m.box,
            "mask": m.seg if task == "seg" else None,
            "min": minutos,
            "ms": m.speed["inference"],
        }
        task_result = {
            "model": pesos,
            "best_weights": str(best),
            "epochs_run": epocas,
            "best_epoch": mejor_epoca,
            "train_minutes": round(minutos, 2),
            "inference_ms_per_img": round(float(m.speed["inference"]), 2),
            "primary_split": args.eval_split,
            "box": extract_metrics_dict(m.box, m.names, i_ev),
        }
        if task == "seg":
            task_result["mask"] = extract_metrics_dict(m.seg, m.names, i_ev)
        if args.eval_split == "test":
            m_val, i_val = eval_metrics["val"]
            task_result["val_box"] = extract_metrics_dict(m_val.box, m_val.names, i_val)
            if task == "seg":
                task_result["val_mask"] = extract_metrics_dict(m_val.seg, m_val.names, i_val)
        summary_payload["results"][task] = task_result

    summary_path = run_root / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n")

    print("\n" + "=" * 78)
    print(f" RESUMEN COMPARATIVO ({args.eval_split})")
    print("=" * 78)
    print(f"  {'modelo':<26}{'P':>7}{'R':>7}{'mAP50':>8}{'mAP50-95':>10}{'min':>7}{'ms/img':>8}")
    for task, r in resumen_consola.items():
        filas = [(f"{r['label']} (box)", r["box"])]
        if r["mask"] is not None:
            filas.append((f"{r['label']} (mask)", r["mask"]))
        for etiqueta, mm in filas:
            print(
                f"  {etiqueta:<26}{mm.mp:>7.3f}{mm.mr:>7.3f}{mm.map50:>8.3f}{mm.map:>10.3f}"
                f"{r['min']:>7.1f}{r['ms']:>8.1f}"
            )
    print(f"\nResumen JSON guardado en: {summary_path}")


if __name__ == "__main__":
    main()
