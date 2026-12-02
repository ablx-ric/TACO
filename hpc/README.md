# Guía de Entrenamiento Final en el HPC (`UNTRM-DataScience`)

Guía paso a paso **en orden exacto** y con explicación de cada comando para ejecutar el entrenamiento definitivo de **`YOLO26s` (detección)** y **`YOLO26s-seg` (segmentación)** sobre las **459 imágenes** (y opcionalmente comparar con `YOLO26n` / `YOLO26n-seg`).

- **Acceso SSH:** `<usuario>@<ip-hpc>`
- **Carpeta en el HPC:** `~/waste-det-seg`
- **GPU del clúster:** NVIDIA L4 (24 GB VRAM), Driver `570.124`, CUDA `12.8` (`--partition=gpu --gres=gpu:1`)
- **Entorno ya instalado y validado:** Python `3.12.7` + PyTorch `2.11.0+cu128` + Ultralytics `8.4.220` + pesos `yolo26s.pt`, `yolo26s-seg.pt`, `yolo26n.pt`, `yolo26n-seg.pt` en `~/waste-det-seg/weights/`.
- **Tiempo estimado en la L4:** ~30–60 minutos en total para ambos modelos (`det` + `seg`, 300 épocas máx. con *early stopping* de 30).

> **No necesitas volver a ejecutar `setup_hpc.sh`:** el entorno virtual y los pesos preentrenados ya quedaron listos en el HPC.

---

## Paso 0 (opcional, ~1 minuto) — Corregir el único desfase pendiente: ID `21`

Hoy tienes **458 de 459 imágenes** listas para ambas tareas (`prepare_dataset.py` ya soporta automáticamente los 6 objetos multi-parte de TACO: IDs `67, 68, 87, 147, 148, 503`). El único caso pendiente es el **ID `21`** (`batch_10_000011.jpg`), que tiene 2 cajas `cup` vs 3 polígonos `cup-seg`.

- **Si quieres que entren las 459/459 imágenes completas en `seg`:**
  1. Abre Label Studio desde tu PC local (en la raíz `TACO/`):
     ```bash
     export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
     export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$(pwd)/subset"
     label-studio start
     ```
  2. Entra a `http://localhost:8080`, abre la tarea **ID `21`**, ajusta para que el número de cajas `cup` y polígonos `cup-seg` coincida, y pulsa **Update**.
  3. Ve a **Export → JSON → Export** y guarda el archivo reemplazando `label_studio/export_actual.json`.
- **Si prefieres omitir este paso:** salta directo al Paso 1; el script entrenará con **459 imágenes en `det`** y **458 en `seg`** (solo excluyendo el ID `21` de `seg`).

---

## Paso 1 (en tu PC local, ~5 segundos) — Generar el dataset YOLO final (`70 / 15 / 15`)

Desde la raíz del proyecto (`~/Projects/TACO`), ejecuta:

```bash
uv run python hpc/prepare_dataset.py --export label_studio/export_actual.json
```

**Qué hace este comando:**
- Lee `label_studio/export_actual.json` y las imágenes de `subset/images/`.
- Divide estratificadamente por imagen con semilla fija `42` en **70 % `train` / 15 % `val` / 15 % `test`** (la partición `test` nunca se usa en el entrenamiento ni en *early stopping*, para reportar métricas limpias en el informe).
- Incluye automáticamente los **6 casos multi-parte** de TACO en `seg`.
- Redimensiona imágenes a lado máximo 1600 px y empaqueta todo en `hpc/taco_yolo.zip` (~710 MB; contiene `det/` y `seg/` completos).

**Qué verificar en la salida de consola:**
- `annotated images in export: 459 (tasks in export: 459)`.
- En las tablas `[det]` y `[seg]`, las 3 clases (`bottle`, `can`, `cup`) deben tener instancias en `train`, `val` y `test`.
- `excluded from seg`: debe ser **`0`** si corregiste el ID `21` (o **`1`** —solo el ID `21`— si lo omitiste).

*(Nota: si prefirieras la partición 80/20 sin `test`, añade `--val 0.2 --test 0` y en el Paso 3 usa `EVAL_SPLIT=val`).*

---

## Paso 2 (en tu PC local, ~10 segundos) — Subir el dataset final y actualizar `train.py` en el HPC

Desde la raíz del proyecto (`~/Projects/TACO`), ejecuta estos 3 comandos en orden:

```bash
# 1. Actualizar train.py en el HPC (ahora evalúa y reporta tanto val como test en summary.json)
rsync -avP hpc/train.py hpc/train.slurm <usuario>@<ip-hpc>:~/waste-det-seg/scripts/

# 2. Limpiar el dataset parcial anterior (223 imágenes) en el HPC para evitar mezclas
ssh <usuario>@<ip-hpc> "rm -rf ~/waste-det-seg/data/taco_yolo ~/waste-det-seg/data/taco_yolo.tar.gz ~/waste-det-seg/data/taco_yolo.zip"

# 3. Subir el dataset definitivo de 459 imágenes (~710 MB, tarda ~15 s a 50 MB/s)
rsync -avP hpc/taco_yolo.zip <usuario>@<ip-hpc>:~/waste-det-seg/data/
```

**Qué hace cada comando:**
1. Sube la versión actualizada de `train.py` (que valida que exista `test` antes de arrancar y guarda métricas de `val` y `test` por separado en `summary.json`).
2. Borra `taco_yolo/` y el viejo `taco_yolo.tar.gz` del HPC para que `train.py` descomprima limpio el nuevo `taco_yolo.zip`.
3. Transfiere el nuevo `hpc/taco_yolo.zip` a `~/waste-det-seg/data/`.

---

## Paso 3 (en el HPC por SSH) — Lanzar el entrenamiento definitivo

Conéctate al HPC:

```bash
ssh <usuario>@<ip-hpc>
```

### 3A. Entrenamiento principal: **`YOLO26s` (detección) + `YOLO26s-seg` (segmentación)**

```bash
sbatch --time=06:00:00 \
  --export=ALL,EPOCHS=300,PATIENCE=30,MODEL_SIZE=s,IMGSZ=1024,BATCH=8,CACHE=disk,EVAL_SPLIT=test,RUN_TAG=final_yolo26s \
  ~/waste-det-seg/scripts/train.slurm
```

**Qué significa cada parámetro:**
- `--time=06:00:00`: reserva hasta 6 horas (en la L4 suele acabar en ~30–60 min).
- `EPOCHS=300,PATIENCE=30`: entrena hasta 300 épocas y se detiene automáticamente si la métrica de validación no mejora durante 30 épocas seguidas, conservando `best.pt`.
- `MODEL_SIZE=s`: usa `yolo26s.pt` y `yolo26s-seg.pt` desde `~/waste-det-seg/weights/` (sin internet).
- `IMGSZ=1024,BATCH=8`: resolución alta para los objetos pequeños (~1 % del área) y 8 imágenes por lote.
- `CACHE=disk`: caché determinista en disco (evita el aviso de no-determinismo de `cache=ram` y aprovecha los 58 TB de `/home`).
- `EVAL_SPLIT=test`: entrena usando `train`/`val` y al finalizar evalúa `best.pt` tanto en `val` como en el conjunto independiente **`test`**.
- `RUN_TAG=final_yolo26s`: guarda todo en `~/waste-det-seg/runs/final_yolo26s/`.

> Guarda el número `JOBID` que imprime `Submitted batch job <JOBID>`. A partir de aquí puedes cerrar tu terminal SSH o apagar tu PC: el trabajo sigue corriendo en el nodo GPU (`g001` o `g002`).

### 3B (opcional) — Entrenamiento comparativo de línea base ligera: **`YOLO26n` + `YOLO26n-seg`**

Si también quieres comparar `nano` vs. `small` en tu informe bajo exactamente la misma partición e hiperparámetros (puede encolarse justo después o correr en el segundo nodo GPU `g002`):

```bash
sbatch --time=04:00:00 \
  --export=ALL,EPOCHS=300,PATIENCE=30,MODEL_SIZE=n,IMGSZ=1024,BATCH=8,CACHE=disk,EVAL_SPLIT=test,RUN_TAG=final_yolo26n \
  ~/waste-det-seg/scripts/train.slurm
```

---

## Paso 4 (en el HPC por SSH) — Monitorear el progreso y revisar métricas

Reemplaza `JOBID` por el número que devolvió `sbatch`:

```bash
# Ver si el job está en cola (PD) o corriendo (R) y en qué nodo (g001/g002)
squeue -u $USER

# Ver el progreso época por época en tiempo real (salir con Ctrl+C, NO cancela el job)
tail -f ~/waste-det-seg/logs/waste-yolo26-JOBID.out

# Ver posibles errores o advertencias en stderr
tail -n 40 ~/waste-det-seg/logs/waste-yolo26-JOBID.err

# Cuando ya no aparezca en squeue, ver estado final (COMPLETED) y duración total
sacct -j JOBID --format=JobID,JobName,State,Elapsed,MaxRSS

# Ver el resumen final completo en JSON (métricas de val y test, tiempos y rutas de best.pt)
cat ~/waste-det-seg/runs/final_yolo26s/summary.json
```

*(Solo si necesitaras abortar un job: `scancel JOBID`).*

---

## Paso 5 (en tu PC local) — Descargar resultados, gráficas y pesos entrenados

Cuando `sacct` muestre `COMPLETED`, ejecuta desde tu PC local (en `~/Projects/TACO`):

```bash
# Descargar la corrida principal (YOLO26s + YOLO26s-seg)
rsync -avP <usuario>@<ip-hpc>:~/waste-det-seg/runs/final_yolo26s/ hpc/runs_final_yolo26s/

# (Opcional) Si también corriste YOLO26n:
rsync -avP <usuario>@<ip-hpc>:~/waste-det-seg/runs/final_yolo26n/ hpc/runs_final_yolo26n/
```

**Qué contiene `hpc/runs_final_yolo26s/`:**
- `summary.json`: todas las métricas (`P`, `R`, `mAP@0,5`, `mAP@0,5:0,95`) por clase y globales para `box` y `mask`, tanto en `val` como en `test`, además de duración y `ms/imagen`.
- `det/weights/best.pt` y `seg/weights/best.pt`: mejores pesos entrenados listos para inferencia.
- `det/results.csv`, `det/results.png`, `seg/results.csv`, `seg/results.png`: curvas de pérdida y mAP por época.
- `det_test/` y `seg_test/` (y `det_val/` / `seg_val/`): matrices de confusión, curvas PR/F1 y ejemplos visuales de predicciones sobre el conjunto de prueba.

---

## Paso 6 (opcional, en tu PC local) — Limpiar temporales locales tras subir al HPC

Después de confirmar que el entrenamiento en el HPC terminó bien, puedes liberar ~750 MB locales borrando los archivos de empaquetado regenerables:

```bash
rm -rf hpc/build hpc/taco_yolo.zip
```

---

## Referencia rápida: instalación desde cero (solo si alguna vez recreas el entorno)

```bash
ssh <usuario>@<ip-hpc> "mkdir -p ~/waste-det-seg/{scripts,data,weights,logs,runs}"
rsync -avP hpc/train.py hpc/train.slurm hpc/setup_hpc.sh <usuario>@<ip-hpc>:~/waste-det-seg/scripts/
ssh <usuario>@<ip-hpc> "bash ~/waste-det-seg/scripts/setup_hpc.sh"
```

### Notas técnicas del clúster `UNTRM-DataScience` (ya resueltas en los scripts)
- **Python 3.12:** el módulo `Python/3.12.7` expone `python3.12` (no `python`). `setup_hpc.sh` usa `python3.12` explícitamente.
- **CUDA 12.8:** el driver `570.124` soporta hasta CUDA 12.8. `setup_hpc.sh` instala PyTorch desde `--index-url https://download.pytorch.org/whl/cu128` (`torch 2.11.0+cu128`).
- **Disco `/` al 98 % vs. sockets `AF_UNIX`:** las cachés y `pip` se redirigen a `/home` (58 TB libres), mientras que durante el entrenamiento `train.slurm` usa un `TMPDIR` corto en `/tmp` local del nodo (`/tmp/w_${USER}_${SLURM_JOB_ID}`) para respetar el límite de 108 bytes de sockets Unix de Python `multiprocessing`.
