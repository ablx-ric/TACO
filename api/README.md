# API de Inferencia — Detección y Segmentación de Residuos (UNTRM)

Servicio FastAPI estructurado por capas (`controladores`, `servicios`, `esquemas`, `persistencia`, `almacenamiento` y `datos`) para realizar inferencia local con los modelos `.pt` entrenados en el HPC (`YOLO26s` / `YOLO26s-seg`).

## 1. Colocar los pesos `.pt` entrenados en el HPC

Después de descargar tus resultados del HPC (`hpc/runs_final_yolo26s/`), copia los mejores pesos a `api/almacenamiento/modelos/`:

```bash
cp hpc/runs_final_yolo26s/det/weights/best.pt api/almacenamiento/modelos/yolo26s_det_best.pt
cp hpc/runs_final_yolo26s/seg/weights/best.pt api/almacenamiento/modelos/yolo26s_seg_best.pt
```

*(Los identificadores y archivos esperados se gestionan en `api/almacenamiento/modelos/registro.json`).*

## 2. Arrancar la API (usando `uv` desde la raíz `TACO/`)

```bash
uv run python api/main.py
```

*(Alternativa desde dentro de `api/`: `uv run uvicorn app.main:app --reload`).*

## 3. Probar la API

- **Interfaz web interactiva:** `http://localhost:8000/` (sube una imagen, elige modelo `det` o `seg`, ajusta confianza y revisa el historial).
- **Documentación Swagger UI:** `http://localhost:8000/docs`.
- **Estado de salud:** `http://localhost:8000/salud`.

### Ejemplo con `curl`

```bash
# Listar modelos registrados y verificar cuáles tienen .pt disponible
curl -s http://localhost:8000/modelos | python -m json.tool

# Ejecutar predicción sobre una imagen
curl -s -X POST http://localhost:8000/predicciones \
  -F "archivo=@subset/images/batch_1_000006.jpg" \
  -F "modelo_id=residuos_det_yolo26s_v1" \
  -F "conf=0.25" | python -m json.tool

# Consultar historial en SQLite
curl -s http://localhost:8000/historial | python -m json.tool
```
