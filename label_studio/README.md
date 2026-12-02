# Label Studio: bottle / can / cup

Anotación de bounding boxes sobre `subset/images/` (459 imágenes). Las clases y su índice YOLO son `bottle` = 0, `can` = 1 y `cup` = 2, en el orden de `config.xml`.

## a) Arrancar Label Studio (Linux)

Desde la raíz del repo (`TACO/`):

```bash
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$(pwd)/subset"
label-studio start
```

Label Studio está instalado como herramienta global con `uv tool install --python 3.12 label-studio`, fuera del entorno del proyecto. Las variables solo duran en la terminal donde las exportas.

Abre http://localhost:8080 y crea una cuenta local.

## b) Crear el proyecto y conectar Local Storage

1. **Create Project**, ponle un nombre y ve a **Labeling Setup → Custom template → Code**. Pega el contenido de `label_studio/config.xml` y guarda.
2. **Settings → Cloud Storage → Add Source Storage → Local files**:
   - **Absolute local path**: `<ruta absoluta a TACO>/subset/images`. Tiene que estar dentro de `LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT`.
   - **File Filter Regex**: `.*\.(jpg|JPG)$` (algunos archivos tienen la extensión en mayúsculas)
   - Activa **Treat every bucket object as a source file**.
3. **Add Storage** y después **Sync Storage**. Deberían aparecer 459 tareas.

**Si la descarga aún no terminó**, `subset/images/` tendrá solo una parte de las imágenes. Cuando lleguen más, ejecuta `uv run python scripts/build_subset.py`, que solo añade las nuevas, y pulsa otra vez **Sync Storage**. Las tareas nuevas se suman y las anotaciones existentes no se tocan.

## c) Exportar en formato YOLO

En el proyecto: **Export → YOLO → Export**. El zip trae:

- `classes.txt` con `bottle`, `can`, `cup`. Comprueba que el orden sea exactamente ese.
- `labels/*.txt` con una línea por caja: `class x_center y_center width height`, normalizados a 0–1.
- `images/`. Puedes ignorarla, porque las imágenes ya están en `subset/images/`.

El nombre de cada `.txt` coincide con el de la imagen (por ejemplo `batch_1_000006.txt`). Label Studio a veces añade un prefijo hash; si pasa, quítalo antes de entrenar.

## d) Criterios de anotación

**Anota las tres clases en cada imagen**, no solo la que motivó su selección. Una imagen elegida por tener una lata también necesita sus botellas y vasos.

| Clase | Qué incluye | Qué no |
|---|---|---|
| **bottle** | Botellas de plástico (agua, refresco, detergente) y de vidrio (cerveza, vino). Cuenta aunque esté aplastada, rota o sin tapón. | Tapones sueltos, etiquetas sueltas, tarros de boca ancha y bricks. |
| **can** | Latas de bebida, latas de comida (conservas) y aerosoles (spray). Cuenta aunque esté aplastada. | Tapas o anillas sueltas y envases de aluminio planos (bandejas, papel de aluminio). |
| **cup** | Vasos desechables de plástico, de papel o cartón (incluidos los de café) y de espuma (poliestireno), y vasos de vidrio. | Tapas de vaso sueltas, pajitas y tazas de cerámica con asa. |

**Cómo dibujar la caja**
- La caja debe quedar ajustada al contorno visible del objeto, sin margen extra.
- **Parcialmente oculto** (tapado por hojas, arena u otro objeto): anótalo si se reconoce la clase. La caja cubre solo la parte visible, sin extrapolar lo que está tapado.
- **Cortado por el borde de la imagen**: anótalo y lleva la caja hasta el borde.
- **Fragmentos**: si es un trozo claramente reconocible (por ejemplo, media botella rota), anótalo. Si son esquirlas sin forma, no.
- **Objetos agrupados**: pon una caja por objeto, no una caja para todo el grupo.

**Cuándo NO anotar**
- Objetos muy pequeños, de unos 15 px de lado en la imagen original (hazte una idea con el zoom).
- Objetos tan borrosos o desenfocados que no puedes decidir la clase con seguridad.
- Reflejos o imágenes de objetos (por ejemplo, una botella impresa en un cartel).
- Si dudas entre dos clases y no puedes resolverlo, mejor no anotes. No adivines.
