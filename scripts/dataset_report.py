"""Presentation-ready figures for docs/DATASET.md (TACO and our bottle/can/cup subset).

Every figure is a 16:9 slide-sized canvas (12 x 6.75 in) with a takeaway
headline, a subtitle and a source line, exported as PNG (200 dpi, 2400 px wide)
and vector PDF to docs/img/.

Colors: validated categorical slots 1-3 for the three classes, neutral gray for
context; identity is never color-only (direct labels / panel titles everywhere).
All numbers come from TACO's annotations.json and subset/manifest_selected.csv.

Usage: uv run python scripts/dataset_report.py
"""

import csv
import random
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image

from taco_common import ROOT, SUBSET_DIR, load_annotations

OUT = ROOT / "docs" / "img"
SLIDE = (12, 6.75)
CLASSES = ["Bottle", "Can", "Cup"]
ES = {"Bottle": "Botella", "Can": "Lata", "Cup": "Vaso"}
ES_PL = {"Bottle": "botellas", "Can": "latas", "Cup": "vasos"}
COLOR = {"Bottle": "#2a78d6", "Can": "#eb6834", "Cup": "#1baf7a"}
TINT = {"Bottle": "#cde2fb", "Can": "#fbd9cb", "Cup": "#c6eedf"}
GRAY, GRAY_DARK = "#d6d4cc", "#9b998f"
INK, INK2, INK3, GRID = "#141413", "#52514e", "#8a8880", "#e8e6df"
SOURCE = "Fuente: TACO, Trash Annotations in Context (Proença y Simões, 2020) · elaboración propia"

SUPERCAT_ES = {
    "Plastic bag & wrapper": "Bolsas y envoltorios plásticos", "Cigarette": "Colillas de cigarrillo",
    "Unlabeled litter": "Basura sin clasificar", "Bottle": "Botellas", "Bottle cap": "Tapas de botella",
    "Can": "Latas", "Other plastic": "Otros plásticos", "Carton": "Envases de cartón", "Cup": "Vasos",
    "Straw": "Pajitas (sorbetes)", "Paper": "Papel", "Broken glass": "Vidrio roto",
    "Styrofoam piece": "Trozos de poliestireno", "Pop tab": "Anillas de lata", "Lid": "Tapas",
    "Plastic container": "Envases plásticos", "Aluminium foil": "Papel aluminio",
    "Plastic utensils": "Cubiertos plásticos", "Rope & strings": "Cuerdas e hilos",
    "Paper bag": "Bolsas de papel", "Scrap metal": "Chatarra", "Food waste": "Restos de comida",
    "Squeezable tube": "Tubos exprimibles", "Shoe": "Zapatos", "Blister pack": "Blísteres",
    "Glass jar": "Frascos de vidrio", "Plastic glooves": "Guantes plásticos", "Battery": "Pilas",
}
SUBCAT_ES = {
    "Clear plastic bottle": "Plástico transparente", "Glass bottle": "Vidrio",
    "Other plastic bottle": "Otro plástico", "Drink can": "De bebida", "Food Can": "De conserva",
    "Aerosol": "Aerosol", "Disposable plastic cup": "Plástico desechable", "Paper cup": "Papel",
    "Foam cup": "Espuma (poliestireno)", "Glass cup": "Vidrio", "Other plastic cup": "Otro plástico",
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Inter 18pt", "Open Sans", "DejaVu Sans"],
    "font.size": 13, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
    "axes.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK, "xtick.labelsize": 12, "ytick.labelsize": 13,
    "axes.labelsize": 13, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "svg.fonttype": "none",
})


# ---------- helpers ----------

def slide(title, subtitle, source=SOURCE):
    """Blank 16:9 figure with headline, subtitle and footer; returns (fig, content rect)."""
    fig = plt.figure(figsize=SLIDE)
    fig.text(0.04, 0.94, title, fontsize=24, fontweight="bold", va="top", color=INK)
    fig.text(0.04, 0.865, subtitle, fontsize=14, va="top", color=INK2)
    fig.text(0.04, 0.03, source, fontsize=10, color=INK3, va="bottom")
    return fig, [0.04, 0.10, 0.92, 0.70]  # left, bottom, width, height for content


def save(fig, name, raster="png"):
    raster_kw = {"dpi": 200} if raster == "png" else {"dpi": 200, "pil_kwargs": {"quality": 90}}
    for ext, kw in ((raster, raster_kw), ("pdf", {})):
        fig.savefig(OUT / f"{name}.{ext}", **kw)
    plt.close(fig)


def clean_hbar(ax):
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([])


# ---------- figures ----------

def fig_key_numbers(stats):
    fig, rect = slide("Del dataset completo a un subconjunto enfocado",
                      "TACO reúne fotos de basura en entornos reales; este trabajo se centra en tres envases")
    cols = [("TACO completo", GRAY_DARK, [
                (f"{stats['taco_images']:,}".replace(",", "."), "imágenes", ""),
                (f"{stats['taco_objects']:,}".replace(",", "."), "objetos anotados", ""),
                ("60", "categorías", "en 28 supercategorías")]),
            ("Subconjunto de este trabajo", COLOR["Bottle"], [
                (f"{stats['sel_images']}", "imágenes", f"+ {stats['holdout_images']} de reserva"),
                (f"{stats['sel_objects']}", "objetos anotados", ""),
                ("3", "clases", "botella · lata · vaso")])]
    for c, (head, accent, rows) in enumerate(cols):
        x0 = 0.06 + c * 0.47
        fig.add_artist(FancyBboxPatch((x0, 0.12), 0.41, 0.66, boxstyle="round,pad=0,rounding_size=0.015",
                                      transform=fig.transFigure, fc="#f7f6f2" if c == 0 else "#f1f6fd",
                                      ec="none"))
        fig.add_artist(plt.Line2D([x0, x0 + 0.41], [0.78, 0.78], transform=fig.transFigure,
                                  color=accent, lw=5, solid_capstyle="butt"))
        fig.text(x0 + 0.03, 0.72, head, fontsize=16, fontweight="bold", color=INK2, va="top")
        for r, (num, label, note) in enumerate(rows):
            y = 0.555 - r * 0.15
            fig.text(x0 + 0.03, y, num, fontsize=40, fontweight="bold", color=INK, va="center")
            fig.text(x0 + 0.185, y + (0.018 if note else 0), label, fontsize=16, color=INK, va="center")
            if note:
                fig.text(x0 + 0.185, y - 0.03, note, fontsize=12.5, color=INK2, va="center")
    fig.text(0.505, 0.45, "→", fontsize=40, color=INK3, ha="center", va="center")
    save(fig, "cifras_clave")


def fig_pipeline(stats):
    fig, rect = slide("Cómo se construyó el subconjunto",
                      "Selección balanceada y reproducible (semilla fija = 42), luego re-anotación manual")
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")

    def box(x, y, w, h, num, text, fc, ec, numcolor=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                    fc=fc, ec=ec, lw=1.8))
        ax.text(x + w / 2, y + h * 0.63, num, ha="center", va="center", fontsize=26,
                fontweight="bold", color=numcolor)
        ax.text(x + w / 2, y + h * 0.27, text, ha="center", va="center", fontsize=12.5,
                color=INK2, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=GRAY_DARK, lw=2, mutation_scale=18,
                                    shrinkA=0, shrinkB=0))

    box(0, 21, 19, 18, f"{stats['taco_images']:,}".replace(",", "."), "imágenes\nen TACO", "#f7f6f2", GRAY)
    arrow(19.5, 30, 25.5, 30)
    box(26, 21, 21, 18, str(stats["candidates"]), "con al menos una\nbotella, lata o vaso", "#f7f6f2", GRAY)
    arrow(47.5, 33, 54, 44)
    arrow(47.5, 27, 54, 16)
    box(54.5, 35, 21, 18, str(stats["sel_images"]), "seleccionadas\n(entrenar y validar)", "#f1f6fd",
        COLOR["Bottle"], numcolor=COLOR["Bottle"])
    box(54.5, 7, 21, 18, str(stats["holdout_images"]), "de reserva\n(posible test)", "#f7f6f2", GRAY)
    arrow(76, 44, 81.5, 44)
    box(81.5, 35, 18, 18, str(stats["sel_objects"]), "objetos a re-anotar\ncajas + polígonos",
        "#f1f6fd", COLOR["Bottle"], numcolor=COLOR["Bottle"])

    ax.text(0, 15, "Reglas de selección", fontsize=13, fontweight="bold", color=INK)
    ax.text(0, 11.5, "1. Todas las imágenes con lata o vaso\n"
                     "2. Completar al azar con imágenes solo de botella\n"
                     "    hasta 190 imágenes con botella",
            fontsize=12, color=INK2, va="top", linespacing=1.5)
    ax.text(54.5, 55, f"Incluye {stats['multi_class']} imágenes con más de una clase",
            fontsize=12, color=INK2)
    save(fig, "flujo_seleccion")


def fig_supercategories(d, cat):
    inst = Counter(cat[a["category_id"]]["supercategory"] for a in d["annotations"])
    ranked = inst.most_common()
    top, rest = ranked[:14], ranked[14:]
    items = top + [(f"Otras {len(rest)} supercategorías", sum(n for _, n in rest))]
    fig, rect = slide("Botellas, latas y vasos: tres de los residuos más frecuentes",
                      f"Objetos anotados por supercategoría en TACO ({sum(inst.values()):,} en total)"
                      .replace(",", "."))
    ax = fig.add_axes([0.30, 0.09, 0.64, 0.72])
    y = np.arange(len(items))[::-1]
    for yi, (s, n) in zip(y, items):
        hl = s in COLOR
        ax.barh(yi, n, height=0.68, color=COLOR[s] if hl else GRAY)
        ax.text(n + 8, yi, f"{n}", va="center", fontsize=12.5 if hl else 11.5,
                fontweight="bold" if hl else "normal", color=INK if hl else INK2)
    ax.set_yticks(y, [SUPERCAT_ES.get(s, s) for s, _ in items])
    for lbl, (s, _) in zip(ax.get_yticklabels(), items):
        if s in COLOR:
            lbl.set_fontweight("bold")
        else:
            lbl.set_color(INK2)
    ax.set_xlim(0, max(n for _, n in items) * 1.08)
    ax.set_ylim(-0.6, len(items) - 0.4)
    clean_hbar(ax)
    share = sum(inst[s] for s in CLASSES) / sum(inst.values()) * 100
    ax.text(0.98, 0.22, f"Juntas suman\n{sum(inst[s] for s in CLASSES)} objetos\n({share:.0f} % del total)",
            transform=ax.transAxes, ha="right", va="center", fontsize=14, color=INK2, linespacing=1.4)
    save(fig, "supercategorias")


def fig_balance(d, cat, sel):
    full, chosen = defaultdict(set), defaultdict(set)
    for a in d["annotations"]:
        s = cat[a["category_id"]]["supercategory"]
        if s in COLOR:
            full[s].add(a["image_id"])
            if a["image_id"] in sel:
                chosen[s].add(a["image_id"])
    fig, rect = slide("Un subconjunto balanceado entre las tres clases",
                      "Imágenes que contienen cada clase: disponibles en TACO vs. seleccionadas")
    ax = fig.add_axes([0.13, 0.12, 0.80, 0.66])
    y = np.arange(len(CLASSES))[::-1] * 1.25
    h = 0.42
    xmax = max(len(v) for v in full.values())
    for yi, s in zip(y, CLASSES):
        ax.barh(yi + h / 2 + 0.03, len(full[s]), height=h, color=TINT[s])
        ax.barh(yi - h / 2 - 0.03, len(chosen[s]), height=h, color=COLOR[s])
        ax.text(len(full[s]) + 5, yi + h / 2 + 0.03, f"{len(full[s])} disponibles en TACO",
                va="center", fontsize=12.5, color=INK2)
        ax.text(len(chosen[s]) + 5, yi - h / 2 - 0.03, f"{len(chosen[s])} seleccionadas",
                va="center", fontsize=13.5, fontweight="bold", color=INK)
    ax.set_yticks(y, [ES[s] for s in CLASSES], fontsize=16, fontweight="bold")
    ax.set_xlim(0, xmax * 1.45)
    clean_hbar(ax)
    ax.text(0.99, 0.02, "Se incluyen todas las imágenes con lata o vaso\ny se limitan las de botella a 190",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=12.5, color=INK2, linespacing=1.4)
    save(fig, "balanceo_clases")


def fig_subtypes(d, cat, sel):
    sub = {s: Counter() for s in CLASSES}
    for a in d["annotations"]:
        c = cat[a["category_id"]]
        if c["supercategory"] in COLOR and a["image_id"] in sel:
            sub[c["supercategory"]][c["name"]] += 1
    total = sum(sum(v.values()) for v in sub.values())
    fig, rect = slide("Cada clase agrupa varios materiales",
                      f"Objetos por subtipo de TACO dentro del subconjunto ({total} objetos)")
    xmax = max(n for v in sub.values() for n in v.values())
    for i, s in enumerate(CLASSES):
        ax = fig.add_axes([0.175 + i * 0.315, 0.10, 0.15, 0.60])
        items = sub[s].most_common()
        y = 4 - np.arange(len(items))
        ax.barh(y, [n for _, n in items], height=0.62, color=COLOR[s])
        for yi, (_, n) in zip(y, items):
            ax.text(n + xmax * 0.03, yi, str(n), va="center", fontsize=12.5, color=INK)
        ax.set_yticks(y, [SUBCAT_ES[k] for k, _ in items], fontsize=12)
        ax.set_xlim(0, xmax * 1.25)
        ax.set_ylim(-0.6, 4.6)
        clean_hbar(ax)
        fig.text(0.04 + i * 0.315, 0.76, f"{ES[s]}  ·  {sum(sub[s].values())} objetos", fontsize=17,
                 fontweight="bold", color=COLOR[s])
    save(fig, "subtipos")


def fig_object_size(d, cat, sel, images):
    area = defaultdict(list)
    for a in d["annotations"]:
        s = cat[a["category_id"]]["supercategory"]
        if s in COLOR and a["image_id"] in sel:
            im = images[a["image_id"]]
            area[s].append(100 * a["bbox"][2] * a["bbox"][3] / (im["width"] * im["height"]))
    allv = np.concatenate([np.array(v) for v in area.values()])
    fig, rect = slide(f"La mitad de los objetos ocupa menos del 1 % de la foto",
                      f"Tamaño de cada objeto: área de su caja respecto al área de la imagen "
                      f"(mediana {np.median(allv):.2f} %, escala logarítmica)".replace(".", ","))
    bins = np.logspace(-3, 2, 26)
    axes = [fig.add_axes([0.06 + i * 0.31, 0.16, 0.27, 0.56]) for i in range(3)]
    ymax = max(np.histogram(area[s], bins=bins)[0].max() for s in CLASSES) * 1.15
    for ax, s in zip(axes, CLASSES):
        v = np.array(area[s])
        ax.axvspan(1e-3, 1, color="#f4f3ef", zorder=0)
        ax.hist(v, bins=bins, color=COLOR[s], edgecolor="white", lw=1.2, zorder=2)
        ax.axvline(1, color=INK3, lw=1.2, ls=(0, (4, 3)), zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 100)
        ax.set_ylim(0, ymax)
        ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0,01 %", "0,1 %", "1 %", "10 %", "100 %"])
        ax.minorticks_off()
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=1)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=11, labelcolor=INK3)
        ax.tick_params(axis="x", length=4, color=GRID)
        small = (v < 1).mean() * 100
        ax.set_title(f"{ES[s]}", loc="left", fontsize=17, fontweight="bold", color=COLOR[s], pad=10)
        ax.text(0.03, 0.95, f"{small:.0f} %\npequeños", transform=ax.transAxes, va="top",
                fontsize=13, color=INK2, linespacing=1.2)
        if s != CLASSES[0]:
            ax.set_yticklabels([])
    axes[0].set_ylabel("Número de objetos", fontsize=12)
    fig.text(0.5, 0.075, "Zona sombreada: objetos que ocupan menos del 1 % de la imagen",
             ha="center", fontsize=12, color=INK2)
    save(fig, "tamano_objetos")


def fig_examples(d, cat, rows, images):
    by_img = defaultdict(list)
    for a in d["annotations"]:
        s = cat[a["category_id"]]["supercategory"]
        if s in COLOR:
            by_img[a["image_id"]].append((s, a))
    # Prefer images whose objects are visible at slide size (largest object >= 1.5 % of the image).
    def ok(r):
        im = images[int(r["image_id"])]
        return max(a["bbox"][2] * a["bbox"][3] for _, a in by_img[int(r["image_id"])]) \
            >= 0.015 * im["width"] * im["height"]
    pool = [r for r in rows if ok(r)]
    rng = random.Random(11)
    multi = [r for r in pool if len({s for s, _ in by_img[int(r["image_id"])]}) > 1]
    single = {s: [r for r in pool if {x for x, _ in by_img[int(r["image_id"])]} == {s}] for s in CLASSES}
    picks = rng.sample(multi, 3) + [rng.choice(single[s]) for s in CLASSES]

    fig, rect = slide("Escenas reales: fondos variados, objetos deformados y ocultos",
                      "Imágenes del subconjunto con los polígonos originales de TACO")
    handles = [patches.Patch(fc=COLOR[s] + "55", ec=COLOR[s], lw=2.5, label=ES[s]) for s in CLASSES]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(0.965, 0.85), ncol=3, frameon=False,
               fontsize=14, handlelength=1.4, columnspacing=1.6)
    cell_w, cell_h = 0.29, 0.30
    for k, r in enumerate(picks):
        col, row = k % 3, k // 3
        x0 = 0.04 + col * (cell_w + 0.025)
        y0 = 0.475 - row * (cell_h + 0.065)
        ax = fig.add_axes([x0, y0, cell_w, cell_h])
        im = Image.open(SUBSET_DIR / "images" / r["subset_file"])
        scale = 1100 / max(im.size)
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        ax.set_facecolor("#f4f3ef")
        ax.imshow(im)
        counts = Counter()
        for s, a in by_img[int(r["image_id"])]:
            counts[s] += 1
            for flat in a["segmentation"]:
                pts = np.array(flat).reshape(-1, 2) * scale
                ax.add_patch(patches.Polygon(pts, closed=True, fc=COLOR[s] + "55", ec=COLOR[s], lw=2.2))
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        caption = "  ·  ".join(f"{n} {ES_PL[s] if n > 1 else ES[s].lower()}" for s, n in
                               sorted(counts.items(), key=lambda kv: CLASSES.index(kv[0])))
        ax.text(0.0, -0.03, caption, transform=ax.transAxes, va="top", fontsize=12, color=INK2)
    save(fig, "ejemplos", raster="jpg")
    return [p["subset_file"] for p in picks]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_annotations()
    cat = {c["id"]: c for c in d["categories"]}
    images = {im["id"]: im for im in d["images"]}
    with open(SUBSET_DIR / "manifest_selected.csv") as f:
        rows = list(csv.DictReader(f))
    with open(SUBSET_DIR / "manifest_all.csv") as f:
        all_rows = list(csv.DictReader(f))
    sel = {int(r["image_id"]) for r in rows}
    stats = {
        "taco_images": len(d["images"]), "taco_objects": len(d["annotations"]),
        "candidates": len(all_rows), "sel_images": len(rows),
        "holdout_images": len(all_rows) - len(rows),
        "sel_objects": sum(int(r["n_bottle"]) + int(r["n_can"]) + int(r["n_cup"]) for r in rows),
        "multi_class": sum(sum(int(r[k]) > 0 for k in ("n_bottle", "n_can", "n_cup")) > 1 for r in rows),
    }

    fig_key_numbers(stats)
    fig_pipeline(stats)
    fig_supercategories(d, cat)
    fig_balance(d, cat, sel)
    fig_subtypes(d, cat, sel)
    fig_object_size(d, cat, sel, images)
    picked = fig_examples(d, cat, rows, images)
    print("stats:", stats)
    print("figures in", OUT.relative_to(ROOT), "| examples:", ", ".join(picked))


if __name__ == "__main__":
    main()
