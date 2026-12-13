"""Hoja(s) PDF con las AprilTag de tags.yaml a tamaño real, para imprimir al 100 % (sin "ajustar a página").

    python scripts/xarm5/calib/make_tags.py [--out ~/data/calib_tags] [--paper oficio|carta|a4]

Cada etiqueta lleva su id y un borde blanco de una celda alrededor (lo necesita el detector). Cada hoja trae una
regla de 100 mm: medirla después de imprimir; si no mide 100 mm, la impresora escaló y las medidas salen mal.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

HERE = Path(__file__).resolve().parent
PAPERS = {"oficio": (216, 330), "carta": (216, 279), "a4": (210, 297)}   # mm
MARGIN = 8.0
CELLS = 8          # tag36h11: 6x6 datos + borde negro = 8 celdas


def tag_image(tag_id: int, px_per_cell: int = 40):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    return cv2.aruco.generateImageMarker(d, tag_id, CELLS * px_per_cell)


def layout(tags, paper):
    """(id, tamaño, x, y) en mm desde la esquina inferior izquierda, en filas; varias hojas si no caben."""
    W, H = paper
    pages, page, x, y, row_h = [], [], MARGIN, H - MARGIN - 20, 0.0
    for tid, size in tags:
        cell = size / CELLS
        box = size + 2 * cell + 2          # borde blanco (el texto va dentro del borde de abajo)
        if x + box > W - MARGIN:
            x, y, row_h = MARGIN, y - row_h, 0.0
        if y - box < MARGIN + 15:
            pages.append(page); page, x, y, row_h = [], MARGIN, H - MARGIN - 20, 0.0
        page.append((tid, size, x + cell, y - cell - size))
        x += box; row_h = max(row_h, box)
    pages.append(page)
    return pages


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path.home() / "data" / "calib_tags")
    ap.add_argument("--paper", choices=PAPERS, default="oficio")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(HERE / "tags.yaml"))
    tags = [(i, cfg[g]["size_mm"]) for g in ("platform", "tool") for i in cfg[g]["ids"]]
    W, H = PAPERS[a.paper]
    a.out.mkdir(parents=True, exist_ok=True)
    pdf = a.out / f"tags_{a.paper}.pdf"
    with PdfPages(pdf) as out:
        for k, page in enumerate(layout(tags, (W, H))):
            fig = plt.figure(figsize=(W / 25.4, H / 25.4))
            ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
            for tid, size, x, y in page:
                ax.imshow(tag_image(tid), cmap="gray", extent=(x, x + size, y, y + size), interpolation="nearest",
                          vmin=0, vmax=255)
                group = "herramienta" if tid in cfg["tool"]["ids"] else "plataforma"
                ax.text(x, y - 2, f"id {tid} · {size} mm · {group}", fontsize=7, va="top")
            ax.plot([MARGIN, MARGIN + 100], [MARGIN, MARGIN], "k", lw=1)
            for t in range(0, 101, 10):
                ax.plot([MARGIN + t] * 2, [MARGIN, MARGIN + (3 if t % 50 else 5)], "k", lw=0.7)
            ax.text(MARGIN + 103, MARGIN, f"100 mm (medir) · tag36h11 · hoja {k + 1}", fontsize=7, va="center")
            out.savefig(fig); plt.close(fig)
    for tid, _ in tags:
        cv2.imwrite(str(a.out / f"tag36h11_{tid:02d}.png"), cv2.copyMakeBorder(tag_image(tid), 40, 40, 40, 40,
                                                                             cv2.BORDER_CONSTANT, value=255))
    print(f"{pdf} ({a.paper} {W}x{H} mm) y un PNG por etiqueta en {a.out}")


if __name__ == "__main__":
    main()
