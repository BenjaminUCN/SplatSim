"""El tomate real (rojo) en una imagen de cámara, cerca de donde se espera.

Lo usan scripts/xarm5/trials/tomato_offset.py (dónde quedó el tomate respecto de la grilla) y el medidor de
oclusión del panel (splatsim/robots/station/occlusion_overlay.py).
"""
import cv2
import numpy as np


def red_mask(rgb: np.ndarray) -> np.ndarray:
    """1 donde el píxel es rojo de tomate (HSV), sin el naranjo de la cortadora; uint8."""
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (((h <= 10) | (h >= 170)) & (s >= 110) & (v >= 60)).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def detect(rgb: np.ndarray, uv, r_proj: float, scale: float = 4.0, min_half: int = 70) -> dict | None:
    """El tomate cerca de uv (px): la componente roja grande y cercana en una región de media anchura
    max(min_half, scale * r_proj). Devuelve u, v y r_px (círculo mínimo que la encierra, menos sesgado si
    una hoja tapa una parte), area (px), fill (área / círculo), edge (toca el borde de la región) y roi."""
    h, w = rgb.shape[:2]
    half = int(max(min_half, scale * r_proj))
    u0, v0 = int(round(uv[0])), int(round(uv[1]))
    x0, x1, y0, y1 = max(0, u0 - half), min(w, u0 + half), max(0, v0 - half), min(h, v0 + half)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    mask = red_mask(rgb[y0:y1, x0:x1])
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    best, best_score = None, 0.0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < max(30, 0.1 * np.pi * r_proj ** 2):
            continue
        d = np.hypot(cents[i][0] + x0 - uv[0], cents[i][1] + y0 - uv[1])
        score = area / (1 + d / max(r_proj, 1))
        if score > best_score:
            best, best_score = i, score
    if best is None:
        return None
    pts = np.argwhere(labels == best)[:, ::-1].astype(np.float32)
    (cu, cv_), r = cv2.minEnclosingCircle(pts)
    area = int(stats[best, cv2.CC_STAT_AREA])
    x, y, bw, bh = stats[best, :4]
    return {"u": cu + x0, "v": cv_ + y0, "r_px": r, "area": area, "fill": area / (np.pi * r * r + 1e-9),
            "edge": bool(x == 0 or y == 0 or x + bw == x1 - x0 or y + bh == y1 - y0),
            "roi": (x0, y0, x1, y1)}


def red_in_circle(rgb: np.ndarray, u: float, v: float, r: float) -> tuple[int, np.ndarray, tuple]:
    """Píxeles rojos dentro del círculo (u, v, r): cuántos, su máscara y la caja (x0, y0, x1, y1)."""
    h, w = rgb.shape[:2]
    x0, x1 = max(0, int(u - r) - 1), min(w, int(u + r) + 2)
    y0, y1 = max(0, int(v - r) - 1), min(h, int(v + r) + 2)
    if x1 <= x0 or y1 <= y0:
        return 0, np.zeros((0, 0), np.uint8), (x0, y0, x1, y1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = (xx - u) ** 2 + (yy - v) ** 2 <= r * r
    mask = red_mask(rgb[y0:y1, x0:x1]) & inside.astype(np.uint8)
    return int(mask.sum()), mask, (x0, y0, x1, y1)
