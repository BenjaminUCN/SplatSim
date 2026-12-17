"""Cuánto del tomate tapa una hoja en una cámara, en vivo, para ponerla con una fracción fija.

En el robot real, run_policy_trials.py --leaf_cover_camera <cam> --leaf_cover_pct <p> pide al operador poner
una hoja delante del tomate en esa cámara. Mientras la pregunta está abierta, el panel mide la vista:

  1. Referencia: el tomate entero. Es la mayor área roja vista cerca del punto de la grilla desde que se
     abrió la pregunta (la hoja solo resta), así que hay que empezar con la hoja fuera de la vista. Se
     conserva entre preguntas con la misma key (los modelos del mismo bloque, con la hoja ya puesta) y
     "Re-measure" la borra.
  2. Visible: los píxeles rojos dentro del círculo del tomate de referencia (un poco agrandado).
  3. Tapado = 1 - visible / referencia, en %; verde si está dentro de target ± tolerance.

El panel dibuja el círculo de referencia, el rojo que se ve y una barra con el % y el objetivo. Lo mide en
todas las cámaras con proyección: en la de la hoja el objetivo es leaf_cover_pct; en las demás, 0 (deben
quedar despejadas, así la prueba es que la política se arregla con las otras cámaras).
"""
import cv2
import numpy as np

from splatsim.utils.trials.tomato_detect import detect, red_in_circle

GROW = 1.2               # el círculo donde se cuentan los píxeles rojos, respecto del de referencia
OK = (60, 220, 60)       # RGB
WARN = (255, 200, 0)
BAD = (255, 60, 60)
REF_COLOR = (0, 200, 255)


class OcclusionMeter:
    def __init__(self):
        self.refs: dict = {}        # key -> {"u", "v", "r", "area"} del tomate sin tapar
        self.last: dict | None = None

    def reset(self, key) -> None:
        self.refs.pop(key, None)
        self.last = None

    def measure(self, img: np.ndarray, uv, r_proj: float, key) -> dict | None:
        """Actualiza la referencia de key con lo que se ve y devuelve la medición (o None sin tomate)."""
        det = detect(img, uv, r_proj)
        ref = self.refs.get(key)
        if det is not None and (ref is None or det["area"] > ref["area"]):
            ref = self.refs[key] = {"u": det["u"], "v": det["v"], "r": det["r_px"], "area": det["area"]}
        if ref is None:
            self.last = None
            return None
        visible, _, _ = red_in_circle(img, ref["u"], ref["v"], GROW * ref["r"])
        occluded = float(np.clip(100.0 * (1.0 - visible / max(ref["area"], 1)), 0.0, 100.0))
        self.last = {"occluded_pct": round(occluded, 1), "visible_px": visible, "reference_px": ref["area"],
                     "u": round(ref["u"], 1), "v": round(ref["v"], 1), "r_px": round(ref["r"], 1)}
        return self.last


def draw_occlusion(img: np.ndarray, m: dict | None, target: float, tolerance: float,
                   clear: bool = False) -> np.ndarray:
    """Copia de img (RGB) con el círculo de referencia, el rojo visible teñido y una barra con el %.
    clear: cámara que debe quedar sin hoja (objetivo 0)."""
    out = img.copy()
    h, w = out.shape[:2]
    if m is None:
        _bar_text(out, "Leaf: tomato not visible in this view" if clear else
                  "Leaf cover: no tomato found near the grid point", WARN if clear else BAD)
        return out
    u, v, r = m["u"], m["v"], m["r_px"]
    _, mask, (x0, y0, x1, y1) = red_in_circle(img, u, v, GROW * r)
    if mask.size:
        region = out[y0:y1, x0:x1]
        region[mask.astype(bool)] = (0.4 * region[mask.astype(bool)] + 0.6 * np.array(OK)).astype(np.uint8)
    c = (int(round(u)), int(round(v)))
    cv2.circle(out, c, int(round(r)), (0, 0, 0), 4, cv2.LINE_AA)
    cv2.circle(out, c, int(round(r)), REF_COLOR, 2, cv2.LINE_AA)
    occ = m["occluded_pct"]
    err = abs(occ - target)
    color = OK if err <= tolerance else WARN if err <= 2 * tolerance else BAD
    # barra: 0..100 %, la franja objetivo y el valor medido
    bx0, bx1, by0, by1 = 10, w - 10, h - 34, h - 14
    cv2.rectangle(out, (bx0, by0), (bx1, by1), (30, 30, 30), -1)
    xs = lambda p: int(bx0 + (bx1 - bx0) * np.clip(p, 0, 100) / 100)
    cv2.rectangle(out, (xs(target - tolerance), by0), (xs(target + tolerance), by1), (70, 110, 70), -1)
    cv2.rectangle(out, (bx0, by0 + 5), (xs(occ), by1 - 5), color, -1)
    cv2.line(out, (xs(target), by0 - 4), (xs(target), by1 + 4), (255, 255, 255), 2)
    if clear:
        hint = "clear, OK" if err <= tolerance else "the leaf shows here: move it"
        _bar_text(out, f"No leaf here: {occ:.0f}% covered (max {tolerance:g}): {hint}", color)
    else:
        hint = "OK" if err <= tolerance else ("cover more" if occ < target else "cover less")
        _bar_text(out, f"Leaf covers {occ:.0f}% of the tomato (target {target:g} +/- {tolerance:g}): {hint}", color)
    return out


def _bar_text(img, s, color):
    h = img.shape[0]
    for c, wdt in (((0, 0, 0), 4), (color, 2)):
        cv2.putText(img, s, (10, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, wdt, cv2.LINE_AA)
