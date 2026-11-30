"""Variación de nitidez de la cámara (desenfoque, desenfoque de movimiento y realce) para cerrar la brecha render → real.

El 28-nov comparamos el tomate en wrist_rgb del render (xarm5_realscan_v1w100_m87, tomato_real_tab) con el de la D415
real en los ensayos del robot del 26-nov (cut_a0rs_s3_30k_1126, ensayo 261126_205023, cuadros 10–24): gradiente medio
dentro del tomate, después de un suavizado gaussiano de sigma 1 px para no contar el ruido del sensor:
- render: 4.4 (tomate de 301 px de ancho);
- real: 8.8–11.3 (154–214 px): el splat del tomate es más blando que la cámara real;
- y en el mismo ensayo real el fondo tiene un desenfoque de movimiento fuerte, porque el brazo se mueve rápido.
Las fotos con que se entrenó el splat (tomate_tab), llevadas a la misma escala, dan 6–20 (mediana 9.3).

SharpnessShift sortea por muestra uno de tres filtros (o ninguno) y lo aplica igual a todos los cuadros observados de
la muestra (LeRobot pasa el tensor (T, C, H, W) de cada cámara de una vez), como ColorShift:
- desenfoque gaussiano (sigma en px);
- desenfoque de movimiento: un segmento de largo y ángulo al azar;
- realce (unsharp mask): img + amount · (img − gauss(img, sigma)).
Así la política no depende de la nitidez exacta del splat. El realce no inventa el detalle que le falta al splat
(con amount 4 y sigma 2, el gradiente del tomate del render solo sube de 4.4 a 7.0), así que para evaluar contra
una imagen más nítida sirve mejor un splat del tomate más definido que un filtro.
"""
from dataclasses import dataclass
from math import ceil, cos, radians, sin

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SharpnessRanges:
    blur_sigma: tuple[float, float] = (0.4, 1.6)        # px
    motion_length: tuple[float, float] = (3.0, 13.0)    # px
    sharpen_amount: tuple[float, float] = (0.5, 3.0)
    sharpen_sigma: float = 2.0                          # px
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0)   # gaussiano, movimiento, realce
    p: float = 0.8                                      # probabilidad de aplicar un filtro a una muestra


def gaussian_kernel(sigma: float) -> torch.Tensor:
    r = max(1, ceil(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    k = torch.outer(g, g)
    return k / k.sum()


def motion_kernel(length: float, angle_deg: float) -> torch.Tensor:
    """Segmento de largo `length` px con ese ángulo, rasterizado con submuestreo y normalizado."""
    r = max(1, ceil(length / 2))
    k = torch.zeros(2 * r + 1, 2 * r + 1)
    dx, dy = cos(radians(angle_deg)), sin(radians(angle_deg))
    for t in np.linspace(-length / 2, length / 2, int(4 * length) + 1):
        x, y = r + t * dx, r + t * dy
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for xi, yi, w in ((x0, y0, (1 - fx) * (1 - fy)), (x0 + 1, y0, fx * (1 - fy)),
                          (x0, y0 + 1, (1 - fx) * fy), (x0 + 1, y0 + 1, fx * fy)):
            if 0 <= xi <= 2 * r and 0 <= yi <= 2 * r:
                k[yi, xi] += w
    return k / k.sum()


def convolve(img: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """img (..., C, H, W) float; el mismo kernel en cada canal, borde replicado."""
    shape = img.shape
    x = img.reshape(-1, 1, *shape[-2:])
    k = kernel.to(img.device, img.dtype)[None, None]
    ph, pw = k.shape[-2] // 2, k.shape[-1] // 2
    x = F.pad(x, (pw, pw, ph, ph), mode="replicate")
    return F.conv2d(x, k).reshape(shape)


def sharpen(img: torch.Tensor, amount: float, sigma: float = 1.0) -> torch.Tensor:
    return (img + amount * (img - convolve(img, gaussian_kernel(sigma)))).clamp(0.0, 1.0)


class SharpnessShift(torch.nn.Module):
    """Transformación aleatoria para LeRobotDataset(image_transforms=...): (..., C, H, W) float en [0, 1]."""

    def __init__(self, ranges: SharpnessRanges = SharpnessRanges()):
        super().__init__()
        self.ranges = ranges

    @staticmethod
    def _uniform(lo_hi) -> float:
        lo, hi = lo_hi
        return float(lo + (hi - lo) * torch.rand(()))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if not img.is_floating_point() or float(torch.rand(())) >= self.ranges.p:
            return img
        rg = self.ranges
        w = torch.tensor(rg.weights, dtype=torch.float32)
        kind = int(torch.multinomial(w / w.sum(), 1))
        if kind == 0:
            return convolve(img, gaussian_kernel(self._uniform(rg.blur_sigma))).clamp(0.0, 1.0)
        if kind == 1:
            k = motion_kernel(self._uniform(rg.motion_length), float(torch.rand(())) * 180.0)
            return convolve(img, k).clamp(0.0, 1.0)
        return sharpen(img, self._uniform(rg.sharpen_amount), rg.sharpen_sigma)


def sharpen_image(image, amount: float, sigma: float = 1.0):
    """Realce fijo para una imagen de la observación, (H, W, 3) o (3, H, W), uint8 o float [0, 1], numpy o torch;
    devuelve el mismo tipo, forma y dtype (como color_augment.shift_image)."""
    is_torch = hasattr(image, "detach")
    arr = image.detach().cpu().numpy() if is_torch else np.asarray(image)
    as_uint8 = arr.dtype == np.uint8
    channels_last = arr.shape[-1] == 3
    x = torch.from_numpy(arr.astype(np.float32) / (255.0 if as_uint8 else 1.0))
    x = x.permute(2, 0, 1) if channels_last else x
    y = sharpen(x, amount, sigma)
    y = (y.permute(1, 2, 0) if channels_last else y).numpy()
    y = (y * 255.0).round().astype(np.uint8) if as_uint8 else y.astype(arr.dtype)
    return torch.from_numpy(y).to(image.device) if is_torch else y
