"""Variación de color de la cámara (balance de blancos, saturación, gamma) para cerrar la brecha render → real.

El 27-nov comparamos las fotos reales de la D415 de muñeca (24-nov) con el render de xarm5_realscan_v1w100
en la misma pose, en la parte de arriba de la imagen (sin la cortadora). Real / render:
- ganancia R 0.75–0.84, G 0.84–0.97, B 0.92–1.14: el render es más cálido;
- saturación 0.6x: el render está más saturado;
- brillo 0.83–0.97.

ColorShift sortea por muestra una ganancia por canal, un factor de saturación y una gamma, en rangos que
cubren lo medido y también el lado opuesto, para que la política no dependa del color exacto. Se aplica
igual a todos los cuadros observados de una muestra (LeRobot pasa el tensor (T, C, H, W) de cada cámara
de una vez), como una cámara con otro balance de blancos durante todo el episodio.

fixed_shift() da la transformación fija con lo medido, para evaluar en simulación con el color del real
(run_policy_trials.py --color_shift).
"""
from dataclasses import dataclass

import numpy as np
import torch

# coeficientes de luminancia (BT.601), los mismos que usa torchvision para la saturación
LUMA = (0.299, 0.587, 0.114)
# lo medido el 27-nov, real / render (promedio de las 3 poses): ganancias R, G, B (ya incluyen el brillo,
# porque son cocientes de las medias de cada canal) y saturación
MEASURED_REAL = (0.81, 0.92, 1.06, 0.6)


@dataclass(frozen=True)
class ColorRanges:
    r: tuple[float, float] = (0.7, 1.1)
    g: tuple[float, float] = (0.8, 1.1)
    b: tuple[float, float] = (0.85, 1.25)
    saturation: tuple[float, float] = (0.5, 1.2)
    gamma: tuple[float, float] = (0.8, 1.25)
    p: float = 0.8                 # probabilidad de aplicar la variación a una muestra


def apply_color(img: torch.Tensor, gains, saturation: float = 1.0, gamma: float = 1.0) -> torch.Tensor:
    """img: (..., 3, H, W) en [0, 1]. gains: 3 ganancias R, G, B."""
    g = torch.as_tensor(gains, dtype=img.dtype, device=img.device).view(3, 1, 1)
    out = img * g
    if saturation != 1.0:
        w = torch.as_tensor(LUMA, dtype=img.dtype, device=img.device).view(3, 1, 1)
        gray = (out * w).sum(dim=-3, keepdim=True)
        out = gray + saturation * (out - gray)
    out = out.clamp(0.0, 1.0)
    if gamma != 1.0:
        out = out.pow(gamma)
    return out


class ColorShift(torch.nn.Module):
    """Transformación aleatoria para LeRobotDataset(image_transforms=...)."""

    def __init__(self, ranges: ColorRanges = ColorRanges()):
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
        gains = (self._uniform(rg.r), self._uniform(rg.g), self._uniform(rg.b))
        return apply_color(img, gains, self._uniform(rg.saturation), self._uniform(rg.gamma))


class Chain(torch.nn.Module):
    """Aplica transformaciones en orden (ColorShift antes de las de LeRobot)."""

    def __init__(self, *transforms):
        super().__init__()
        self.transforms = [t for t in transforms if t is not None]

    def forward(self, img):
        for t in self.transforms:
            img = t(img)
        return img


def shift_image(image, gains, saturation: float = 1.0):
    """Lo mismo que apply_color para una imagen de la observación, (H, W, 3) o (3, H, W), en uint8 o
    float [0, 1], numpy o torch; devuelve el mismo tipo, forma y dtype."""
    is_torch = hasattr(image, "detach")
    arr = image.detach().cpu().numpy() if is_torch else np.asarray(image)
    as_uint8 = arr.dtype == np.uint8
    channels_last = arr.shape[-1] == 3
    x = torch.from_numpy(arr.astype(np.float32) / (255.0 if as_uint8 else 1.0))
    x = x.permute(2, 0, 1) if channels_last else x
    y = apply_color(x, gains, saturation)
    y = (y.permute(1, 2, 0) if channels_last else y).numpy()
    y = (y * 255.0).round().astype(np.uint8) if as_uint8 else y.astype(arr.dtype)
    return torch.from_numpy(y).to(image.device) if is_torch else y


def fixed_shift(r: float, g: float, b: float, saturation: float = 1.0, brightness: float = 1.0):
    """Transformación fija (para evaluar): ganancias por canal con el brillo incluido, y saturación."""
    gains = (r * brightness, g * brightness, b * brightness)
    return lambda img: apply_color(img, gains, saturation)
