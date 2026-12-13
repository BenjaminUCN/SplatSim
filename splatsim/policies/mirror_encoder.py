"""Encoder compartido en espejo para dos cámaras simétricas (train_diffusion.py --mirror-cameras izq der).

Las cámaras base_left y base_right están casi en espejo respecto del plano x-z del robot (y -0,200 / +0,188,
yaw 1,218 / 1,951 ≈ π - 1,218). Con mirror_cameras la cámara derecha usa el mismo encoder que la izquierda
(los mismos pesos, el mismo objeto), con su imagen volteada horizontalmente antes de entrar: así las dos
cámaras se ven como "ojos izquierdos" y el encoder aprende con las imágenes de ambas. La U-Net sigue
recibiendo las features de cada cámara por separado, en su lugar (3 × 64 con 3 cámaras), y el gradiente de
las dos cámaras se suma en los pesos compartidos.

Al guardar (untied_copy) el modelo queda en el formato normal de LeRobot, con un encoder por cámara (dos con
los mismos pesos): cualquier código que carga DiffusionPolicy lo puede leer. El volteo no queda en los
pesos: lo anota train_config.yaml (mirror_cameras) y el agente lo vuelve a poner con use_mirror(tie=False).
"""
import copy
import os

import torch
from torch import nn


class Mirrored(nn.Module):
    """Voltea la imagen (B, C, H, W) en el ancho y la pasa por `inner`."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(torch.flip(x, dims=[-1]))


def _indices(policy, cameras) -> tuple[int, int]:
    if len(cameras) != 2:
        raise ValueError(f"mirror_cameras: dos cámaras (izquierda derecha), no {list(cameras)}")
    if not policy.config.use_separate_rgb_encoder_per_camera:
        raise ValueError("mirror_cameras necesita use_separate_rgb_encoder_per_camera")
    keys = [k.removeprefix("observation.images.") for k in policy.config.image_features]
    missing = set(cameras) - set(keys)
    if missing:
        raise ValueError(f"mirror_cameras: el modelo no usa {sorted(missing)} (usa {keys})")
    return keys.index(cameras[0]), keys.index(cameras[1])


def use_mirror(policy, cameras, tie: bool = True) -> None:
    """La segunda cámara pasa a usar el encoder de la primera (tie=True, para entrenar) o el suyo
    (tie=False, al cargar un modelo guardado, que ya tiene los dos iguales), con la imagen volteada."""
    left, right = _indices(policy, cameras)
    encs = policy.diffusion.rgb_encoder
    if isinstance(encs[right], Mirrored):
        return
    encs[right] = Mirrored(encs[left] if tie else encs[right])


def untied_copy(policy):
    """Copia para save_pretrained: la cámara volteada con su propio encoder (copia de los pesos
    compartidos) y sin el volteo, con las claves de siempre (diffusion.rgb_encoder.<i>.backbone...)."""
    encs = policy.diffusion.rgb_encoder
    if not any(isinstance(e, Mirrored) for e in encs):
        return policy
    out = copy.deepcopy(policy)
    for i, e in enumerate(out.diffusion.rgb_encoder):
        if isinstance(e, Mirrored):
            out.diffusion.rgb_encoder[i] = copy.deepcopy(e.inner)
    return out


def checkpoint_mirror(checkpoint: str) -> list[str]:
    """mirror_cameras de train_config.yaml del modelo ([] si no está o no hay archivo)."""
    import yaml
    path = os.path.join(checkpoint, "train_config.yaml")
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return list((yaml.safe_load(f) or {}).get("mirror_cameras") or [])


def flip_cameras(policy, cameras) -> None:
    """Cada una de esas cámaras entra volteada horizontalmente a su propio encoder (train_diffusion.py
    --flip-cameras). Sirve para que un modelo con base_right use un encoder entrenado para la izquierda
    (init_encoders desde un modelo en espejo). Se guarda igual que el espejo: untied_copy quita el volteo
    de los pesos, train_config.yaml lo anota (flip_cameras) y el agente lo vuelve a poner."""
    keys = [k.removeprefix("observation.images.") for k in policy.config.image_features]
    missing = set(cameras) - set(keys)
    if missing:
        raise ValueError(f"flip_cameras: el modelo no usa {sorted(missing)} (usa {keys})")
    if not policy.config.use_separate_rgb_encoder_per_camera:
        raise ValueError("flip_cameras necesita use_separate_rgb_encoder_per_camera")
    encs = policy.diffusion.rgb_encoder
    for cam in cameras:
        i = keys.index(cam)
        if not isinstance(encs[i], Mirrored):
            encs[i] = Mirrored(encs[i])


def checkpoint_flip(checkpoint: str) -> list[str]:
    """flip_cameras de train_config.yaml del modelo ([] si no está)."""
    import yaml
    path = os.path.join(checkpoint, "train_config.yaml")
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return list((yaml.safe_load(f) or {}).get("flip_cameras") or [])


def init_encoders(policy, src_dir: str, mapping) -> list[str]:
    """Copia encoders de imagen de otro modelo guardado (train_diffusion.py --init-encoders-from), sin la
    U-Net. mapping: "nuestra=suya" (p. ej. base_right_rgb=base_left_rgb), o solo "cámara" si se llama igual
    en los dos. Las cámaras del modelo de origen salen de su config.json, en el orden de sus encoders.
    Devuelve las líneas de resumen."""
    import json
    from safetensors.torch import load_file
    cfg = json.loads(open(os.path.join(src_dir, "config.json")).read())
    theirs = [k.removeprefix("observation.images.") for k in cfg["input_features"]
              if k.startswith("observation.images.")]
    ours = [k.removeprefix("observation.images.") for k in policy.config.image_features]
    saved = load_file(os.path.join(src_dir, "model.safetensors"), device="cpu")
    encs = policy.diffusion.rgb_encoder
    done = []
    for item in mapping:
        dst, _, src = item.partition("=")
        src = src or dst
        if dst not in ours or src not in theirs:
            raise ValueError(f"init_encoders: {item}: el modelo usa {ours} y el de origen {theirs}")
        i, j = ours.index(dst), theirs.index(src)
        prefix = f"diffusion.rgb_encoder.{j}."
        state = {k[len(prefix):]: v for k, v in saved.items() if k.startswith(prefix)}
        target = encs[i].inner if isinstance(encs[i], Mirrored) else encs[i]
        target.load_state_dict(state)       # estricto: tienen que ser la misma arquitectura
        done.append(f"{dst} <- {src} ({len(state)} tensores)")
    return done
