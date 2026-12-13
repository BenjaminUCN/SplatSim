"""Probing lineal de los encoders de imagen de la política: ¿codifican dónde está el tomate?

    python scripts/xarm5/analysis/probe_encoders.py --out ~/data/experiments/261130_probe \
        --model a0=cut_a0rscdm_s1_30k_1128 a4=cut_a4rscdm_s1_30k_1128   (una sola --model, separados por espacio)

Para cada cuadro (uno de cada --every) del dataset:
- etiquetas: el tomate (apple_position del meta.json del episodio, marco de la base del robot) en ese marco y en el
  de wrist_camera_link, con la cinemática directa de las articulaciones del cuadro (URDF de la escena);
- features de cada encoder de cámara (DiffusionRgbEncoder: ResNet18 con GroupNorm, spatial softmax de 32 puntos
  y la capa lineal): gap = promedio global del mapa del backbone (512), kp = las coordenadas de los 32 puntos (64),
  out = la salida del encoder (64), la que recibe la U-Net;
- comparación: el mismo encoder con pesos al azar (semilla 0) y un ResNet18 de ImageNet (gap, 512).
Ajusta una regresión ridge (alfa por validación cruzada) con el 80 % de los episodios y la evalúa en el 20 % restante
(por episodio, nunca cuadros del mismo episodio a ambos lados). Reporta R² y la mediana del error en cm, en todos los
cuadros y solo en el primero de cada episodio (el brazo en la pose inicial, que no depende del tomate: ahí las
articulaciones no dicen nada de dónde está). Como referencia, las articulaciones solas y articulaciones + features.
Escribe features.npz (caché), probe.csv y probe.md en --out.
"""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import tyro

MODELS = Path.home() / "lerobot/examples/tutorial/diffusion/outputs/robot_learning_tutorial"
DATA = Path.home() / "lerobot/splatsim_test_data/splatsim_xarm5_lite_10fps_261127_cutr3hb3_m87_3cam_joints"
URDF = Path.home() / "data/xarm5_lite_urdf/ufactory_xarm5_urdf/xarm5_b3_d415_w15_s50_rs.urdf"
RECORDINGS = Path.home() / "data/bc_data/cut_r3h_b3"


@dataclass
class Args:
    out: Path
    model: list[str] = field(default_factory=lambda: ["a0=cut_a0rscdm_s1_30k_1128", "a4=cut_a4rscdm_s1_30k_1128"])
    """etiqueta=carpeta del modelo en MODELS"""
    dataset: Path = DATA
    recordings: Path = RECORDINGS
    every: int = 4
    batch: int = 64
    test_fraction: float = 0.2
    seed: int = 0
    estimator: str = "ridge"
    """ridge (lineal) o mlp (2 capas ocultas de 256, ReLU, parada temprana con el 10 % del entrenamiento)"""


def labels(ds, idx, recordings: Path, dataset: Path):
    import pybullet as p
    import yaml
    src = yaml.safe_load(open(dataset / "meta/splatsim_sources.yaml"))["sources"]
    names = [f"{e:03d}" if isinstance(e, int) else str(e) for s in src for e in s["episodes"]]
    apple = {}
    cid = p.connect(p.DIRECT)
    robot = p.loadURDF(str(URDF), useFixedBase=True, physicsClientId=cid)
    joints = {p.getJointInfo(robot, j, physicsClientId=cid)[1].decode(): j for j in range(p.getNumJoints(robot, physicsClientId=cid))}
    arm = [joints[f"joint{k}"] for k in range(1, 6)]
    cam = joints["wrist_camera_joint"]
    ep, fr, q, t_base, t_cam = [], [], [], [], []
    hf = ds.hf_dataset
    for i in idx:
        row = hf[int(i)]
        e = int(row["episode_index"])
        if e not in apple:
            meta = next((recordings / names[e]).glob("*.json"))
            apple[e] = np.array(json.load(open(meta))["apple_position"])
        s = np.asarray(row["observation.state"], dtype=float)
        for j, v in zip(arm, s[:5]):
            p.resetJointState(robot, j, v, physicsClientId=cid)
        pos, orn = p.getLinkState(robot, cam, computeForwardKinematics=True, physicsClientId=cid)[4:6]
        R = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        ep.append(e)
        fr.append(int(row["frame_index"]))
        q.append(s)
        t_base.append(apple[e])
        t_cam.append(R.T @ (apple[e] - np.array(pos)))
    p.disconnect(cid)
    return dict(episode=np.array(ep), frame=np.array(fr), state=np.array(q), t_base=np.array(t_base), t_cam=np.array(t_cam))


def encoders(args: Args, device):
    """{nombre: (cámara, función imágenes [0,1] (B,3,H,W) -> dict de features)}"""
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy, DiffusionRgbEncoder
    from safetensors.torch import load_file
    import torchvision

    def wrap(enc, mean, std):
        enc = enc.to(device).eval()

        @torch.no_grad()
        def f(x):
            x = (x - mean) / std
            fmap = enc.backbone(x)
            kp = torch.flatten(enc.pool(fmap), 1)
            return {"gap": fmap.mean((2, 3)), "kp": kp, "out": enc.relu(enc.out(kp))}
        return f

    out = {}
    cfg_random = None
    for spec in args.model:
        tag, name = spec.split("=")
        pol = DiffusionPolicy.from_pretrained(str(MODELS / name))
        st = load_file(str(MODELS / name / "policy_preprocessor_step_3_normalizer_processor.safetensors"))
        cams = list(pol.config.image_features)
        for k, enc in zip(cams, pol.diffusion.rgb_encoder):
            cam = k.split(".")[-1]
            mean, std = st[f"{k}.mean"].to(device), st[f"{k}.std"].to(device)
            out[f"{tag}_{cam}"] = (k, wrap(enc, mean, std))
            if cfg_random is None and cam == "wrist_rgb":
                cfg_random = (pol.config, k, mean, std)
        del pol
    if cfg_random:
        cfg, k, mean, std = cfg_random
        torch.manual_seed(args.seed)
        out["random_wrist_rgb"] = (k, wrap(DiffusionRgbEncoder(cfg), mean, std))
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = torch.nn.Identity()
        net = net.to(device).eval()
        im_mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
        im_std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]
        out["imagenet_wrist_rgb"] = (k, torch.no_grad()(lambda x: {"gap": net((x - im_mean) / im_std)}))
    return out


def extract(args: Args):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    cache = args.out / "features.npz"
    if cache.exists():
        return dict(np.load(cache))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = LeRobotDataset("local/probe", root=args.dataset)
    starts = np.flatnonzero(np.asarray(ds.hf_dataset["frame_index"]) == 0)   # el primer cuadro de cada episodio, siempre
    idx = np.union1d(np.arange(0, ds.num_frames, args.every), starts)
    lab = labels(ds, idx, args.recordings, args.dataset)
    print(f"{len(idx)} cuadros de {ds.num_episodes} episodios", flush=True)
    encs = encoders(args, device)
    feats = {}
    for b in range(0, len(idx), args.batch):
        items = [ds[int(i)] for i in idx[b:b + args.batch]]
        for name, (key, f) in encs.items():
            x = torch.stack([it[key] for it in items]).to(device)
            for kind, v in f(x).items():
                feats.setdefault(f"{name}.{kind}", []).append(v.float().cpu().numpy())
        if (b // args.batch) % 20 == 0:
            print(f"  {b + len(items)}/{len(idx)}", flush=True)
    res = {**lab, **{k: np.concatenate(v) for k, v in feats.items()}}
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **res)
    return res


def probe(data: dict, args: Args):
    import pandas as pd
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    eps = np.unique(data["episode"])
    rng = np.random.default_rng(args.seed)
    test_eps = rng.choice(eps, int(len(eps) * args.test_fraction), replace=False)
    test = np.isin(data["episode"], test_eps)
    first = data["frame"] == 0
    inputs = {"articulaciones": data["state"]}
    for k in data:
        if "." in k and not (args.estimator == "mlp" and k.endswith(".kp")):   # el MLP solo con gap y out (tiempo)
            inputs[k] = data[k]
            if k.endswith(".out"):
                inputs[k + " + articulaciones"] = np.hstack([data[k], data["state"]])
    rows = []
    for target in ("t_base", "t_cam"):
        y = data[target]
        for name, X in inputs.items():
            if args.estimator == "mlp":
                from sklearn.neural_network import MLPRegressor
                from sklearn.compose import TransformedTargetRegressor
                reg = TransformedTargetRegressor(
                    MLPRegressor(hidden_layer_sizes=(256, 256), alpha=1e-3, early_stopping=True, validation_fraction=0.1,
                                 max_iter=300, random_state=args.seed), transformer=StandardScaler())
            else:
                reg = RidgeCV(alphas=np.logspace(-3, 4, 15))
            m = make_pipeline(StandardScaler(), reg)
            m.fit(X[~test], y[~test])
            for subset, sel in (("todos", test), ("primer cuadro", test & first)):
                if sel.sum() < 2:
                    continue
                pred = m.predict(X[sel])
                err = np.linalg.norm(pred - y[sel], axis=1) * 100
                rows.append(dict(objetivo=target, entrada=name, cuadros=subset, n=int(sel.sum()),
                                 r2=round(r2_score(y[sel], pred), 3), err_cm_mediana=round(float(np.median(err)), 1)))
            print(rows[-2], flush=True)
    df = pd.DataFrame(rows)
    suffix = "" if args.estimator == "ridge" else f"_{args.estimator}"
    df.to_csv(args.out / f"probe{suffix}.csv", index=False)
    base = {t: np.median(np.linalg.norm(data[t][test] - data[t][~test].mean(0), axis=1)) * 100 for t in ("t_base", "t_cam")}
    with open(args.out / f"probe{suffix}.md", "w") as f:
        f.write(f"Probing {args.estimator}, {len(test_eps)} episodios de prueba de {len(eps)}; error de predecir la media: "
                f"t_base {base['t_base']:.1f} cm, t_cam {base['t_cam']:.1f} cm\n\n")
        f.write("| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n")
        for r in df.itertuples(index=False):
            f.write("| " + " | ".join(str(v) for v in r) + " |\n")
    print(df.to_string())


def main(args: Args):
    args.out = args.out.expanduser()
    probe(extract(args), args)


if __name__ == "__main__":
    main(tyro.cli(Args))
