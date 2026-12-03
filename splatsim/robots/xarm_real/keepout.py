"""Volúmenes prohibidos del xArm5 real (keepout en configs/xarm5_real.yaml).

El servidor revisa cada comando: con las articulaciones pedidas pone el URDF del panel (brazo,
cortadora y cámara de muñeca) y mira si algún punto de sus mallas (sin link_base ni link1, que no
se mueven de la plataforma) cae en un volumen prohibido. Coordenadas del URDF = mundo del sim: origen
en el eje de J1, z = 0 en la cara de la plataforma, -x hacia las plantas.

  platform: {x: [min, max], y: [min, max], min_z}  sobre ese rectángulo nada baja de min_z
  boxes: {nombre: {center, rpy, size}}             cajas orientadas (rpy como las cámaras del sim)
  trapezoids: {nombre: {x: [delantera, trasera], half_width: [en x delantera, en x trasera],
               y_center, z: [min, max]}}            prisma de planta trapezoidal (la Kinect)
  margin: m que se agrandan las cajas y los trapecios

Medido el 3-dic con scripts/xarm5/robot/probe_workspace.py (paradas de emergencia del operador) y
las vistas de la muñeca: explica las 9 paradas sin tocar los ensayos de C20.
"""
import os

import numpy as np

POINTS_PER_MESH = 400   # vértices por malla (submuestreados): ~6000 puntos, ~2 ms por comando


class Keepout:
    def __init__(self, urdf_path: str, config: dict):
        import yourdfpy

        self.u = yourdfpy.URDF.load(os.path.expanduser(urdf_path), build_collision_scene_graph=False,
                                    load_collision_meshes=False)
        self.names = list(self.u.actuated_joint_names)
        self.idx = [self.names.index(f"joint{i + 1}") for i in range(5)]
        rng = np.random.default_rng(0)
        self.meshes = []
        for node in self.u.scene.graph.nodes_geometry:
            if "link_base" in node or "link1." in node:
                continue
            _, geom = self.u.scene.graph[node]
            v = np.asarray(self.u.scene.geometry[geom].vertices, dtype=float)
            if len(v) > POINTS_PER_MESH:
                v = v[rng.choice(len(v), POINTS_PER_MESH, replace=False)]
            self.meshes.append((node, v))
        self.margin = float(config.get("margin", 0.0))
        self.platform = config.get("platform")
        self.boxes = []
        for name, b in (config.get("boxes") or {}).items():
            from splatsim.robots.xarm.cameras import rpy_matrix
            self.boxes.append((name, rpy_matrix(b["rpy"]), np.asarray(b["center"], dtype=float),
                               np.asarray(b["size"], dtype=float) / 2 + self.margin))
        self.trapezoids = [(name, t) for name, t in (config.get("trapezoids") or {}).items()]

    def points(self, q) -> np.ndarray:
        cfg = np.zeros(len(self.names))
        cfg[self.idx] = np.asarray(q, dtype=float)[:5]
        self.u.update_cfg(cfg)
        out = []
        for node, v in self.meshes:
            T, _ = self.u.scene.graph[node]
            out.append(v @ T[:3, :3].T + T[:3, 3])
        return np.vstack(out)

    def violation(self, q) -> str | None:
        """Qué volumen invade la pose q (5 ángulos), o None."""
        P = self.points(q)
        p = self.platform
        if p is not None:
            over = ((P[:, 0] >= p["x"][0]) & (P[:, 0] <= p["x"][1])
                    & (P[:, 1] >= p["y"][0]) & (P[:, 1] <= p["y"][1]))
            if over.any() and P[over, 2].min() < p["min_z"]:
                return f"brazo a {P[over, 2].min() * 100:.1f} cm sobre la plataforma (mínimo {p['min_z'] * 100:.0f} cm)"
        for name, R, c, half in self.boxes:
            local = (P - c) @ R
            if np.all(np.abs(local) <= half, axis=1).any():
                return f"brazo dentro de {name}"
        m = self.margin
        for name, t in self.trapezoids:
            (xf, xb), (wf, wb), (z0, z1) = t["x"], t["half_width"], t["z"]
            frac = np.clip((P[:, 0] - xb) / (xf - xb), 0.0, 1.0)
            half = wb + frac * (wf - wb) + m
            inside = ((P[:, 0] >= min(xf, xb) - m) & (P[:, 0] <= max(xf, xb) + m)
                      & (np.abs(P[:, 1] - t.get("y_center", 0.0)) <= half)
                      & (P[:, 2] >= z0 - m) & (P[:, 2] <= z1 + m))
            if inside.any():
                return f"brazo dentro de {name}"
        return None
