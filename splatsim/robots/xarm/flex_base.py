"""Base flexible del xArm5 en el simulador: el robot real está sobre una plancha de latón de 2.39 mm con
ruedas, y al frenar o acelerar el brazo entero oscila. Medido con el IMU de la D435i el 4-dic
(lab-laptop, ~/data/vibration/261204_*_arm, scripts/xarm5/robot/measure_vibration.py): en la muñeca un modo
de ~4.5 Hz (3.75–4.9) con amortiguamiento ζ ~0.03, ~5 mm de amplitud tras parar J1 o J2 desde 0.4 rad/s.

Modelo: dos osciladores de segundo orden que giran la base del URDF alrededor de su origen,
  yaw   (eje vertical)                 excitado por la aceleración de J1
  pitch (eje de J2, horizontal ⟂ al plano del brazo) excitado por la aceleración de J2
  δ'' + 2 ζ ω δ' + ω² δ = -gain · q̈
Es la respuesta de un soporte elástico a la reacción del brazo. Con gain = 1 una parada brusca desde v deja
δ ≈ v / ω (0.4 rad/s a 4.5 Hz → 0.014 rad ≈ 6 mm a 0.45 m), del orden de lo medido. Los encoders no ven la
oscilación (como en el real): solo se mueve la base, y con ella los links, la cámara de muñeca y la cortadora.
Las cámaras base no se mueven (en el real vibran ~0.2 mm, despreciable).
"""
import numpy as np


class FlexibleBase:
    def __init__(self, client, body: int, hz: float = 4.5, zeta: float = 0.03, gain: float = 1.0,
                 j1: int = 1, j2: int = 2):
        self.c, self.body = client, body
        self.w, self.zeta, self.gain = 2 * np.pi * hz, zeta, gain
        self.j1, self.j2 = j1, j2
        self.pos0, self.quat0 = client.getBasePositionAndOrientation(body)
        self.axis2_local = np.array(client.getJointInfo(body, j2)[13], dtype=float)
        self.reset()

    def reset(self) -> None:
        """Base quieta en su pose original (al resetear el robot o un episodio)."""
        self.d = np.zeros(2)       # (yaw, pitch) en rad
        self.dd = np.zeros(2)
        self.qd_prev = None
        self.c.resetBasePositionAndOrientation(self.body, self.pos0, self.quat0)

    def update(self, dt: float) -> None:
        """Un paso de física: integra los osciladores y mueve la base."""
        qd = np.array([self.c.getJointState(self.body, j)[1] for j in (self.j1, self.j2)])
        qdd = np.zeros(2) if self.qd_prev is None else (qd - self.qd_prev) / dt
        self.qd_prev = qd
        acc = -self.gain * qdd - 2 * self.zeta * self.w * self.dd - self.w ** 2 * self.d
        self.dd += acc * dt                     # Euler semi-implícito: estable con dt = 1/240 y ω ~ 28
        self.d += self.dd * dt
        c = self.c
        # eje de J2 en el mundo (el de su link hijo); la perturbación de la base no lo cambia apreciablemente
        R2 = np.array(c.getMatrixFromQuaternion(c.getLinkState(self.body, self.j2)[5])).reshape(3, 3)
        axis2 = R2 @ self.axis2_local
        q_yaw = c.getQuaternionFromAxisAngle([0, 0, 1], float(self.d[0]))
        q_pitch = c.getQuaternionFromAxisAngle(axis2.tolist(), float(self.d[1]))
        _, q = c.multiplyTransforms([0, 0, 0], q_pitch, [0, 0, 0], q_yaw)
        _, q = c.multiplyTransforms([0, 0, 0], q, [0, 0, 0], self.quat0)
        c.resetBasePositionAndOrientation(self.body, self.pos0, q)

    def amplitude(self) -> float:
        """|δ| actual en rad (para registro)."""
        return float(np.linalg.norm(self.d))
