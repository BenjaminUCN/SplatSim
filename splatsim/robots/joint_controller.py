"""Convierte objetivos articulares (de la política o de GELLO) en comandos de bajo nivel.

La política y GELLO siempre entregan posiciones; el modo solo cambia cómo se llega a ellas.
Lo usan el servidor de simulación y el driver real del xArm5, así ambos siguen la misma ley:

  position  paso hacia el objetivo con norma acotada a max_delta por tick (comportamiento
            original del driver real); el robot llega rápido y espera el siguiente objetivo.
  interp    interpola con un perfil de mínimo jerk desde el comando anterior hasta el nuevo
            objetivo a lo largo de un periodo de comandos; movimiento continuo, con un periodo
            de retraso.
  velocity  v = feedforward + kp * error, con límites de velocidad y aceleración. El
            feedforward es la velocidad que implican dos objetivos seguidos, así el brazo sigue
            moviéndose entre objetivos en vez de detenerse en cada uno.
  vtrack    velocidad que sigue una referencia continua: recta desde donde iba la referencia
            hasta el nuevo objetivo, recorrida en un periodo (un periodo de retraso, como interp).
            v = pendiente de la recta + kp_track * (referencia - q), con límites de velocidad y
            aceleración y un pasa-bajos de constante lp_tau. Sin escalones de posición (lo que
            hace temblar al brazo real en position) ni el retraso del feedforward de velocity.
            Con shaper_hz > 0 la referencia pasa por un input shaper ZV (Singer y Seering, 1990):
            mitad (ponderada) de cada cambio ahora y el resto medio periodo de oscilación después,
            así la oscilación que deja la primera parte la cancela la segunda. La frecuencia y el
            amortiguamiento son los de la base flexible del robot real (medidos con el IMU de la
            D435i el 4-dic: muñeca ~4.5 Hz, ζ ~0.03). Agrega medio periodo de retraso (~110 ms).

step() devuelve ("position", q) o ("velocity", v); quien lo llama lo traduce a su API.
Los tiempos (now) los pone quien llama: tiempo simulado en el sim, time.monotonic() en el real.
"""
from dataclasses import dataclass

import numpy as np

MODES = ("position", "interp", "velocity", "vtrack")
VELOCITY_MODES = ("velocity", "vtrack")   # en el xArm real: modo 4 (velocidad articular)


@dataclass
class ControllerGains:
    max_delta: float = 0.05     # rad, norma máxima del paso por tick (position, y tope en interp)
    kp: float = 3.0             # 1/s, ganancia proporcional (velocity)
    v_max: float = 1.0          # rad/s por articulación (velocity)
    a_max: float = 5.0          # rad/s² por articulación (velocity)
    deadband: float = 0.002     # rad, error bajo el cual no se corrige si no hay feedforward
    stale_periods: float = 2.0  # sin objetivos nuevos por más de esto, se deja de extrapolar
    # velocity: sin feedforward en una articulación que ya llegó o pasó su objetivo, así un objetivo
    # atrasado (la política infiriendo ~0.25 s) no la hace seguir de largo. El real lo activa; el sim no,
    # para no cambiar las evaluaciones hechas
    hold_at_target: bool = False
    kp_track: float = 8.0       # 1/s, ganancia proporcional sobre la referencia (vtrack)
    lp_tau: float = 0.03        # s, constante del pasa-bajos de la velocidad (vtrack; 0 = sin filtro)
    shaper_hz: float = 0.0      # Hz, modo a cancelar con el input shaper ZV (vtrack; 0 = sin shaper)
    shaper_zeta: float = 0.03   # amortiguamiento de ese modo


def _clip_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    n = np.linalg.norm(v)
    return v * (max_norm / n) if n > max_norm else v


def _min_jerk(tau: float) -> float:
    tau = min(max(tau, 0.0), 1.0)
    return tau**3 * (10 - 15 * tau + 6 * tau**2)


class JointController:
    def __init__(self, mode: str, command_period: float, gains: ControllerGains | None = None):
        """command_period: periodo nominal entre objetivos (1 / hz del cliente)."""
        if mode not in MODES:
            raise ValueError(f"control_mode debe ser uno de {MODES}, no {mode!r}")
        self.mode = mode
        self.nominal_period = command_period
        self.g = gains or ControllerGains()
        self._target = None

    def reset(self, q: np.ndarray, now: float) -> None:
        """Sin movimiento pendiente: objetivo = posición actual."""
        q = np.asarray(q, dtype=float)
        self._target = q.copy()
        self._start = q.copy()          # interp: desde dónde parte el tramo actual
        self._q_cmd = q.copy()          # último comando de posición enviado
        self._v_cmd = np.zeros_like(q)  # último comando de velocidad enviado
        self._v_ff = np.zeros_like(q)
        self._t_target = now
        self._period = self.nominal_period
        self._ref_hist = []             # vtrack con shaper: (t, referencia, velocidad) por tick

    def set_target(self, q_target: np.ndarray, now: float) -> None:
        q_target = np.asarray(q_target, dtype=float)
        if self._target is None:
            self.reset(q_target, now)
            return
        # periodo medido entre objetivos (acotado: un cliente que se pausa no infla el feedforward)
        dt = now - self._t_target
        self._period = float(np.clip(dt, 0.5 * self.nominal_period, 2.0 * self.nominal_period))
        if self.mode == "vtrack":
            # el tramo nuevo parte donde va la referencia: continua aunque el objetivo llegue antes o tarde
            self._start = self._reference(now)[0]
            self._target = q_target
            self._t_target = now
            return
        self._v_ff = np.clip((q_target - self._target) / self._period, -self.g.v_max, self.g.v_max)
        self._start = self._q_cmd.copy()
        self._target = q_target
        self._t_target = now

    def _reference(self, now: float) -> tuple[np.ndarray, np.ndarray]:
        """vtrack: (posición, velocidad) de la referencia en now; quieta al final del tramo."""
        tau = (now - self._t_target) / self._period
        if tau >= 1.0:
            return self._target.copy(), np.zeros_like(self._target)
        tau = max(tau, 0.0)
        return self._start + tau * (self._target - self._start), (self._target - self._start) / self._period

    def _shaped_reference(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """vtrack: referencia en t, pasada por el input shaper ZV si shaper_hz > 0."""
        ref, v_ref = self._reference(t)
        if self.g.shaper_hz <= 0:
            return ref, v_ref
        z = self.g.shaper_zeta
        wd = np.sqrt(1 - z * z)
        k = np.exp(-z * np.pi / wd)
        delay = 0.5 / (self.g.shaper_hz * wd)          # medio periodo amortiguado
        h = self._ref_hist
        h.append((t, ref, v_ref))
        td = t - delay
        while len(h) > 2 and h[1][0] <= td:
            h.pop(0)                                   # h[0] es el último tick en o antes de td
        if h[0][0] >= td or len(h) == 1:               # sin historia suficiente: el más antiguo
            ref_d, v_ref_d = h[0][1], h[0][2]
        else:                                          # interpolado entre ticks (el lazo va a 30 Hz)
            (t0, r0, v0), (t1, r1, v1) = h[0], h[1]
            w = (td - t0) / (t1 - t0)
            ref_d, v_ref_d = r0 + w * (r1 - r0), v0 + w * (v1 - v0)
        a1, a2 = 1 / (1 + k), k / (1 + k)
        return a1 * ref + a2 * ref_d, a1 * v_ref + a2 * v_ref_d

    def step(self, q: np.ndarray, now: float, dt: float) -> tuple[str, np.ndarray]:
        """q: posición medida; dt: tiempo desde el tick anterior."""
        q = np.asarray(q, dtype=float)
        if self._target is None:
            self.reset(q, now)
        error = self._target - q

        if self.mode == "position":
            self._q_cmd = q + _clip_norm(error, self.g.max_delta)
            return "position", self._q_cmd

        if self.mode == "interp":
            # dónde debe estar al final de este tick (al inicio daría el punto anterior y, con un
            # tick por comando, el brazo nunca avanzaría)
            s = _min_jerk((now + dt - self._t_target) / self._period)
            desired = self._start + s * (self._target - self._start)
            # mismo tope de seguridad que position, respecto a la posición medida
            self._q_cmd = q + _clip_norm(desired - q, self.g.max_delta)
            return "position", self._q_cmd

        if self.mode == "vtrack":
            ref, v_ref = self._shaped_reference(now + dt)
            v = np.clip(v_ref + self.g.kp_track * (ref - q), -self.g.v_max, self.g.v_max)
            dv_max = self.g.a_max * max(dt, 1e-3)
            v = self._v_cmd + np.clip(v - self._v_cmd, -dv_max, dv_max)
            if self.g.lp_tau > 0:
                a = dt / (self.g.lp_tau + dt)
                v = self._v_cmd + a * (v - self._v_cmd)
            self._v_cmd = v
            return "velocity", v

        stale = now - self._t_target > self.g.stale_periods * self._period
        v_ff = np.zeros_like(q) if stale else self._v_ff.copy()
        if self.g.hold_at_target:
            v_ff[error * v_ff <= 0] = 0.0
        v = v_ff + self.g.kp * error
        v[(np.abs(error) < self.g.deadband) & (v_ff == 0)] = 0.0
        v = np.clip(v, -self.g.v_max, self.g.v_max)
        dv_max = self.g.a_max * max(dt, 1e-3)
        v = self._v_cmd + np.clip(v - self._v_cmd, -dv_max, dv_max)
        self._v_cmd = v
        return "velocity", v
