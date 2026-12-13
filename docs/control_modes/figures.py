"""Gráficos de los modos de control de splatsim/robots/joint_controller.py.

Usa la clase real JointController (no una copia) sobre una planta de una articulación:
  - comando "position": el servo sigue q_cmd con un primer orden de constante TAU_SERVO;
  - comando "velocity": el servo integra v (seguimiento ideal de velocidad);
  - base flexible: un modo de 4.5 Hz, ζ = 0.03 (medido en el robot real el 4-dic), excitado por la
    aceleración de la articulación. Su desplazamiento ilustra el temblor de la muñeca.
La planta es un modelo simple para comparar los modos entre sí, no una identificación del xArm5.

Uso: ~/miniconda3/envs/fork-splatsim/bin/python docs/control_modes/figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from splatsim.robots.joint_controller import ControllerGains, JointController  # noqa: E402

OUT = Path(__file__).resolve().parent
LOOP_HZ = 30.0          # lazo del controlador (servidor)
CMD_HZ = 10.0           # objetivos de la política (10 fps)
TAU_SERVO = 0.02        # s, servo de posición del brazo
F_BASE, Z_BASE = 4.5, 0.03
SIM_DT = 1e-3           # integración fina de la planta
COLORS = {"position": "#d1495b", "interp": "#edae49", "velocity": "#00798c",
          "vtrack": "#30638e", "vtrack+ZV": "#6a4c93"}


def targets_ramp(t):
    """Objetivo continuo: ida y vuelta suave de 0.4 rad, más una pausa."""
    return 0.4 * np.sin(np.clip(t - 0.3, 0, None) * np.pi / 2.0) ** 2 * (t < 2.3)


def simulate(mode, target_fn, T=3.5, shaper=False):
    gains = ControllerGains(shaper_hz=F_BASE if shaper else 0.0, shaper_zeta=Z_BASE)
    ctl = JointController(mode, 1 / CMD_HZ, gains)
    ctl.reset(np.zeros(1), 0.0)
    w = 2 * np.pi * F_BASE
    q = qd = 0.0
    x = xd = 0.0                               # desplazamiento de la base flexible
    kind, cmd = "position", np.zeros(1)
    next_cmd, next_loop = 0.0, 0.0
    log = {k: [] for k in ("t", "q", "qd", "x", "target", "cmd_t", "cmd_q")}
    for i in range(int(T / SIM_DT)):
        t = i * SIM_DT
        if t >= next_cmd - 1e-9:
            tgt = target_fn(t)
            ctl.set_target(np.array([tgt]), t)
            log["cmd_t"].append(t)
            log["cmd_q"].append(tgt)
            next_cmd += 1 / CMD_HZ
        if t >= next_loop - 1e-9:
            kind, cmd = ctl.step(np.array([q]), t, 1 / LOOP_HZ)
            next_loop += 1 / LOOP_HZ
        qd_new = (cmd[0] - q) / TAU_SERVO if kind == "position" else cmd[0]
        qdd = (qd_new - qd) / SIM_DT
        qd = qd_new
        q += qd * SIM_DT
        xdd = -w * w * x - 2 * Z_BASE * w * xd - qdd * 0.01   # 0.01: brazo de palanca arbitrario
        xd += xdd * SIM_DT
        x += xd * SIM_DT
        for k, v in (("t", t), ("q", q), ("qd", qd), ("x", x), ("target", target_fn(t))):
            log[k].append(v)
    return {k: np.array(v) for k, v in log.items()}


RUNS = [("position", False), ("interp", False), ("velocity", False), ("vtrack", False), ("vtrack", True)]


def label(mode, shaper):
    return mode + ("+ZV" if shaper else "")


def fig_tracking(fn, name, title):
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for mode, sh in RUNS:
        r = simulate(mode, fn, shaper=sh)
        c = COLORS[label(mode, sh)]
        axes[0].plot(r["t"], r["q"], color=c, label=label(mode, sh))
        axes[1].plot(r["t"], r["qd"], color=c)
        axes[2].plot(r["t"], r["x"] * 1000, color=c)
    axes[0].step(r["cmd_t"], r["cmd_q"], where="post", color="k", lw=0.8, ls="--", label="objetivos (10 Hz)")
    axes[0].set_ylabel("posición (rad)")
    axes[1].set_ylabel("velocidad (rad/s)")
    axes[2].set_ylabel("base flexible (mm, ilustr.)")
    axes[2].set_xlabel("tiempo (s)")
    axes[0].legend(ncol=3, fontsize=8)
    axes[0].set_title(title)
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=120)
    plt.close(fig)


def fig_zoom():
    """Detalle de 0.5 s: escalones de position contra la referencia continua de vtrack."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for mode, sh in RUNS:
        r = simulate(mode, targets_ramp, shaper=sh)
        m = (r["t"] > 0.6) & (r["t"] < 1.1)
        c = COLORS[label(mode, sh)]
        axes[0].plot(r["t"][m], r["q"][m], color=c, label=label(mode, sh))
        axes[1].plot(r["t"][m], r["qd"][m], color=c)
    ct, cq = np.array(r["cmd_t"]), np.array(r["cmd_q"])
    mm = (ct > 0.5) & (ct < 1.1)
    axes[0].plot(ct[mm], cq[mm], "ko", ms=4, label="objetivo")
    axes[0].set_ylabel("posición (rad)")
    axes[1].set_ylabel("velocidad (rad/s)")
    for a in axes:
        a.set_xlabel("tiempo (s)")
        a.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Detalle: cómo se recorre cada intervalo entre objetivos")
    fig.tight_layout()
    fig.savefig(OUT / "detalle_entre_objetivos.png", dpi=120)
    plt.close(fig)


def fig_shaper():
    """Input shaper ZV: dos impulsos cuya oscilación se cancela."""
    wd = np.sqrt(1 - Z_BASE**2)
    k = np.exp(-Z_BASE * np.pi / wd)
    a1, a2 = 1 / (1 + k), k / (1 + k)
    delay = 0.5 / (F_BASE * wd)
    w = 2 * np.pi * F_BASE
    t = np.linspace(0, 1.5, 3000)

    def resp(t0, amp):
        tt = np.clip(t - t0, 0, None)
        return amp * (t >= t0) * np.exp(-Z_BASE * w * tt) * np.sin(w * wd * tt)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, resp(0, 1), color="#999", label="sin shaper (un impulso)")
    ax.plot(t, resp(0, a1), color=COLORS["vtrack"], ls=":", label=f"impulso 1 ({a1:.2f})")
    ax.plot(t, resp(delay, a2), color=COLORS["position"], ls=":", label=f"impulso 2 ({a2:.2f}), +{delay*1000:.0f} ms")
    ax.plot(t, resp(0, a1) + resp(delay, a2), color=COLORS["vtrack+ZV"], lw=2, label="suma: se cancela")
    ax.set_xlabel("tiempo (s)")
    ax.set_ylabel("oscilación de la base (norm.)")
    ax.set_title(f"Input shaper ZV para el modo de {F_BASE} Hz, ζ = {Z_BASE}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "shaper_zv.png", dpi=120)
    plt.close(fig)


def table():
    rows = []
    for mode, sh in RUNS:
        r = simulate(mode, targets_ramp, shaper=sh)
        m = r["t"] > 0.3
        lag = np.argmax(np.correlate(r["q"][m] - r["q"][m].mean(), r["target"][m] - r["target"][m].mean(), "full"))
        lag_ms = (lag - (m.sum() - 1)) * SIM_DT * 1000
        rows.append((label(mode, sh), np.abs(r["q"] - r["target"]).max(), lag_ms,
                     np.abs(r["x"]).max() * 1000, np.abs(np.diff(r["qd"]) / SIM_DT).max()))
    lines = ["| Modo | Error máx. (rad) | Retraso (ms) | Base flexible máx. (mm, ilustr.) | Aceleración máx. (rad/s²) |",
             "|---|---|---|---|---|"]
    lines += [f"| {a} | {b:.3f} | {c:.0f} | {d:.2f} | {e:.0f} |" for a, b, c, d, e in rows]
    (OUT / "tabla.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    fig_tracking(targets_ramp, "seguimiento_trayectoria.png", "Objetivos de una trayectoria suave a 10 Hz")
    fig_tracking(lambda t: 0.3 * (t >= 0.5), "respuesta_escalon.png", "Un solo objetivo nuevo (escalón de 0.3 rad)")
    fig_zoom()
    fig_shaper()
    table()
