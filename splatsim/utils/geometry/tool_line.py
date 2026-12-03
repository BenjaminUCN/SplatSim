"""Recta de la herramienta con la orientación fija, en articulaciones (--lower_before_cut_mm).

Para bajar la tijera unos mm antes de cortar: cada punto de la recta se resuelve con IK de las 5
articulaciones (Gauss-Newton amortiguado sobre posición y orientación de la brida), partiendo del
anterior. Con la orientación fija el cuerpo rígido entero se traslada, así la hoja baja lo mismo
que la brida. En el xArm5 una recta vertical con J1 fijo queda en el plano del brazo, donde J2-J4
mantienen la inclinación: es alcanzable exacto salvo cerca de los límites o singularidades.
"""
import numpy as np

MAX_POS_ERR = 0.0005           # m: error de posición aceptado en cada punto
MAX_ROT_ERR = np.radians(0.5)  # rad: error de orientación aceptado
DAMPING = 1e-4
FD_STEP = 1e-6                 # rad: paso de las diferencias finitas del jacobiano


def _rot_err(R_target: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Vector de rotación (eje * ángulo) que lleva R a R_target, en el mundo."""
    E = R_target @ R.T
    angle = np.arccos(np.clip((np.trace(E) - 1) / 2, -1.0, 1.0))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / (2 * np.sin(angle))
    return axis * angle


def _error(fk, q, target: np.ndarray) -> np.ndarray:
    T = fk(q)
    return np.r_[target[:3, 3] - T[:3, 3], _rot_err(target[:3, :3], T[:3, :3])]


def solve_pose(fk, q0, target: np.ndarray, iters: int = 50) -> np.ndarray | None:
    """Articulaciones con fk(q) = target (4x4), desde q0; None si no llega a MAX_POS_ERR / MAX_ROT_ERR."""
    q = np.array(q0, dtype=float)
    for _ in range(iters):
        e = _error(fk, q, target)
        if np.linalg.norm(e[:3]) < MAX_POS_ERR / 10 and np.linalg.norm(e[3:]) < MAX_ROT_ERR / 10:
            break
        J = np.empty((6, q.size))
        for i in range(q.size):
            dq = np.zeros(q.size)
            dq[i] = FD_STEP
            J[:, i] = (_error(fk, q, target) - _error(fk, q + dq, target)) / FD_STEP
        q = q + J.T @ np.linalg.solve(J @ J.T + DAMPING * np.eye(6), e)
    e = _error(fk, q, target)
    if np.linalg.norm(e[:3]) > MAX_POS_ERR or np.linalg.norm(e[3:]) > MAX_ROT_ERR:
        return None
    return q


def straight_line(fk, q0, offset, step: float) -> list[np.ndarray] | None:
    """Puntos (articulaciones) de la recta que traslada la brida `offset` (m, xyz del mundo) desde
    fk(q0) con su orientación, separados a lo más `step` m; el último llega al final. None si algún
    punto no tiene IK."""
    offset = np.asarray(offset, dtype=float)
    n = max(1, int(np.ceil(np.linalg.norm(offset) / step)))
    start = fk(np.asarray(q0, dtype=float))
    q, out = np.asarray(q0, dtype=float), []
    for k in range(1, n + 1):
        target = start.copy()
        target[:3, 3] += offset * k / n
        q = solve_pose(fk, q, target)
        if q is None:
            return None
        out.append(q)
    return out
