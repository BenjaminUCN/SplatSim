"""Cómo terminó el corte en un ensayo real exitoso (<corrida>/cut_outcomes.yaml).

El operador marca éxito o fallo al final de cada ensayo (run_policy_trials.py, manual_success) y, en los
éxitos, qué pasó con el tomate (columna cut_outcome de trials.csv):
  cut_held      cortó el pedúnculo y el tomate quedó sujeto en la cortadora
  cut_fell      cortó el pedúnculo y el tomate se cayó
  uncut_torque  agarró el pedúnculo pero no lo cortó del todo: le faltó torque con el pedúnculo solo
  uncut_cable   agarró el pedúnculo pero no lo cortó del todo: mordió también el cable que sostiene el
                tomate, que pide más torque del que haría falta con el pedúnculo solo
En scripts/xarm5/recordings/review_recordings.py se puede marcar o corregir después; esas marcas van a
<corrida>/cut_outcomes.yaml ({episodio: resultado}) y mandan sobre la columna de trials.csv.
"""
from pathlib import Path

import yaml

OUTCOMES_FILE = "cut_outcomes.yaml"
OUTCOMES = {
    "cut_held": "Cut, held",
    "cut_fell": "Cut, fell",
    "uncut_torque": "Uncut: torque",
    "uncut_cable": "Uncut: cable",
}
SHORT = {"cut_held": "held", "cut_fell": "fell", "uncut_torque": "uncut (torque)", "uncut_cable": "uncut (cable)"}
LATER = "Later"     # el operador no lo vio bien: se marca en review_recordings.py
UNSET = "–"

_HEADER = """\
# Outcome of each successful real trial, marked in scripts/xarm5/recordings/review_recordings.py
# (splatsim/utils/trials/cut_outcome.py): cut_held, cut_fell, uncut_torque or uncut_cable.
# Overrides the cut_outcome column of trials.csv.
"""


def load_outcomes(run) -> dict[str, str]:
    path = Path(run) / OUTCOMES_FILE
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    return {str(k): str(v) for k, v in (data.get("outcomes") or {}).items() if v in OUTCOMES}


def save_outcomes(run, outcomes: dict[str, str]) -> None:
    bad = {k: v for k, v in outcomes.items() if v not in OUTCOMES}
    if bad:
        raise ValueError(f"resultados desconocidos {bad}: usa {list(OUTCOMES)}")
    path = Path(run) / OUTCOMES_FILE
    if not outcomes:
        path.unlink(missing_ok=True)
        return
    ordered = dict(sorted(outcomes.items(), key=lambda kv: (len(kv[0]), kv[0])))
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        f.write(_HEADER)
        yaml.safe_dump({"outcomes": ordered}, f, sort_keys=False)
    tmp.replace(path)


def applies(row: dict | None) -> bool:
    """Solo ensayos reales (marcados a mano por el operador) que fueron éxito."""
    return bool(row) and (row.get("manual_success") or "").strip() in ("1", "true", "True") \
        and row.get("success") is not False


def label(outcome: str | None) -> str:
    return OUTCOMES.get(outcome or "", UNSET)


def from_label(text: str) -> str | None:
    """La clave de un rótulo de OUTCOMES (botón del panel o desplegable del revisor); None si no es uno."""
    return next((k for k, v in OUTCOMES.items() if v == text), None)
