"""Cómo terminó el corte en un ensayo real exitoso (<corrida>/cut_outcomes.yaml).

El operador marca éxito o fallo al final de cada ensayo (run_policy_trials.py, manual_success). Al revisar
los videos en scripts/xarm5/recordings/review_recordings.py se puede precisar, solo en los éxitos, qué pasó
con el tomate:
  cut_held    cortó el pedúnculo y el tomate quedó sujeto en la cortadora
  cut_fell    cortó el pedúnculo y el tomate se cayó
  held_uncut  la cortadora agarró el pedúnculo pero no lo cortó por completo
El archivo es {episodio: resultado}; los episodios sin marcar no aparecen.
"""
from pathlib import Path

import yaml

OUTCOMES_FILE = "cut_outcomes.yaml"
OUTCOMES = {
    "cut_held": "Cut, fruit held",
    "cut_fell": "Cut, fruit fell",
    "held_uncut": "Gripped, not fully cut",
}
UNSET = "–"

_HEADER = """\
# Outcome of each successful real trial, marked in scripts/xarm5/recordings/review_recordings.py
# (splatsim/utils/trials/cut_outcome.py): cut_held, cut_fell or held_uncut.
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
