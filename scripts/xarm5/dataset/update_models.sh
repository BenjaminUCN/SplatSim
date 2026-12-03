#!/bin/bash
# Regenera configs/registry.yaml (build_registry.py) y el catálogo legible docs/experiments/catalogo_modelos.md
# (models_catalog.py, que también completa name/description vacíos del registro). Lo llaman las colas (queue_lib.sh)
# al terminar cada entrenamiento; a mano: bash scripts/xarm5/dataset/update_models.sh [--no-registry]
cd "$(dirname "$0")/../../.."
PY=${PY:-$HOME/miniconda3/envs/fork-splatsim/bin/python}
[ "$1" = --no-registry ] || $PY scripts/xarm5/dataset/build_registry.py || exit 1
$PY scripts/xarm5/dataset/models_catalog.py --fill-registry
