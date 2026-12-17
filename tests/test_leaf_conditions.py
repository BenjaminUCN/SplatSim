"""Condiciones de hoja con el tomate en la misma posición (run_policy_trials.py --leaf_conditions)."""
import os
import sys
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripts.xarm5.trials import run_policy_trials as rpt  # noqa: E402


def test_block_plan_keeps_conditions_of_a_placement_together_and_rotates_them():
    plan = rpt.block_plan([4, 5], [None], 2, [None, "base_left_rgb", "base_right_rgb"])
    assert len(plan) == 2 * 2 * 3
    # las 3 condiciones de cada posición × ensayo van seguidas
    assert [p[:3] for p in plan[:3]] == [(4, None, 0)] * 3
    firsts = [plan[i][3] for i in range(0, len(plan), 3)]
    assert firsts == [None, "base_left_rgb", "base_right_rgb", None]   # cada una va primero por turnos
    # sin hojas el plan es el de antes: un bloque por posición × ensayo
    assert rpt.block_plan([4, 5], [None], 3, [None]) == [(p, None, t, None) for p in (4, 5) for t in range(3)]


def test_condition_runs_only_models_using_the_covered_camera():
    runs = [{"n": "A0", "c": ["wrist_rgb"]}, {"n": "A2L", "c": ["base_left_rgb", "wrist_rgb"]},
            {"n": "A2R", "c": ["base_right_rgb", "wrist_rgb"]},
            {"n": "C20", "c": ["base_left_rgb", "base_right_rgb", "wrist_rgb"]}]
    cams = lambda r: r["c"]
    names = lambda cam, all_models=False: [r["n"] for r in rpt.condition_runs(runs, cam, all_models, cams)]
    assert names(None) == ["A0", "A2L", "A2R", "C20"]
    assert names("base_right_rgb") == ["A2R", "C20"]
    assert names("wrist_rgb") == ["A0", "A2L", "A2R", "C20"]
    assert names("base_left_rgb", all_models=True) == ["A0", "A2L", "A2R", "C20"]


def test_leaf_condition_list():
    args = types.SimpleNamespace(leaf_conditions=("none", "base_left_rgb"), leaf_cover_camera=None)
    assert rpt.leaf_condition_list(args) == [None, "base_left_rgb"]
    args = types.SimpleNamespace(leaf_conditions=(), leaf_cover_camera="base_right_rgb")
    assert rpt.leaf_condition_list(args) == ["base_right_rgb"]
    args = types.SimpleNamespace(leaf_conditions=(), leaf_cover_camera=None)
    assert rpt.leaf_condition_list(args) == [None]


def test_place_leaf_cover_records_every_camera(monkeypatch):
    answers = iter(["Start"])
    monkeypatch.setattr(rpt, "ask_operator", lambda *a, **k: next(answers))
    measured = {"base_left_rgb": {"occluded_pct": 52.0}, "base_right_rgb": {"occluded_pct": 3.0},
                "wrist_rgb": None}
    monkeypatch.setattr(rpt, "call", lambda robot, name, *a: measured if name == "operator_leaf_cover" else None)
    args = types.SimpleNamespace(leaf_cover_pct=50.0, leaf_cover_tol=10.0)
    row = rpt.place_leaf_cover(None, args, "Trial 1/2", "4/0", 4, [0, 0, 0], [[0, 0, 0]], "base_left_rgb")
    assert row["leaf_cover_camera"] == "base_left_rgb" and row["leaf_cover_measured"] == 52.0
    assert row["leaf_cover_by_camera"] == "base_left_rgb=52 base_right_rgb=3 wrist_rgb="
    answers = iter(["Start"])
    row = rpt.place_leaf_cover(None, args, "Trial 2/2", "4/0", 4, [0, 0, 0], [[0, 0, 0]], None)
    assert row["leaf_cover_camera"] == "" and row["leaf_cover_target"] == 0.0


def test_panel_draws_leaf_meter_on_every_camera():
    from splatsim.robots.station.occlusion_overlay import draw_occlusion
    img = np.zeros((360, 640, 3), np.uint8)
    m = {"occluded_pct": 30.0, "visible_px": 10, "reference_px": 20, "u": 320.0, "v": 180.0, "r_px": 20.0}
    clear = draw_occlusion(img, m, 0.0, 10.0, clear=True)
    target = draw_occlusion(img, m, 50.0, 10.0)
    assert clear.shape == img.shape and not np.array_equal(clear, target)
