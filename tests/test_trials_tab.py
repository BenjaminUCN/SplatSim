"""Pestaña Trials del panel: carpetas por modelo y corridas que se pueden retomar."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from splatsim.robots.station.trials_tab import csv_rows, folder_name, resumable_stamps  # noqa: E402


def test_folder_name_matches_run_policy_trials():
    assert folder_name("A2L · rs/cdm c20") == "A2L_rs_cdm_c20"
    assert folder_name("cut_a0rscdmc20_s1_30k_1204") == "cut_a0rscdmc20_s1_30k_1204"


def test_resumable_stamps_are_common_to_all_models(tmp_path):
    for model, stamps in {"a": ["261214_1", "261217_1"], "b": ["261217_1", "261218_1"]}.items():
        for stamp in stamps:
            (tmp_path / model / stamp).mkdir(parents=True)
            (tmp_path / model / stamp / "trials.csv").write_text("pos_idx,trial\n4,0\n4,1\n")
    (tmp_path / "a" / "261218_1").mkdir()            # sin trials.csv: no cuenta
    assert resumable_stamps(str(tmp_path), ["a", "b"]) == ["261217_1"]
    assert resumable_stamps(str(tmp_path), ["a"]) == ["261217_1", "261214_1"]
    assert resumable_stamps(str(tmp_path), ["a", "missing"]) == []
    assert csv_rows(str(tmp_path / "a" / "261217_1" / "trials.csv")) == 2


def test_resume_keeps_the_runs_model_order(tmp_path):
    from splatsim.robots.station.trials_tab import original_order
    # corrida con --models a b c: en el bloque 1 el orden es b c a
    rows = {"a": (1, 3), "b": (1, 1), "c": (1, 2)}
    paths = {}
    for model, (block, order) in rows.items():
        paths[model] = tmp_path / f"{model}.csv"
        paths[model].write_text(f"pos_idx,block,model_order\n4,{block},{order}\n")
    ticked = ["c", "a", "b"]                         # el orden de las casillas del panel
    assert original_order(ticked, [str(paths[m]) for m in ticked]) == ["a", "b", "c"]
    (tmp_path / "old.csv").write_text("pos_idx,trial\n4,0\n")   # corrida sin block: sin cambios
    assert original_order(["c", "a"], [str(paths["c"]), str(tmp_path / "old.csv")]) == ["c", "a"]
