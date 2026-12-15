import pytest

from splatsim.utils.trials import cut_outcome, trial_table


def test_roundtrip_and_clear(tmp_path):
    cut_outcome.save_outcomes(tmp_path, {"010": "cut_fell", "002": "cut_held"})
    assert cut_outcome.load_outcomes(tmp_path) == {"002": "cut_held", "010": "cut_fell"}
    cut_outcome.save_outcomes(tmp_path, {})
    assert not (tmp_path / cut_outcome.OUTCOMES_FILE).exists()
    assert cut_outcome.load_outcomes(tmp_path) == {}


def test_rejects_unknown(tmp_path):
    with pytest.raises(ValueError):
        cut_outcome.save_outcomes(tmp_path, {"000": "dropped"})


def test_applies_only_to_manual_successes():
    assert cut_outcome.applies({"manual_success": "1", "success": True})
    assert not cut_outcome.applies({"manual_success": "0", "success": False})
    assert not cut_outcome.applies({"min_grasp_err": "0.01", "success": True})   # sim: no lo marca el operador
    assert not cut_outcome.applies(None)


def test_trial_table_shows_outcome():
    row = {"manual_success": "1", "pos_idx": "4", "trial": "0", "cut_outcome": "uncut_cable"}
    row["success"] = trial_table.is_success(row)
    assert "uncut (cable)" in trial_table.short_label(row)
    assert any("Uncut: cable" in line for line in trial_table.details(row))


def test_labels_roundtrip():
    for key, text in cut_outcome.OUTCOMES.items():
        assert cut_outcome.from_label(text) == key
        assert key in cut_outcome.SHORT
    assert cut_outcome.from_label(cut_outcome.LATER) is None
