"""Streamlit smoke, guided workflow, replay-control, and reset tests."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_app() -> AppTest:
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=180).run()


def control(app: AppTest, kind: str, key: str):
    return next(item for item in getattr(app, kind) if item.key == key)


def button(app: AppTest, label: str):
    return next(item for item in app.button if item.label == label)


def all_text(app: AppTest) -> str:
    values = []
    for kind in ("markdown", "text", "caption", "info", "success", "subheader", "title"):
        values.extend(str(item.value) for item in getattr(app, kind))
    return "\n".join(values)


def test_default_dashboard_is_populated_without_exceptions():
    app = make_app()
    assert not app.exception
    assert app.title[0].value == "Reinforcement Learning Agent"
    assert [metric.value for metric in app.metric] == ["100%", "9.480", "14.00", "0%"]
    assert "Fixed grid · seed 42 · 64 states · 10 walls · 6 hazards" in all_text(app)
    assert not app.session_state.playing
    assert app.session_state.replay_step == 0


def test_guided_buttons_open_compare_and_replay():
    app = make_app()
    button(app, "Open guided experiment").click().run()
    assert app.session_state.workflow == "5 · Compare"
    assert "Guided experiment → deterministic movement versus 20% slip" in all_text(app)
    button(app, "Reset everything").click().run()
    button(app, "Replay the selected evaluation episode").click().run()
    assert app.session_state.workflow == "3 · Analysis"
    assert "Analysis → policy arrows and bounded episode replay" in all_text(app)


def test_preparation_contains_validation_cells_and_q_preview():
    app = make_app()
    control(app, "radio", "workflow").set_value("2 · Preparation").run()
    assert not app.exception
    assert app.dataframe[0].value.shape[0] == 10
    assert app.dataframe[1].value.shape[0] == 16
    checks = app.dataframe[0].value
    assert "Safe route exists" in checks["Check"].tolist()
    assert "Training seed / first evaluation seed" in checks["Check"].tolist()
    text = all_text(app)
    assert "Simulation assumptions" in text


def test_analysis_step_back_and_reset_are_bounded():
    app = make_app()
    control(app, "radio", "workflow").set_value("3 · Analysis").run()
    assert app.session_state.replay_max == 14
    button(app, "Step →").click().run()
    assert app.session_state.replay_step == 1
    assert not app.session_state.playing
    button(app, "← Back").click().run()
    assert app.session_state.replay_step == 0
    assert button(app, "← Back").disabled
    button(app, "Step →").click().run()
    button(app, "Reset replay").click().run()
    assert app.session_state.replay_step == 0


def test_playback_runs_to_terminal_and_stops():
    app = make_app()
    control(app, "radio", "workflow").set_value("3 · Analysis").run()
    button(app, "Play").click().run()
    assert app.session_state.replay_step == 14
    assert not app.session_state.playing
    assert button(app, "Step →").disabled
    assert "goal" in all_text(app).lower()


def test_episode_and_policy_changes_reset_replay():
    app = make_app()
    control(app, "radio", "workflow").set_value("3 · Analysis").run()
    button(app, "Step →").click().run()
    control(app, "slider", "selected_episode").set_value(5).run()
    assert app.session_state.replay_step == 0
    button(app, "Step →").click().run()
    control(app, "radio", "replay_policy").set_value("random").run()
    assert app.session_state.replay_step == 0
    assert app.session_state.replay_policy == "random"


def test_evaluation_contains_all_200_rows_and_outcome_explanation():
    app = make_app()
    control(app, "radio", "workflow").set_value("4 · Evaluation").run()
    assert not app.exception
    assert app.dataframe[0].value.shape[0] == 2
    assert app.dataframe[1].value.shape[0] == 200
    assert "early terminal hazards" in all_text(app)
    assert "identical" in all_text(app) or "seeds 2026–2125" in all_text(app)


def test_compare_has_required_pairs_and_export_filters():
    app = make_app()
    control(app, "radio", "workflow").set_value("5 · Compare").run()
    assert app.dataframe[0].value.shape[0] == 4
    assert "**100 evaluation rows** ready to export" in all_text(app)
    control(app, "selectbox", "result_filter").set_value("Hazards").run()
    assert "**100 evaluation rows** ready to export" in all_text(app)
    control(app, "selectbox", "result_filter").set_value("Timeouts").run()
    assert "**0 evaluation rows** ready to export" in all_text(app)
    assert "empty CSV keeps its header" in all_text(app)


def test_grid_changes_only_after_explicit_regeneration():
    app = make_app()
    control(app, "number_input", "seed_input").set_value(43).run()
    assert app.session_state.active_seed == 42
    assert "Fixed grid · seed 42" in all_text(app)
    button(app, "Regenerate grid and retrain").click().run()
    assert app.session_state.active_seed == 43
    assert "Fixed grid · seed 43" in all_text(app)


def test_twenty_percent_slip_updates_measured_metrics():
    app = make_app()
    control(app, "select_slider", "slip").set_value(0.2).run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["86%", "6.234", "32.16", "0%"]
    assert "slip 20%" in all_text(app)


def test_one_click_default_and_full_reset_restore_controls():
    app = make_app()
    control(app, "select_slider", "slip").set_value(0.2).run()
    control(app, "number_input", "seed_input").set_value(7).run()
    button(app, "Regenerate grid and retrain").click().run()
    button(app, "One-click default scenario").click().run()
    assert app.session_state.active_seed == 42
    assert app.session_state.slip == 0.0
    assert app.session_state.workflow == "5 · Compare"
    assert "No settings changed" in all_text(app)
    button(app, "Reset everything").click().run()
    assert app.session_state.workflow == "1 · Inputs"
    assert app.metric[0].value == "100%"


def test_case_study_dialog_opens_and_explicit_close_updates_state():
    app = make_app()
    button(app, "View Case Study").click().run()
    assert app.session_state.show_case is True
    text = all_text(app)
    assert "Executive summary" in text
    assert "Measured movement comparison" in text
    assert "Guided experiment" in text
    button(app, "Close case study").click().run()
    assert app.session_state.show_case is False
    assert not app.exception
