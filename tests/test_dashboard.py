"""Run the Streamlit dashboard headlessly with Streamlit's AppTest and check it behaves."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import project  # noqa: E402
import store  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = str(ROOT / "code" / "dashboard.py")


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory):
    base = tmp_path_factory.mktemp("dash")
    project.run_pipeline(ROOT / "data" / "sample", base / "archive", base / "out", season="all")
    return base / "out"


def open_app(out_dir, monkeypatch):
    import streamlit as st
    st.cache_data.clear()
    monkeypatch.setenv("OOTP_OUTPUT_DIR", str(out_dir))
    app = AppTest.from_file(DASHBOARD, default_timeout=90)
    app.run()
    return app


def test_opens_on_the_best_team_of_the_latest_season(out_dir, monkeypatch):
    app = open_app(out_dir, monkeypatch)
    assert not app.exception
    assert app.title[0].value == "Oakland Pilgrims"
    metrics = {metric.label: metric for metric in app.metric}
    assert metrics["Record"].value == "104-58"
    assert metrics["Record"].delta == "+7 wins vs 2029"
    assert metrics["Division finish"].value == "1st"
    assert metrics["Concerns flagged"].value == "15"
    assert [tab.label for tab in app.tabs] == ["Team report", "Concerns", "Year over year", "League", "The Future",
                                                 "Prospects", "Suggested moves", "Contract value"]


def test_changing_the_team_updates_the_page(out_dir, monkeypatch):
    app = open_app(out_dir, monkeypatch)
    app.sidebar.selectbox(key="team").set_value("SJ").run()
    assert not app.exception
    assert app.title[0].value == "San Jose Screaming Eagles"
    assert {m.label: m.value for m in app.metric}["Record"] == "67-95"


def test_older_season_works_and_team_is_remembered(out_dir, monkeypatch):
    app = open_app(out_dir, monkeypatch)
    app.sidebar.selectbox(key="team").set_value("SJ").run()
    app.sidebar.selectbox(key="season").set_value(2029).run()
    assert not app.exception
    assert app.title[0].value == "San Jose Screaming Eagles"
    assert {m.label: m.value for m in app.metric}["Record"] == "81-81"


def test_first_season_has_no_earlier_data_to_compare(out_dir, monkeypatch):
    app = open_app(out_dir, monkeypatch)
    app.sidebar.selectbox(key="season").set_value(2026).run()
    assert not app.exception
    assert any("no earlier rating snapshot" in info.value.lower() for info in app.info)
    assert app.metric[0].delta in (None, "")


def test_missing_output_shows_instructions_instead_of_crashing(tmp_path, monkeypatch):
    app = open_app(tmp_path / "nothing_here", monkeypatch)
    assert not app.exception
    assert app.error and "Run the pipeline first" in app.error[0].value


def board_headers(app):
    return [block.value for block in app.markdown if block.value.startswith("#### ")]


def test_concerns_board_starts_from_the_default_levels(out_dir, monkeypatch):
    app = open_app(out_dir, monkeypatch)
    assert board_headers(app) == ["#### :red[High] (4)", "#### :orange[Medium] (3)", "#### :blue[Low] (8)"]


def test_saved_concern_levels_are_used(tmp_path, monkeypatch):
    project.run_pipeline(ROOT / "data" / "sample", tmp_path / "archive", tmp_path / "out")
    flags = store.load_tables(tmp_path / "out", 2030)["flags"]
    galvan = flags[flags["name"] == "Fernando Galvan"].iloc[0]
    store.save_tiers(tmp_path / "out", 2030, {store.concern_key("OAK", galvan["rule"], galvan["name"],
                                                                 galvan["detail"]): "Dismissed"})
    app = open_app(tmp_path / "out", monkeypatch)
    assert not app.exception
    assert board_headers(app) == ["#### :red[High] (4)", "#### :orange[Medium] (2)", "#### :blue[Low] (8)"]   # Aging core is Medium
    assert any(expander.label == "Dismissed (1)" for expander in app.expander)


def test_the_future_tab_shows_prospects_moves_and_value(out_dir, monkeypatch):
    app = open_app(out_dir, monkeypatch)
    assert any("Make room at SP" in warning.value for warning in app.warning)
    assert any(metric.label == "Payroll" for metric in app.metric)
    assert any("Biggest needs" in block.value and "DH" in block.value for block in app.markdown)


def test_a_report_from_an_older_version_asks_for_a_rerun(tmp_path, monkeypatch):
    project.run_pipeline(ROOT / "data" / "sample", tmp_path / "archive", tmp_path / "out")
    (store.season_folder(tmp_path / "out", 2030) / "moves.parquet").unlink()
    app = open_app(tmp_path / "out", monkeypatch)
    assert not app.exception
    assert "Run the pipeline again" in app.error[0].value


def test_biggest_improver_can_be_a_small_sample_player_and_says_so(out_dir, monkeypatch):
    app = open_app(out_dir, monkeypatch)
    app.sidebar.selectbox(key="team").set_value("DET").run()
    assert not app.exception
    improver = next(block.value for block in app.markdown if block.value.startswith("**Biggest improver:**"))
    assert "Ken Heck" in improver and "141 PA in 2029" in improver


def test_the_team_picker_lists_all_thirty_teams_alphabetically(out_dir, monkeypatch):
    app = open_app(out_dir, monkeypatch)
    options = app.sidebar.selectbox(key="team").options
    assert len(options) == 30
    names = [option.split(" - ", 1)[1] for option in options]
    assert names == sorted(names)
