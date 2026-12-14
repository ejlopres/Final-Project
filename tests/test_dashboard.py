"""Run the Streamlit dashboard headlessly with Streamlit's AppTest and check it behaves."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import project  # noqa: E402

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
    assert app.title[0].value == "Los Angeles Condors"
    metrics = {metric.label: metric for metric in app.metric}
    assert metrics["Record"].value == "109-53"
    assert metrics["Record"].delta == "+19 wins vs 2027"
    assert metrics["Division finish"].value == "1st"
    assert metrics["Concerns flagged"].value == "5"
    assert [tab.label for tab in app.tabs] == ["Team report", "Concerns", "Year over year", "League"]


def test_changing_the_team_updates_the_page(out_dir, monkeypatch):
    app = open_app(out_dir, monkeypatch)
    app.sidebar.selectbox(key="team").set_value("SJ").run()
    assert not app.exception
    assert app.title[0].value == "San Jose Glory"
    assert {m.label: m.value for m in app.metric}["Record"] == "73-89"


def test_older_season_works_and_team_is_remembered(out_dir, monkeypatch):
    app = open_app(out_dir, monkeypatch)
    app.sidebar.selectbox(key="team").set_value("SJ").run()
    app.sidebar.selectbox(key="season").set_value(2027).run()
    assert not app.exception
    assert app.title[0].value == "San Jose Glory"
    assert {m.label: m.value for m in app.metric}["Record"] == "76-86"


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
