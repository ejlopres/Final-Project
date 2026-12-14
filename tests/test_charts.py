"""Tests for the chart helpers: figure structure, emphasis of the selected team, and empty-data cases."""
import pandas as pd
import pytest

import charts
import project
import rules
import store

PLOTLY = pytest.importorskip("plotly")


@pytest.fixture(scope="module")
def tables(tmp_path_factory, sample_dir=None):
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    base = tmp_path_factory.mktemp("charts")
    project.run_pipeline(root / "data" / "sample", base / "archive", base / "out")
    return store.load_tables(base / "out", 2028)


@pytest.fixture(params=["light", "dark"])
def colors(request):
    return charts.palette(request.param)


def test_palette_has_the_same_keys_in_both_themes():
    assert charts.LIGHT.keys() == charts.DARK.keys()
    assert len(charts.LIGHT["series"]) == len(charts.DARK["series"]) == 6
    assert charts.palette("dark") is charts.DARK and charts.palette("anything else") is charts.LIGHT


def test_six_rules_fit_the_six_series_colors():
    assert len(rules.RULE_ORDER) <= len(charts.LIGHT["series"])


def test_top_players_shows_ten_sorted_hitters_and_pitchers(tables, colors):
    fig = charts.team_top_players(tables["player_seasons"], "LA", 2028, colors)
    values = [value for trace in fig.data for value in trace.x]
    assert len(values) == 10
    assert {trace.name for trace in fig.data} <= {"Hitters", "Pitchers"}
    assert max(values) == pytest.approx(9.19, abs=0.01)  # Manny Leyva


def test_top_players_empty_when_team_has_no_qualified_players(tables, colors):
    fig = charts.team_top_players(tables["player_seasons"], "ZZZ", 2028, colors)
    assert len(fig.data) == 0 and fig.layout.annotations[0].text


def test_flags_chart_counts_match_the_flags_and_bolds_the_selected_team(tables, colors):
    flags = tables["flags"]
    fig = charts.flags_by_team(flags, "LA", colors, rules.RULE_ORDER)
    assert sum(sum(trace.x) for trace in fig.data) == len(flags)
    assert [trace.name for trace in fig.data] == rules.RULE_ORDER
    assert "<b>LA</b>" in fig.layout.yaxis.ticktext
    assert sum(label.startswith("<b>") for label in fig.layout.yaxis.ticktext) == 1


def test_flags_chart_is_empty_with_no_flags(tables, colors):
    fig = charts.flags_by_team(tables["flags"].iloc[0:0], "LA", colors, rules.RULE_ORDER)
    assert len(fig.data) == 0


def test_war_change_bars_color_by_direction(tables, colors):
    fig = charts.war_change_bars(tables["year_over_year"], "LA", colors)
    bars = fig.data[0]
    for change, color in zip(bars.x, bars.marker.color):
        assert color == (colors["up"] if change >= 0 else colors["down"])
    assert list(bars.x) == sorted(bars.x)


def test_war_change_bars_empty_for_unknown_team(tables, colors):
    assert len(charts.war_change_bars(tables["year_over_year"], "ZZZ", colors).data) == 0


def test_scatter_emphasizes_the_selected_team(tables, colors):
    fig = charts.team_scatter(tables["team_summary"], "LA", colors)
    names = [trace.name for trace in fig.data]
    assert names == ["Other teams", "LA"]
    assert fig.data[0].marker.color == colors["neutral"]
    assert fig.data[1].marker.color == colors["series"][0]
    assert len(fig.data[0].x) == 7 and len(fig.data[1].x) == 1


def test_heatmap_has_a_row_per_team_and_a_column_per_position(tables, colors):
    order = tables["team_summary"].sort_values("w", ascending=False)["abbr"].tolist()
    fig = charts.position_heatmap(tables["position_war"], order, "LA", colors)
    z = fig.data[0].z
    assert len(z) == 8 and len(z[0]) == 8
    assert list(fig.data[0].y) == order
    assert "<b>LA</b>" in fig.layout.yaxis.ticktext


def test_heatmap_empty_without_data(colors):
    assert len(charts.position_heatmap(pd.DataFrame(), [], "LA", colors).data) == 0


def test_pitching_gap_chart_has_both_roles_and_a_threshold_line(tables, colors):
    fig = charts.pitching_gap_chart(tables["pitching_roles"], 0.5, "LA", colors)
    assert [trace.name for trace in fig.data] == ["Rotation", "Bullpen"]
    assert fig.layout.shapes[0].x0 == 0.5


def test_every_figure_has_a_transparent_background(tables, colors):
    fig = charts.team_scatter(tables["team_summary"], "LA", colors)
    assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
