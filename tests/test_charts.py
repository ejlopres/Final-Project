"""Tests for the chart helpers: figure structure, emphasis of the selected team, and empty-data cases."""
from pathlib import Path

import pandas as pd
import pytest

import charts
import project
import rules
import store


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    root = Path(__file__).resolve().parent.parent
    base = tmp_path_factory.mktemp("charts")
    project.run_pipeline(root / "data" / "sample", base / "archive", base / "out")
    return store.load_tables(base / "out", 2030)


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
    fig = charts.team_top_players(tables["player_seasons"], "OAK", 2030, colors)
    values = [value for trace in fig.data for value in trace.x]
    assert len(values) == 10
    assert {trace.name for trace in fig.data} <= {"Hitters", "Pitchers"}
    assert max(values) == pytest.approx(7.2, abs=0.05)  # Fernando Galvan


def test_top_players_empty_when_team_has_no_qualified_players(tables, colors):
    fig = charts.team_top_players(tables["player_seasons"], "ZZZ", 2030, colors)
    assert len(fig.data) == 0 and fig.layout.annotations[0].text


def test_flags_chart_counts_match_the_flags_and_bolds_the_selected_team(tables, colors):
    flags = tables["flags"]
    fig = charts.flags_by_team(flags, "OAK", colors, rules.RULE_ORDER)
    assert sum(sum(trace.x) for trace in fig.data) == len(flags)
    assert [trace.name for trace in fig.data] == rules.RULE_ORDER
    assert "<b>OAK</b>" in fig.layout.yaxis.ticktext
    assert sum(label.startswith("<b>") for label in fig.layout.yaxis.ticktext) == 1


def test_flags_chart_is_empty_with_no_flags(tables, colors):
    fig = charts.flags_by_team(tables["flags"].iloc[0:0], "OAK", colors, rules.RULE_ORDER)
    assert len(fig.data) == 0


def test_war_change_bars_color_by_direction(tables, colors):
    fig = charts.war_change_bars(tables["roster_change"], "OAK", colors)
    bars = fig.data[0]
    for change, color in zip(bars.x, bars.marker.color):
        assert color == (colors["up"] if change >= 0 else colors["down"])
    assert list(bars.x) == sorted(bars.x)


def test_war_change_bars_include_small_sample_players_and_mark_them(tables, colors):
    roster = tables["roster_change"]
    mine = roster[(roster["abbr"] == "OAK") & roster["war_change"].notna()]
    bars = charts.war_change_bars(roster, "OAK", colors).data[0]
    assert len(bars.x) == len(mine)                                  # everyone, not just regulars
    marked = [label for label in bars.y if label.endswith(" *")]
    assert len(marked) == int(mine["small_sample"].sum()) > 0


def test_war_change_bars_empty_for_unknown_team(tables, colors):
    assert len(charts.war_change_bars(tables["roster_change"], "ZZZ", colors).data) == 0


def test_scatter_emphasizes_the_selected_team(tables, colors):
    fig = charts.team_scatter(tables["team_summary"], "OAK", colors)
    names = [trace.name for trace in fig.data]
    assert names == ["Other teams", "OAK"]
    assert fig.data[0].marker.color == colors["neutral"]
    assert fig.data[1].marker.color == colors["series"][0]
    assert len(fig.data[0].x) == 29 and len(fig.data[1].x) == 1


def test_heatmap_has_a_row_per_team_and_a_column_per_position(tables, colors):
    order = tables["team_summary"].sort_values("w", ascending=False)["abbr"].tolist()
    fig = charts.position_heatmap(tables["position_war"], order, "OAK", colors)
    z = fig.data[0].z
    assert len(z) == 30 and len(z[0]) == 9              # 8 fielding positions plus DH
    assert list(fig.data[0].y) == order
    assert "<b>OAK</b>" in fig.layout.yaxis.ticktext


def test_heatmap_empty_without_data(colors):
    assert len(charts.position_heatmap(pd.DataFrame(), [], "OAK", colors).data) == 0


def test_pitching_gap_chart_has_both_roles_and_a_threshold_line(tables, colors):
    fig = charts.pitching_gap_chart(tables["pitching_roles"], 0.5, "OAK", colors)
    assert [trace.name for trace in fig.data] == ["Rotation", "Bullpen"]
    assert fig.layout.shapes[0].x0 == 0.5


def test_every_figure_has_a_transparent_background(tables, colors):
    fig = charts.team_scatter(tables["team_summary"], "OAK", colors)
    assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"



def test_diamond_labels_every_position_with_age_and_war(tables, colors):
    fig = charts.diamond(tables["depth_chart"], "OAK", colors)
    labels = [annotation.text for annotation in fig.layout.annotations]
    assert len(labels) == 9                                           # eight fielders and the DH
    assert any("<b>CF</b> Kevin Wood" in label and "Age 26" in label and "3.0 WAR" in label for label in labels)
    assert any(label.startswith("<b>DH</b>") for label in labels)


def test_diamond_is_empty_for_an_unknown_team(tables, colors):
    assert not charts.diamond(tables["depth_chart"], "ZZZ", colors).layout.annotations[0].text.startswith("<b>")


def test_heatmap_runs_red_to_green_around_the_median(tables, colors):
    order = tables["team_summary"]["abbr"].tolist()
    heat = charts.position_heatmap(tables["position_war"], order, "OAK", colors).data[0]
    assert heat.colorscale[0][1] == colors["red_green"][0] and heat.colorscale[-1][1] == colors["red_green"][-1]
    assert (heat.zmin + heat.zmax) / 2 == pytest.approx(tables["position_war"]["war"].median())


def test_value_scatter_has_a_break_even_line_and_emphasis(tables, colors):
    fig = charts.value_scatter(tables["player_value"], "OAK", 10_000_000, colors)
    line, others, chosen = fig.data
    assert line.name == "Break-even" and line.y[1] == pytest.approx(line.x[1] / 10)
    assert chosen.name == "OAK" and chosen.marker.color == colors["series"][0]
    assert others.marker.color == colors["neutral"]
