"""Tests for code/display.py: the formatting behind the dashboard's tables."""
import pandas as pd
import pytest

import display
import store


@pytest.mark.parametrize("innings, text", [(204.6667, "204.2"), (61.3333, "61.1"), (9.0, "9.0"), (None, "")])
def test_innings_are_written_in_thirds(innings, text):
    assert display.ip_text(innings) == text


def test_ops_text():
    assert display.ops_text(0.894) == ".894" and display.ops_text(1.06) == "1.060" and display.ops_text(None) == ""


@pytest.mark.parametrize("current, change, text", [(6, 1, "6 ▲1"), (5, -1, "5 ▼1"), (7, 0, "7"), (None, 1, "")])
def test_rating_cell(current, change, text):
    assert display.rating_cell(current, change) == text


def test_formatted_leaves_missing_values_blank_and_drops_signed_zero():
    table = pd.DataFrame({"WAR +/-": [1.0, None, -0.004], "Name": ["a", "b", None]})
    text = display.formatted(table, {"WAR +/-": "{:+.1f}"})
    assert list(text["WAR +/-"]) == ["+1.0", "", "0.0"]
    assert list(text["Name"]) == ["a", "b", ""]


@pytest.mark.parametrize("value, lower, color", [(1.0, False, display.GOOD), (-1.0, False, display.BAD),
                                                 (-0.5, True, display.GOOD), ("6 ▲1", False, display.GOOD),
                                                 ("5 ▼1", False, display.BAD)])
def test_color_change(value, lower, color):
    assert display.color_change(value, lower_is_better=lower) == f"color: {color}"


def test_no_color_for_no_change():
    assert display.color_change(0) == "" and display.color_change(None) == "" and display.color_change("7") == ""


def test_style_table_colors_by_the_real_values():
    table = pd.DataFrame({"ERA +/-": [0.5, -0.5, 0.001]})
    html = display.style_table(table, {"ERA +/-": "{:+.2f}"}, lower_better=["ERA +/-"]).to_html()
    assert display.BAD in html and display.GOOD in html
    assert html.count("color: ") == 2                     # +0.00 gets no color


def test_holder_text():
    prospect = {"incumbent": "Matt Ludwig", "incumbent_age": 33, "incumbent_war": 2.23, "incumbent_until": 2028.0}
    assert display.holder_text(prospect) == "Matt Ludwig (33, 2.2 WAR, thru 2028)"
    assert display.holder_text({"incumbent": None}) == ""


def test_signed_money():
    assert display.signed_money(3.24) == "+$3.2M" and display.signed_money(-1.5) == "-$1.5M"


def concern_inputs():
    flags = pd.DataFrame({"season": 2028, "team_id": 1, "abbr": "LA", "team": "Los Angeles",
                          "player_id": pd.array([5, None], dtype="Int64"), "name": ["Al Ace", ""],
                          "rule": ["Expiring star", "Weak position"], "detail": ["ends", "SS: 0.1 WAR"]})
    seasons = pd.DataFrame({"player_id": [5, 5], "year": [2028, 2027], "kind": "pitcher", "slot": "SP", "age": 30,
                            "g": [33, 30], "pa": None, "ip": [200.3333, 180.0], "war": [5.0, 4.0]})
    return flags, seasons


def test_concern_details_adds_player_facts_and_default_levels():
    flags, seasons = concern_inputs()
    details = display.concern_details(flags, seasons, 2028, {}, {"Expiring star": "High", "Weak position": "Low"})
    first, team = details.iloc[0], details.iloc[1]
    assert (first["who"], first["slot"], first["age"], first["war"]) == ("Al Ace", "SP", 30, 5.0)
    assert first["playing"] == "33 G, 200.1 IP" and first["tier"] == "High"
    assert team["who"] == "Team" and team["tier"] == "Low"


def test_concern_details_prefers_the_saved_level():
    flags, seasons = concern_inputs()
    key = store.concern_key("LA", "Expiring star", "Al Ace", "ends")
    details = display.concern_details(flags, seasons, 2028, {key: "Dismissed"}, {"Expiring star": "High"})
    assert details.loc[0, "tier"] == "Dismissed"


def test_roster_tables_split_into_three_groups():
    roster = pd.DataFrame({
        "abbr": "LA", "group": ["Position players", "Starting pitchers", "Relievers"], "slot": ["C", "SP", "RP"],
        "name": ["C1", "S1", "R1"], "age": 25, "g": 10, "gs": [None, 10, 0], "pa": [40, None, None],
        "ip": [None, 60.0, 20.0], "ops": [0.7, None, None], "ops_change": [0.01, None, None],
        "era": [None, 3.0, 2.0], "era_change": [None, -0.5, 0.2], "war": [1.0, 2.0, 0.5],
        "war_prev": [0.5, None, 0.4], "war_change": [0.5, None, 0.1]})
    tables = display.roster_tables(roster, "LA", 2028)
    assert list(tables) == ["Position players", "Starting pitchers", "Relievers"]
    assert "WAR 2027" in tables["Relievers"].columns and tables["Starting pitchers"].loc[0, "IP"] == "60.0"
