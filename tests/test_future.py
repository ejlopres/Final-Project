"""Tests for code/future.py: contract value, prospects, team needs and suggested moves."""
from pathlib import Path

import pandas as pd
import pytest

import future
import report
from config import load_config

ROOT = Path(__file__).resolve().parent.parent
CONFIG = load_config()


@pytest.fixture(scope="module")
def tables():
    snapshots = {year: ROOT / "data" / "sample" / f"season_{year}" for year in (2026, 2027, 2028, 2029, 2030)}
    return report.build_report(snapshots, 2028, CONFIG)


# ------------------------------------------------------------------ small pieces
def test_money_text():
    assert future.money(12_500_000) == "$12.5M"
    assert future.money(-3_000_000) == "-$3.0M"
    assert future.money(float("nan")) == "n/a"


@pytest.mark.parametrize("now, expected", [(5.0, future.READY), (4.5, future.READY), (3.0, future.SOON),
                                           (2.9, future.LATER)])
def test_readiness_from_the_now_rating(now, expected):
    assert future.readiness(now, 4.5) == expected


RULES = {"fa_years": 6, "arbitration_years": 3}


@pytest.mark.parametrize("last_year, service, expected", [
    (2031, 2, "Signed through 2031"),
    (2028, 8, "Free agent after the season"),
    (2028, 6, "Free agent after the season"),
    (2028, 5, "Team control (arbitration)"),
    (2028, 3, "Team control (arbitration)"),
    (2028, 1, "Team control (pre-arbitration)"),
    (float("nan"), 4, "No contract"),
])
def test_control_text_follows_the_league_rules(last_year, service, expected):
    assert future.control_text(last_year, service, 2028, RULES) == expected


def test_only_players_with_enough_service_can_leave():
    assert future.can_leave(2028, 6, 2028, RULES) and not future.can_leave(2028, 5, 2028, RULES)
    assert not future.can_leave(2029, 9, 2028, RULES) and not future.can_leave(float("nan"), 9, 2028, RULES)


def test_player_value_math():
    seasons = pd.DataFrame({
        "player_id": [1, 2, 3], "name": ["A", "B", "C"], "year": 2028, "team_id": 1, "abbr": "LA",
        "kind": ["hitter", "pitcher", "hitter"], "pos_label": ["SS", "P", "P"], "slot": ["SS", "SP", "P"],
        "age": [25, 30, 30], "war": [3.0, 1.0, 0.1]})
    salaries = pd.DataFrame({"player_id": [1, 2], "salary": [5_000_000.0, 20_000_000.0], "last_year": [2028, 2030],
                             "mlb_service_years": [7, 4]})
    values = future.player_value(seasons, salaries, 2028, 10_000_000, RULES).set_index("player_id")
    assert list(values.index) == [1, 2]                 # a pitcher's batting line is not a separate player
    assert values.loc[1, "value"] == 30_000_000 and values.loc[1, "surplus"] == 25_000_000
    assert values.loc[2, "surplus"] == -10_000_000
    assert values.loc[1, "control"] == "Free agent after the season" and values.loc[2, "control"] == "Signed through 2030"


def test_player_without_a_contract_has_no_surplus():
    seasons = pd.DataFrame({"player_id": [1], "name": ["A"], "year": 2028, "team_id": 1, "abbr": "LA",
                            "kind": "hitter", "pos_label": "C", "slot": "C", "age": 25, "war": 2.0})
    empty = pd.DataFrame(columns=["player_id", "salary", "last_year", "mlb_service_years"])
    values = future.player_value(seasons, empty, 2028, 1e7, RULES)
    assert values.loc[0, "value"] == 20_000_000 and pd.isna(values.loc[0, "surplus"])
    assert values.loc[0, "control"] == "No contract"


# ------------------------------------------------------------------ sample league
def test_value_table_covers_the_league(tables):
    values = tables["player_value"]
    assert values["player_id"].is_unique
    assert values["salary"].notna().mean() > 0.9
    best = values.sort_values("war", ascending=False).iloc[0]
    assert best["name"] == "Adan Hernandes"
    assert best["value"] == pytest.approx(best["war"] * 10_000_000)
    assert {"Free agent after the season", "Team control (arbitration)"} <= set(values["control"])


def test_prospects_meet_every_threshold(tables):
    settings = CONFIG["future"]
    prospects = tables["prospects"]
    assert not prospects.empty
    assert (prospects["age"] <= settings["prospect_max_age"]).all()
    assert (prospects["potential"] >= settings["prospect_min_potential"]).all()
    assert (prospects["room"] >= settings["prospect_min_gap"]).all()
    assert set(prospects["abbr"]) <= set(tables["team_summary"]["abbr"])


def test_path_open_only_for_prospects_who_are_close(tables):
    prospects = tables["prospects"]
    opened = prospects[prospects["status"] == future.PATH_OPEN]
    assert not opened.empty
    assert (opened["eta"] != future.LATER).all()
    assert ((opened["incumbent_age"] >= CONFIG["future"]["blocker_age"])
            | (opened["incumbent_war"] < CONFIG["weak_position"]["max_war"])).all()


def test_needs_are_below_the_league_median(tables):
    needs = tables["team_needs"]
    assert (needs["gap"] < 0).all()
    assert needs.groupby("abbr").size().max() <= CONFIG["future"]["needs"]
    fw = needs[needs["abbr"] == "FW"]
    assert list(fw["slot"]) == ["DH", "RP", "SS"]


def test_trade_targets_fill_a_need_and_come_from_other_teams(tables):
    moves, needs = tables["moves"], tables["team_needs"]
    trades = moves[moves["move"] == future.TRADE]
    assert not trades.empty
    assert (trades["from_team"] != trades["abbr"]).all()
    assert (trades["war"] >= CONFIG["future"]["trade_min_war"]).all()
    needed = set(zip(needs["abbr"], needs["slot"]))
    assert all((abbr, slot) in needed for abbr, slot in zip(trades["abbr"], trades["slot"]))


def test_losing_teams_come_first_among_trade_targets(tables):
    trades = tables["moves"]
    fw = trades[(trades["abbr"] == "FW") & (trades["move"] == future.TRADE)]
    assert "likely seller" in fw.iloc[0]["reason"]


def test_offloads_are_the_teams_own_players_with_a_reason(tables):
    offloads = tables["moves"][tables["moves"]["move"] == future.OFFLOAD]
    assert (offloads["from_team"] == offloads["abbr"]).all()
    assert offloads["reason"].str.len().gt(0).all()
    ruiz = offloads[offloads["name"] == "Gabriel Repenicado"].iloc[0]
    assert "Age 35" in ruiz["reason"] and "blocking Mauricio Ruiz" in ruiz["reason"]


def test_every_move_has_a_known_type(tables):
    assert set(tables["moves"]["move"]) <= set(future.MOVE_ORDER)


def test_free_agent_targets_can_really_leave_their_teams(tables):
    moves, values = tables["moves"], tables["player_value"].set_index("player_id")
    targets = moves[(moves["move"] == future.FREE_AGENT) & (moves["from_team"] != "Free agent now")]
    assert not targets.empty
    assert (values.loc[targets["player_id"].astype(int), "control"] == "Free agent after the season").all()
    assert (values.loc[targets["player_id"].astype(int), "service"] >= 6).all()    # this league's rule


def test_rentals_come_after_players_a_buyer_would_keep(tables):
    trades = tables["moves"]
    trades = trades[trades["move"] == future.TRADE]
    assert not trades["control"].isna().any()
    assert (trades["control"] == "Free agent after the season").any()          # rentals are labelled, not hidden
    assert trades["reason"][trades["control"] == "Free agent after the season"].str.contains("rental").all()


def test_prospects_are_scored_with_OOTP_own_ratings(tables):
    prospects = tables["prospects"]
    assert prospects["potential"].between(1, 10).all() and prospects["now"].between(1, 10).all()
    assert (prospects["incumbent_control"].dropna().str.len() > 0).all()
