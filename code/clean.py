"""Turn the raw OOTP tables into clean, analysis-ready tables.

Each function takes one raw table (as read by acquire.load_table) and returns a new
DataFrame; nothing here touches the files on disk. Rates such as OPS and ERA are computed
from summed totals, never averaged, so players who were traded mid-season are handled
correctly.
"""
import numpy as np
import pandas as pd

MAJOR_LEVEL = 1       # level_id / level value for the major league
OVERALL_SPLIT = 1     # split_id value for full-season totals (not vs left/right or playoffs)

# OOTP position codes. Code 1 is pitcher; there is no designated-hitter code in this league.
POSITIONS = {1: "P", 2: "C", 3: "1B", 4: "2B", 5: "3B", 6: "SS", 7: "LF", 8: "CF", 9: "RF", 10: "DH"}

BATTING_COUNTING = ["g", "pa", "ab", "h", "d", "t", "hr", "bb", "hp", "sf", "war"]
PITCHING_COUNTING = ["outs", "er", "g", "gs", "s", "war"]


def safe_divide(numerator, denominator):
    """Divide, returning NaN (instead of inf or an error) wherever the denominator is zero."""
    denominator = pd.Series(denominator).astype(float)
    result = pd.Series(numerator, index=denominator.index).astype(float) / denominator.where(denominator > 0)
    return result.replace([np.inf, -np.inf], np.nan)


def filter_major_overall(stats):
    """Keep only major league, full-season rows of a career stats table."""
    return stats[(stats["level_id"] == MAJOR_LEVEL) & (stats["split_id"] == OVERALL_SPLIT)]


def aggregate_stints(stats, counting, weight):
    """Combine a player's separate stints in one season into a single row.

    Counting stats are summed. The season is credited to the team where he played the most
    (largest `weight`), which is how a mid-season trade is assigned to one team.
    """
    ordered = stats.sort_values(weight, kind="stable")
    aggregation = {column: "sum" for column in counting}
    aggregation["team_id"] = "last"
    return ordered.groupby(["player_id", "year"], as_index=False).agg(aggregation)


def add_ops(batting):
    """Add on-base, slugging and OPS columns computed from the summed counting stats."""
    batting = batting.copy()
    total_bases = batting["h"] + batting["d"] + 2 * batting["t"] + 3 * batting["hr"]
    batting["obp"] = safe_divide(batting["h"] + batting["bb"] + batting["hp"],
                                 batting["ab"] + batting["bb"] + batting["hp"] + batting["sf"])
    batting["slg"] = safe_divide(total_bases, batting["ab"])
    batting["ops"] = batting["obp"] + batting["slg"]
    return batting


def clean_batting(raw):
    """One row per hitter per season (major league only) with OPS added."""
    major = filter_major_overall(raw)
    batting = aggregate_stints(major, BATTING_COUNTING, weight="pa")
    return add_ops(batting)


def clean_pitching(raw, starter_share=0.5):
    """One row per pitcher per season (major league only) with innings, ERA and role added.

    A pitcher is a "starter" if at least `starter_share` of his games were starts.
    """
    major = filter_major_overall(raw)
    pitching = aggregate_stints(major, PITCHING_COUNTING, weight="outs")
    pitching["ip"] = pitching["outs"] / 3
    pitching["era"] = safe_divide(pitching["er"] * 27, pitching["outs"])
    start_share = safe_divide(pitching["gs"], pitching["g"])
    pitching["role"] = np.where(start_share >= starter_share, "starter", "reliever")
    return pitching


def clean_players(raw):
    """One row per player with a full name, a real birth date and a readable position."""
    players = raw[["player_id", "team_id", "league_id", "position", "age"]].copy()
    players = players.rename(columns={"team_id": "current_team_id", "league_id": "current_league_id"})
    first = raw["first_name"].fillna("").str.strip()
    last = raw["last_name"].fillna("").str.strip()
    players["name"] = (first + " " + last).str.strip()
    players["birth_date"] = pd.to_datetime(raw["date_of_birth"], format="%Y-%m-%d", errors="coerce")
    players["pos_label"] = players["position"].map(POSITIONS).fillna("?")
    return players


def clean_teams(raw):
    """The major league teams only (no minor league clubs or all-star squads)."""
    teams = raw[(raw["level"] == MAJOR_LEVEL) & (raw["allstar_team"] == 0)].copy()
    teams["team"] = (teams["name"].str.strip() + " " + teams["nickname"].str.strip()).str.strip()
    return teams[["team_id", "team", "abbr", "league_id", "sub_league_id", "division_id"]].reset_index(drop=True)


def clean_contracts(raw):
    """One row per player with a current major league contract and the season it ends.

    A contract signed for `years` years in `season_year` runs through
    season_year + years - 1. Free agents and minor leaguers (no major contract) are dropped.
    """
    contracts = raw[(raw["is_major"] == 1) & (raw["years"] > 0) & (raw["season_year"] > 0)].copy()
    contracts["last_year"] = contracts["season_year"] + contracts["years"] - 1
    latest = contracts.groupby("player_id", as_index=False)["last_year"].max()
    return latest


def _clean_ratings(raw, prefix, names):
    """Keep player_id plus the chosen ratings, renamed from 'batting_ratings_overall_x' to 'x'."""
    columns = {f"{prefix}{name}": name for name in names}
    return raw[["player_id", *columns]].rename(columns=columns)


def clean_hitter_ratings(raw, names):
    """Hitter ratings (such as contact, power) from the players_batting table."""
    return _clean_ratings(raw, "batting_ratings_overall_", names)


def clean_pitcher_ratings(raw, names):
    """Pitcher ratings (such as stuff, control) from the players_pitching table."""
    return _clean_ratings(raw, "pitching_ratings_overall_", names)


def clean_standings(raw):
    """Team records by season, with the division finish named clearly."""
    standings = raw[["team_id", "year", "g", "w", "l", "pos", "pct"]].copy()
    return standings.rename(columns={"pos": "division_rank"})
