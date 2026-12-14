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

PITCHER_CODE = 1      # fielding / player position code for a pitcher
STARTER_ROLE = 11     # players.role value for a starting pitcher (12 = reliever, 13 = closer)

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
    players = raw[["player_id", "team_id", "league_id", "position", "role", "age", "organization_id", "free_agent",
                   "retired"]].copy()
    players = players.rename(columns={"team_id": "current_team_id", "league_id": "current_league_id",
                                      "role": "player_role", "organization_id": "org_id"})
    first = raw["first_name"].fillna("").str.strip()
    last = raw["last_name"].fillna("").str.strip()
    players["name"] = (first + " " + last).str.strip()
    players["birth_date"] = pd.to_datetime(raw["date_of_birth"], format="%Y-%m-%d", errors="coerce")
    players["pos_label"] = players["position"].map(POSITIONS).fillna("?")
    # The spot a player is built for: his fielding position, or SP / RP for pitchers.
    players["slot"] = players["pos_label"].where(players["pos_label"] != "P",
                                                 np.where(players["player_role"] == STARTER_ROLE, "SP", "RP"))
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


def clean_salaries(raw, season):
    """Each player's salary for `season` and the last season of his contract.

    OOTP stores a contract as salary0, salary1, ... for the seasons from season_year on,
    so the salary for `season` is column salary{season - season_year}. Players with no
    contract covering `season` are left out.
    """
    contracts = raw[(raw["years"] > 0) & (raw["season_year"] > 0)].copy()
    index = season - contracts["season_year"]
    covered = (index >= 0) & (index < contracts["years"])
    contracts, index = contracts[covered], index[covered]
    salary_columns = [f"salary{number}" for number in range(15) if f"salary{number}" in contracts.columns]
    salaries = contracts[salary_columns].to_numpy()
    rows = np.arange(len(contracts))
    contracts["salary"] = salaries[rows, index.clip(upper=len(salary_columns) - 1).to_numpy()].astype(float)
    contracts["last_year"] = contracts["season_year"] + contracts["years"] - 1
    contracts = contracts.sort_values("is_major").drop_duplicates("player_id", keep="last")
    return contracts[["player_id", "salary", "last_year"]].reset_index(drop=True)


def clean_fielding(raw):
    """Games played at each fielding position, one row per player, season, team and position.

    Major league rows only. (Fielding stats have no splits, so the split column is 0 here,
    unlike batting and pitching where 1 means the full season.) Pitchers are left out: a
    pitcher's "position" is just 1, and his work is in the pitching table.
    """
    major = raw[(raw["level_id"] == MAJOR_LEVEL) & (raw["position"] != PITCHER_CODE)]
    fielding = major.groupby(["player_id", "year", "team_id", "position"], as_index=False)[["g", "gs", "ip"]].sum()
    fielding["pos_label"] = fielding["position"].map(POSITIONS).fillna("?")
    return fielding


def clean_service(raw):
    """Major league service time (whole years) for every player."""
    return raw[["player_id", "mlb_service_years"]].drop_duplicates("player_id").reset_index(drop=True)


def clean_value(raw):
    """OOTP's own overall and potential ratings (1-10 scale), one row per player."""
    return raw[["player_id", "oa_rating", "pot_rating"]].drop_duplicates("player_id").reset_index(drop=True)


def clean_league_rules(raw, league_id):
    """The rules of the major league as a plain dict.

    Keys: fa_years (service years to reach free agency), arbitration_years (service years
    to reach arbitration), games (games per team in a season), minimum_salary.
    """
    row = raw[raw["league_id"] == league_id]
    if row.empty:
        raise ValueError(f"leagues.csv has no league {league_id}")
    row = row.iloc[0]
    return {"fa_years": int(row["rules_fa_minimum_years"]),
            "arbitration_years": int(row["rules_salary_arbitration_minimum_years"]),
            "games": int(row["rules_schedule_games_per_team"]), "minimum_salary": int(row["rules_minimum_salary"])}


def team_levels(raw):
    """Every real club (major and minor league), with its level and abbreviation."""
    clubs = raw[raw["allstar_team"] == 0]
    return clubs[["team_id", "abbr", "level"]].reset_index(drop=True)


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
