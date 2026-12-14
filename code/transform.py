"""Combine the cleaned tables into the analysis tables the rules and dashboard use.

Techniques used here: concat (hitters + pitchers stacked into one table), merge (adding
names and teams), groupby (team totals), pivot and melt (position WAR and rating changes),
and year-over-year comparison within a single export.
"""
import pandas as pd

from clean import safe_divide

# Positions that a team has to fill in the field. Pitchers are judged separately (rule 5).
FIELD_POSITIONS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF"]
# The designated hitter is a lineup spot too. A hitter is a DH when he batted in more games than
# he fielded (see hitter_slots), so the spot is only used in leagues that actually have a DH.
DH = "DH"
HITTER_SLOTS = FIELD_POSITIONS + [DH]

SEASON_COLUMNS = ["player_id", "name", "year", "team_id", "team", "abbr", "kind", "pos_label", "slot", "role", "age",
                  "g", "gs", "pa", "ip", "war", "ops", "era", "qualified"]

# How the season tables are grouped and ordered, the way Baseball-Reference lists a roster.
SLOT_ORDER = HITTER_SLOTS + ["SP", "RP"]
GROUPS = {"hitter": "Position players", "SP": "Starting pitchers", "RP": "Relievers"}


def hitter_slots(batting, fielding):
    """Where each hitter played in each season: the spot with the most games.

    `fielding` is the cleaned fielding table (games at each position). A player's games at
    each position are added across teams. His DH games are the games he batted in minus
    the games he fielded (a hitter who rarely fielded is a DH). The slot is whichever of
    those is largest. Returns player_id, year, slot and slot_games, plus dh_games.
    """
    fielded = fielding.groupby(["player_id", "year", "pos_label"], as_index=False)["g"].sum()
    fielded = fielded.rename(columns={"pos_label": "slot"})
    total = fielded.groupby(["player_id", "year"], as_index=False)["g"].sum().rename(columns={"g": "field_g"})
    seasons = batting[["player_id", "year", "g"]].merge(total, on=["player_id", "year"], how="left")
    seasons["dh_games"] = (seasons["g"] - seasons["field_g"].fillna(0)).clip(lower=0)
    dh = seasons[seasons["dh_games"] > 0].assign(slot=DH, g=lambda frame: frame["dh_games"])
    options = pd.concat([fielded, dh[["player_id", "year", "slot", "g"]]], ignore_index=True)
    best = options.sort_values(["g", "slot"], ascending=[False, True]).drop_duplicates(["player_id", "year"])
    best = best.rename(columns={"g": "slot_games"})
    return best.merge(seasons[["player_id", "year", "dh_games"]], on=["player_id", "year"], how="left")[
        ["player_id", "year", "slot", "slot_games", "dh_games"]]


def build_player_seasons(batting, pitching, players, teams, config, fielding=None):
    """Stack every hitter season and pitcher season into one table, one row per player per season.

    Rows get the player's name, age and position, and the team's name. `qualified` marks
    seasons with enough playing time (config min_pa / min_ip) to be compared fairly.
    Age is the player's age at the time of the export, so it is only meaningful for the
    latest season. `slot` is the spot he filled that season: for hitters the position (or DH)
    where he played the most games, taken from `fielding` when it is given and otherwise
    from his listed position; for pitchers SP or RP.
    """
    hitters = batting[["player_id", "year", "team_id", "g", "pa", "war", "ops"]].copy()
    hitters["kind"] = "hitter"
    hitters["role"] = "hitter"
    hitters["qualified"] = hitters["pa"] >= config["min_pa"]

    pitchers = pitching[["player_id", "year", "team_id", "g", "gs", "ip", "war", "era", "role"]].copy()
    pitchers["kind"] = "pitcher"
    pitchers["qualified"] = pitchers["ip"] >= config["min_ip"]

    seasons = pd.concat([hitters, pitchers], ignore_index=True)
    seasons = seasons.merge(players[["player_id", "name", "age", "pos_label"]], on="player_id", how="left")
    seasons = seasons.merge(teams[["team_id", "team", "abbr"]], on="team_id", how="inner")
    missing_name = seasons["name"].isna()
    seasons.loc[missing_name, "name"] = "Player " + seasons.loc[missing_name, "player_id"].astype(str)
    seasons["pos_label"] = seasons["pos_label"].fillna("?")
    # Hitters fill the spot where they played most; pitchers are SP or RP by how they were used that season.
    slot = seasons["pos_label"]
    if fielding is not None:
        played = hitter_slots(batting, fielding).rename(columns={"slot": "played_slot"})
        seasons = seasons.merge(played[["player_id", "year", "played_slot"]], on=["player_id", "year"], how="left")
        slot = seasons["played_slot"].where(seasons["played_slot"].notna() & (seasons["pos_label"] != "P"),
                                            seasons["pos_label"])
        seasons = seasons.drop(columns="played_slot")
    seasons["slot"] = slot.where(seasons["kind"] == "hitter", seasons["role"].map({"starter": "SP", "reliever": "RP"}))
    return seasons[SEASON_COLUMNS].sort_values(["year", "team_id", "war"], ascending=[True, True, False],
                                               ignore_index=True)


def rank_within_team(frame):
    """Add team_rank: 1 for the team's highest-WAR player in `frame`, 2 for the next, and so on."""
    frame = frame.copy()
    frame["team_rank"] = frame.groupby("team_id")["war"].rank(ascending=False, method="first").astype(int)
    return frame


def season_performers(seasons, season):
    """Qualified players of one season, ranked by WAR within their own team."""
    chosen = seasons[(seasons["year"] == season) & seasons["qualified"]]
    return rank_within_team(chosen).sort_values(["team_id", "team_rank"], ignore_index=True)


def top_performers(seasons, season, n):
    """The league's `n` best qualified players of a season by WAR."""
    chosen = seasons[(seasons["year"] == season) & seasons["qualified"]]
    return chosen.sort_values("war", ascending=False).head(n).reset_index(drop=True)


def year_over_year(seasons, season):
    """Compare each qualified player's season with the season before.

    Only players who qualified in BOTH seasons are included, so a part-time year cannot
    look like a collapse. Hitters get an OPS change and pitchers get an ERA change.
    Everything comes from one export, because the career tables hold every season.
    """
    now = seasons[(seasons["year"] == season) & seasons["qualified"]]
    before = seasons[(seasons["year"] == season - 1) & seasons["qualified"]]
    before = before[["player_id", "kind", "war", "ops", "era"]]
    merged = now.merge(before, on=["player_id", "kind"], suffixes=("", "_prev"))
    merged["war_change"] = merged["war"] - merged["war_prev"]
    merged["ops_change"] = merged["ops"] - merged["ops_prev"]
    merged["era_change"] = merged["era"] - merged["era_prev"]
    columns = ["player_id", "name", "team_id", "team", "abbr", "kind", "pos_label", "war_prev", "war", "war_change",
               "ops_prev", "ops", "ops_change", "era_prev", "era", "era_change"]
    return merged[columns].reset_index(drop=True)


def team_position_war(seasons, teams, season):
    """Total WAR each team got from its hitters at each lineup spot (by where they played most).

    Every team gets a row for every spot; a spot nobody filled counts as 0 WAR. DH is
    included only if some hitter that season was a DH (so a league without the DH has none).
    """
    hitters = seasons[(seasons["year"] == season) & (seasons["kind"] == "hitter")
                      & seasons["slot"].isin(HITTER_SLOTS)]
    spots = FIELD_POSITIONS + ([DH] if (hitters["slot"] == DH).any() else [])
    wide = hitters.pivot_table(index="team_id", columns="slot", values="war", aggfunc="sum", fill_value=0.0)
    wide = wide.reindex(index=teams["team_id"], columns=spots, fill_value=0.0)
    long = wide.reset_index().melt(id_vars="team_id", var_name="pos_label", value_name="war")
    return long.sort_values(["team_id", "pos_label"], ignore_index=True)


def pitching_by_role(pitching, teams, season):
    """Each team's ERA as a group of starters and as a group of relievers, next to the league's.

    ERA is computed from summed earned runs and outs, so it is weighted by innings.
    """
    year = pitching[pitching["year"] == season].merge(teams[["team_id"]], on="team_id")
    by_team = year.groupby(["team_id", "role"], as_index=False)[["er", "outs"]].sum()
    by_team["era"] = safe_divide(by_team["er"] * 27, by_team["outs"])
    league = year.groupby("role", as_index=False)[["er", "outs"]].sum()
    league["league_era"] = safe_divide(league["er"] * 27, league["outs"])
    result = by_team.merge(league[["role", "league_era"]], on="role")
    result["gap"] = result["era"] - result["league_era"]
    return result[["team_id", "role", "outs", "era", "league_era", "gap"]].sort_values(["team_id", "role"],
                                                                                     ignore_index=True)


def ratings_long(hitters_by_season, pitchers_by_season):
    """Melt each season's wide ratings tables into one long table.

    Both arguments are {season: DataFrame}. The result has one row per player, rating and
    season: player_id, rating, value, kind, season.
    """
    parts = []
    for kind, by_season in (("hitter", hitters_by_season), ("pitcher", pitchers_by_season)):
        for season, frame in by_season.items():
            part = frame.melt(id_vars="player_id", var_name="rating", value_name="value")
            part["kind"] = kind
            part["season"] = season
            parts.append(part)
    if not parts:
        return pd.DataFrame(columns=["player_id", "rating", "value", "kind", "season"])
    return pd.concat(parts, ignore_index=True)


RATING_CHANGE_COLUMNS = ["player_id", "kind", "rating", "previous_season", "previous", "current", "change"]


def rating_changes(long_ratings, season):
    """How each rating moved between the previous archived snapshot and `season`'s snapshot.

    The previous snapshot is the latest earlier season in the archive (not necessarily
    season - 1). Players missing from either snapshot are left out. Returns an empty table
    if there is no earlier snapshot.
    """
    earlier = sorted(s for s in long_ratings["season"].unique() if s < season)
    if not earlier or season not in set(long_ratings["season"]):
        return pd.DataFrame(columns=RATING_CHANGE_COLUMNS)
    previous = earlier[-1]
    pair = long_ratings[long_ratings["season"].isin([previous, season])]
    wide = pair.pivot_table(index=["player_id", "kind", "rating"], columns="season", values="value")
    wide = wide.dropna(subset=[previous, season]).reset_index()
    wide.columns.name = None
    wide = wide.rename(columns={previous: "previous", season: "current"})
    wide["previous_season"] = previous
    wide["change"] = wide["current"] - wide["previous"]
    return wide[RATING_CHANGE_COLUMNS]


def attach_contracts(frame, contracts):
    """Add each player's final contract year (last_year); players without a contract get NaN."""
    return frame.merge(contracts[["player_id", "last_year"]], on="player_id", how="left")


def build_team_summary(standings, seasons, teams, season):
    """One row per major league team: record, change in wins, WAR by group and best player."""
    record = standings[standings["year"] == season][["team_id", "w", "l", "pct", "division_rank"]]
    before = standings[standings["year"] == season - 1][["team_id", "w"]].rename(columns={"w": "prev_w"})

    year = seasons[seasons["year"] == season]
    war = year.pivot_table(index="team_id", columns="kind", values="war", aggfunc="sum", fill_value=0.0)
    war = war.reindex(columns=["hitter", "pitcher"], fill_value=0.0)
    war.columns = ["hitter_war", "pitcher_war"]
    war["team_war"] = war["hitter_war"] + war["pitcher_war"]
    war = war.reset_index()

    best = (year[year["qualified"]].sort_values("war", ascending=False).drop_duplicates("team_id")
            [["team_id", "name", "war"]].rename(columns={"name": "best_player", "war": "best_war"}))

    summary = (teams[["team_id", "team", "abbr"]].merge(record, on="team_id", how="left")
               .merge(before, on="team_id", how="left").merge(war, on="team_id", how="left")
               .merge(best, on="team_id", how="left"))
    summary["season"] = season
    summary["win_change"] = summary["w"] - summary["prev_w"]
    return summary


DEPTH_COLUMNS = ["team_id", "abbr", "slot", "rank", "player_id", "name", "pos_label", "age", "slot_g", "g", "gs",
                 "pa", "ip", "war", "ops", "era"]


def _lineup_assignments(fielding, batting_slots, season, team_ids):
    """For each team, who played the most games at each lineup spot.

    Candidates are every player's games at each position for that team (from the fielding
    table) plus each hitter's DH games. Spots are filled from the most games down, and a
    player takes at most one spot per team, so one versatile player cannot hold two.
    Returns team_id, slot, player_id and slot_g (games at that spot).
    """
    year = fielding[(fielding["year"] == season) & fielding["team_id"].isin(team_ids)
                    & fielding["pos_label"].isin(FIELD_POSITIONS)]
    options = year[["team_id", "player_id", "pos_label", "g"]].rename(columns={"pos_label": "slot"})
    dh = batting_slots[(batting_slots["year"] == season) & (batting_slots["dh_games"] > 0)
                       & batting_slots["team_id"].isin(team_ids)]
    options = pd.concat([options, dh.assign(slot=DH, g=dh["dh_games"])[["team_id", "player_id", "slot", "g"]]],
                        ignore_index=True)
    taken, placed, rows = set(), set(), []
    for row in options.sort_values(["g", "player_id"], ascending=[False, True]).itertuples():
        if (row.team_id, row.slot) in taken or (row.team_id, row.player_id) in placed:
            continue
        taken.add((row.team_id, row.slot))
        placed.add((row.team_id, row.player_id))
        rows.append((row.team_id, row.slot, row.player_id, row.g))
    return pd.DataFrame(rows, columns=["team_id", "slot", "player_id", "slot_g"])


def depth_chart(seasons, season, fielding, batting, rotation_size=5, bullpen_size=8):
    """Who held down each spot on each team in `season`.

    Lineup: for each position (and DH) the player with the most games there for that team,
    from the fielding table (see _lineup_assignments). Rotation: the `rotation_size` starters
    with the most innings. Bullpen: the `bullpen_size` relievers with the most games.
    `rank` orders pitchers within a spot by WAR. `slot_g` is games at that spot.
    """
    year = seasons[seasons["year"] == season]
    team_ids = set(year["team_id"])
    info = year[(year["kind"] == "hitter") & (year["pos_label"] != "P")].drop_duplicates("player_id")
    batting_slots = hitter_slots(batting, fielding).merge(batting[["player_id", "year", "team_id"]],
                                                          on=["player_id", "year"])
    batting_slots = batting_slots[batting_slots["player_id"].isin(info["player_id"])]   # pitchers who batted are not DHs
    lineup = _lineup_assignments(fielding, batting_slots, season, team_ids)
    hitters = lineup.merge(info.drop(columns=["team_id", "slot", "abbr", "team"]), on="player_id", how="left")
    hitters = hitters.merge(year[["team_id", "abbr"]].drop_duplicates("team_id"), on="team_id").assign(rank=1)
    staffs = []
    for slot, size, playing_time in (("SP", rotation_size, "ip"), ("RP", bullpen_size, "g")):
        group = year[(year["kind"] == "pitcher") & (year["slot"] == slot)]
        group = group.sort_values(playing_time, ascending=False).groupby("team_id").head(size)
        group = group.assign(rank=group.groupby("team_id")["war"].rank(ascending=False, method="first"),
                             slot_g=group["g"])
        staffs.append(group)
    depth = pd.concat([hitters, *staffs], ignore_index=True)
    depth["rank"] = depth["rank"].astype(int)
    depth["slot_order"] = depth["slot"].map({slot: index for index, slot in enumerate(SLOT_ORDER)})
    return depth.sort_values(["team_id", "slot_order", "rank"], ignore_index=True)[DEPTH_COLUMNS]


def roster_change(seasons, season):
    """Every player's `season` next to his season before, grouped like a Baseball-Reference roster.

    Unlike year_over_year (which only keeps regulars, for the rules), this keeps everyone
    who played, so the tables show the whole roster. Pitchers batting and position players
    pitching are left out. Previous-season columns are empty for players who did not play.
    `small_sample` marks players whose season before had less playing time than the
    minimum (so a big change may partly be a bigger role); pa_prev / ip_prev show how much.
    """
    now = seasons[seasons["year"] == season]
    now = now[((now["kind"] == "hitter") & now["slot"].isin(HITTER_SLOTS)) | (now["kind"] == "pitcher")]
    now = now[(now["kind"] == "hitter") | (now["pos_label"] == "P")]
    before = seasons[seasons["year"] == season - 1][["player_id", "kind", "war", "ops", "era", "pa", "ip",
                                                     "qualified"]]
    merged = now.merge(before, on=["player_id", "kind"], how="left", suffixes=("", "_prev"))
    merged["war_change"] = merged["war"] - merged["war_prev"]
    merged["ops_change"] = merged["ops"] - merged["ops_prev"]
    merged["era_change"] = merged["era"] - merged["era_prev"]
    merged["small_sample"] = merged["war_prev"].notna() & ~merged["qualified_prev"].fillna(False).astype(bool)
    merged["group"] = merged["slot"].where(merged["kind"] == "pitcher", "hitter").map(GROUPS)
    merged["slot_order"] = merged["slot"].map({slot: index for index, slot in enumerate(SLOT_ORDER)})
    merged["playing_time"] = merged["pa"].fillna(merged["ip"])
    merged = merged.sort_values(["team_id", "slot_order", "playing_time"], ascending=[True, True, False])
    columns = ["player_id", "name", "team_id", "abbr", "kind", "group", "slot", "age", "g", "gs", "pa", "ip", "ops",
               "ops_prev", "ops_change", "era", "era_prev", "era_change", "war", "war_prev", "war_change", "pa_prev",
               "ip_prev", "small_sample"]
    return merged[columns].reset_index(drop=True)


def ratings_wide(changes, seasons, season):
    """One row per player with every rating's current value and change side by side.

    `changes` is the rating_changes table (long: one row per player and rating). The result
    has the player's group and slot so it can be listed like a roster, plus a `net` column
    (all of his rating changes added up).
    """
    if changes.empty:
        return pd.DataFrame(columns=["player_id", "kind", "name", "abbr", "group", "slot", "age", "net"])
    current = changes.pivot_table(index=["player_id", "kind"], columns="rating", values="current")
    change = changes.pivot_table(index=["player_id", "kind"], columns="rating", values="change")
    wide = current.join(change.add_suffix("_change"))
    wide["net"] = change.sum(axis=1)
    wide = wide.reset_index()
    wide.columns.name = None
    year = seasons[seasons["year"] == season].sort_values("war", ascending=False)
    info = year.drop_duplicates(["player_id", "kind"])[["player_id", "kind", "name", "abbr", "slot", "age", "war"]]
    wide = wide.merge(info, on=["player_id", "kind"])
    wide = wide[(wide["kind"] == "pitcher") | wide["slot"].isin(HITTER_SLOTS)]
    wide["group"] = wide["slot"].where(wide["kind"] == "pitcher", "hitter").map(GROUPS)
    wide["slot_order"] = wide["slot"].map({slot: index for index, slot in enumerate(SLOT_ORDER)})
    return wide.sort_values(["slot_order", "war"], ascending=[True, False], ignore_index=True)
