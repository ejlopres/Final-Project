"""Looking ahead: what each player is worth, which young players are coming, and what each team should do.

Three tables come out of here for the dashboard's "The Future" tab:

  player_value  every major leaguer's WAR, salary and value (WAR x dollars_per_war)
  prospects     young players whose potential ratings are well above their current ratings,
                with the spot they are built for and who holds that spot today
  moves         suggested moves for every team: who to offload, who to trade for, which
                free agents to chase, and which prospects to plan around

A player's "now" and "potential" scores are OOTP's own overall and potential ratings on the
1-10 scale (players_value.csv). Service time and the league's free agency rules decide who can
actually leave. All thresholds come from the `future` section of config/rules.yaml.
"""
import pandas as pd

from transform import HITTER_SLOTS

LEVEL_NAMES = {1: "MLB", 2: "AAA", 3: "AA", 4: "A", 5: "Short A", 6: "Rookie"}

VALUE_COLUMNS = ["player_id", "name", "team_id", "abbr", "kind", "slot", "age", "war", "salary", "value", "surplus",
                 "last_year", "service", "control"]
PROSPECT_COLUMNS = ["team_id", "abbr", "player_id", "name", "age", "level", "slot", "now", "potential", "room", "eta",
                    "incumbent", "incumbent_age", "incumbent_war", "incumbent_now", "incumbent_until",
                    "incumbent_control", "status", "outlook"]
NEED_COLUMNS = ["team_id", "abbr", "slot", "team_war", "league_median", "gap"]
MOVE_COLUMNS = ["team_id", "abbr", "move", "slot", "player_id", "name", "from_team", "age", "war", "salary",
                "surplus", "last_year", "control", "reason"]

OFFLOAD, TRADE, FREE_AGENT, PROMOTE = "Offload", "Trade target", "Free agent target", "Plan around"
MOVE_ORDER = [OFFLOAD, TRADE, FREE_AGENT, PROMOTE]
PATH_OPEN, UPGRADE, BLOCKED, OPEN_SPOT, STARTING = "Path open", "Upgrade later", "Blocked", "Open spot", "Already there"
READY, SOON, LATER = "Ready now", "1-2 years", "3+ years"


def money(amount):
    """$12.5M style text; 'n/a' when unknown."""
    if pd.isna(amount):
        return "n/a"
    return f"-${abs(amount) / 1e6:.1f}M" if amount < 0 else f"${amount / 1e6:.1f}M"


def _season_players(seasons, season):
    """One row per player for `season`: hitters at a field position and real pitchers only."""
    year = seasons[seasons["year"] == season]
    keep = ((year["kind"] == "hitter") & year["slot"].isin(HITTER_SLOTS)) | (
        (year["kind"] == "pitcher") & (year["pos_label"] == "P"))
    return year[keep].sort_values("war", ascending=False).drop_duplicates("player_id")


def control_text(last_year, service, season, rules):
    """Where a player's contract stands: signed through a year, or what happens when it ends.

    `rules` is the league rules dict (fa_years, arbitration_years). A contract that ends this
    season means free agency for a player with enough service, otherwise the team keeps control
    (through arbitration if he has the service for it).
    """
    if pd.isna(last_year):
        return "No contract"
    if last_year > season:
        return f"Signed through {int(last_year)}"
    if pd.notna(service) and service >= rules["fa_years"]:
        return "Free agent after the season"
    if pd.notna(service) and service >= rules["arbitration_years"]:
        return "Team control (arbitration)"
    return "Team control (pre-arbitration)"


def can_leave(last_year, service, season, rules):
    """True if his contract ends this season and he has the service to become a free agent."""
    return bool(pd.notna(last_year) and last_year <= season and pd.notna(service) and service >= rules["fa_years"])


def player_value(seasons, salaries, season, dollars_per_war, rules):
    """WAR, salary, dollar value and contract status for every player who played in `season`.

    value = WAR x dollars_per_war; surplus = value - salary (positive means a bargain).
    `salaries` has player_id, salary, last_year and mlb_service_years. Players without a
    contract in the export get an empty salary and surplus.
    """
    year = _season_players(seasons, season).merge(salaries, on="player_id", how="left")
    year = year.rename(columns={"mlb_service_years": "service"})
    year["value"] = year["war"] * dollars_per_war
    year["surplus"] = year["value"] - year["salary"]
    year["control"] = [control_text(last_year, service, season, rules)
                       for last_year, service in zip(year["last_year"], year["service"])]
    return year[VALUE_COLUMNS].sort_values("surplus", ascending=False, ignore_index=True)


def player_scores(players, value):
    """Add OOTP's overall ("now") and potential ratings (1-10) to each player."""
    merged = players.merge(value.rename(columns={"oa_rating": "now", "pot_rating": "potential"}), on="player_id",
                           how="left")
    return merged


def readiness(now, ready_rating):
    """A rough arrival estimate from the current rating: ready, close (within 1.5 points), or a long way off."""
    if now >= ready_rating:
        return READY
    return SOON if now >= ready_rating - 1.5 else LATER


def _level(row, levels, played):
    """'MLB', 'AAA (COL)' and so on for where the player is right now.

    Players on the major league club's books who did not play in the majors this season
    are 'Org reserve' (the export does not say exactly where they are).
    """
    if row["current_team_id"] == row["org_id"]:
        return "MLB" if row["player_id"] in played else "Org reserve"
    club = levels.get(row["current_team_id"])
    if club is None:
        return "Org reserve"
    level, abbr = club
    return f"{LEVEL_NAMES.get(level, 'Minors')} ({abbr})"


def _incumbent(prospect, depth):
    """The player whose spot this prospect would take: the starter at his position, or the
    weakest member (by WAR) of the rotation or bullpen. None if the team has nobody there."""
    spot = depth[(depth["team_id"] == prospect["org_id"]) & (depth["slot"] == prospect["slot"])]
    if spot.empty:
        return None
    if prospect["player_id"] in set(spot["player_id"]):
        return "self"
    return spot.sort_values("war").iloc[0]


def _outlook(prospect, incumbent, scores, control, weak_war, blocker_age):
    """Status and a plain-English outlook for one prospect."""
    if incumbent is None:
        return {"status": OPEN_SPOT, "outlook": f"Nobody holds {prospect['slot']} - an open spot when he is ready"}
    if isinstance(incumbent, str):
        where = {"SP": "in the rotation", "RP": "in the bullpen"}.get(prospect["slot"], f"the starting {prospect['slot']}")
        return {"status": STARTING, "outlook": f"Already {where} and still improving"}
    now = scores.get(incumbent["player_id"], float("nan"))
    until, status = control.get(incumbent["player_id"], (float("nan"), "No contract"))
    signed = status[0].lower() + status[1:]
    info = {"incumbent": incumbent["name"], "incumbent_age": incumbent["age"], "incumbent_war": incumbent["war"],
            "incumbent_now": now, "incumbent_until": until, "incumbent_control": status}
    better = pd.isna(now) or prospect["potential"] > now
    in_the_way = incumbent["age"] >= blocker_age or incumbent["war"] < weak_war
    who = f"{incumbent['name']} ({int(incumbent['age'])}, {incumbent['war']:.1f} WAR, {signed})"
    if better and in_the_way and prospect["eta"] != LATER:
        info.update(status=PATH_OPEN, outlook=f"{who} is in the way - consider moving on to make room")
    elif better:
        info.update(status=UPGRADE, outlook=f"Should pass {who} in time - plan the hand-off")
    else:
        info.update(status=BLOCKED, outlook=f"Blocked by {who} - a trade chip or a position change")
    return info


def prospects(players, value, depth, controls, levels, teams, played, config):
    """Young players in each organization with real room to grow, and the spot they are coming for.

    A prospect is `prospect_max_age` or younger, has an OOTP potential rating of at least
    `prospect_min_potential`, and potential at least `prospect_min_gap` above his rating now.
    `controls` is {player_id: (last contract year, contract status text)}.
    Free agents are left out (they belong to no team); they appear as free agent targets.
    `played` is the set of player_ids who played in the majors this season. `eta` is a rough
    arrival estimate from the now score (see readiness); only a prospect who is ready now or
    within 1-2 years marks an incumbent as "in the way".
    """
    settings = config["future"]
    scored = player_scores(players, value)
    young = scored[(scored["org_id"].isin(teams["team_id"])) & (scored["retired"] == 0)
                   & (scored["age"] <= settings["prospect_max_age"])
                   & (scored["potential"] >= settings["prospect_min_potential"])
                   & (scored["potential"] - scored["now"] >= settings["prospect_min_gap"])].copy()
    if young.empty:
        return pd.DataFrame(columns=PROSPECT_COLUMNS)
    now_scores = dict(zip(scored["player_id"], scored["now"]))
    club_levels = {row.team_id: (row.level, row.abbr) for row in levels.itertuples()}
    rows = []
    for _, prospect in young.iterrows():
        row = {"team_id": prospect["org_id"], "player_id": prospect["player_id"], "name": prospect["name"],
               "age": prospect["age"], "level": _level(prospect, club_levels, played), "slot": prospect["slot"],
               "now": prospect["now"], "potential": prospect["potential"],
               "eta": readiness(prospect["now"], settings["ready_rating"])}
        prospect = prospect.copy()
        prospect["eta"] = row["eta"]
        row.update(_outlook(prospect, _incumbent(prospect, depth), now_scores, controls,
                            config["weak_position"]["max_war"], settings["blocker_age"]))
        rows.append(row)
    result = pd.DataFrame(rows).merge(teams[["team_id", "abbr"]], on="team_id")
    result["room"] = result["potential"] - result["now"]
    result = result.reindex(columns=PROSPECT_COLUMNS)
    return result.sort_values(["team_id", "potential"], ascending=[True, False], ignore_index=True)


def team_needs(seasons, position_war, teams, season, count):
    """Each team's weakest spots: where its WAR is furthest below the league's median team.

    Field positions use position_war; the rotation (SP) and bullpen (RP) use the WAR of
    the team's starters and relievers. Only spots below the median count, at most `count`.
    """
    field = position_war.rename(columns={"pos_label": "slot"})[["team_id", "slot", "war"]]
    year = seasons[(seasons["year"] == season) & (seasons["kind"] == "pitcher")]
    staff = year.pivot_table(index="team_id", columns="slot", values="war", aggfunc="sum", fill_value=0.0)
    staff = staff.reindex(index=teams["team_id"], columns=["SP", "RP"], fill_value=0.0)
    staff = staff.reset_index().melt(id_vars="team_id", var_name="slot", value_name="war")
    spots = pd.concat([field, staff], ignore_index=True).rename(columns={"war": "team_war"})
    spots["league_median"] = spots.groupby("slot")["team_war"].transform("median")
    spots["gap"] = spots["team_war"] - spots["league_median"]
    needs = spots[spots["gap"] < 0].sort_values("gap").groupby("team_id").head(count)
    needs = needs.merge(teams[["team_id", "abbr"]], on="team_id")
    return needs.sort_values(["team_id", "gap"], ignore_index=True)[NEED_COLUMNS]


def _move(team, move, slot, player, from_team, reason):
    """One row of the moves table."""
    return {"team_id": team["team_id"], "abbr": team["abbr"], "move": move, "slot": slot,
            "player_id": player.get("player_id"), "name": player.get("name"), "from_team": from_team,
            "age": player.get("age"), "war": player.get("war"), "salary": player.get("salary"),
            "surplus": player.get("surplus"), "last_year": player.get("last_year"), "control": player.get("control"),
            "reason": reason}


def _offloads(team, values, team_prospects, season, config):
    """Players this team could move: overpaid beyond this season, old and unproductive, or blocking a prospect."""
    settings = config["future"]
    mine = values[values["team_id"] == team["team_id"]]
    blocking = team_prospects[team_prospects["status"] == PATH_OPEN]
    rows = []
    for _, player in mine.iterrows():
        reasons = []
        if (pd.notna(player["surplus"]) and player["surplus"] <= -settings["offload_overpay"]
                and player["last_year"] > season):
            reasons.append(f"paid {money(player['salary'])} for {player['war']:.1f} WAR "
                           f"({money(player['surplus'])} of value), {player['control'][0].lower()}{player['control'][1:]}")
        if player["age"] >= config["aging_core"]["age"] and player["war"] < config["weak_position"]["max_war"]:
            reasons.append(f"age {int(player['age'])} with only {player['war']:.1f} WAR")
        blocked = blocking[blocking["incumbent"] == player["name"]]
        if not blocked.empty:
            reasons.append("blocking " + ", ".join(f"{row['name']} ({int(row['age'])})" for _, row in blocked.iterrows()))
        if reasons:
            text = "; ".join(reasons)
            rows.append(_move(team, OFFLOAD, player["slot"], player, team["abbr"], text[0].upper() + text[1:]))
    return sorted(rows, key=lambda row: row["surplus"] if pd.notna(row["surplus"]) else 0)


def _trade_targets(team, need, values, records, config):
    """Productive, good-value players at a needed spot on other teams, likely sellers first.

    A player who can leave in free agency after the season is a rental, so players the buyer
    would keep come before rentals.
    """
    settings = config["future"]
    pool = values[(values["team_id"] != team["team_id"]) & (values["slot"] == need["slot"])
                  & (values["war"] >= settings["trade_min_war"])].copy()
    # Losing teams are the likely sellers, so their players come first; then players the buyer keeps;
    # then the best value for money.
    pool["contender"] = pool["team_id"].map(lambda team_id: team_id in records and records[team_id]["pct"] >= 0.5)
    pool["rental"] = pool["control"] == "Free agent after the season"
    pool = pool.sort_values(["contender", "rental", "surplus"], ascending=[True, True, False], na_position="last")
    pool = pool.head(settings["suggestions"])
    rows = []
    for _, player in pool.iterrows():
        record = records.get(player["team_id"])
        reason = f"{player['war']:.1f} WAR on {money(player['salary'])}"
        if record is not None:
            reason += f"; {player['abbr']} went {int(record['w'])}-{int(record['l'])}"
            reason += " (likely seller)" if record["pct"] < 0.5 else ""
        reason += f"; {player['control'][0].lower()}{player['control'][1:]}"
        reason += " (a rental)" if player["rental"] else ""
        rows.append(_move(team, TRADE, need["slot"], player, player["abbr"], reason))
    return rows


def _free_agent_targets(team, need, values, scored, season, config, rules):
    """Players at a needed spot who can leave their team in free agency, or are free agents right now.

    Leaving: his contract ends this season and he has the service time to become a free agent.
    Free agents now: unsigned, not retired, with an overall rating of at least fa_min_rating.
    """
    settings = config["future"]
    leaving = values[(values["team_id"] != team["team_id"]) & (values["slot"] == need["slot"]) & (values["war"] > 0)]
    leaving = leaving[[can_leave(last, service, season, rules)
                       for last, service in zip(leaving["last_year"], leaving["service"])]]
    rows = [_move(team, FREE_AGENT, need["slot"], player, player["abbr"],
                  f"Contract ends after {season} and he has {int(player['service'])} years of service, so he can "
                  f"leave. {player['war']:.1f} WAR this season")
            for _, player in leaving.sort_values("war", ascending=False).iterrows()]
    known_war = values.drop_duplicates("player_id").set_index("player_id")["war"]
    available = scored[(scored["free_agent"] == 1) & (scored["retired"] == 0) & (scored["slot"] == need["slot"])
                       & (scored["now"] >= settings["fa_min_rating"])].sort_values("now", ascending=False)
    for _, player in available.iterrows():
        details = {"player_id": player["player_id"], "name": player["name"], "age": player["age"],
                   "war": known_war.get(player["player_id"]), "control": "Free agent now"}
        rows.append(_move(team, FREE_AGENT, need["slot"], details, "Free agent now",
                          f"Unsigned; overall rating {player['now']:.0f}, potential {player['potential']:.0f}"))
    return rows[:settings["suggestions"]]


def _plan_around(team, need, team_prospects):
    """The team's best prospect for a needed spot, if his potential beats the current holder."""
    options = team_prospects[(team_prospects["slot"] == need["slot"]) & (team_prospects["status"] != BLOCKED)]
    if options.empty:
        return []
    prospect = options.iloc[0]
    details = {"player_id": prospect["player_id"], "name": prospect["name"], "age": prospect["age"]}
    return [_move(team, PROMOTE, need["slot"], details, prospect["level"],
                  f"Potential {prospect['potential']:.1f}, now {prospect['now']:.1f} ({prospect['eta'].lower()})"
                  + (f"; would take over from {prospect['incumbent']}" if pd.notna(prospect["incumbent"]) else ""))]


def suggested_moves(values, prospect_table, needs, scored, team_summary, teams, season, config, rules):
    """Suggested moves for every team: offload, trade targets, free agent targets and prospects to plan around.

    Targets are found for each of the team's needs (team_needs). `rules` is the league rules dict
    (see clean.clean_league_rules). Every suggestion carries a reason, so the user can judge it.
    These are starting points, not orders.
    """
    records = {row["team_id"]: row for _, row in team_summary.iterrows()}
    rows = []
    for _, team in teams.iterrows():
        team_prospects = prospect_table[prospect_table["team_id"] == team["team_id"]]
        rows.extend(_offloads(team, values, team_prospects, season, config))
        for _, need in needs[needs["team_id"] == team["team_id"]].iterrows():
            rows.extend(_trade_targets(team, need, values, records, config))
            rows.extend(_free_agent_targets(team, need, values, scored, season, config, rules))
            rows.extend(_plan_around(team, need, team_prospects))
    if not rows:
        return pd.DataFrame(columns=MOVE_COLUMNS)
    moves = pd.DataFrame(rows, columns=MOVE_COLUMNS)
    moves["move_order"] = moves["move"].map({move: index for index, move in enumerate(MOVE_ORDER)})
    moves = moves.sort_values(["team_id", "move_order"], kind="stable").drop(columns="move_order")
    moves["player_id"] = moves["player_id"].astype("Int64")
    return moves.reset_index(drop=True)
