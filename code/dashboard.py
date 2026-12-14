"""Streamlit dashboard for the end-of-season report.

Run the pipeline first (python code/project.py), then:

    streamlit run code/dashboard.py

Pick a season and a team in the sidebar. The tabs show the team's report card and lineup,
the concerns the six rules flagged (which you can sort into concern levels), how players
changed since last season, how the team compares with the league, and The Future:
prospects, suggested moves and value for money. Everything is read from the files the
pipeline saved in output/ (set OOTP_OUTPUT_DIR to read them from somewhere else).
"""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

import charts
import display
import future
import rules
import store
import transform
from config import PROJECT_ROOT, TIERS

OUTPUT_DIR = Path(os.environ.get("OOTP_OUTPUT_DIR", PROJECT_ROOT / "output"))
TIER_COLORS = {"High": "red", "Medium": "orange", "Low": "blue", "Dismissed": "gray"}


# ----------------------------------------------------------------------- helpers
def page_theme():
    """'dark' or 'light', matching the page so the charts use the right colors.

    A theme set in .streamlit/config.toml (theme.base) wins; otherwise newer Streamlit
    reports the browser's light or dark setting; failing both, light.
    """
    try:
        kind = st.get_option("theme.base")
    except Exception:  # noqa: BLE001 - the option may not exist
        kind = None
    if kind is None:
        try:
            kind = st.context.theme.type
        except Exception:  # noqa: BLE001 - older Streamlit has no st.context.theme
            kind = None
    return "dark" if kind == "dark" else "light"


def ordinal(number):
    """1 -> '1st', 2 -> '2nd', 3 -> '3rd', 4 -> '4th'."""
    number = int(number)
    suffix = "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def describe_rules(config):
    """Plain-English description of each rule, using the thresholds the report was built with."""
    aging, drop, rating = config["aging_core"], config["production_drop"], config["rating_decline"]
    weak, gap, expiring = config["weak_position"], config["pitching_gap"], config["expiring_star"]
    return {
        rules.AGING_CORE: f"One of the team's top {aging['top_n']} players by WAR who is {aging['age']} or older.",
        rules.PRODUCTION_DROP: (f"WAR fell by {drop['war']:g} or more since last season, or OPS fell by "
                                f"{drop['ops']:.3f} or more (hitters), or ERA rose by {drop['era']:g} or more "
                                f"(pitchers). Both seasons need {config['min_pa']}+ plate appearances or "
                                f"{config['min_ip']}+ innings."),
        rules.RATING_DECLINE: (f"A core rating of one of the team's top {rating['top_n']} players fell by "
                               f"{rating['drop']:g} or more since the previous saved season."),
        rules.WEAK_POSITION: (f"The team's WAR at a position is in the league's bottom {weak['quantile']:.0%} "
                              f"and no higher than {weak['max_war']:g}."),
        rules.PITCHING_GAP: f"The rotation's or the bullpen's ERA is {gap['margin']:.2f} or more worse than the league's.",
        rules.EXPIRING_STAR: (f"One of the team's top {expiring['top_n']} players with {expiring['min_war']:g}+ WAR "
                              f"whose contract ends within {expiring['years']} season(s)."),
    }


def show(fig, key):
    """Draw a Plotly figure full width (works on older and newer Streamlit)."""
    try:
        st.plotly_chart(fig, width="stretch", theme=None, key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, theme=None, key=key)


def show_table(frame, **kwargs):
    """Draw a table (or a pandas Styler) full width without row numbers, on older and newer Streamlit.

    Tables up to 30 rows are drawn tall enough to show every row without scrolling.
    """
    rows = len(getattr(frame, "data", frame))
    if rows <= 30 and "height" not in kwargs:
        kwargs["height"] = 35 * (rows + 1) + 3
    try:
        st.dataframe(frame, hide_index=True, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(frame, hide_index=True, use_container_width=True, **kwargs)


def number(fmt, **kwargs):
    """A number column with a printf-style format such as '%.1f' or '$%.1fM'."""
    return st.column_config.NumberColumn(format=fmt, **kwargs)


@st.cache_data(show_spinner=False)
def load_report(out_dir, season, generated_at):
    """Read one season's saved tables. Cached, and refreshed whenever the pipeline writes a new report."""
    return store.load_tables(out_dir, season)


# ------------------------------------------------------------------ team report
def staff_tables(team, depth):
    """The rotation (most innings, listed by WAR) and the bullpen (most games, listed by WAR)."""
    staff = depth[depth["abbr"] == team]
    war_bar = st.column_config.ProgressColumn(
        "WAR", format="%.1f", min_value=min(0.0, float(depth["war"].min())), max_value=float(depth["war"].max()))
    for slot, title, label in (("SP", "Rotation", "SP"), ("RP", "Bullpen", "RP")):
        group = staff[staff["slot"] == slot].sort_values("rank")
        st.markdown(f"**{title}**")
        if group.empty:
            st.caption("Nobody pitched in this role.")
            continue
        table = pd.DataFrame({"": [f"{label}{rank}" for rank in group["rank"]], "Pitcher": group["name"],
                              "Age": group["age"], "G": group["g"], "GS": group["gs"],
                              "IP": group["ip"].map(display.ip_text), "ERA": group["era"], "WAR": group["war"]})
        if slot == "RP":
            table = table.drop(columns="GS")
        show_table(table, column_config={"ERA": number("%.2f"), "WAR": war_bar})


def team_tab(team, tables, season, colors):
    """The lineup on a diamond with the pitching staff below; highlights and top performers beside it."""
    summary, flags = tables["team_summary"], tables["flags"]
    row = summary[summary["abbr"] == team].iloc[0]
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Lineup")
        show(charts.diamond(tables["depth_chart"], team, colors), f"diamond_{team}_{season}")
        st.caption("The player with the most games at each position, from the fielding stats. DH is the player "
                   "with the most games as designated hitter (games batted minus games fielded). Hover a name "
                   "for games, plate appearances and OPS.")
        st.subheader("Pitching staff")
        staff_tables(team, tables["depth_chart"])
        st.caption("Rotation: the five starters with the most innings. Bullpen: the relievers with the most "
                   "games. Both are listed by WAR.")
    with right:
        st.subheader("Highlights")
        st.markdown(f"**Best player:** {row['best_player']} ({row['best_war']:.1f} WAR)")
        mine = tables["roster_change"]
        mine = mine[(mine["abbr"] == team) & mine["war_change"].notna()]
        if mine.empty:
            st.markdown("**Change since last season:** no earlier season to compare with")
        else:
            best, worst = mine.loc[mine["war_change"].idxmax()], mine.loc[mine["war_change"].idxmin()]
            for title, player in (("Biggest improver", best), ("Biggest decline", worst)):
                st.markdown(f"**{title}:** {player['name']} ({player['war_change']:+.1f} WAR)"
                            + display.sample_note(player, season))
        st.subheader("Needs attention")
        counts = flags[flags["abbr"] == team]["rule"].value_counts()
        if counts.empty:
            st.success("No concerns flagged.")
        else:
            for rule in rules.RULE_ORDER:
                if rule in counts:
                    st.markdown(f"- **{rule}:** {counts[rule]}")
            st.caption("See the Concerns tab for who and why.")
        st.subheader("Top performers")
        show(charts.team_top_players(tables["player_seasons"], team, season, colors), f"top_{team}_{season}")


# --------------------------------------------------------------------- concerns
def concern_card(item):
    """One flag drawn as a small card."""
    with st.container(border=True):
        facts = [part for part in (item["slot"] if pd.notna(item["slot"]) else "",
                                   f"age {int(item['age'])}" if pd.notna(item["age"]) else "",
                                   item["playing"] if pd.notna(item["playing"]) else "",
                                   f"{item['war']:.1f} WAR" if pd.notna(item["war"]) else "") if part]
        st.markdown(f"**{item['who']}**" + (f" · {' · '.join(facts)}" if facts else ""))
        st.caption(f"{item['rule']}: {item['detail']}")


def concerns_tab(team, tables, season, config, colors):
    """The team's flags with player details, sorted into concern levels the user can change and save."""
    flags = tables["flags"]
    mine = flags[flags["abbr"] == team]
    st.subheader("Concerns for this team")
    if mine.empty:
        st.success("No concerns flagged for this team.")
    else:
        saved = store.load_tiers(OUTPUT_DIR, season)
        details = display.concern_details(mine, tables["player_seasons"], season, saved, config["concern_tiers"])
        board = st.container()       # filled in after the editor below, so it shows the latest levels
        st.markdown("**Set concern levels**")
        st.caption("Change a level in the first column. Your choices are saved with the report and remembered "
                   "next time. Starting levels come from concern_tiers in config/rules.yaml.")
        edited = st.data_editor(
            details[["tier", "rule", "who", "slot", "age", "playing", "war", "detail"]],
            hide_index=True, key=f"tiers_{season}_{team}",
            disabled=["rule", "who", "slot", "age", "playing", "war", "detail"],
            column_config={"tier": st.column_config.SelectboxColumn("Level", options=TIERS, required=True),
                           "rule": "Rule", "who": "Player", "slot": "Pos", "age": number("%d", label="Age"),
                           "playing": "Playing time", "war": number("%.1f", label="WAR"), "detail": "Why"},
        )
        changed = {key: new for key, old, new in zip(details["key"], details["tier"], edited["tier"]) if old != new}
        details["tier"] = edited["tier"].to_numpy()
        if changed:
            try:
                store.save_tiers(OUTPUT_DIR, season, changed)
            except store.StoreError as error:
                st.warning(f"Your levels apply for now but could not be saved: {error}")
        with board:
            columns = st.columns(3)
            for column, tier in zip(columns, ["High", "Medium", "Low"]):
                group = details[details["tier"] == tier]
                with column:
                    st.markdown(f"#### :{TIER_COLORS[tier]}[{tier}] ({len(group)})")
                    for _, item in group.iterrows():
                        concern_card(item)
            dismissed = details[details["tier"] == "Dismissed"]
            if not dismissed.empty:
                with st.expander(f"Dismissed ({len(dismissed)})"):
                    for _, item in dismissed.iterrows():
                        concern_card(item)
        export = mine.assign(level=details["tier"].to_numpy())
        st.download_button("Download these concerns (CSV)", export[[*rules.FLAG_COLUMNS, "level"]].to_csv(index=False),
                           file_name=f"{team}_{season}_concerns.csv", mime="text/csv")
    st.subheader("League comparison")
    show(charts.flags_by_team(flags, team, colors, rules.RULE_ORDER), f"flags_{team}")
    st.caption("Every team's concerns, stacked by rule. Hover a segment for the count.")
    with st.expander("How the rules work"):
        for rule, text in describe_rules(config).items():
            st.markdown(f"**{rule}** - {text}")


# ----------------------------------------------------------------- year to year
def change_tab(team, tables, season, config, colors):
    """The roster next to last season (by position, then starters and relievers) and rating changes."""
    yoy = tables["year_over_year"]
    st.subheader("Change in WAR since last season")
    show(charts.war_change_bars(tables["roster_change"], team, colors), f"change_{team}_{season}")
    st.caption(f"Every player who played in both {season - 1} and {season}. * marks a small sample last season "
               "(under the playing time minimum), so part of the change is a bigger role.")

    st.subheader(f"Roster: {season} compared with {season - 1}")
    st.caption("Grouped like a Baseball-Reference roster. Green is better than last season, red is worse "
               "(for ERA, lower is better). Blank means he did not play in the majors last season.")
    last = f"WAR {season - 1}"
    formats = {"OPS": display.ops_text, "OPS +/-": "{:+.3f}", "ERA": "{:.2f}", "ERA +/-": "{:+.2f}", "Age": "{:.0f}",
               "WAR": "{:.1f}", last: "{:.1f}", "WAR +/-": "{:+.1f}", "PA": "{:.0f}", "G": "{:.0f}", "GS": "{:.0f}"}
    for group, table in display.roster_tables(tables["roster_change"], team, season).items():
        st.markdown(f"**{group}**")
        if table.empty:
            st.caption("Nobody in this group.")
            continue
        show_table(display.style_table(table, formats, higher_better=["OPS +/-", "WAR +/-"],
                                       lower_better=["ERA +/-"]))

    st.subheader("Rating changes")
    changes = tables["rating_changes"]
    if changes.empty:
        st.info("There is no earlier rating snapshot to compare with. Export and add last season to see rating changes.")
    else:
        previous = int(changes["previous_season"].iloc[0])
        st.caption(f"Each player's ratings now, with the change since the {previous} snapshot "
                   f"(▲ up, ▼ down; the scale is the one in your export).")
        only_changed = st.checkbox("Only players whose ratings changed", key="only_changed")
        wide = transform.ratings_wide(changes, tables["player_seasons"], season)
        for kind, title, names in (("hitter", "Position players", config["rating_decline"]["hitter_ratings"]),
                                   ("pitcher", "Pitchers", config["rating_decline"]["pitcher_ratings"])):
            table = display.ratings_table(wide, team, kind, names, only_changed)
            st.markdown(f"**{title}**")
            if table.empty:
                st.caption("No players to show.")
                continue
            rating_columns = [column for column in table.columns if column not in ("Pos", "Player", "Age")]
            show_table(display.style_table(table, {"Age": "{:.0f}"}, higher_better=rating_columns))

    st.subheader("League-wide movers")
    st.caption(f"Regulars only: players with enough playing time in both {season - 1} and {season}.")
    low, high = st.columns(2)
    columns = {"name": "Player", "abbr": "Team", "war_change": "WAR change"}
    with low:
        st.markdown("**Biggest improvers**")
        show_table(yoy.nlargest(5, "war_change")[list(columns)].rename(columns=columns),
                   column_config={"WAR change": number("%+.1f")})
    with high:
        st.markdown("**Biggest declines**")
        show_table(yoy.nsmallest(5, "war_change")[list(columns)].rename(columns=columns),
                   column_config={"WAR change": number("%+.1f")})


# ----------------------------------------------------------------------- league
def league_tab(team, tables, season, config, colors):
    """How the team compares with the rest of the league."""
    summary = tables["team_summary"].sort_values("w", ascending=False)
    st.subheader("Wins and player production")
    show(charts.team_scatter(summary, team, colors), f"scatter_{team}_{season}")
    st.caption("Teams with more WAR from their players tend to win more. A team far below the pattern had a "
               "record better or worse than its players' numbers suggest.")
    st.subheader("WAR by position")
    show(charts.position_heatmap(tables["position_war"], summary["abbr"].tolist(), team, colors), f"heat_{team}_{season}")
    st.caption("Teams are listed by wins. Green cells beat the league's typical position (the middle color is "
               "the league median), red cells fall short.")
    st.subheader("Pitching compared with the league")
    show(charts.pitching_gap_chart(tables["pitching_roles"], config["pitching_gap"]["margin"], team, colors),
         f"pitch_{team}_{season}")
    st.subheader("Standings and totals")
    table = summary[["team", "w", "l", "pct", "win_change", "hitter_war", "pitcher_war", "flag_count"]]
    show_table(table.rename(columns={"team": "Team", "w": "W", "l": "L", "pct": "Pct", "win_change": "Wins vs last year",
                                     "hitter_war": "Hitter WAR", "pitcher_war": "Pitcher WAR",
                                     "flag_count": "Concerns"}),
               column_config={"Pct": number("%.3f"), "Hitter WAR": number("%.1f"), "Pitcher WAR": number("%.1f")})
    st.subheader("League's best players")
    best = tables["top_performers"][["name", "abbr", "pos_label", "war"]]
    show_table(best.rename(columns={"name": "Player", "abbr": "Team", "pos_label": "Pos", "war": "WAR"}),
               column_config={"WAR": number("%.1f")})


# ------------------------------------------------------------------- the future
def prospects_section(team, tables, config):
    """Young players with room to grow, the spot they are coming for, and who holds it now."""
    settings = config["future"]
    table = tables["prospects"]
    mine = table[table["abbr"] == team]
    st.caption(f"Players {settings['prospect_max_age']} or younger whose OOTP potential rating is at least "
               f"{settings['prospect_min_potential']:g} (1-10 scale) and {settings['prospect_min_gap']:g}+ above "
               f"their overall rating now. A typical MLB regular is about 5. Ready now means an overall rating "
               f"of {settings['ready_rating']:g}+.")
    if mine.empty:
        st.info("No prospects in this organization meet the thresholds.")
    else:
        coming = mine[mine["status"] == future.PATH_OPEN]
        for (slot, incumbent), group in coming.groupby(["slot", "incumbent"], sort=False):
            names = " and ".join(f"{row['name']} ({int(row['age'])}, {row['eta'].lower()})"
                                 for _, row in group.iterrows())
            first = group.iloc[0]
            until = str(first["incumbent_control"]).lower() if pd.notna(first["incumbent_control"]) else "no contract"
            st.warning(f"**Make room at {slot}:** {names} {'is' if len(group) == 1 else 'are'} coming. "
                       f"{incumbent} ({int(first['incumbent_age'])}, {first['incumbent_war']:.1f} WAR, {until}) "
                       "is in the way - consider moving on.")
        view = mine.assign(holder=[display.holder_text(row) for _, row in mine.iterrows()])
        view = view[["name", "age", "slot", "level", "now", "potential", "eta", "status", "holder"]]
        show_table(view.rename(columns={"name": "Player", "age": "Age", "slot": "Pos", "level": "Level", "now": "Now",
                                        "potential": "Potential", "eta": "Arrival", "status": "Status",
                                        "holder": "Spot held by"}),
                   column_config={"Now": number("%.1f"),
                                  "Potential": st.column_config.ProgressColumn("Potential", format="%.1f",
                                                                               min_value=0.0, max_value=10.0)})
        st.caption("Status: Path open = the holder is old or unproductive and the prospect is close, so the spot "
                   "can be cleared. Upgrade later = the prospect should pass the holder in time. Blocked = the "
                   "holder is better. Already there = the prospect holds the spot. Open spot = nobody holds it.")
    with st.expander("The league's top prospects"):
        best = table.sort_values("potential", ascending=False).head(15)
        show_table(best[["name", "abbr", "age", "slot", "level", "now", "potential", "eta"]].rename(columns={
            "name": "Player", "abbr": "Team", "age": "Age", "slot": "Pos", "level": "Level", "now": "Now",
            "potential": "Potential", "eta": "Arrival"}),
            column_config={"Now": number("%.1f"), "Potential": number("%.1f")})


def moves_section(team, tables, season):
    """Suggested moves: who to offload, trade for, sign, and plan around."""
    needs = tables["team_needs"][tables["team_needs"]["abbr"] == team]
    if needs.empty:
        st.success("No spot is below the league's median team, so there are no needs to fill.")
    else:
        text = ", ".join(f"**{need['slot']}** ({need['gap']:+.1f} WAR vs the median team)"
                         for _, need in needs.iterrows())
        st.markdown(f"Biggest needs: {text}")
    moves = tables["moves"][tables["moves"]["abbr"] == team].copy()
    moves["salary"] = display.millions(moves["salary"])
    money = {"Salary": number("$%.1fM"), "WAR": number("%.1f"), "Age": number("%d"), "Through": number("%d")}
    layouts = {
        future.OFFLOAD: ("Players to move on from", {"name": "Player", "slot": "Pos", "age": "Age", "war": "WAR",
                                                     "salary": "Salary", "control": "Contract", "reason": "Why"}),
        future.TRADE: ("Trade targets", {"slot": "Need", "name": "Player", "from_team": "Team", "age": "Age",
                                         "war": "WAR", "salary": "Salary", "control": "Contract", "reason": "Why"}),
        future.FREE_AGENT: ("Free agency targets", {"slot": "Need", "name": "Player", "from_team": "Now with",
                                                    "age": "Age", "war": "WAR", "reason": "Why"}),
        future.PROMOTE: ("Prospects to plan around", {"slot": "Need", "name": "Player", "from_team": "Level",
                                                      "age": "Age", "reason": "Why"}),
    }
    for move, (title, columns) in layouts.items():
        st.markdown(f"**{title}**")
        group = moves[moves["move"] == move]
        if group.empty:
            st.caption("None suggested.")
            continue
        show_table(group[list(columns)].rename(columns=columns), column_config=money)
    rules_row = tables["league_rules"].iloc[0]
    st.caption(f"Suggestions come straight from the numbers: needs are the team's weakest spots compared with "
               f"the league, and targets are ranked by WAR and value for money. A player can leave in free agency "
               f"when his contract ends and he has {int(rules_row['fa_years'])}+ years of MLB service (this "
               f"league's rule); with fewer, his team keeps control, with arbitration from "
               f"{int(rules_row['arbitration_years'])} years.")


def value_section(team, tables, config, colors):
    """Salary against production: who is a bargain and who is overpaid."""
    dollars = config["future"]["dollars_per_war"]
    values = tables["player_value"]
    st.caption(f"Value = WAR x ${dollars / 1e6:g}M (the market price of one win). Surplus = value - salary: "
               "positive is a bargain, negative is an overpay.")
    mine = values[values["abbr"] == team]
    payroll, war, surplus = mine["salary"].sum(), mine["war"].sum(), mine["surplus"].sum()
    first, second, third = st.columns(3)
    first.metric("Payroll", f"${payroll / 1e6:.1f}M")
    second.metric("Value produced", f"${war * dollars / 1e6:.1f}M")
    third.metric("Surplus", display.signed_money(surplus / 1e6))
    show(charts.value_scatter(values, team, dollars, colors), f"value_{team}")
    whole_league = st.toggle("Show the whole league", key="value_league")
    rows = values if whole_league else mine
    table = pd.DataFrame({"Player": rows["name"], "Team": rows["abbr"], "Pos": rows["slot"], "Age": rows["age"],
                          "WAR": rows["war"], "Salary": display.millions(rows["salary"]),
                          "Value": display.millions(rows["value"]), "Surplus": display.millions(rows["surplus"]),
                          "Contract": rows["control"]})
    if not whole_league:
        table = table.drop(columns="Team")
    show_table(display.style_table(table, {"Age": "{:.0f}", "WAR": "{:.1f}", "Salary": "${:.1f}M",
                                           "Value": "${:.1f}M", "Surplus": display.signed_money},
                                   higher_better=["Surplus"]))


def future_tab(team, tables, season, config, colors):
    """Prospects, suggested moves and value for money."""
    prospects_part, moves_part, value_part = st.tabs(["Prospects", "Suggested moves", "Contract value"])
    with prospects_part:
        prospects_section(team, tables, config)
    with moves_part:
        moves_section(team, tables, season)
    with value_part:
        value_section(team, tables, config, colors)


# -------------------------------------------------------------------------- page
def main():
    """Lay out the page: pick a season and team, then show the tabs."""
    st.set_page_config(page_title="OOTP end-of-season report", page_icon="⚾", layout="wide")
    seasons = store.list_saved_seasons(OUTPUT_DIR)
    if not seasons:
        st.title("OOTP end-of-season report")
        st.error(f"No report found in {OUTPUT_DIR}. Run the pipeline first, then reload this page:")
        st.code("python code/project.py", language="bash")
        st.stop()

    st.sidebar.header("Report")
    if st.session_state.get("season") not in seasons:
        st.session_state.pop("season", None)
    season = st.sidebar.selectbox("Season", seasons[::-1], key="season")
    try:
        metadata = store.load_metadata(OUTPUT_DIR, season)
        tables = load_report(str(OUTPUT_DIR), season, metadata["generated_at"])
    except store.StoreError as error:
        st.error(str(error))
        st.code("python code/project.py --season all", language="bash")
        st.stop()

    summary = tables["team_summary"].sort_values("w", ascending=False)
    names = dict(zip(summary["abbr"], summary["team"]))
    abbrs = sorted(names, key=lambda abbr: names[abbr])       # alphabetical by team name is easiest to scan
    if st.session_state.get("team") not in abbrs:       # remembered between seasons while the team still exists
        st.session_state["team"] = summary["abbr"].iloc[0]
    team = st.sidebar.selectbox("Team", abbrs, format_func=lambda abbr: f"{abbr} - {names[abbr]}", key="team")
    st.sidebar.caption(f"Report built {metadata['generated_at'][:10]} from {Path(str(metadata['source'])).name}.")

    row = summary[summary["abbr"] == team].iloc[0]
    st.title(row["team"])
    st.caption(f"{season} season")
    record, finish, war, concerns = st.columns(4)
    change = row["win_change"]
    record.metric("Record", f"{row['w']}-{row['l']}",
                  delta=None if pd.isna(change) else f"{int(change):+d} wins vs {season - 1}")
    finish.metric("Division finish", ordinal(row["division_rank"]))
    war.metric("Team WAR", f"{row['team_war']:.1f}", help="Wins above replacement, all hitters and pitchers added up")
    concerns.metric("Concerns flagged", int(row["flag_count"]), help="Total across the six rules")

    colors = charts.palette(page_theme())
    config = metadata["config"]
    tabs = st.tabs(["Team report", "Concerns", "Year over year", "League", "The Future"])
    with tabs[0]:
        team_tab(team, tables, season, colors)
    with tabs[1]:
        concerns_tab(team, tables, season, config, colors)
    with tabs[2]:
        change_tab(team, tables, season, config, colors)
    with tabs[3]:
        league_tab(team, tables, season, config, colors)
    with tabs[4]:
        future_tab(team, tables, season, config, colors)


if __name__ == "__main__":
    main()
