"""Streamlit dashboard for the end-of-season report.

Run the pipeline first (python code/project.py), then:

    streamlit run code/dashboard.py

Pick a season and a team in the sidebar. The tabs show the team's report card, the
concerns the six rules flagged, how players changed since last season, and how the team
compares with the rest of the league. Everything is read from the files the pipeline saved
in output/ (set OOTP_OUTPUT_DIR to read them from somewhere else).
"""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

import charts
import rules
import store
from config import PROJECT_ROOT

OUTPUT_DIR = Path(os.environ.get("OOTP_OUTPUT_DIR", PROJECT_ROOT / "output"))


# ----------------------------------------------------------------------- helpers
def page_theme():
    """'dark' or 'light', matching the page. Older Streamlit versions cannot tell, so they get light."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:  # noqa: BLE001 - any failure just means "use the default"
        return "light"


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
    """Draw a table full width without the row numbers (works on older and newer Streamlit)."""
    try:
        st.dataframe(frame, hide_index=True, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(frame, hide_index=True, use_container_width=True, **kwargs)


@st.cache_data(show_spinner=False)
def load_report(out_dir, season, generated_at):
    """Read one season's saved tables. Cached, and refreshed whenever the pipeline writes a new report."""
    return store.load_tables(out_dir, season)


# -------------------------------------------------------------------------- tabs
def team_tab(team, tables, season, colors):
    """Top performers on the left, highlights and a concern count on the right."""
    summary, yoy, flags = tables["team_summary"], tables["year_over_year"], tables["flags"]
    row = summary[summary["abbr"] == team].iloc[0]
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Top performers")
        show(charts.team_top_players(tables["player_seasons"], team, season, colors), f"top_{team}_{season}")
        st.caption("WAR (wins above replacement) for the team's regulars. Hover a bar for position and OPS or ERA.")
    with right:
        st.subheader("Highlights")
        st.markdown(f"**Best player:** {row['best_player']} ({row['best_war']:.1f} WAR)")
        mine = yoy[yoy["abbr"] == team]
        if mine.empty:
            st.markdown("**Change since last season:** no earlier season to compare with")
        else:
            best, worst = mine.loc[mine["war_change"].idxmax()], mine.loc[mine["war_change"].idxmin()]
            st.markdown(f"**Biggest improver:** {best['name']} ({best['war_change']:+.1f} WAR)")
            st.markdown(f"**Biggest decline:** {worst['name']} ({worst['war_change']:+.1f} WAR)")
        st.subheader("Needs attention")
        counts = flags[flags["abbr"] == team]["rule"].value_counts()
        if counts.empty:
            st.success("No concerns flagged.")
        else:
            for rule in rules.RULE_ORDER:
                if rule in counts:
                    st.markdown(f"- **{rule}:** {counts[rule]}")
            st.caption("See the Concerns tab for who and why.")


def concerns_tab(team, tables, config, colors):
    """The team's flags as a table, plus how every team compares."""
    flags = tables["flags"]
    mine = flags[flags["abbr"] == team]
    st.subheader("Concerns for this team")
    if mine.empty:
        st.success("No concerns flagged for this team.")
    else:
        present = [rule for rule in rules.RULE_ORDER if rule in set(mine["rule"])]
        chosen = st.multiselect("Show these rules", present, default=present, key="rules_shown")
        view = mine[mine["rule"].isin(chosen)].copy()
        view["who"] = view["name"].where(view["name"] != "", "Team")
        show_table(view[["rule", "who", "detail"]].rename(columns={"rule": "Rule", "who": "Who", "detail": "Detail"}))
        st.download_button("Download these concerns (CSV)", view[rules.FLAG_COLUMNS].to_csv(index=False),
                           file_name=f"{team}_concerns.csv", mime="text/csv")
    st.subheader("League comparison")
    show(charts.flags_by_team(flags, team, colors, rules.RULE_ORDER), f"flags_{team}")
    st.caption("Every team's concerns, stacked by rule. Hover a segment for the count.")
    with st.expander("How the rules work"):
        for rule, text in describe_rules(config).items():
            st.markdown(f"**{rule}** - {text}")


def change_tab(team, tables, season, colors):
    """Year-over-year change for the team's players, and rating changes."""
    yoy, changes = tables["year_over_year"], tables["rating_changes"]
    st.subheader("Change in WAR since last season")
    show(charts.war_change_bars(yoy, team, colors), f"change_{team}_{season}")
    st.caption(f"Only players with enough playing time in both {season - 1} and {season} are compared.")
    mine = yoy[yoy["abbr"] == team].sort_values("war_change", ascending=False)
    if not mine.empty:
        table = mine[["name", "pos_label", "war_prev", "war", "war_change", "ops_change", "era_change"]]
        show_table(table.rename(columns={"name": "Player", "pos_label": "Pos", "war_prev": "WAR before", "war": "WAR now",
                                         "war_change": "WAR change", "ops_change": "OPS change",
                                         "era_change": "ERA change"}),
                   column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                                  ["WAR before", "WAR now", "WAR change", "OPS change", "ERA change"]})
    st.subheader("Rating changes")
    if changes.empty:
        st.info("There is no earlier rating snapshot to compare with. Export and add last season to see rating changes.")
        return
    previous = int(changes["previous_season"].iloc[0])
    moved = changes[(changes["abbr"] == team) & (changes["change"] != 0)].sort_values("change")
    st.caption(f"Core ratings now compared with the {previous} snapshot (the rating scale is the one used in your export).")
    if moved.empty:
        st.write("No core ratings moved for this team's players.")
    else:
        show_table(moved[["name", "rating", "previous", "current", "change"]].rename(columns={
            "name": "Player", "rating": "Rating", "previous": f"{previous}", "current": f"{season}", "change": "Change"}))
    st.subheader("League-wide movers")
    low, high = st.columns(2)
    columns = {"name": "Player", "abbr": "Team", "war_change": "WAR change"}
    with low:
        st.markdown("**Biggest improvers**")
        show_table(yoy.nlargest(5, "war_change")[list(columns)].rename(columns=columns))
    with high:
        st.markdown("**Biggest declines**")
        show_table(yoy.nsmallest(5, "war_change")[list(columns)].rename(columns=columns))


def league_tab(team, tables, season, config, colors):
    """How the team compares with the rest of the league."""
    summary = tables["team_summary"].sort_values("w", ascending=False)
    st.subheader("Wins and player production")
    show(charts.team_scatter(summary, team, colors), f"scatter_{team}_{season}")
    st.caption("Teams with more WAR from their players tend to win more. A team far below the pattern had a "
               "record better or worse than its players' numbers suggest.")
    st.subheader("WAR by position")
    show(charts.position_heatmap(tables["position_war"], summary["abbr"].tolist(), team, colors), f"heat_{team}_{season}")
    st.caption("Teams are listed by wins. Light cells are positions that produced little.")
    st.subheader("Pitching compared with the league")
    show(charts.pitching_gap_chart(tables["pitching_roles"], config["pitching_gap"]["margin"], team, colors),
         f"pitch_{team}_{season}")
    st.subheader("Standings and totals")
    table = summary[["team", "w", "l", "pct", "win_change", "hitter_war", "pitcher_war", "flag_count"]]
    show_table(table.rename(columns={"team": "Team", "w": "W", "l": "L", "pct": "Pct", "win_change": "Wins vs last year",
                                     "hitter_war": "Hitter WAR", "pitcher_war": "Pitcher WAR",
                                     "flag_count": "Concerns"}),
               column_config={"Pct": st.column_config.NumberColumn(format="%.3f"),
                              "Hitter WAR": st.column_config.NumberColumn(format="%.1f"),
                              "Pitcher WAR": st.column_config.NumberColumn(format="%.1f")})
    st.subheader("League's best players")
    best = tables["top_performers"][["name", "abbr", "pos_label", "war"]]
    show_table(best.rename(columns={"name": "Player", "abbr": "Team", "pos_label": "Pos", "war": "WAR"}),
               column_config={"WAR": st.column_config.NumberColumn(format="%.1f")})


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
        st.stop()

    summary = tables["team_summary"].sort_values("w", ascending=False)
    abbrs = summary["abbr"].tolist()
    names = dict(zip(summary["abbr"], summary["team"]))
    if st.session_state.get("team") not in abbrs:       # remembered between seasons while the team still exists
        st.session_state["team"] = abbrs[0]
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
    tab_team, tab_concerns, tab_change, tab_league = st.tabs(["Team report", "Concerns", "Year over year", "League"])
    with tab_team:
        team_tab(team, tables, season, colors)
    with tab_concerns:
        concerns_tab(team, tables, config, colors)
    with tab_change:
        change_tab(team, tables, season, colors)
    with tab_league:
        league_tab(team, tables, season, config, colors)


if __name__ == "__main__":
    main()
