"""Plotly figures for the dashboard. Every function takes plain DataFrames and returns a figure.

Nothing here imports Streamlit, so the charts can be tested (and reused) on their own.

Design choices, in short:
  - one accent color for "the team being looked at" and gray for everyone else (emphasis)
  - fixed color order for categories (hitter = blue, pitcher = orange, rules in a set order)
  - one hue light-to-dark for magnitude (the position heatmap), blue/red around zero for change
  - thin bars, quiet grid lines, values printed only where they help, details on hover
"""
import pandas as pd
import plotly.graph_objects as go

import transform

# Colors by role, for a light and a dark page. Slots are in a fixed order (never reshuffled).
LIGHT = {
    "surface": "#ffffff", "text": "#191919", "text2": "#666666", "grid": "#ebebeb", "neutral": "#b3b3b3",
    "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"],
    "up": "#257de0", "down": "#ec4647",
    "sequential": ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
}
DARK = {
    "surface": "#191919", "text": "#efefef", "text2": "#9c9c9c", "grid": "#2e2e2e", "neutral": "#6b6b6b",
    "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"],
    "up": "#338ced", "down": "#eb6263",
    "sequential": ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
}

KIND_LABELS = {"hitter": "Hitters", "pitcher": "Pitchers"}
ROLE_LABELS = {"starter": "Rotation", "reliever": "Bullpen"}


def palette(theme="light"):
    """The color set for a page theme ('light' or 'dark')."""
    return DARK if theme == "dark" else LIGHT


def _scale(colors):
    """A Plotly colorscale from an evenly spaced list of colors."""
    last = len(colors) - 1
    return [[index / last, color] for index, color in enumerate(colors)]


def _bold(abbrs, selected):
    """Tick labels with the selected team in bold."""
    return [f"<b>{abbr}</b>" if abbr == selected else abbr for abbr in abbrs]


def _style(fig, colors, height, legend=True, top=40):
    """Apply the shared look: transparent background, quiet grid, legend above on the left."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=16, t=top if legend else 12, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13, color=colors["text2"]),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text="", traceorder="normal",
                    font=dict(color=colors["text"])),
        hoverlabel=dict(bgcolor=colors["surface"], font=dict(color=colors["text"])),
    )
    fig.update_xaxes(gridcolor=colors["grid"], zeroline=False, linecolor=colors["grid"], automargin=True)
    fig.update_yaxes(gridcolor=colors["grid"], zeroline=False, linecolor=colors["grid"], automargin=True)
    return fig


def empty_figure(message, colors):
    """A blank figure that says why there is nothing to draw."""
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=14, color=colors["text2"]))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, colors, 180, legend=False)


def _stat_text(row):
    """'OPS .894' for a hitter, 'ERA 3.12' for a pitcher."""
    if row["kind"] == "hitter":
        return "OPS " + (f"{row['ops']:.3f}".lstrip("0") if pd.notna(row["ops"]) else "n/a")
    return "ERA " + (f"{row['era']:.2f}" if pd.notna(row["era"]) else "n/a")


def team_top_players(player_seasons, abbr, season, colors, n=10):
    """The team's best players of the season by WAR, hitters and pitchers in two colors."""
    rows = player_seasons[(player_seasons["year"] == season) & player_seasons["qualified"]
                          & (player_seasons["abbr"] == abbr)]
    rows = rows.sort_values("war", ascending=False).head(n).sort_values("war")
    if rows.empty:
        return empty_figure("No qualified players for this team", colors)
    fig = go.Figure()
    for slot, kind in enumerate(["hitter", "pitcher"]):
        part = rows[rows["kind"] == kind]
        if part.empty:
            continue
        fig.add_bar(
            y=part["name"], x=part["war"], orientation="h", name=KIND_LABELS[kind], marker_color=colors["series"][slot],
            text=part["war"].map("{:.1f}".format), textposition="outside", cliponaxis=False,
            textfont=dict(color=colors["text"]),
            customdata=part.apply(lambda row: [row["pos_label"], _stat_text(row)], axis=1).tolist(),
            hovertemplate="<b>%{y}</b><br>%{customdata[0]} - %{x:.1f} WAR<br>%{customdata[1]}<extra></extra>",
        )
    fig.update_layout(barmode="stack", bargap=0.4)
    fig.update_yaxes(categoryorder="array", categoryarray=rows["name"].tolist(), showgrid=False)
    fig.update_xaxes(title_text="WAR")
    return _style(fig, colors, max(220, 34 * len(rows) + 70))


def flags_by_team(flags, selected, colors, rule_order):
    """How many concerns each team has, stacked by rule. The selected team's label is bold."""
    if flags.empty:
        return empty_figure("No concerns flagged", colors)
    counts = flags.groupby(["abbr", "rule"]).size().unstack(fill_value=0).reindex(columns=rule_order, fill_value=0)
    counts = counts.loc[counts.sum(axis=1).sort_values().index]
    fig = go.Figure()
    for slot, rule in enumerate(rule_order):
        fig.add_bar(y=counts.index, x=counts[rule], orientation="h", name=rule, marker_color=colors["series"][slot],
                    marker_line=dict(color=colors["surface"], width=2),
                    hovertemplate="<b>%{y}</b><br>" + rule + ": %{x}<extra></extra>")
    fig.update_layout(barmode="stack", bargap=0.4)
    fig.update_yaxes(tickmode="array", tickvals=list(counts.index), ticktext=_bold(counts.index, selected),
                     showgrid=False)
    fig.update_xaxes(title_text="Concerns flagged", dtick=2)
    return _style(fig, colors, max(260, 34 * len(counts) + 120), top=80)


def war_change_bars(year_over_year, abbr, colors):
    """Each of the team's regulars: how much his WAR changed since last season."""
    rows = year_over_year[year_over_year["abbr"] == abbr].sort_values("war_change")
    if rows.empty:
        return empty_figure("No players qualified in both seasons", colors)
    fig = go.Figure(go.Bar(
        y=rows["name"], x=rows["war_change"], orientation="h",
        marker_color=[colors["up"] if change >= 0 else colors["down"] for change in rows["war_change"]],
        text=rows["war_change"].map("{:+.1f}".format), textposition="outside", cliponaxis=False,
        textfont=dict(color=colors["text"]),
        customdata=rows[["war_prev", "war", "pos_label"]].to_numpy(),
        hovertemplate="<b>%{y}</b> (%{customdata[2]})<br>WAR %{customdata[0]:.1f} to %{customdata[1]:.1f}"
                      "<br>Change %{x:+.1f}<extra></extra>",
    ))
    fig.update_layout(bargap=0.4)
    fig.update_yaxes(categoryorder="array", categoryarray=rows["name"].tolist(), showgrid=False)
    fig.update_xaxes(title_text="Change in WAR from last season (worse to the left, better to the right)",
                     zeroline=True, zerolinecolor=colors["text2"], zerolinewidth=1)
    return _style(fig, colors, max(220, 34 * len(rows) + 70), legend=False)


def team_scatter(team_summary, selected, colors):
    """Team WAR against wins: does the player production add up to the record?"""
    others = team_summary[team_summary["abbr"] != selected]
    chosen = team_summary[team_summary["abbr"] == selected]
    fig = go.Figure()
    for frame, color, size, name in ((others, colors["neutral"], 11, "Other teams"),
                                      (chosen, colors["series"][0], 15, selected)):
        if frame.empty:
            continue
        fig.add_scatter(
            x=frame["team_war"], y=frame["w"], mode="markers+text", name=name, text=frame["abbr"],
            textposition="top center", textfont=dict(color=colors["text"]),
            marker=dict(color=color, size=size, line=dict(color=colors["surface"], width=2)),
            customdata=frame[["team", "l", "hitter_war", "pitcher_war"]].to_numpy(),
            hovertemplate="<b>%{customdata[0]}</b><br>%{y} wins, %{customdata[1]} losses<br>"
                          "Hitters %{customdata[2]:.1f} WAR, pitchers %{customdata[3]:.1f} WAR<extra></extra>",
        )
    fig.update_xaxes(title_text="Team WAR (all hitters and pitchers)")
    fig.update_yaxes(title_text="Wins")
    return _style(fig, colors, 380, legend=False)


def position_heatmap(position_war, order, selected, colors):
    """WAR by team and fielding position. Darker means more production."""
    if position_war.empty:
        return empty_figure("No position data", colors)
    grid = position_war.pivot_table(index="abbr", columns="pos_label", values="war", aggfunc="sum")
    grid = grid.reindex(index=[abbr for abbr in order if abbr in grid.index], columns=transform.FIELD_POSITIONS)
    fig = go.Figure(go.Heatmap(
        z=grid.to_numpy(), x=list(grid.columns), y=list(grid.index), colorscale=_scale(colors["sequential"]),
        xgap=2, ygap=2, texttemplate="%{z:.1f}", colorbar=dict(title="WAR", thickness=10, outlinewidth=0),
        hovertemplate="<b>%{y}</b> at %{x}: %{z:.1f} WAR<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", tickmode="array", tickvals=list(grid.index),
                     ticktext=_bold(grid.index, selected), showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    return _style(fig, colors, max(300, 38 * len(grid) + 70), legend=False)


def pitching_gap_chart(pitching_roles, margin, selected, colors):
    """Each team's ERA compared with the league average, for starters and for relievers."""
    if pitching_roles.empty:
        return empty_figure("No pitching data", colors)
    order = pitching_roles.groupby("abbr")["gap"].sum().sort_values(ascending=False).index.tolist()
    fig = go.Figure()
    for slot, role in enumerate(["starter", "reliever"]):
        part = pitching_roles[pitching_roles["role"] == role].set_index("abbr").reindex(order)
        fig.add_bar(y=order, x=part["gap"], orientation="h", name=ROLE_LABELS[role], marker_color=colors["series"][slot],
                    customdata=part[["era", "league_era"]].to_numpy(),
                    hovertemplate="<b>%{y}</b> " + ROLE_LABELS[role].lower() + "<br>ERA %{customdata[0]:.2f} vs league "
                                  "%{customdata[1]:.2f}<br>Gap %{x:+.2f}<extra></extra>")
    fig.add_vline(x=margin, line_dash="dash", line_color=colors["text2"], line_width=1,
                  annotation_text="flagged beyond this", annotation_font_color=colors["text2"],
                  annotation_position="top")
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.1)
    fig.update_yaxes(categoryorder="array", categoryarray=order[::-1], tickmode="array", tickvals=order,
                     ticktext=_bold(order, selected), showgrid=False)
    fig.update_xaxes(title_text="ERA minus league ERA (lower is better)", zeroline=True,
                     zerolinecolor=colors["text2"], zerolinewidth=1)
    return _style(fig, colors, max(320, 46 * len(order) + 80), top=50)
