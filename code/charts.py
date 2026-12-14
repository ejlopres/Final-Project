"""Plotly figures for the dashboard. Every function takes plain DataFrames and returns a figure.

Nothing here imports Streamlit, so the charts can be tested (and reused) on their own.

Design choices, in short:
  - one accent color for "the team being looked at" and gray for everyone else (emphasis)
  - fixed color order for categories (hitter = blue, pitcher = orange, rules in a set order)
  - one hue light-to-dark for magnitude (the position heatmap), blue/red around zero for change
  - thin bars, quiet grid lines, values printed only where they help, details on hover
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import transform

# Colors by role, for a light and a dark page. Slots are in a fixed order (never reshuffled).
LIGHT = {
    "surface": "#ffffff", "text": "#191919", "text2": "#666666", "grid": "#ebebeb", "neutral": "#b3b3b3",
    "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"],
    "up": "#257de0", "down": "#ec4647",
    "sequential": ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
    "red_green": ["#d64541", "#ec8a84", "#f4f4f4", "#7cc58f", "#2f9e50"],
    "grass": "#e4f2e4", "dirt": "#f2e5d2", "chalk": "#ffffff",
}
DARK = {
    "surface": "#191919", "text": "#efefef", "text2": "#9c9c9c", "grid": "#2e2e2e", "neutral": "#6b6b6b",
    "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"],
    "up": "#338ced", "down": "#eb6263",
    "sequential": ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
    "red_green": ["#b23a35", "#5c2c2a", "#2a2a2a", "#25492f", "#2f8a49"],
    "grass": "#1f2c21", "dirt": "#352d24", "chalk": "#5a5a5a",
}

# Where each position's label sits on the diamond (home plate at 0, 0; second base at 0, 2).
DIAMOND_SPOTS = {"C": (0, -0.5), "1B": (1.5, 1.05), "2B": (0.78, 2.25), "SS": (-0.78, 2.25), "3B": (-1.5, 1.05),
                 "LF": (-1.8, 3.15), "CF": (0, 3.7), "RF": (1.8, 3.15), "DH": (1.95, -0.3)}

CROWDED = 12   # with more teams than this the team charts use thinner rows and fewer labels


def _row_height(count, roomy, tight):
    """Pixels per row: `roomy` for a few rows, `tight` once the chart is crowded."""
    return roomy if count <= CROWDED else tight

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
    return _style(fig, colors, max(260, _row_height(len(counts), 34, 24) * len(counts) + 120), top=80)


def war_change_bars(roster, abbr, colors):
    """Each of the team's players who played in both seasons: how much his WAR changed.

    Players whose season before was below the playing-time minimum are marked with *, since part
    of their change is simply a bigger role. Hover shows last season's plate appearances or innings.
    """
    rows = roster[(roster["abbr"] == abbr) & roster["war_change"].notna()].sort_values("war_change")
    if rows.empty:
        return empty_figure("No players in both seasons", colors)
    labels = [f"{name} *" if small else name for name, small in zip(rows["name"], rows["small_sample"])]
    before = ["" if pd.isna(pa) and pd.isna(ip) else (f"{pa:.0f} PA last season" if pd.notna(pa) else
                                                     f"{ip:.0f} IP last season")
              for pa, ip in zip(rows["pa_prev"], rows["ip_prev"])]
    fig = go.Figure(go.Bar(
        y=labels, x=rows["war_change"], orientation="h",
        marker_color=[colors["up"] if change >= 0 else colors["down"] for change in rows["war_change"]],
        text=rows["war_change"].map("{:+.1f}".format), textposition="outside", cliponaxis=False,
        textfont=dict(color=colors["text"]),
        customdata=list(zip(rows["war_prev"], rows["war"], rows["slot"], before)),
        hovertemplate="<b>%{y}</b> (%{customdata[2]})<br>WAR %{customdata[0]:.1f} to %{customdata[1]:.1f}"
                      "<br>Change %{x:+.1f}<br>%{customdata[3]}<extra></extra>",
    ))
    fig.update_layout(bargap=0.4)
    fig.update_yaxes(categoryorder="array", categoryarray=labels, showgrid=False)
    fig.update_xaxes(title_text="Change in WAR from last season (worse to the left, better to the right)",
                     zeroline=True, zerolinecolor=colors["text2"], zerolinewidth=1)
    return _style(fig, colors, max(220, 30 * len(rows) + 70), legend=False)


def team_scatter(team_summary, selected, colors):
    """Team WAR against wins: does the player production add up to the record?"""
    others = team_summary[team_summary["abbr"] != selected]
    chosen = team_summary[team_summary["abbr"] == selected]
    fig = go.Figure()
    for frame, color, size, name in ((others, colors["neutral"], 11, "Other teams"),
                                      (chosen, colors["series"][0], 15, selected)):
        if frame.empty:
            continue
        label_all = len(team_summary) <= CROWDED or frame is chosen   # 30 labels would collide
        fig.add_scatter(
            x=frame["team_war"], y=frame["w"], mode="markers+text" if label_all else "markers", name=name,
            text=frame["abbr"], textposition="top center", textfont=dict(color=colors["text"]),
            marker=dict(color=color, size=size, line=dict(color=colors["surface"], width=2)),
            customdata=frame[["team", "l", "hitter_war", "pitcher_war"]].to_numpy(),
            hovertemplate="<b>%{customdata[0]}</b><br>%{y} wins, %{customdata[1]} losses<br>"
                          "Hitters %{customdata[2]:.1f} WAR, pitchers %{customdata[3]:.1f} WAR<extra></extra>",
        )
    fig.update_xaxes(title_text="Team WAR (all hitters and pitchers)")
    fig.update_yaxes(title_text="Wins")
    return _style(fig, colors, 380 if len(team_summary) <= CROWDED else 460, legend=False)


def position_heatmap(position_war, order, selected, colors):
    """WAR by team and fielding position: green for strong production, red for weak.

    The middle (neutral) color is the league's median position WAR, so green and red mean
    better and worse than a typical team at a typical position. The values are printed in
    every cell, so the chart still reads without telling red from green.
    """
    if position_war.empty:
        return empty_figure("No position data", colors)
    grid = position_war.pivot_table(index="abbr", columns="pos_label", values="war", aggfunc="sum")
    spots = [spot for spot in transform.HITTER_SLOTS if spot in set(position_war["pos_label"])]
    grid = grid.reindex(index=[abbr for abbr in order if abbr in grid.index], columns=spots)
    # Center the colors on the median and let the most extreme 5% at each end share the strongest color,
    # so one huge season does not wash out everything else.
    middle = float(position_war["war"].median())
    spread = max(abs(float(position_war["war"].quantile(q)) - middle) for q in (0.05, 0.95)) or 1.0
    fig = go.Figure(go.Heatmap(
        z=grid.to_numpy(), x=list(grid.columns), y=list(grid.index), colorscale=_scale(colors["red_green"]),
        zmin=middle - spread, zmax=middle + spread, textfont=dict(color=colors["text"]),
        xgap=2, ygap=2, texttemplate="%{z:.1f}", colorbar=dict(title="WAR", thickness=10, outlinewidth=0),
        hovertemplate="<b>%{y}</b> at %{x}: %{z:.1f} WAR<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", tickmode="array", tickvals=list(grid.index),
                     ticktext=_bold(grid.index, selected), showgrid=False)
    fig.update_xaxes(showgrid=False, side="top")
    return _style(fig, colors, max(300, _row_height(len(grid), 38, 28) * len(grid) + 70), legend=False)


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
    return _style(fig, colors, max(320, _row_height(len(order), 46, 34) * len(order) + 80), top=50)


def _arc(radius, start, end, steps=40):
    """Points along a circle around home plate, from angle `start` to `end` (degrees)."""
    angles = np.radians(np.linspace(start, end, steps))
    return list(radius * np.cos(angles)), list(radius * np.sin(angles))


def diamond(depth, abbr, colors):
    """The team's regulars drawn at their positions on a baseball field.

    Each label shows the player, his age and WAR; hovering shows games, plate appearances and OPS.
    """
    hitters = depth[(depth["abbr"] == abbr) & depth["slot"].isin(DIAMOND_SPOTS)]
    if hitters.empty:
        return empty_figure("No position players for this team", colors)
    fig = go.Figure()
    arc_x, arc_y = _arc(3.35, 135, 45)
    fig.add_scatter(x=[0, -2.37] + arc_x + [2.37, 0], y=[0, 2.37] + arc_y + [2.37, 0], fill="toself",
                    fillcolor=colors["grass"], line=dict(color=colors["chalk"], width=2), hoverinfo="skip",
                    showlegend=False)
    dirt_x, dirt_y = _arc(2.3, 135, 45)
    fig.add_scatter(x=[0, -1.63] + dirt_x + [1.63, 0], y=[0, 1.63] + dirt_y + [1.63, 0], fill="toself",
                    fillcolor=colors["dirt"], line=dict(width=0), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[0, 0.8, 0, -0.8, 0], y=[0.22, 1.0, 1.78, 1.0, 0.22], fill="toself", mode="lines",
                    fillcolor=colors["grass"], line=dict(width=0), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[0, 1, 0, -1, 0], y=[0, 1, 2, 1, 0], mode="lines", line=dict(color=colors["chalk"], width=2),
                    hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[-2.37, 0, 2.37], y=[2.37, 0, 2.37], mode="lines", line=dict(color=colors["chalk"], width=2),
                    hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[0, 1, 0, -1], y=[0, 1, 2, 1], mode="markers", hoverinfo="skip", showlegend=False,
                    marker=dict(symbol="square", size=9, color=colors["chalk"], line=dict(color=colors["neutral"],
                                                                                           width=1)))
    hover_x, hover_y, hover_text = [], [], []
    for _, player in hitters.iterrows():
        x, y = DIAMOND_SPOTS[player["slot"]]
        listed = "" if player["pos_label"] == player["slot"] else f" (listed {player['pos_label']})"
        fig.add_annotation(
            x=x, y=y, showarrow=False, align="center", bgcolor=colors["surface"], bordercolor=colors["neutral"],
            borderwidth=1, borderpad=5, font=dict(size=12, color=colors["text"]),
            text=(f"<b>{player['slot']}</b> {player['name']}<br>"
                  f"<span style='color:{colors['text2']}'>Age {int(player['age'])} · {player['war']:.1f} WAR</span>"),
        )
        ops = f"{player['ops']:.3f}".lstrip("0") if pd.notna(player["ops"]) else "n/a"
        hover_x.append(x)
        hover_y.append(y)
        hover_text.append(f"<b>{player['name']}</b>{listed}<br>{int(player['g'])} games, {int(player['pa'])} PA"
                          f"<br>OPS {ops} · {player['war']:.1f} WAR")
    fig.add_scatter(x=hover_x, y=hover_y, mode="markers", marker=dict(size=40, opacity=0), hovertext=hover_text,
                    hovertemplate="%{hovertext}<extra></extra>", showlegend=False)
    fig.update_xaxes(visible=False, range=[-2.6, 2.6], fixedrange=True)
    fig.update_yaxes(visible=False, range=[-0.85, 4.0], fixedrange=True, scaleanchor="x", scaleratio=1)
    return _style(fig, colors, 470, legend=False)


def value_scatter(values, selected, dollars_per_war, colors):
    """Salary against WAR for every player; above the dashed line means more value than salary."""
    rows = values.dropna(subset=["salary"])
    if rows.empty:
        return empty_figure("No salary data", colors)
    fig = go.Figure()
    top = float(rows["salary"].max()) / 1e6
    fig.add_scatter(x=[0, top], y=[0, top * 1e6 / dollars_per_war], mode="lines", name="Break-even",
                    line=dict(color=colors["text2"], dash="dash", width=1), hoverinfo="skip")
    others, chosen = rows[rows["abbr"] != selected], rows[rows["abbr"] == selected]
    for frame, color, size, name in ((others, colors["neutral"], 8, "Other teams"),
                                      (chosen, colors["series"][0], 11, selected)):
        if frame.empty:
            continue
        fig.add_scatter(
            x=frame["salary"] / 1e6, y=frame["war"], mode="markers", name=name,
            marker=dict(color=color, size=size, line=dict(color=colors["surface"], width=1.5)),
            customdata=frame[["name", "abbr", "slot", "surplus"]].assign(surplus=frame["surplus"] / 1e6).to_numpy(),
            hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]} %{customdata[2]})<br>Salary $%{x:.1f}M · "
                          "%{y:.1f} WAR<br>Surplus %{customdata[3]:+.1f}M<extra></extra>",
        )
    fig.update_xaxes(title_text="Salary this season ($ millions)", rangemode="tozero")
    fig.update_yaxes(title_text="WAR", zeroline=True, zerolinecolor=colors["grid"])
    return _style(fig, colors, 400)
