

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


TEAM = "Pafos"
STATSBOMB_FOLDER = Path("./league_phase")
SKILLCORNER_FOLDER = Path("./skillcorner_pafos")
OUTPUT_FOLDER = Path("./regain_lifecycle_output")

PITCH_LENGTH = 120
WINDOW_SECONDS = 10
PRESSURE_LOOKBACK = 3
RETAIN_SECONDS = 5
PROGRESSION_METRES = 15
BOX_X, BOX_Y_MIN, BOX_Y_MAX = 102, 18, 62


def sb_name(value):
    return value.get("name") if isinstance(value, dict) else None


def to_seconds(value):
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    try:
        h, m, s = value.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    except ValueError:
        return None


def location(event, key="location"):
    value = event.get(key)
    return (float(value[0]), float(value[1])) if isinstance(value, list) and len(value) >= 2 else (None, None)


def get_nested(data, keys):
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def event_points(event):
    points = []
    x, y = location(event)
    if x is not None:
        points.append((x, y))
    for key in ["pass", "carry", "shot"]:
        end = get_nested(event, [key, "end_location"])
        if isinstance(end, list) and len(end) >= 2:
            points.append((float(end[0]), float(end[1])))
    return points


def load_statsbomb(folder):
    rows = []
    for path in sorted(folder.glob("*.json")):
        if "lineup" in path.name.lower():
            continue
        with open(path, encoding="utf-8") as f:
            events = json.load(f)
        for order, event in enumerate(events):
            x, y = location(event)
            rows.append(
                {
                    "match_id": path.stem,
                    "order": order,
                    "index": event.get("index", order),
                    "period": event.get("period"),
                    "seconds": to_seconds(event.get("timestamp")),
                    "team": sb_name(event.get("team")),
                    "possession_team": sb_name(event.get("possession_team")),
                    "possession": event.get("possession"),
                    "type": sb_name(event.get("type")),
                    "x": x,
                    "y": y,
                    "event": event,
                    "failed_recovery": event.get("ball_recovery", {}).get("recovery_failure", False),
                }
            )
    return pd.DataFrame(rows).sort_values(["match_id", "period", "index", "order"]).reset_index(drop=True)


def load_skillcorner_pressures(folder):
    rows = []
    for path in sorted(folder.rglob("*on_ball_pressures.json")):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        records = data if isinstance(data, list) else []
        if isinstance(data, dict):
            records = [r for v in data.values() if isinstance(v, list) for r in v if isinstance(r, dict)]
        if not records:
            continue

        frame = pd.json_normalize(records, sep="_")
        period_col = next((c for c in frame.columns if "period" in c.lower()), None)
        time_col = next((c for c in frame.columns if any(t in c.lower() for t in ["second", "time", "timestamp"])), None)
        if period_col is None or time_col is None:
            continue

        for _, row in frame.iterrows():
            if TEAM.lower() not in " ".join(str(v).lower() for v in row.values):
                continue
            sec = to_seconds(row[time_col])
            if sec is None:
                try:
                    sec = float(row[time_col])
                except (TypeError, ValueError):
                    continue
            try:
                rows.append({"match_id": str(path.parent.name), "period": int(row[period_col]), "seconds": sec})
            except (TypeError, ValueError):
                continue
    return pd.DataFrame(rows)


def attack_direction(events):
    directions = {}
    for key, group in events.groupby(["match_id", "period"]):
        shots = group[(group["team"] == TEAM) & (group["type"] == "Shot")]["x"].dropna()
        directions[key] = True if shots.empty else shots.mean() >= PITCH_LENGTH / 2
    return directions


def orient_x(x, left_to_right):
    return x if left_to_right else PITCH_LENGTH - x


def window_before(events, recovery, seconds_back):
    return events[
        (events["match_id"] == recovery["match_id"])
        & (events["period"] == recovery["period"])
        & (events["seconds"] < recovery["seconds"])
        & (events["seconds"] >= recovery["seconds"] - seconds_back)
    ]


def pressure_before(events, pressures, recovery):
    sb_pressure = window_before(events, recovery, PRESSURE_LOOKBACK)
    if not sb_pressure[(sb_pressure["team"] == TEAM) & (sb_pressure["type"] == "Pressure")].empty:
        return True
    if pressures.empty:
        return False
    sc_pressure = pressures[
        (pressures["match_id"].astype(str) == str(recovery["match_id"]))
        & (pressures["period"].astype(int) == int(recovery["period"]))
        & (pressures["seconds"] < recovery["seconds"])
        & (pressures["seconds"] >= recovery["seconds"] - PRESSURE_LOOKBACK)
    ]
    return not sc_pressure.empty


def regain_origin(events, pressures, recovery):
    if pressure_before(events, pressures, recovery):
        return "Pressure before regain"

    opponent_events = window_before(events, recovery, 5)
    opponent_events = opponent_events[opponent_events["team"] != TEAM]
    if opponent_events.empty:
        return "Loose ball / other"

    prev = opponent_events.iloc[-1]
    if prev["type"] == "Pass" and get_nested(prev["event"], ["pass", "outcome", "name"]):
        return "Opponent mistake"
    if prev["type"] in ["Miscontrol", "Error", "Dispossessed"]:
        return "Opponent mistake"
    if prev["type"] in ["Duel", "50/50", "Clearance", "Block"]:
        return "Duel / second ball"
    if prev["type"] == "Shot":
        return "Rebound after shot"
    return "Loose ball / other"


def controlled_sequence(events, recovery, max_seconds=None):
    end_time = float("inf") if max_seconds is None else recovery["seconds"] + max_seconds
    window = events[
        (events["match_id"] == recovery["match_id"])
        & (events["period"] == recovery["period"])
        & (events["seconds"] >= recovery["seconds"])
        & (events["seconds"] <= end_time)
    ].sort_values(["seconds", "index", "order"])

    kept_control = []
    for _, event in window.iterrows():
        if event["possession_team"] != TEAM:
            break
        if event["team"] == TEAM:
            kept_control.append(event)

    return pd.DataFrame(kept_control)


def possession_end(events, recovery, sequence):
    if sequence.empty:
        return "No controlled action"

    last = sequence.iloc[-1]
    if last["type"] == "Shot":
        return "Shot taken"
    if last["type"] == "Pass" and get_nested(last["event"], ["pass", "outcome", "name"]):
        return "Failed pass"
    if last["type"] in ["Miscontrol", "Dispossessed", "Error"]:
        return "Lost control"
    if last["type"] == "Dribble" and get_nested(last["event"], ["dribble", "outcome", "name"]) not in [None, "Complete"]:
        return "Lost control"
    if last["type"] == "Foul Committed":
        return "Foul committed"
    if last["type"] == "Foul Won":
        return "Foul won"

    later_window = events[
        (events["match_id"] == recovery["match_id"])
        & (events["period"] == recovery["period"])
        & (events["seconds"] > last["seconds"])
    ].sort_values(["seconds", "index", "order"])

    if not later_window.empty and later_window.iloc[0]["possession_team"] != TEAM:
        return "Opponent regained"
    return "Retained until period end"


def analyse(events, pressures):
    recoveries = events[
        (events["team"] == TEAM)
        & (events["type"] == "Ball Recovery")
        & (events["failed_recovery"] == False)
        & (events["possession_team"] == TEAM)
        & events["x"].notna()
        & events["seconds"].notna()
    ]

    rows = []
    for _, recovery in recoveries.iterrows():
        full_sequence = controlled_sequence(events, recovery)
        rows.append(
            {
                "regain_origin": regain_origin(events, pressures, recovery),
                "end_reason": possession_end(events, recovery, full_sequence),
            }
        )
    return pd.DataFrame(rows)


def pct_counts(series):
    counts = series.value_counts()
    return pd.DataFrame({"count": counts, "pct": counts / counts.sum() * 100}).sort_values("count")


def style_axis(ax):
    ax.set_facecolor("white")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#BEB7AA")
    ax.spines["bottom"].set_color("#BEB7AA")
    ax.grid(axis="x", color="#D8D1C3", alpha=0.55)


def bar_panel(ax, labels, values, notes, color, title, xlabel, x_max=None):
    y = list(range(len(labels)))
    x_max = x_max or max(max(values) * 1.25, 1)
    ax.barh(y, values, color=color, alpha=0.92, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(["\n".join(textwrap.wrap(str(label), 26)) for label in labels], fontsize=9)
    ax.set_xlim(0, x_max)
    for yy, value, note in zip(y, values, notes):
        ax.text(min(value + x_max * 0.015, x_max * 0.96), yy, note, va="center", fontsize=9)
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
    ax.set_xlabel(xlabel, fontsize=9)
    style_axis(ax)


def plot_report(lifecycle, output_path):
    origin = pct_counts(lifecycle["regain_origin"])
    ends = pct_counts(lifecycle["end_reason"])

    fig = plt.figure(figsize=(12.5, 8.5), facecolor="white")
    grid = fig.add_gridspec(2, 1, left=0.24, right=0.92, top=0.78, bottom=0.20, hspace=0.70)
    axes = [fig.add_subplot(grid[i, 0]) for i in range(2)]
    fig.text(0.06, 0.92, "Opponent Losses Against Pafos", fontsize=21, fontweight="bold")
    fig.text(0.06, 0.875, "Scouting view: how opponents give the ball away to Pafos, and how Pafos' next possession ends.", fontsize=11, color="#4F4F4F")

    bar_panel(axes[0], origin.index, origin["count"], [f"{int(c)} ({p:.0f}%)" for c, p in zip(origin["count"], origin["pct"])], "#4169A8", "1. How Opponents Lose It", "losses")
    bar_panel(axes[1], ends.index, ends["count"], [f"{int(c)} ({p:.0f}%)" for c, p in zip(ends["count"], ends["pct"])], "#7C5C9E", "2. How Pafos' Possession Ends", "possessions")

    fig.text(0.06, 0.055, "Possession end follows the full Pafos control sequence after the opponent loss.", fontsize=8.8, color="#666666")
    fig.text(0.06, 0.033, "Loss origin uses SkillCorner pressure when available, with StatsBomb event context as fallback.", fontsize=8.8, color="#666666")
    plt.savefig(output_path, dpi=300, facecolor=fig.get_facecolor())
    plt.close()


def main():
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    events = load_statsbomb(STATSBOMB_FOLDER)
    lifecycle = analyse(events, load_skillcorner_pressures(SKILLCORNER_FOLDER))
    lifecycle.to_csv(OUTPUT_FOLDER / "opponent_losses_against_pafos_events.csv", index=False)
    output_png = OUTPUT_FOLDER / "opponent_losses_against_pafos.png"
    plot_report(lifecycle, output_png)
    print(f"Saved {output_png}")
    if sys.platform == "darwin":
        subprocess.run(["open", str(output_png)], check=False)


if __name__ == "__main__":
    main()
