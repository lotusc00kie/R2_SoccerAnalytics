

import bisect
import json
import math
import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


TEAM = "Pafos"
BASE = Path(__file__).resolve().parents[1]
STATSBOMB_FOLDER = BASE / "league_phase"
SKILLCORNER_FOLDER = BASE / "skillcorner_pafos"
MATCH_MAP_CSV = BASE / "matches.csv"
OUTPUT_FOLDER = Path(__file__).resolve().parent / "chaos_validation"
LEGACY_OUTPUTS = [
    "anti_pafos_transition_risk.png",
    "validated_anti_pafos_transition_risk.png",
    "validated_counterpressure_after_loss.png",
    "validated_stretch_vs_threat.png",
    "transition_risk_validation_check.png",
    "counterpressure_validation_check.png",
    "stretch_vs_threat_validation_check.png",
    "02_chaos_recovery_map.png",
    "02_validated_chaos_vs_threat.png",
    "03_validated_chaos_vs_threat.png",
]

PRE_SECONDS = 2
POST_SECONDS = 5
COUNTERPRESS_WINDOW = 5
MIN_VALIDATION_SAMPLE = 5
TRACKING_TOLERANCE = 0.35
VALUE_WINDOW = 15
PROGRESS_METRES = 15
PITCH_LENGTH = 120
PITCH_LENGTH_M = 105
PITCH_WIDTH_M = 68
PRESSURE_DISTANCE_METRES = 5
LOW_GOAL_SIDE_COVER = 4


def sb_name(value):
    return value.get("name") if isinstance(value, dict) else None


def clean_id(value):
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def is_pafos_name(value):
    return TEAM.lower() in str(value).lower()


def load_match_map():
    if not MATCH_MAP_CSV.exists():
        return {}
    table = pd.read_csv(MATCH_MAP_CSV)
    cols = list(table.columns)
    sb_col = next((c for c in cols if "statsbomb" in c.lower() or c.lower().startswith("sb")), None)
    sc_col = next((c for c in cols if "skillcorner" in c.lower() or c.lower().startswith("sc")), None)
    if not sb_col or not sc_col:
        return {}
    return {clean_id(row[sb_col]): clean_id(row[sc_col]) for _, row in table.iterrows()}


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


def nested(data, keys):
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
        end = nested(event, [key, "end_location"])
        if isinstance(end, list) and len(end) >= 2:
            points.append((float(end[0]), float(end[1])))
    return points


def load_statsbomb():
    match_map = load_match_map()
    rows = []
    for path in sorted(STATSBOMB_FOLDER.glob("*.json")):
        if "lineup" in path.name.lower():
            continue
        match_id = match_map.get(clean_id(path.stem), clean_id(path.stem))
        with open(path, encoding="utf-8") as f:
            events = json.load(f)
        for order, event in enumerate(events):
            x, y = location(event)
            rows.append(
                {
                    "match_id": match_id,
                    "order": order,
                    "index": event.get("index", order),
                    "period": event.get("period"),
                    "timestamp": event.get("timestamp"),
                    "seconds": to_seconds(event.get("timestamp")),
                    "team": sb_name(event.get("team")),
                    "possession_team": sb_name(event.get("possession_team")),
                    "type": sb_name(event.get("type")),
                    "player": sb_name(event.get("player")),
                    "x": x,
                    "y": y,
                    "event": event,
                    "failed_recovery": event.get("ball_recovery", {}).get("recovery_failure", False),
                    "shot_xg": nested(event, ["shot", "statsbomb_xg"]) or 0,
                }
            )
    return pd.DataFrame(rows).sort_values(["match_id", "period", "index", "order"]).reset_index(drop=True)


def attack_direction(events):
    direction = {}
    for key, group in events.groupby(["match_id", "period"]):
        shots = group[(group["team"] == TEAM) & (group["type"] == "Shot")]["x"].dropna()
        direction[key] = True if shots.empty else shots.mean() >= PITCH_LENGTH / 2
    return direction


def orient_x(x, left_to_right):
    return x if left_to_right else PITCH_LENGTH - x


def period_window(events, row, start, end):
    return events[
        (events["match_id"] == row["match_id"])
        & (events["period"] == row["period"])
        & (events["seconds"] >= start)
        & (events["seconds"] <= end)
    ].sort_values(["seconds", "index", "order"])


def control_sequence(events, recovery):
    window = period_window(events, recovery, recovery["seconds"], recovery["seconds"] + VALUE_WINDOW)
    kept = []
    for _, row in window.iterrows():
        if row["possession_team"] != TEAM:
            break
        if row["team"] == TEAM:
            kept.append(row)
    return pd.DataFrame(kept, columns=events.columns)


def recovery_zone(x):
    if x < 40:
        return "Defensive third"
    if x < 80:
        return "Middle third"
    return "Attacking third"


def recovery_method(events, recovery):
    before = period_window(events, recovery, recovery["seconds"] - 5, recovery["seconds"])
    if not before[(before["team"] == TEAM) & (before["type"] == "Pressure")].empty:
        return "Pressure before regain"
    opponent = before[before["team"] != TEAM]
    if opponent.empty:
        return "Loose ball / other"
    previous = opponent.iloc[-1]
    if previous["type"] == "Pass" and nested(previous["event"], ["pass", "outcome", "name"]):
        return "Opponent mistake"
    if previous["type"] in ["Miscontrol", "Error", "Dispossessed"]:
        return "Opponent mistake"
    if previous["type"] in ["Duel", "50/50", "Clearance", "Block"]:
        return "Duel / second ball"
    if previous["type"] == "Shot":
        return "Rebound after shot"
    return "Loose ball / other"


def pafos_value(sequence, recovery, left_to_right):
    if sequence.empty:
        return {
            "post_recovery_value": 0,
            "pafos_xg": 0,
            "box_entry": False,
            "final_third_entry": False,
            "progressed_15m": False,
            "box_entry_value": 0,
            "final_third_value": 0,
            "progression_value": 0,
        }
    start_x = orient_x(recovery["x"], left_to_right)
    xs = [start_x]
    final_third = box = False
    xg = 0.0
    for _, row in sequence.iterrows():
        if row["type"] == "Shot":
            xg += float(row["shot_xg"] or 0)
        for raw_x, raw_y in event_points(row["event"]):
            x = orient_x(raw_x, left_to_right)
            xs.append(x)
            final_third = final_third or x >= 80
            box = box or (x >= 102 and 18 <= raw_y <= 62)
    progressed = max(xs) - start_x >= PROGRESS_METRES
    box_value = 0.35 if box else 0
    final_third_value = 0.15 if final_third else 0
    progression_value = 0.15 if progressed else 0
    value = xg + box_value + final_third_value + progression_value
    return {
        "post_recovery_value": value,
        "pafos_xg": xg,
        "box_entry": box,
        "final_third_entry": final_third,
        "progressed_15m": progressed,
        "box_entry_value": box_value,
        "final_third_value": final_third_value,
        "progression_value": progression_value,
    }


def find_metadata(folder):
    for path in sorted(folder.glob("*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and "players" in data:
            return data
    return {}


def player_team_map(metadata):
    teams = {}
    for side in ["home_team", "away_team"]:
        team = metadata.get(side, {})
        if isinstance(team, dict):
            teams[str(team.get("id"))] = team.get("name")
    mapping = {}
    for player in metadata.get("players", []):
        team_name = teams.get(str(player.get("team_id")))
        if not team_name:
            continue
        for key in ["trackable_object", "trackable_object_id", "player_id", "id"]:
            if player.get(key) is not None:
                mapping[str(player[key])] = team_name
    return mapping


def frame_seconds(frame, metadata):
    for key in ["timestamp", "time", "game_time", "seconds"]:
        sec = to_seconds(frame.get(key))
        if sec is not None:
            return sec
    if frame.get("frame") is None or frame.get("period") is None:
        return None
    for period in metadata.get("match_periods", []):
        if int(period.get("period", -1)) == int(frame["period"]):
            return max(0.0, (float(frame["frame"]) - float(period.get("start_frame", 0))) / 10.0)
    return None


def near_target(seconds, targets):
    pos = bisect.bisect_left(targets, seconds)
    for idx in [pos - 1, pos, pos + 1]:
        if 0 <= idx < len(targets) and abs(targets[idx] - seconds) <= TRACKING_TOLERANCE:
            return True
    return False


def recovery_targets(recoveries):
    targets = {}
    for _, row in recoveries.iterrows():
        match_id = str(row["match_id"])
        period = int(row["period"])
        targets.setdefault(match_id, {}).setdefault(period, [])
        targets[match_id][period].extend([row["seconds"] - PRE_SECONDS, row["seconds"] + POST_SECONDS])
    for periods in targets.values():
        for period in periods:
            periods[period] = sorted(set(periods[period]))
    return targets


def load_tracking_frames(targets):
    rows = []
    for path in sorted(SKILLCORNER_FOLDER.rglob("*tracking_extrapolated.jsonl")):
        match_id = path.parent.name
        if match_id not in targets:
            continue
        metadata = find_metadata(path.parent)
        team_by_object = player_team_map(metadata)
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    frame = json.loads(line)
                except json.JSONDecodeError:
                    continue
                period = frame.get("period")
                sec = frame_seconds(frame, metadata)
                if period is None or sec is None or not near_target(float(sec), targets[match_id].get(int(period), [])):
                    continue
                for player in frame.get("player_data", []) or frame.get("players", []):
                    obj = player.get("trackable_object") or player.get("trackable_object_id") or player.get("player_id") or player.get("id")
                    if player.get("x") is None or player.get("y") is None:
                        continue
                    rows.append(
                        {
                            "match_id": match_id,
                            "period": int(period),
                            "seconds": float(sec),
                            "team": team_by_object.get(str(obj), str(player.get("team_name") or player.get("group") or "")),
                            "x": float(player["x"]),
                            "y": float(player["y"]),
                        }
                    )
    tracking = pd.DataFrame(rows)
    if tracking.empty:
        return tracking
    return normalise_tracking(tracking)


def normalise_tracking(tracking):
    tracking = tracking.copy()
    if tracking["x"].min() < 0 and tracking["y"].min() < 0:
        tracking["x_m"] = tracking["x"] + 52.5
        tracking["y_m"] = tracking["y"] + 34.0
    elif tracking["x"].max() <= 106 and tracking["y"].max() <= 69:
        tracking["x_m"] = tracking["x"]
        tracking["y_m"] = tracking["y"]
    else:
        tracking["x_m"] = tracking["x"] / 120 * 105
        tracking["y_m"] = tracking["y"] / 80 * 68
    return tracking


def nearest_frame(tracking, recovery, target_time):
    if tracking.empty:
        return tracking
    sample = tracking[
        (tracking["match_id"].astype(str) == str(recovery["match_id"]))
        & (tracking["period"].astype(int) == int(recovery["period"]))
    ]
    if sample.empty:
        return sample
    nearest = sample.iloc[(sample["seconds"] - target_time).abs().argsort().iloc[0]]["seconds"]
    if abs(nearest - target_time) > TRACKING_TOLERANCE:
        return sample.iloc[0:0]
    return sample[(sample["seconds"] - nearest).abs() < 0.001]


def opponent_stretch(frame):
    opponent = frame[~frame["team"].apply(is_pafos_name)]
    if len(opponent) < 6:
        return None
    length = opponent["x_m"].max() - opponent["x_m"].min()
    width = opponent["y_m"].max() - opponent["y_m"].min()
    return length + width


def chaos_for_recovery(tracking, recovery):
    before = nearest_frame(tracking, recovery, recovery["seconds"] - PRE_SECONDS)
    after = nearest_frame(tracking, recovery, recovery["seconds"] + POST_SECONDS)
    before_stretch = opponent_stretch(before)
    after_stretch = opponent_stretch(after)
    if before_stretch is None or after_stretch is None:
        return {"opponent_stretch_before": None, "opponent_stretch_after": None, "chaos_delta": None}
    return {
        "opponent_stretch_before": before_stretch,
        "opponent_stretch_after": after_stretch,
        "chaos_delta": after_stretch - before_stretch,
    }


def orient_frame(frame, left_to_right):
    if frame.empty:
        return frame
    oriented = frame.copy()
    oriented["x_o"] = oriented["x_m"] if left_to_right else PITCH_LENGTH_M - oriented["x_m"]
    oriented["y_o"] = oriented["y_m"]
    return oriented


def recovery_point_metres(recovery, left_to_right):
    x = orient_x(recovery["x"], left_to_right) / PITCH_LENGTH * PITCH_LENGTH_M
    y = float(recovery["y"]) / 80 * PITCH_WIDTH_M
    return x, y


def defensive_control_after_loss(tracking, recovery, left_to_right):
    after = nearest_frame(tracking, recovery, recovery["seconds"] + POST_SECONDS)
    after = orient_frame(after, left_to_right)
    opponent = after[~after["team"].apply(is_pafos_name)] if not after.empty else after
    if opponent.empty or len(opponent) < 6:
        return {
            "nearest_opponent_after": None,
            "goal_side_cover_after": None,
            "central_cover_after": None,
            "poor_pressure_access": None,
            "low_goal_side_cover": None,
        }

    ball_x, ball_y = recovery_point_metres(recovery, left_to_right)
    distances = ((opponent["x_o"] - ball_x) ** 2 + (opponent["y_o"] - ball_y) ** 2) ** 0.5
    nearest = float(distances.min())
    goal_side = opponent[opponent["x_o"] >= ball_x]
    central_cover = goal_side[(goal_side["y_o"] - ball_y).abs() <= 12]
    return {
        "nearest_opponent_after": nearest,
        "goal_side_cover_after": int(len(goal_side)),
        "central_cover_after": int(len(central_cover)),
        "poor_pressure_access": nearest > PRESSURE_DISTANCE_METRES,
        "low_goal_side_cover": len(goal_side) < LOW_GOAL_SIDE_COVER,
    }


def counterpressure_after(events, recovery):
    after = period_window(events, recovery, recovery["seconds"], recovery["seconds"] + COUNTERPRESS_WINDOW)
    pressure = after[(after["team"] != TEAM) & (after["type"] == "Pressure")]
    if pressure.empty:
        return {"counterpressure_after_loss": False, "counterpressure_count": 0, "first_counterpressure_seconds": None}
    first_pressure = pressure.iloc[0]
    return {
        "counterpressure_after_loss": True,
        "counterpressure_count": len(pressure),
        "first_counterpressure_seconds": max(0.0, float(first_pressure["seconds"]) - float(recovery["seconds"])),
    }


def analyse(events, tracking):
    directions = attack_direction(events)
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
        left_to_right = directions.get((recovery["match_id"], recovery["period"]), True)
        sequence = control_sequence(events, recovery)
        chaos = chaos_for_recovery(tracking, recovery)
        control = defensive_control_after_loss(tracking, recovery, left_to_right)
        counterpressure = counterpressure_after(events, recovery)
        value = pafos_value(sequence, recovery, left_to_right)
        row = {
            "match_id": recovery["match_id"],
            "period": recovery["period"],
            "timestamp": recovery["timestamp"],
            "player": recovery["player"] or "Unknown",
            "x": orient_x(recovery["x"], left_to_right),
            "y": recovery["y"],
            "zone": recovery_zone(orient_x(recovery["x"], left_to_right)),
            "method": recovery_method(events, recovery),
            **chaos,
            **control,
            **counterpressure,
            **value,
        }
        row["validated_chaos_score"] = validated_chaos_score(row)
        rows.append(
            row
        )
    return pd.DataFrame(rows)


def validated_chaos_score(row):
    signals = []
    weights = []
    if row.get("counterpressure_after_loss") is not None:
        signals.append(0 if row["counterpressure_after_loss"] else 1)
        weights.append(1.0)
    if row.get("poor_pressure_access") is not None:
        signals.append(1 if row["poor_pressure_access"] else 0)
        weights.append(1.0)
    if row.get("low_goal_side_cover") is not None:
        signals.append(1 if row["low_goal_side_cover"] else 0)
        weights.append(1.0)
    if row.get("chaos_delta") is not None and not pd.isna(row["chaos_delta"]):
        signals.append(max(0, min(float(row["chaos_delta"]) / 8, 1)))
        weights.append(0.5)
    if not signals:
        return None
    return sum(signal * weight for signal, weight in zip(signals, weights)) / sum(weights)


def summarise(table, group_col):
    valid = table.dropna(subset=["chaos_delta"])
    if valid.empty:
        return pd.DataFrame(
            columns=[
                "recoveries",
                "avg_chaos_delta",
                "share_disorganising",
                "share_no_counterpressure",
                "share_poor_pressure_access",
                "share_low_goal_side_cover",
                "share_shape_expansion",
                "avg_nearest_opponent_after",
                "avg_goal_side_cover_after",
                "avg_validated_chaos_score",
                "avg_pafos_threat_after_loss",
                "avg_xg",
                "avg_box_entry_value",
                "avg_final_third_value",
                "avg_progression_value",
                "box_entry_rate",
                "final_third_entry_rate",
                "progression_rate",
                "total_xg",
                "total_box_entry_value",
                "total_final_third_value",
                "total_progression_value",
                "total_post_recovery_value",
                "validated_risk_score",
            ]
        )
    summary = valid.groupby(group_col).agg(
        recoveries=("chaos_delta", "size"),
        avg_chaos_delta=("chaos_delta", "mean"),
        share_disorganising=("chaos_delta", lambda x: (x > 0).mean()),
        share_no_counterpressure=("counterpressure_after_loss", lambda x: 1 - x.mean()),
        share_poor_pressure_access=("poor_pressure_access", "mean"),
        share_low_goal_side_cover=("low_goal_side_cover", "mean"),
        share_shape_expansion=("chaos_delta", lambda x: (x > 0).mean()),
        avg_first_counterpressure_seconds=("first_counterpressure_seconds", "mean"),
        avg_nearest_opponent_after=("nearest_opponent_after", "mean"),
        avg_goal_side_cover_after=("goal_side_cover_after", "mean"),
        avg_validated_chaos_score=("validated_chaos_score", "mean"),
        avg_pafos_threat_after_loss=("post_recovery_value", "mean"),
        avg_xg=("pafos_xg", "mean"),
        avg_box_entry_value=("box_entry_value", "mean"),
        avg_final_third_value=("final_third_value", "mean"),
        avg_progression_value=("progression_value", "mean"),
        box_entry_rate=("box_entry", "mean"),
        final_third_entry_rate=("final_third_entry", "mean"),
        progression_rate=("progressed_15m", "mean"),
        total_xg=("pafos_xg", "sum"),
        total_box_entry_value=("box_entry_value", "sum"),
        total_final_third_value=("final_third_value", "sum"),
        total_progression_value=("progression_value", "sum"),
        total_post_recovery_value=("post_recovery_value", "sum"),
    )
    summary["validated_risk_score"] = summary["avg_pafos_threat_after_loss"] * summary["avg_validated_chaos_score"]
    return summary.sort_values("validated_risk_score", ascending=False).round(3)


def plot_evidence_report(method_summary, output_path):
    data = reliable_summary(method_summary).sort_values("validated_risk_score", ascending=False)
    height = max(7.2, 3.8 + 0.62 * max(len(data), 4))
    fig = plt.figure(figsize=(14.5, height), facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=[4.2, 1.55])
    fig.subplots_adjust(left=0.25, right=0.92, top=0.75, bottom=0.16, wspace=0.05)
    fig.text(0.07, 0.92, "Defensive-Control Evidence After Losses to Pafos", fontsize=21, fontweight="bold")
    fig.text(
        0.07,
        0.865,
        f"Only repeated loss types are plotted (n >= {MIN_VALIDATION_SAMPLE}). Each row is checked against four evidence signals.",
        fontsize=10.5,
        color="#555555",
    )
    ax = fig.add_subplot(grid[0])
    ax_meta = fig.add_subplot(grid[1], sharey=ax)
    if data.empty:
        empty_panel(ax, f"No repeated samples, n >= {MIN_VALIDATION_SAMPLE}")
        ax_meta.axis("off")
    else:
        numeric_cols = [
            "avg_validated_chaos_score",
            "avg_pafos_threat_after_loss",
            "validated_risk_score",
            "recoveries",
        ]
        for col in numeric_cols:
            data[col] = pd.to_numeric(data[col], errors="coerce")
        signal_cols = [
            ("No counterpressure", "share_no_counterpressure"),
            ("Poor pressure access", "share_poor_pressure_access"),
            ("Low goal-side cover", "share_low_goal_side_cover"),
            ("Shape expansion", "share_shape_expansion"),
        ]
        matrix = (
            data[[col for _, col in signal_cols]]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0)
            .clip(0, 1)
            .to_numpy(dtype=float)
            * 100
        )
        image = ax.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(signal_cols)))
        ax.set_xticklabels([wrap_label(label, 16) for label, _ in signal_cols], fontsize=9.3)
        ax.set_yticks(range(len(data)))
        ax.set_yticklabels([wrap_label(label, 23) for label in data.index], fontsize=9.5)
        ax.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False, length=0)
        ax.tick_params(axis="y", length=0)
        for row_idx, (_, row) in enumerate(data.iterrows()):
            for col_idx, (_, col) in enumerate(signal_cols):
                value = number(row[col]) * 100
                text_color = "white" if value >= 62 else "#222222"
                ax.text(col_idx, row_idx, f"{value:.0f}%", ha="center", va="center", fontsize=9.3, color=text_color)
        ax.set_xlim(-0.5, len(signal_cols) - 0.5)
        ax.set_title("Evidence signals by loss type", loc="left", fontweight="bold", fontsize=13, pad=44)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for y in [idx + 0.5 for idx in range(len(data) - 1)]:
            ax.axhline(y, color="white", linewidth=2)
        plt.colorbar(image, ax=[ax, ax_meta], fraction=0.025, pad=0.04, label="Share of losses (%)")

        ax_meta.set_xlim(0, 1)
        ax_meta.set_xticks([])
        ax_meta.tick_params(axis="y", left=False, labelleft=False)
        ax_meta.set_title("Result", loc="left", fontweight="bold", fontsize=13, pad=44)
        for row_idx, (_, row) in enumerate(data.iterrows()):
            ax_meta.text(
                0.00,
                row_idx,
                f"chaos {number(row['avg_validated_chaos_score']):.2f}",
                va="center",
                fontsize=8.9,
                color="#222222",
                fontweight="bold",
            )
            ax_meta.text(
                0.42,
                row_idx,
                f"threat {number(row['avg_pafos_threat_after_loss']):.2f}",
                va="center",
                fontsize=8.9,
                color="#222222",
            )
            ax_meta.text(
                0.77,
                row_idx,
                f"n={int(number(row['recoveries']))}",
                va="center",
                fontsize=8.9,
                color="#222222",
            )
        for spine in ax_meta.spines.values():
            spine.set_visible(False)
    fig.text(
        0.07,
        0.07,
        f"n = losses to Pafos with matched tracking. Shape expansion supports the score, but it is weighted less than pressure and cover signals.",
        fontsize=8.8,
        color="#666666",
    )
    save_fig(fig, output_path)
    plt.close()


def plot_final_risk_report(method_summary, output_path):
    data = reliable_summary(method_summary).sort_values("validated_risk_score", ascending=True)
    height = max(7.4, 3.8 + 0.58 * max(len(data), 4))
    fig = plt.figure(figsize=(14.5, height), facecolor="white")
    grid = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 0.72])
    fig.subplots_adjust(left=0.22, right=0.94, top=0.80, bottom=0.16, wspace=0.35)
    fig.text(0.07, 0.93, "Validated Chaos and Pafos Threat", fontsize=21, fontweight="bold")
    fig.text(
        0.07,
        0.878,
        "A loss type becomes risky when defensive-control signals and post-regain threat are both high.",
        fontsize=10.4,
        color="#555555",
    )
    if data.empty:
        ax = fig.add_subplot(grid[:, :])
        empty_panel(ax, f"No repeated samples, n >= {MIN_VALIDATION_SAMPLE}")
    else:
        for col in ["avg_validated_chaos_score", "avg_pafos_threat_after_loss", "validated_risk_score", "recoveries"]:
            data[col] = pd.to_numeric(data[col], errors="coerce")
        data = data.dropna(subset=["avg_validated_chaos_score", "avg_pafos_threat_after_loss", "validated_risk_score"])
        if data.empty:
            ax = fig.add_subplot(grid[:, :])
            empty_panel(ax, f"No repeated numeric samples, n >= {MIN_VALIDATION_SAMPLE}")
            fig.text(
                0.07,
                0.06,
                f"Only loss types with n >= {MIN_VALIDATION_SAMPLE} are plotted. Threat score combines xG, box entry, final-third entry and {PROGRESS_METRES}m progression within {VALUE_WINDOW}s.",
                fontsize=8.8,
                color="#666666",
            )
            save_fig(fig, output_path)
            plt.close()
            return
        labels = [wrap_label(label, 22) for label in data.index]
        y_pos = range(len(data))
        colors = ["#91D7A3" if value < data["validated_risk_score"].median() else "#2E9F65" for value in data["validated_risk_score"]]

        ax_chaos = fig.add_subplot(grid[0])
        ax_threat = fig.add_subplot(grid[1], sharey=ax_chaos)
        ax_score = fig.add_subplot(grid[2], sharey=ax_chaos)

        ax_chaos.barh(y_pos, data["avg_validated_chaos_score"], color=colors, alpha=0.94)
        ax_chaos.set_yticks(list(y_pos))
        ax_chaos.set_yticklabels(labels, fontsize=9.5)
        ax_chaos.set_xlim(0, max(0.7, data["avg_validated_chaos_score"].max() + 0.12))
        ax_chaos.set_title("Defensive-control loss", loc="left", fontweight="bold", fontsize=12)
        ax_chaos.set_xlabel("Validated chaos score")

        ax_threat.barh(y_pos, data["avg_pafos_threat_after_loss"], color=colors, alpha=0.94)
        ax_threat.tick_params(axis="y", left=False, labelleft=False)
        ax_threat.set_xlim(0, max(0.35, data["avg_pafos_threat_after_loss"].max() + 0.08))
        ax_threat.set_title("Threat after regain", loc="left", fontweight="bold", fontsize=12)
        ax_threat.set_xlabel("Average Pafos threat")

        ax_score.axis("off")
        ax_score.set_title("Combined read", loc="left", fontweight="bold", fontsize=12, pad=12)
        for y, (_, row) in enumerate(data.iterrows()):
            ax_score.text(
                0.0,
                y,
                f"risk {number(row['validated_risk_score']):.2f}\n"
                f"n={int(number(row['recoveries']))}",
                va="center",
                fontsize=9.0,
                color="#222222",
            )

        for ax in [ax_chaos, ax_threat]:
            style(ax)
            ax.grid(axis="x", color="#D8D8D8", alpha=0.55)
            ax.grid(axis="y", visible=False)
            for y in [idx + 0.5 for idx in range(len(data) - 1)]:
                ax.axhline(y, color="#F1F1F1", linewidth=1)
    fig.text(
        0.07,
        0.06,
        f"Only loss types with n >= {MIN_VALIDATION_SAMPLE} are plotted. Threat score combines xG, box entry, final-third entry and {PROGRESS_METRES}m progression within {VALUE_WINDOW}s.",
        fontsize=8.8,
        color="#666666",
    )
    save_fig(fig, output_path)
    plt.close()


def reliable_summary(summary):
    return summary[summary["recoveries"] >= MIN_VALIDATION_SAMPLE].copy()


def threat_breakdown(summary):
    data = reliable_summary(summary).copy()
    columns = [
        "recoveries",
        "avg_pafos_threat_after_loss",
        "avg_xg",
        "avg_box_entry_value",
        "avg_final_third_value",
        "avg_progression_value",
        "box_entry_rate",
        "final_third_entry_rate",
        "progression_rate",
        "total_post_recovery_value",
        "total_xg",
        "total_box_entry_value",
        "total_final_third_value",
        "total_progression_value",
    ]
    return data[[col for col in columns if col in data.columns]]


def empty_panel(ax, title):
    ax.set_title(title, loc="left", fontweight="bold", fontsize=13)
    ax.text(0.5, 0.5, "No matched tracking sample found", transform=ax.transAxes, ha="center", va="center", color="#777777")
    style(ax)


def style(ax):
    ax.set_facecolor("white")
    ax.grid(color="#D8D8D8", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", pad=8)


def wrap_label(label, width):
    return "\n".join(textwrap.wrap(str(label), width=width, break_long_words=False))


def number(value, default=0.0):
    value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return default if pd.isna(value) else float(value)


def save_fig(fig, output_path):
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    for folder in [Path(__file__).resolve().parent, OUTPUT_FOLDER]:
        for name in LEGACY_OUTPUTS:
            legacy_path = folder / name
            if legacy_path.exists():
                legacy_path.unlink()
    events = load_statsbomb()
    recoveries = events[
        (events["team"] == TEAM)
        & (events["type"] == "Ball Recovery")
        & (events["failed_recovery"] == False)
        & (events["possession_team"] == TEAM)
        & events["seconds"].notna()
    ]
    tracking = load_tracking_frames(recovery_targets(recoveries))
    chaos = analyse(events, tracking)
    method_summary = summarise(chaos, "method")
    zone_summary = summarise(chaos, "zone")

    chaos.to_csv(OUTPUT_FOLDER / "chaos_validation_events.csv", index=False)
    method_summary.to_csv(OUTPUT_FOLDER / "chaos_validation_by_loss_type.csv")
    zone_summary.to_csv(OUTPUT_FOLDER / "chaos_validation_by_zone.csv")
    reliable_summary(method_summary).to_csv(OUTPUT_FOLDER / "chaos_validation_by_loss_type_plotted.csv")
    reliable_summary(zone_summary).to_csv(OUTPUT_FOLDER / "chaos_validation_by_zone_plotted.csv")
    threat_breakdown(method_summary).to_csv(OUTPUT_FOLDER / "threat_calculation_by_loss_type.csv")

    evidence_png = OUTPUT_FOLDER / "01_chaos_evidence_by_loss_type.png"
    plot_evidence_report(method_summary, evidence_png)
    print(f"Saved {evidence_png}")

    final_png = OUTPUT_FOLDER / "02_validated_chaos_vs_threat.png"
    plot_final_risk_report(method_summary, final_png)
    print(f"Saved {final_png}")

    if sys.platform == "darwin":
        subprocess.run(["open", str(evidence_png)], check=False)
        subprocess.run(["open", str(final_png)], check=False)


if __name__ == "__main__":
    main()
