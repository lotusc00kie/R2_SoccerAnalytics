

import math
import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from recovery_chaos import (
    PROGRESS_METRES,
    TEAM,
    VALUE_WINDOW,
    attack_direction,
    control_sequence,
    event_points,
    load_statsbomb,
    nested,
    orient_x,
    pafos_value,
    recovery_method,
    recovery_zone,
)


OUTPUT_FOLDER = Path(__file__).resolve().parent / "transition_patterns"
MIN_PATTERN_COUNT = 5
LEGACY_ROOT_OUTPUTS = [
    "dangerous_transition_patterns.png",
    "dangerous_transition_pattern_events.csv",
    "dangerous_transition_patterns.csv",
    "first_action_transition_threat.csv",
    "transition_timing_threat.csv",
]


def first_action(sequence, recovery, left_to_right):
    action = first_follow_up(sequence, recovery)
    if action is None:
        return "No follow-up"

    action_type = action["type"]
    if action_type == "Pass":
        return directed_action(action, left_to_right, "pass")
    if action_type == "Carry":
        return directed_action(action, left_to_right, "carry")
    if action_type == "Shot":
        return "Immediate shot"
    if action_type in ["Miscontrol", "Dispossessed", "Duel", "Error"]:
        return "Immediate pressure/loss"
    if action_type in ["Foul Won", "Ball Receipt*"]:
        return str(action_type)
    return "Other action"


def first_follow_up(sequence, recovery):
    after = sequence[sequence["order"] > recovery["order"]]
    if after.empty:
        return None
    return after.iloc[0]


def first_action_seconds(sequence, recovery):
    action = first_follow_up(sequence, recovery)
    if action is None or pd.isna(action["seconds"]) or pd.isna(recovery["seconds"]):
        return None
    return max(0.0, float(action["seconds"]) - float(recovery["seconds"]))


def speed_window(seconds):
    if seconds is None:
        return "No follow-up"
    if seconds <= 2:
        return "0-2s immediate"
    if seconds <= 5:
        return "2-5s quick"
    if seconds <= 10:
        return "5-10s delayed"
    return "10s+ settled"


def directed_action(row, left_to_right, action_key):
    event = row["event"]
    start_x = orient_x(row["x"], left_to_right)
    end = nested(event, [action_key, "end_location"])
    if not isinstance(end, list) or len(end) < 2 or pd.isna(start_x):
        return f"{action_key.title()} unclear"

    end_x = orient_x(float(end[0]), left_to_right)
    delta = end_x - start_x
    if delta >= 10:
        direction = "Forward"
    elif delta <= -5:
        direction = "Backward"
    else:
        direction = "Sideways"
    return f"{direction} {action_key}"


def transition_flags(sequence, recovery, left_to_right):
    if sequence.empty:
        return {"shot": False, "box_entry": False, "final_third": False, "progressed": False}

    start_x = orient_x(recovery["x"], left_to_right)
    xs = [start_x]
    shot = box_entry = final_third = False

    for _, row in sequence.iterrows():
        shot = shot or row["type"] == "Shot"
        for raw_x, raw_y in event_points(row["event"]):
            x = orient_x(raw_x, left_to_right)
            xs.append(x)
            final_third = final_third or x >= 80
            box_entry = box_entry or (x >= 102 and 18 <= raw_y <= 62)

    return {
        "shot": shot,
        "box_entry": box_entry,
        "final_third": final_third,
        "progressed": max(xs) - start_x >= PROGRESS_METRES,
    }


def main_result(row):
    if row["shot"]:
        return "Shot"
    if row["box_entry"]:
        return "Box entry"
    if row["final_third"]:
        return "Final-third entry"
    if row["progressed"]:
        return "Forward progression"
    return "No clear threat"


def build_patterns(events):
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
        value = pafos_value(sequence, recovery, left_to_right)
        flags = transition_flags(sequence, recovery, left_to_right)
        first_seconds = first_action_seconds(sequence, recovery)
        rows.append(
            {
                "loss_zone": recovery_zone(orient_x(recovery["x"], left_to_right)),
                "loss_type": recovery_method(events, recovery),
                "first_pafos_action": first_action(sequence, recovery, left_to_right),
                "first_action_seconds": first_seconds,
                "speed_window": speed_window(first_seconds),
                **value,
                **flags,
            }
        )

    table = pd.DataFrame(rows)
    table["main_result"] = table.apply(main_result, axis=1)
    return table


def summarise(patterns):
    grouped = patterns.groupby(["loss_zone", "loss_type", "speed_window", "first_pafos_action"]).agg(
        n=("post_recovery_value", "size"),
        avg_threat=("post_recovery_value", "mean"),
        avg_first_action_seconds=("first_action_seconds", "mean"),
        total_xg=("pafos_xg", "sum"),
        shot_rate=("shot", "mean"),
        box_rate=("box_entry", "mean"),
        progression_rate=("progressed", "mean"),
        most_common_result=("main_result", lambda x: x.value_counts().index[0]),
    )
    grouped = grouped[grouped["n"] >= MIN_PATTERN_COUNT].copy()
    grouped["risk_score"] = grouped["avg_threat"] * grouped["n"].apply(lambda n: math.log1p(n))
    return grouped.sort_values("risk_score", ascending=False).round(3)


def first_action_summary(patterns):
    summary = patterns.groupby("first_pafos_action").agg(
        n=("post_recovery_value", "size"),
        avg_threat=("post_recovery_value", "mean"),
        progression_rate=("progressed", "mean"),
    )
    return summary[summary["n"] >= MIN_PATTERN_COUNT].sort_values("avg_threat", ascending=True).round(3)


def speed_summary(patterns):
    order = ["0-2s immediate", "2-5s quick", "5-10s delayed", "10s+ settled", "No follow-up"]
    summary = patterns.groupby("speed_window").agg(
        n=("post_recovery_value", "size"),
        avg_threat=("post_recovery_value", "mean"),
        progression_rate=("progressed", "mean"),
    )
    summary = summary[summary["n"] >= MIN_PATTERN_COUNT].round(3)
    return summary.reindex([item for item in order if item in summary.index])


def plot_report(pattern_summary, action_summary, timing_summary, output_path):
    fig = plt.figure(figsize=(17, 12), facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.6, 1.0])
    fig.subplots_adjust(left=0.08, right=0.96, top=0.86, bottom=0.10, wspace=0.36, hspace=0.38)
    fig.text(0.06, 0.94, "Highest Observed Transition-Threat Patterns Against Pafos", fontsize=21, fontweight="bold")
    fig.text(
        0.06,
        0.902,
        f"Repeated patterns only (n >= {MIN_PATTERN_COUNT}); combines loss zone, loss type, timing, first Pafos action, and observed threat after the regain.",
        fontsize=11,
        color="#555555",
    )

    plot_pattern_table(fig.add_subplot(grid[0, :]), pattern_summary)
    plot_speed_bars(fig.add_subplot(grid[1, 0]), timing_summary)
    plot_first_action_bars(fig.add_subplot(grid[1, 1]), action_summary)

    fig.text(
        0.06,
        0.045,
        f"Threat score combines xG, box entry, final-third entry and {PROGRESS_METRES}m progression within {VALUE_WINDOW}s. It is a ranking score, not a probability. n = losses to Pafos.",
        fontsize=8.8,
        color="#666666",
    )
    save_fig(fig, output_path)
    plt.close()


def plot_pattern_table(ax, summary):
    ax.axis("off")
    ax.set_title("Top repeated transition patterns", loc="left", fontweight="bold", fontsize=13, pad=8)
    data = summary.head(8).reset_index()
    columns = [
        ("Loss zone", 0.02),
        ("Loss type", 0.19),
        ("Timing", 0.37),
        ("First Pafos action", 0.53),
        ("Main result", 0.70),
        ("Threat score", 0.82),
        ("n", 0.93),
    ]
    for label, x in columns:
        ax.text(x, 0.92, label, transform=ax.transAxes, fontsize=9.5, fontweight="bold", color="#333333")

    max_threat = max(data["avg_threat"].max(), 0.01) if not data.empty else 0.01
    y = 0.80
    for _, row in data.iterrows():
        shade = 0.95 - 0.30 * min(row["avg_threat"] / max_threat, 1)
        ax.add_patch(plt.Rectangle((0.01, y - 0.035), 0.96, 0.07, transform=ax.transAxes, color=(shade, 0.97, shade), zorder=0))
        ax.text(0.02, y, wrap(row["loss_zone"], 18), transform=ax.transAxes, fontsize=8.8, va="center")
        ax.text(0.19, y, wrap(row["loss_type"], 16), transform=ax.transAxes, fontsize=8.6, va="center")
        ax.text(0.37, y, wrap(row["speed_window"], 14), transform=ax.transAxes, fontsize=8.6, va="center")
        ax.text(0.53, y, wrap(row["first_pafos_action"], 16), transform=ax.transAxes, fontsize=8.6, va="center")
        ax.text(0.70, y, wrap(row["most_common_result"], 15), transform=ax.transAxes, fontsize=8.6, va="center")
        ax.text(0.82, y, f"{row['avg_threat']:.2f}", transform=ax.transAxes, fontsize=8.8, va="center")
        ax.text(0.93, y, f"{int(row['n'])}", transform=ax.transAxes, fontsize=8.8, va="center")
        y -= 0.085


def plot_speed_bars(ax, summary):
    if summary.empty:
        ax.text(0.5, 0.5, "No repeated timing windows found", transform=ax.transAxes, ha="center", va="center")
        return
    data = summary.sort_values("avg_threat")
    ax.barh(data.index, data["avg_threat"], color="#4169A8", alpha=0.86)
    for label, row in data.iterrows():
        ax.text(row["avg_threat"], label, f"  {row['avg_threat']:.2f} | n={int(row['n'])}", va="center", fontsize=8.7)
    ax.set_xlim(0, max(0.28, data["avg_threat"].max() * 1.22))
    ax.set_title("Timing: when is observed threat highest?", loc="left", fontweight="bold", fontsize=13)
    ax.set_xlabel("Average Pafos threat score after loss")
    style_axis(ax)


def plot_first_action_bars(ax, summary):
    if summary.empty:
        ax.text(0.5, 0.5, "No repeated transition patterns found", transform=ax.transAxes, ha="center", va="center")
        return
    data = summary.tail(8)
    ax.barh(data.index, data["avg_threat"], color="#2FA66A", alpha=0.86)
    for label, row in data.iterrows():
        ax.text(row["avg_threat"], label, f"  {row['avg_threat']:.2f} | n={int(row['n'])}", va="center", fontsize=8.7)
    ax.set_xlim(0, max(0.28, data["avg_threat"].max() * 1.22))
    ax.set_title("First action: which choices show highest observed threat?", loc="left", fontweight="bold", fontsize=13)
    ax.set_xlabel("Average Pafos threat score after loss")
    style_axis(ax)


def style_axis(ax):
    ax.grid(color="#D8D8D8", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", pad=8)


def wrap(value, width):
    return "\n".join(textwrap.wrap(str(value), width=width, break_long_words=False))


def save_fig(fig, output_path):
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    for name in LEGACY_ROOT_OUTPUTS:
        legacy_path = Path(__file__).resolve().parent / name
        if legacy_path.exists():
            legacy_path.unlink()
    patterns = build_patterns(load_statsbomb())
    pattern_summary = summarise(patterns)
    action_summary = first_action_summary(patterns)
    timing_summary = speed_summary(patterns)

    patterns.to_csv(OUTPUT_FOLDER / "dangerous_transition_pattern_events.csv", index=False)
    pattern_summary.to_csv(OUTPUT_FOLDER / "dangerous_transition_patterns.csv")
    action_summary.to_csv(OUTPUT_FOLDER / "first_action_transition_threat.csv")
    timing_summary.to_csv(OUTPUT_FOLDER / "transition_timing_threat.csv")

    output_png = OUTPUT_FOLDER / "dangerous_transition_patterns.png"
    plot_report(pattern_summary, action_summary, timing_summary, output_png)
    print(f"Saved {output_png}")
    if sys.platform == "darwin":
        subprocess.run(["open", str(output_png)], check=False)


if __name__ == "__main__":
    main()
