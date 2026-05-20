

import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
BASE_DIR = SCRIPT_DIR.parent
RECOVERY_CHAOS_DIR = BASE_DIR / "recovery_chaos"
TRANSITION_PATTERNS_DIR = RECOVERY_CHAOS_DIR / "transition_patterns"
HELPER_DIRS = [BASE_DIR, RECOVERY_CHAOS_DIR, TRANSITION_PATTERNS_DIR]
for helper_dir in HELPER_DIRS:
    if str(helper_dir) not in sys.path:
        sys.path.insert(0, str(helper_dir))

from dangerous_transition_patterns import (
    first_action,
    first_action_seconds,
    speed_window,
    transition_flags,
)
from recovery_chaos import (
    PROGRESS_METRES,
    TEAM,
    VALUE_WINDOW,
    attack_direction,
    control_sequence,
    load_statsbomb,
    orient_x,
    pafos_value,
    recovery_method,
    recovery_zone,
)


OUTPUT_FOLDER = SCRIPT_DIR / "transition_model_success"
MIN_GROUP_COUNT = 5
HIGH_THREAT_THRESHOLD = 0.35


def action_family(action):
    text = str(action).lower()
    if "carry" in text:
        return "Carry"
    if "pass" in text:
        return "Pass"
    if "shot" in text:
        return "Shot"
    if "no follow-up" in text:
        return "No follow-up"
    return "Other"


def build_table(events):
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
        action = first_action(sequence, recovery, left_to_right)
        seconds = first_action_seconds(sequence, recovery)
        flags = transition_flags(sequence, recovery, left_to_right)
        value = pafos_value(sequence, recovery, left_to_right)
        rows.append(
            {
                "zone": recovery_zone(orient_x(recovery["x"], left_to_right)),
                "loss_type": recovery_method(events, recovery),
                "first_action": action,
                "action_family": action_family(action),
                "speed_window": speed_window(seconds),
                "is_immediate": speed_window(seconds) == "0-2s immediate",
                **flags,
                **value,
            }
        )
    table = pd.DataFrame(rows)
    table["high_threat"] = table["post_recovery_value"] >= HIGH_THREAT_THRESHOLD
    table["model_pattern"] = table["is_immediate"] & table["action_family"].isin(["Carry", "Shot"])
    table["model_worked"] = table["model_pattern"] & table["high_threat"]
    return table


def group_summary(table, group_cols):
    summary = table.groupby(group_cols).agg(
        n=("post_recovery_value", "size"),
        avg_threat=("post_recovery_value", "mean"),
        high_threat_rate=("high_threat", "mean"),
        shot_rate=("shot", "mean"),
        box_entry_rate=("box_entry", "mean"),
        progression_rate=("progressed", "mean"),
        model_pattern_rate=("model_pattern", "mean"),
        model_worked_rate=("model_worked", "mean"),
        total_xg=("pafos_xg", "sum"),
    )
    summary = summary[summary["n"] >= MIN_GROUP_COUNT].copy()
    summary["work_score"] = summary["avg_threat"] * summary["model_pattern_rate"]
    return summary.sort_values("work_score", ascending=False).round(3)


def plot_report(condition_summary, action_summary, output_path):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    grid = fig.add_gridspec(2, 1, height_ratios=[1.45, 1.0])
    fig.subplots_adjust(left=0.10, right=0.94, top=0.83, bottom=0.12, hspace=0.42)
    fig.text(0.06, 0.93, "When Does Pafos' Transition Model Work?", fontsize=21, fontweight="bold")
    fig.text(
        0.06,
        0.885,
        f"High-value means the post-recovery threat score reaches at least {HIGH_THREAT_THRESHOLD}; this is a share of cases, not a goal probability.",
        fontsize=10.5,
        color="#555555",
    )

    plot_condition_table(fig.add_subplot(grid[0]), condition_summary)
    plot_action_success(fig.add_subplot(grid[1]), action_summary)

    fig.text(
        0.06,
        0.055,
        f"High threat means post-recovery value >= {HIGH_THREAT_THRESHOLD}. Threat combines xG, box entry, final-third entry and {PROGRESS_METRES}m progression within {VALUE_WINDOW}s. Groups with n < {MIN_GROUP_COUNT} are excluded.",
        fontsize=8.8,
        color="#666666",
    )
    save_fig(fig, output_path)
    plt.close()


def plot_condition_table(ax, summary):
    ax.axis("off")
    ax.set_title("Best repeated conditions", loc="left", fontweight="bold", fontsize=13)
    data = summary.head(8).reset_index()
    columns = [
        ("Zone", 0.02),
        ("Loss type", 0.18),
        ("First action", 0.38),
        ("Threat", 0.58),
        (">=0.35 share", 0.67),
        ("Immediate\n+ high", 0.81),
        ("n", 0.93),
    ]
    for label, x in columns:
        ax.text(x, 0.90, label, transform=ax.transAxes, fontsize=9.3, fontweight="bold")
    y = 0.78
    max_score = max(data["work_score"].max(), 0.01) if not data.empty else 0.01
    for _, row in data.iterrows():
        shade = 0.96 - 0.28 * min(row["work_score"] / max_score, 1)
        ax.add_patch(plt.Rectangle((0.01, y - 0.035), 0.97, 0.07, transform=ax.transAxes, color=(shade, 0.98, shade), zorder=0))
        ax.text(0.02, y, wrap(row["zone"], 16), transform=ax.transAxes, fontsize=8.5, va="center")
        ax.text(0.18, y, wrap(row["loss_type"], 18), transform=ax.transAxes, fontsize=8.5, va="center")
        ax.text(0.38, y, wrap(row["action_family"], 14), transform=ax.transAxes, fontsize=8.5, va="center")
        ax.text(0.58, y, f"{row['avg_threat']:.2f}", transform=ax.transAxes, fontsize=8.6, va="center")
        ax.text(0.68, y, f"{row['high_threat_rate']:.0%}", transform=ax.transAxes, fontsize=8.6, va="center")
        ax.text(0.81, y, f"{row['model_worked_rate']:.0%}", transform=ax.transAxes, fontsize=8.6, va="center")
        ax.text(0.93, y, f"{int(row['n'])}", transform=ax.transAxes, fontsize=8.6, va="center")
        y -= 0.085


def plot_action_success(ax, action_summary):
    if action_summary.empty:
        return empty_panel(ax, "No repeated first actions found")
    data = action_summary.sort_values("avg_threat", ascending=True)
    ax.barh(data.index, data["avg_threat"], color="#4169A8", alpha=0.86)
    for label, row in data.iterrows():
        ax.text(row["avg_threat"], label, f"  {row['avg_threat']:.2f} | >=0.35 {row['high_threat_rate']:.0%} | n={int(row['n'])}", va="center", fontsize=8.3)
    ax.set_title("Which first actions actually create value?", loc="left", fontweight="bold", fontsize=12.5)
    ax.set_xlabel("Average Pafos threat")
    ax.set_xlim(0, max(0.35, data["avg_threat"].max() * 1.28))
    style(ax)


def empty_panel(ax, title):
    ax.set_title(title, loc="left", fontweight="bold")
    ax.text(0.5, 0.5, "No usable sample", transform=ax.transAxes, ha="center", va="center", color="#777777")
    style(ax)


def style(ax):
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
    table = build_table(load_statsbomb())
    condition_summary = group_summary(table, ["zone", "loss_type", "action_family"])
    action_summary = group_summary(table, ["action_family"])

    table.to_csv(OUTPUT_FOLDER / "transition_model_success_events.csv", index=False)
    condition_summary.to_csv(OUTPUT_FOLDER / "transition_model_success_conditions.csv")
    action_summary.to_csv(OUTPUT_FOLDER / "transition_model_success_by_first_action.csv")

    output_png = OUTPUT_FOLDER / "transition_model_success.png"
    plot_report(condition_summary, action_summary, output_png)
    print(f"Saved {output_png}")
    if sys.platform == "darwin":
        subprocess.run(["open", str(output_png)], check=False)


if __name__ == "__main__":
    main()
