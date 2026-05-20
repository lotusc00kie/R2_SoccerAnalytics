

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


OUTPUT_FOLDER = SCRIPT_DIR / "opponent_adaptation"
MIN_MATCH_RECOVERIES = 5


def opponent_by_match(events):
    opponents = {}
    for match_id, match_events in events.groupby("match_id"):
        candidates = match_events[match_events["team"].notna() & (match_events["team"] != TEAM)]["team"]
        opponents[match_id] = candidates.value_counts().index[0] if not candidates.empty else str(match_id)
    return opponents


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


def build_transition_table(events):
    directions = attack_direction(events)
    opponents = opponent_by_match(events)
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
                "match_id": recovery["match_id"],
                "opponent": opponents.get(recovery["match_id"], str(recovery["match_id"])),
                "zone": recovery_zone(orient_x(recovery["x"], left_to_right)),
                "loss_type": recovery_method(events, recovery),
                "first_action": action,
                "action_family": action_family(action),
                "speed_window": speed_window(seconds),
                "first_action_seconds": seconds,
                **flags,
                **value,
            }
        )
    return pd.DataFrame(rows)


def summarise_by_opponent(table):
    summary = table.groupby("opponent").agg(
        recoveries=("post_recovery_value", "size"),
        avg_threat=("post_recovery_value", "mean"),
        total_threat=("post_recovery_value", "sum"),
        avg_xg=("pafos_xg", "mean"),
        shot_rate=("shot", "mean"),
        box_entry_rate=("box_entry", "mean"),
        progression_rate=("progressed", "mean"),
        immediate_rate=("speed_window", lambda x: (x == "0-2s immediate").mean()),
        carry_first_rate=("action_family", lambda x: (x == "Carry").mean()),
        pass_first_rate=("action_family", lambda x: (x == "Pass").mean()),
        duel_second_ball_rate=("loss_type", lambda x: (x == "Duel / second ball").mean()),
        pressure_regain_rate=("loss_type", lambda x: (x == "Pressure before regain").mean()),
    )
    summary = summary[summary["recoveries"] >= MIN_MATCH_RECOVERIES]
    return summary.sort_values("avg_threat", ascending=False).round(3)


def plot_report(summary, output_path):
    fig = plt.figure(figsize=(15, 9), facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.4, 1.0])
    fig.subplots_adjust(left=0.16, right=0.95, top=0.80, bottom=0.16, wspace=0.34)
    fig.text(0.07, 0.92, "Opponent-Specific Transition Adaptation", fontsize=21, fontweight="bold")
    fig.text(
        0.07,
        0.875,
        "Match-by-match view: does Pafos change the first action and transition threat depending on the opponent?",
        fontsize=10.5,
        color="#555555",
    )

    plot_metric_heatmap(fig.add_subplot(grid[0]), summary)
    plot_threat_bars(fig.add_subplot(grid[1]), summary)

    fig.text(
        0.07,
        0.06,
        f"Only opponents with at least {MIN_MATCH_RECOVERIES} Pafos recoveries are shown. Threat score combines xG, box entry, final-third entry and forward progression within {VALUE_WINDOW}s.",
        fontsize=8.8,
        color="#666666",
    )
    save_fig(fig, output_path)
    plt.close()


def plot_metric_heatmap(ax, summary):
    if summary.empty:
        return empty_panel(ax, "No opponent sample large enough")
    metrics = [
        ("Immediate", "immediate_rate"),
        ("Carry first", "carry_first_rate"),
        ("Pass first", "pass_first_rate"),
        ("Second-ball", "duel_second_ball_rate"),
        ("Pressure regain", "pressure_regain_rate"),
        ("Shot", "shot_rate"),
        ("Box entry", "box_entry_rate"),
    ]
    matrix = summary[[col for _, col in metrics]].to_numpy(dtype=float) * 100
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_yticks(range(len(summary)))
    ax.set_yticklabels([wrap_label(label, 18) for label in summary.index], fontsize=9.2)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([wrap_label(label, 12) for label, _ in metrics], rotation=0, ha="center", fontsize=8.5)
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = matrix[row_idx, col_idx]
            text_color = "white" if value >= 65 else "#222222"
            ax.text(
                col_idx,
                row_idx,
                f"{value:.0f}%",
                ha="center",
                va="center",
                fontsize=8.0,
                color=text_color,
                fontweight="bold" if value >= 65 else "normal",
            )
    ax.set_title("How Pafos' transition behaviour changes by opponent", loc="left", fontweight="bold", fontsize=12.5, pad=14)
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.colorbar(image, ax=ax, fraction=0.035, pad=0.025, label="Share of recoveries (%)")


def plot_threat_bars(ax, summary):
    if summary.empty:
        return empty_panel(ax, "No opponent sample large enough")
    data = summary.sort_values("avg_threat", ascending=True)
    ax.barh(data.index, data["avg_threat"], color="#2E9F65", alpha=0.9)
    for label, row in data.iterrows():
        ax.text(
            row["avg_threat"],
            label,
            f"  {row['avg_threat']:.2f} | n={int(row['recoveries'])}",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, max(0.35, data["avg_threat"].max() * 1.25))
    ax.set_title("Which opponents allowed the most threat?", loc="left", fontweight="bold", fontsize=12.5)
    ax.set_xlabel("Average Pafos threat after recovery")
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


def wrap_label(label, width):
    return "\n".join(textwrap.wrap(str(label), width=width, break_long_words=False))


def save_fig(fig, output_path):
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    table = build_transition_table(load_statsbomb())
    summary = summarise_by_opponent(table)

    table.to_csv(OUTPUT_FOLDER / "opponent_transition_adaptation_events.csv", index=False)
    summary.to_csv(OUTPUT_FOLDER / "opponent_transition_adaptation_summary.csv")

    output_png = OUTPUT_FOLDER / "opponent_transition_adaptation.png"
    plot_report(summary, output_png)
    print(f"Saved {output_png}")
    if sys.platform == "darwin":
        subprocess.run(["open", str(output_png)], check=False)


if __name__ == "__main__":
    main()
