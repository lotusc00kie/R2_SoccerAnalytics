import json
import os
import matplotlib.pyplot as plt
from collections import defaultdict

events_folder = #statsbomb

carry_outcomes = defaultdict(int)

# ---------------- LOAD DATA ----------------
for file in os.listdir(events_folder):
    if file.endswith(".json"):

        with open(os.path.join(events_folder, file), encoding="utf-8") as f:
            data = json.load(f)

            for i in range(len(data)):
                e = data[i]

                if (
                    e["type"]["name"] == "Ball Recovery"
                    and e.get("team", {}).get("name") == "Pafos"
                    and e.get("ball_recovery", {}).get("recovery_failure") is not True
                ):

                    # find carry after recovery
                    for j in range(i + 1, min(i + 5, len(data))):
                        c = data[j]

                        if (
                            c["type"]["name"] == "Carry"
                            and c.get("team", {}).get("name") == "Pafos"
                        ):

                            # find next action after carry
                            for k in range(j + 1, min(j + 3, len(data))):
                                next_event = data[k]

                                if next_event.get("team", {}).get("name") == "Pafos":
                                    outcome = next_event["type"]["name"]
                                    carry_outcomes[outcome] += 1
                                    break

                            break

# ---------------- COLORS ----------------
outcome_colors = {
    "Pass": "#4488ff",
    "Shot": "#ff4444",
    "Dribble": "#f2d307ff",
    "Pressure": "#ff8800",
    "Dispossessed": "#ff0000",
    "Miscontrol": "#aa0000",
    "Duel": "#ff6600",
    "Ball Recovery": "#00cc44",
    "Clearance": "#888888",
    "Foul Won": "#00ffff",
    "Carry": "#aaaaaa",
}

default_color = "#cccccc"

# ---------------- DATA ----------------
labels = list(carry_outcomes.keys())
values = list(carry_outcomes.values())

colors = [
    outcome_colors.get(label, default_color)
    for label in labels
]

total = sum(values)

# ---------------- PIE CHART ----------------
fig, ax = plt.subplots(figsize=(9, 9))

# white background
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

wedges, texts = ax.pie(
    values,
    colors=colors,
    startangle=140
)

# custom colored labels
legend_labels = [
    f"{label}: {value} ({value / total * 100:.1f}%)"
    for label, value in zip(labels, values)
]

legend = ax.legend(
    wedges,
    legend_labels,
    title="Outcomes",
    loc="center left",
    bbox_to_anchor=(1, 0.5),
    fontsize=10
)

# make each legend text match pie slice color
for text, color in zip(legend.get_texts(), colors):
    text.set_color(color)

ax.set_title(
    "Outcomes After Carry Following Ball Recovery",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "carry_piechart.png",
    dpi=300,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)

plt.show()