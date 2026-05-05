import json
import os
import matplotlib.pyplot as plt
from collections import Counter

folder = r"C:\Users\jhaya\Desktop\ETH\FS26\Soccer Analytics\statsbomb"
target_team = "Pafos"

color_map = {
    "Carry": "#3288bd",
    "Pass": "#66c2a5",
    "Pressure": "#99c793",
    "Ball Recovery": "#c1cf7e",
    "Shot": "#eacd7d",
    "Clearance": "#fdae61",
    "Miscontrol": "#f46d43",
    "Injury Stoppage": "#d53e4f",
    "Duel": "#9e0142",
    "Bad Behaviour": "#5e4fa2"
}

overall = Counter()
success = Counter()
failed = Counter()

for file in os.listdir(folder):
    if not file.endswith(".json"):
        continue

    with open(os.path.join(folder, file), encoding="utf-8") as f:
        data = json.load(f)

    for i in range(len(data) - 1):

        event = data[i]

        if event.get("type", {}).get("name") != "Ball Recovery":
            continue

        if event.get("possession_team", {}).get("name") != target_team:
            continue

        next_event = data[i + 1]

        if next_event.get("possession_team", {}).get("name") != target_team:
            continue

        next_type = next_event.get("type", {}).get("name")

        if not next_type:
            continue

        overall[next_type] += 1

        if event.get("ball_recovery", {}).get("recovery_failure") == True:
            failed[next_type] += 1
        else:
            success[next_type] += 1


def sort_counter(counter):
    total = sum(counter.values())
    return sorted(counter.items(), key=lambda x: x[1] / total if total > 0 else 0, reverse=True)


def plot_pie(ax, data_dict, title):

    sorted_items = sort_counter(data_dict)

    labels = [x[0] for x in sorted_items]
    values = [x[1] for x in sorted_items]
    colors = [color_map.get(l, "#999999") for l in labels]

    ax.pie(
        values,
        colors=colors,
        startangle=90,
        labels=None,
        wedgeprops={"edgecolor": "white", "linewidth": 1}
    )

    ax.set_title(title, fontsize=12)

    total = sum(values)
    y_start = 0.75
    step = 0.14

    for i, (l, v) in enumerate(zip(labels, values)):
        pct = (v / total) * 100 if total > 0 else 0

        ax.text(
            1.05,
            y_start - i * step,
            f"{l}: {v} ({pct:.1f}%)",
            color=color_map.get(l, "#000"),
            fontsize=9,
            fontweight="bold"
        )

    ax.set_aspect("equal")


fig = plt.figure(figsize=(18, 10))

ax1 = plt.subplot2grid((2, 2), (0, 0), colspan=2)
ax2 = plt.subplot2grid((2, 2), (1, 0))
ax3 = plt.subplot2grid((2, 2), (1, 1))

plot_pie(ax1, overall, "Overall Pafos Post-Recovery Actions")
plot_pie(ax2, success, "Successful Post-Recovery Actions")
plot_pie(ax3, failed, "Failed Post-Recovery Actions")

plt.subplots_adjust(
    left=0.08,
    right=0.92,
    top=0.92,
    bottom=0.08,
    wspace=0.25,
    hspace=0.25
)

plt.savefig("rec_actions.png", dpi=300, bbox_inches='tight')
plt.show()