import json
import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from collections import Counter

folder = #statsbomb
target_team = "Pafos"

overall = Counter()
success = Counter()
failed = Counter()

for file in os.listdir(folder):
    if not file.endswith(".json"):
        continue

    with open(os.path.join(folder, file), encoding="utf-8") as f:
        data = json.load(f)

    for i in range(1, len(data)):

        event = data[i]

        # Pafos ball recovery event
        if event.get("type", {}).get("name") != "Ball Recovery":
            continue

        if event.get("possession_team", {}).get("name") != target_team:
            continue

        prev_event = data[i - 1]

        # opponent only
        if prev_event.get("possession_team", {}).get("name") == target_team:
            continue

        prev_type = prev_event.get("type", {}).get("name")
        if not prev_type:
            continue

        overall[prev_type] += 1

        if event.get("ball_recovery", {}).get("recovery_failure") == True:
            failed[prev_type] += 1
        else:
            success[prev_type] += 1


def sort_counter(counter):
    total = sum(counter.values())
    return sorted(counter.items(), key=lambda x: x[1] / total if total > 0 else 0, reverse=True)


def plot_pie(ax, data_dict, title):

    sorted_items = sort_counter(data_dict)

    labels = [x[0] for x in sorted_items]
    values = [x[1] for x in sorted_items]

    # ✅ dynamic colors (fixes your issue completely)
    cmap = cm.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(labels))]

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
            fontsize=9,
            fontweight="bold"
        )

    ax.set_aspect("equal")


fig = plt.figure(figsize=(18, 10))

ax1 = plt.subplot2grid((2, 2), (0, 0), colspan=2)
ax2 = plt.subplot2grid((2, 2), (1, 0))
ax3 = plt.subplot2grid((2, 2), (1, 1))

plot_pie(ax1, overall, "Opponent Actions Before Pafos Ball Recovery")
plot_pie(ax2, success, "Opponent Actions Before Successful Pafos Ball Recovery")
plot_pie(ax3, failed, "Opponent Actions Before Failed Pafos Ball Recovery")

plt.subplots_adjust(
    left=0.08,
    right=0.92,
    top=0.92,
    bottom=0.08,
    wspace=0.25,
    hspace=0.25
)

plt.savefig("opponent_pre_recovery_actions.png", dpi=300, bbox_inches='tight')
plt.show()