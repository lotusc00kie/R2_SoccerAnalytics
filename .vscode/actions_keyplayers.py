import json
import os
import matplotlib.pyplot as plt
from collections import Counter
import textwrap

folder = #statsbomb
target_team = "Pafos"

bruno_name = "Bruno Felipe Souza da Silva"
pedro_name = "Pedro Filipe Figueiredo Rodrigues"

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

bruno_success = Counter()
bruno_failed = Counter()
pedro_success = Counter()
pedro_failed = Counter()

for file in os.listdir(folder):
    if not file.endswith(".json"):
        continue
    with open(os.path.join(folder, file), encoding="utf-8") as f:
        data = json.load(f)

    for i in range(len(data) - 1):
        event = data[i]

        if event.get("type", {}).get("name") != "Ball Recovery":
            continue

        if event.get("team", {}).get("name") != target_team:
            continue

        player_name = event.get("player", {}).get("name")

        next_event = data[i + 1]
        next_type = next_event.get("type", {}).get("name")

        if not next_type:
            continue

        failed_recovery = (
            "ball_recovery" in event and
            event["ball_recovery"].get("recovery_failure") == True
        )

        if player_name == bruno_name:
            if failed_recovery:
                bruno_failed[next_type] += 1
            else:
                bruno_success[next_type] += 1

        if player_name == pedro_name:
            if failed_recovery:
                pedro_failed[next_type] += 1
            else:
                pedro_success[next_type] += 1


def sort_counter(counter):
    total = sum(counter.values())
    return sorted(
        counter.items(),
        key=lambda x: x[1] / total if total > 0 else 0,
        reverse=True
    )


def plot_pie(ax, data_dict, title):
    sorted_items = sort_counter(data_dict)
    labels = [x[0] for x in sorted_items]
    values = [x[1] for x in sorted_items]
    total = sum(values)
    legend_labels = [
        f"{l}: {v} ({(v/total)*100:.1f}%)"
        for l, v in zip(labels, values)
    ]
    colors = [color_map.get(l, "#999999") for l in labels]
    wedges, _ = ax.pie(
        values,
        colors=colors,
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1}
    )
    ax.legend(
        wedges,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        fontsize=9,
        frameon=False
    )
    wrapped_title = "\n".join(textwrap.wrap(title, width=25))
    ax.set_title(wrapped_title, fontsize=14, pad=12)
    ax.set_aspect("equal")


fig, axes = plt.subplots(2, 2, figsize=(16, 12))

plot_pie(axes[0][0], bruno_success, "Bruno Post Successful Ball Recovery Actions")
plot_pie(axes[0][1], bruno_failed, "Bruno Post Failed Ball Recovery Actions")
plot_pie(axes[1][0], pedro_success, "Pêpê Post Successful Ball Recovery Actions")
plot_pie(axes[1][1], pedro_failed, "Pêpê Post Failed Ball Recovery Actions")

plt.subplots_adjust(bottom=0.15, wspace=0.35, hspace=0.8)
plt.savefig("player_recovery_actions.png",
            dpi=300, bbox_inches='tight')
plt.show()