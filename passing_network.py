import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

events_folder = #statsbomb

post_recovery_passes = []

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

                    # Find next pass by Pafos
                    for j in range(i + 1, min(i + 5, len(data))):
                        p = data[j]

                        if (
                            p["type"]["name"] == "Pass"
                            and p.get("team", {}).get("name") == "Pafos"
                            and "location" in p
                            and "end_location" in p.get("pass", {})
                        ):

                            outcome = p["pass"].get("outcome", {}).get("name", "Complete")

                            post_recovery_passes.append({
                                "start": p["location"],
                                "end": p["pass"]["end_location"],
                                "outcome": outcome
                            })

                            break


def draw_pitch(ax):
    ax.set_facecolor('#4a7c3f')

    for i in range(0, 120, 12):
        color = '#4a7c3f' if (i // 12) % 2 == 0 else '#3d6e35'
        ax.add_patch(
            patches.Rectangle(
                (i, 0),
                12,
                80,
                facecolor=color,
                zorder=0
            )
        )

    lw = 1.5
    c = 'white'

    # Outer lines
    ax.plot([0, 120, 120, 0, 0], [0, 0, 80, 80, 0], color=c, linewidth=lw)

    # Halfway line
    ax.plot([60, 60], [0, 80], color=c, linewidth=lw)

    # Centre circle
    centre = plt.Circle((60, 40), 10, color=c, fill=False, linewidth=lw)
    ax.add_patch(centre)

    # Centre spot
    ax.scatter(60, 40, color=c, s=10, zorder=3)

    # Left penalty area
    ax.plot([0, 18, 18, 0], [18, 18, 62, 62], color=c, linewidth=lw)

    # Left 6-yard box
    ax.plot([0, 6, 6, 0], [30, 30, 50, 50], color=c, linewidth=lw)

    # Left penalty spot
    ax.scatter(12, 40, color=c, s=10, zorder=3)

    # Right penalty area
    ax.plot([120, 102, 102, 120], [18, 18, 62, 62], color=c, linewidth=lw)

    # Right 6-yard box
    ax.plot([120, 114, 114, 120], [30, 30, 50, 50], color=c, linewidth=lw)

    # Right penalty spot
    ax.scatter(108, 40, color=c, s=10, zorder=3)

    ax.set_xlim(-2, 122)
    ax.set_ylim(-2, 82)

    ax.axis('off')
    ax.set_aspect('equal')


# ---------------- PASS MAP ----------------
fig, ax = plt.subplots(figsize=(12, 7), facecolor='#1a1a2e')

draw_pitch(ax)

for p in post_recovery_passes:
    sx, sy = p["start"]
    ex, ey = p["end"]

    color = '#44ff44' if (
        p["outcome"] == "Complete" or p["outcome"] is None
    ) else '#ff4444'

    ax.annotate(
        "",
        xy=(ex, ey),
        xytext=(sx, sy),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=0.6,
            mutation_scale=8,
            alpha=0.5
        )
    )

ax.set_title(
    "Pafos First Pass After Recovery\n(green=complete, red=incomplete)",
    color='white',
    fontsize=11,
    pad=8
)

plt.tight_layout()

plt.savefig(
    "pafos_pass_map.png",
    dpi=300,
    bbox_inches='tight',
    facecolor=fig.get_facecolor()
)

plt.show()