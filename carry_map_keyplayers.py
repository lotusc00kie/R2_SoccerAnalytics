import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

events_folder = #statsbomb

bruno = "Bruno Felipe Souza da Silva"
pepe = "Pedro Filipe Figueiredo Rodrigues"

bruno_carries = []
pepe_carries = []

for file in os.listdir(events_folder):
    if file.endswith(".json"):
        with open(os.path.join(events_folder, file), encoding="utf-8") as f:
            data = json.load(f)
            for i in range(len(data)):
                e = data[i]
                if (e["type"]["name"] == "Ball Recovery" and
                    e.get("team", {}).get("name") == "Pafos"):

                    player = e.get("player", {}).get("name", "")

                    for j in range(i+1, min(i+5, len(data))):
                        c = data[j]
                        if (c["type"]["name"] == "Carry" and
                            c.get("team", {}).get("name") == "Pafos"):

                            for k in range(j+1, min(j+3, len(data))):
                                next_event = data[k]
                                if next_event.get("team", {}).get("name") == "Pafos":
                                    outcome = next_event["type"]["name"]
                                    carry = {
                                        "start": c["location"],
                                        "end": c.get("carry", {}).get("end_location", c["location"]),
                                        "outcome": outcome
                                    }
                                    if player == bruno:
                                        bruno_carries.append(carry)
                                    elif player == pepe:
                                        pepe_carries.append(carry)
                                    break
                            break

# ---------------- PITCH FUNCTION ----------------
def draw_pitch(ax):
    ax.set_facecolor('#4a7c3f')
    for i in range(0, 120, 12):
        color = '#4a7c3f' if (i // 12) % 2 == 0 else '#3d6e35'
        ax.add_patch(patches.Rectangle((i, 0), 12, 80,
            facecolor=color, zorder=0))
    lw, c = 1.5, 'white'
    ax.plot([0,120,120,0,0], [0,0,80,80,0], color=c, linewidth=lw)
    ax.plot([60,60], [0,80], color=c, linewidth=lw)
    centre = plt.Circle((60,40), 10, color=c, fill=False, linewidth=lw)
    ax.add_patch(centre)
    ax.scatter(60, 40, color=c, s=10, zorder=3)
    ax.plot([0,18,18,0], [18,18,62,62], color=c, linewidth=lw)
    ax.plot([0,6,6,0], [30,30,50,50], color=c, linewidth=lw)
    ax.scatter(12, 40, color=c, s=10, zorder=3)
    ax.plot([120,102,102,120], [18,18,62,62], color=c, linewidth=lw)
    ax.plot([120,114,114,120], [30,30,50,50], color=c, linewidth=lw)
    ax.scatter(108, 40, color=c, s=10, zorder=3)
    ax.set_xlim(-2, 122)
    ax.set_ylim(-2, 82)
    ax.axis('off')
    ax.set_aspect('equal')

# ---------------- COLOR MAP ----------------
outcome_colors = {
    "Pass": "#4488ff",
    "Shot": "#ff4444",
    "Dribble": "#ffdd00",
    "Pressure": "#ff8800",
    "Dispossessed": "#ff0000",
    "Miscontrol": "#aa0000",
    "Duel": "#ff6600",
    "Ball Recovery": "#00cc44",
    "Clearance": "#888888",
    "Foul Won": "#00ffff",
}
default_color = "#ffffff"

# ---------------- PLOT ----------------
fig, axes = plt.subplots(1, 2, figsize=(20, 7), facecolor='#1a1a2e')

datasets = [
    (bruno_carries, bruno),
    (pepe_carries, pepe),
]

for idx, (carries, title) in enumerate(datasets):
    ax = axes[idx]
    draw_pitch(ax)

    for carry in carries:
        sx, sy = carry["start"]
        ex, ey = carry["end"]
        color = outcome_colors.get(carry["outcome"], default_color)
        ax.annotate("", xy=(ex, ey), xytext=(sx, sy),
                    arrowprops=dict(arrowstyle="-|>",
                                   color=color,
                                   lw=0.8,
                                   mutation_scale=8,
                                   alpha=0.7))

    # Legend
    legend_items = [plt.Line2D([0], [0], color=outcome_colors.get(k, default_color),
                               linewidth=2, label=k)
                    for k in outcome_colors.keys()]
    ax.legend(handles=legend_items, loc='lower right',
               facecolor='#1a1a2e', labelcolor='white',
               fontsize=7, framealpha=0.8)

    ax.set_title(title, color='white', fontsize=12, fontweight='bold', pad=8)

plt.suptitle("Carry Direction After Recovery — Key Players",
             color='white', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("key_players_carry_map.png",
            dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.show()