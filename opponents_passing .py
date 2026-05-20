import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

events_folder = #statsbomb

opp_passes_to_recovery = []  # opponent passes that led to a Pafos recovery
opp_passes_normal = []       # all other opponent passes

for file in os.listdir(events_folder):
    if file.endswith(".json"):
        with open(os.path.join(events_folder, file), encoding="utf-8") as f:
            data = json.load(f)
            for i in range(len(data)):
                e = data[i]
                if (e["type"]["name"] == "Pass" and
                    e.get("team", {}).get("name") != "Pafos" and
                    "location" in e and
                    "end_location" in e.get("pass", {})):
                    
                    # Check if next few events include a Pafos ball recovery
                    led_to_recovery = False
                    for j in range(i+1, min(i+4, len(data))):
                        if (data[j]["type"]["name"] == "Ball Recovery" and
                            data[j].get("team", {}).get("name") == "Pafos"):
                            led_to_recovery = True
                            break
                    
                    if led_to_recovery:
                        opp_passes_to_recovery.append({
                            "start": e["location"],
                            "end": e["pass"]["end_location"]
                        })
                    else:
                        opp_passes_normal.append({
                            "start": e["location"],
                            "end": e["pass"]["end_location"]
                        })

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
    # Left penalty box
    ax.plot([0,18,18,0], [18,18,62,62], color=c, linewidth=lw)
    ax.plot([0,6,6,0], [30,30,50,50], color=c, linewidth=lw)
    ax.scatter(12, 40, color=c, s=10, zorder=3)
    # Right penalty box
    ax.plot([120,102,102,120], [18,18,62,62], color=c, linewidth=lw)
    ax.plot([120,114,114,120], [30,30,50,50], color=c, linewidth=lw)
    ax.scatter(108, 40, color=c, s=10, zorder=3)
    ax.set_xlim(-2, 122)
    ax.set_ylim(-2, 82)
    ax.axis('off')
    ax.set_aspect('equal')

# ---------------- PLOT ----------------
fig, axes = plt.subplots(1, 2, figsize=(20, 7), facecolor='#1a1a2e')

titles = ["Opponent Passes → Led to Ball Recovery of Pafos",
          "Opponent Passes → Did NOT lead to Ball Recovery of Pafos"]
datasets = [opp_passes_to_recovery, opp_passes_normal]
colors = ['#ff4444', '#aaaaaa']

for idx, ax in enumerate(axes):
    draw_pitch(ax)
    for p in datasets[idx][:200]:  # limit for readability
        sx, sy = p["start"]
        ex, ey = p["end"]
        ax.annotate("", xy=(ex, ey), xytext=(sx, sy),
                    arrowprops=dict(arrowstyle="-|>",
                                   color=colors[idx],
                                   lw=0.5,
                                   mutation_scale=8,
                                   alpha=0.4))
    ax.set_title(titles[idx], color='white', fontsize=11, pad=8)

plt.suptitle("Opponent Passing Patterns vs Pafos",
             color='white', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("opponent_passing_patterns.png", dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.show()