import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import defaultdict
import numpy as np


events_folder = #statsbomb

post_recovery_passes = []
pass_connections = defaultdict(int)  # for passing network

for file in os.listdir(events_folder):
    if file.endswith(".json"):
        with open(os.path.join(events_folder, file), encoding="utf-8") as f:
            data = json.load(f)
            for i in range(len(data)):
                e = data[i]
                if (e["type"]["name"] == "Ball Recovery" and
                    e.get("team", {}).get("name") == "Pafos" and
                    e.get("ball_recovery", {}).get("recovery_failure") is not True):
                    
                    # Find next pass by Pafos
                    for j in range(i+1, min(i+5, len(data))):
                        p = data[j]
                        if (p["type"]["name"] == "Pass" and
                            p.get("team", {}).get("name") == "Pafos" and
                            "location" in p and
                            "end_location" in p.get("pass", {})):
                            
                            passer = p.get("player", {}).get("name", "Unknown")
                            recipient = p.get("pass", {}).get("recipient", {}).get("name", "Unknown")
                            outcome = p["pass"].get("outcome", {}).get("name", "Complete")

                            if not passer or not recipient:
                                continue
                            
                            post_recovery_passes.append({
                                "start": p["location"],
                                "end": p["pass"]["end_location"],
                                "outcome": outcome,
                                "passer": passer,
                                "recipient": recipient,
                                "height": p["pass"].get("height", {}).get("name", ""),
                            })
                            
                            pass_connections[(passer, recipient)] += 1
                            break

# ---------------- PLOT 1: Arrow map ----------------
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

fig, axes = plt.subplots(1, 2, figsize=(20, 7), facecolor='#1a1a2e')

# Arrow map — complete vs incomplete
draw_pitch(axes[0])
for p in post_recovery_passes:
    sx, sy = p["start"]
    ex, ey = p["end"]
    color = '#44ff44' if p["outcome"] == "Complete" or p["outcome"] is None else '#ff4444'
    axes[0].annotate("", xy=(ex, ey), xytext=(sx, sy),
                arrowprops=dict(arrowstyle="-|>",
                               color=color,
                               lw=0.6,
                               mutation_scale=8,
                               alpha=0.5))
axes[0].set_title("Pafos First Pass After Recovery\n(green=complete, red=incomplete)",
                  color='white', fontsize=11, pad=8)

# Passing network
draw_pitch(axes[1])

# Get average positions per player
player_positions = defaultdict(list)
for p in post_recovery_passes:
    player_positions[p["passer"]].append(p["start"])
    player_positions[p["recipient"]].append(p["end"])

avg_positions = {
    player: (np.mean([pos[0] for pos in positions]),
             np.mean([pos[1] for pos in positions]))
    for player, positions in player_positions.items()
    if len(positions) >= 2
}

# Draw connections
max_conn = max(pass_connections.values()) if pass_connections else 1
for (passer, recipient), count in pass_connections.items():
    if passer in avg_positions and recipient in avg_positions:
        x1, y1 = avg_positions[passer]
        x2, y2 = avg_positions[recipient]
        lw = (count / max_conn) * 6
        axes[1].plot([x1, x2], [y1, y2],
                    color='#ffdd00', linewidth=lw, alpha=0.6, zorder=3)

# Draw player nodes
for player, (x, y) in avg_positions.items():
    axes[1].scatter(x, y, color='#004D98', s=150,
                   zorder=5, edgecolors='white', linewidths=1)
    if not player or player == "Unknown":
        continue
    short_name = player.split()[-1] if player else ""
    axes[1].text(x, y+2, short_name, color='white',
                fontsize=6, ha='center', zorder=6)

axes[1].set_title("Pafos Passing Network After Recovery",
                  color='white', fontsize=11, pad=8)

plt.suptitle("Pafos Passing Patterns After Ball Recovery",
             color='white', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("pafos_passing_patterns.png", dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.show()