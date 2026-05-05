import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

events_folder = r"C:\Users\jhaya\Desktop\ETH\FS26\Soccer Analytics\statsbomb"
tracking_folder = r"C:\Users\jhaya\Desktop\ETH\FS26\Soccer Analytics\skillcorner"

target_player = "Bruno Felipe Souza da Silva"
pafos_color = "#004D98"
opp_color = "#A50044"

# ---------------- PITCH DRAWING FUNCTION ----------------
def draw_pitch(ax):
    grass_color = '#4CAF50'  # nicer visible green

    # Draw full pitch as rectangle (this fixes your issue)
    ax.add_patch(
        patches.Rectangle((0, 0), 105, 68,
                          facecolor=grass_color,
                          edgecolor='none',
                          zorder=0)
    )

    lw = 1.5
    c = 'white'

    # Outline
    ax.plot([0,105,105,0,0], [0,0,68,68,0], color=c, linewidth=lw)

    # Halfway line
    ax.plot([52.5, 52.5], [0, 68], color=c, linewidth=lw)

    # Centre circle
    centre = plt.Circle((52.5, 34), 9.15, color=c, fill=False, linewidth=lw)
    ax.add_patch(centre)
    ax.scatter(52.5, 34, color=c, s=10, zorder=3)

    # Left penalty box
    ax.plot([0, 16.5, 16.5, 0], [13.84, 13.84, 54.16, 54.16], color=c, linewidth=lw)
    ax.plot([0, 5.5, 5.5, 0], [24.84, 24.84, 43.16, 43.16], color=c, linewidth=lw)
    ax.scatter(11, 34, color=c, s=10, zorder=3)

    arc_left = patches.Arc((11, 34), 18.3, 18.3,
                           theta1=307, theta2=53,
                           color=c, linewidth=lw)
    ax.add_patch(arc_left)

    # Right penalty box
    ax.plot([105, 88.5, 88.5, 105], [13.84, 13.84, 54.16, 54.16], color=c, linewidth=lw)
    ax.plot([105, 99.5, 99.5, 105], [24.84, 24.84, 43.16, 43.16], color=c, linewidth=lw)
    ax.scatter(94, 34, color=c, s=10, zorder=3)

    arc_right = patches.Arc((94, 34), 18.3, 18.3,
                            theta1=127, theta2=233,
                            color=c, linewidth=lw)
    ax.add_patch(arc_right)

    # Goals
    ax.plot([0, -2, -2, 0], [30.34, 30.34, 37.66, 37.66], color=c, linewidth=lw)
    ax.plot([105, 107, 107, 105], [30.34, 30.34, 37.66, 37.66], color=c, linewidth=lw)

    ax.set_xlim(-3, 108)
    ax.set_ylim(-3, 71)
    ax.axis('off')
    ax.set_aspect('equal')

# ---------------- LOAD TRACKING ----------------
tracking_data = {}
for match_folder in os.listdir(tracking_folder):
    match_path = os.path.join(tracking_folder, match_folder)
    if os.path.isdir(match_path):
        for file in os.listdir(match_path):
            if file.endswith(".jsonl"):
                frames = []
                with open(os.path.join(match_path, file), "r") as f:
                    for line in f:
                        frames.append(json.loads(line))
                tracking_data[match_folder] = frames

def get_frame(frames, t):
    return min(frames, key=lambda f: abs(f["timestamp"] - t))

# ---------------- FIND FAILED BRUNO SEQUENCES ----------------
failed = []

for file in os.listdir(events_folder):
    if file.endswith(".json"):
        match_id = file.replace(".json", "")
        if match_id not in tracking_data:
            continue
        frames = tracking_data[match_id]
        with open(os.path.join(events_folder, file), encoding="utf-8") as f:
            data = json.load(f)
            for i in range(len(data)):
                e = data[i]
                if (e.get("possession_team", {}).get("name") == "Pafos" and
                    e["type"]["name"] == "Ball Recovery" and
                    e.get("player", {}).get("name") == target_player):
                    for j in range(i+1, min(i+6, len(data))):
                        p = data[j]
                        if (p["type"]["name"] == "Pass" and
                            p.get("player", {}).get("name") == target_player and
                            p["pass"].get("outcome") is not None):
                            failed.append({
                                "frame": get_frame(frames, p["timestamp"]),
                                "recovery": e,
                                "pass": p,
                                "match_id": match_id
                            })
                            break

failed = failed[:3]
print(f"Found {len(failed)} sequences")

# ---------------- PLOT ----------------
fig, axes = plt.subplots(1, 3, figsize=(21, 7))

# Dark background at lowest layer
fig.patch.set_facecolor('#1a1a2e')

for idx in range(3):
    ax = axes[idx]
    
    # Make axes transparent so background shows behind pitch
    ax.set_facecolor('none')

    draw_pitch(ax)

    if idx >= len(failed):
        ax.set_title(f"Sequence {idx+1} (no data)", fontsize=11, color='white')
        continue

    seq = failed[idx]
    frame = seq["frame"]
    rec = seq["recovery"]
    pas = seq["pass"]

    players = (frame.get("players") or
               frame.get("data") or
               frame.get("tracked_objects") or [])

    for p in players:
        x = p.get("x") or p.get("position", {}).get("x")
        y = p.get("y") or p.get("position", {}).get("y")
        if x is None or y is None:
            continue

        team = (p.get("team") or
                p.get("team_name") or
                p.get("group", ""))

        name = (p.get("name") or
                p.get("player_name") or "")

        is_pafos = "pafos" in str(team).lower()
        is_bruno = target_player in str(name)

        color = pafos_color if is_pafos else opp_color

        ax.scatter(x, y, color=color, s=60,
                   edgecolors='white', linewidths=0.5, alpha=0.9)

        if is_bruno:
            ax.scatter(x, y, color='yellow', s=120,
                       edgecolors='black', linewidths=1)

    def sb_to_metres(loc):
        return (loc[0] / 120 * 105, loc[1] / 80 * 68)

    r = sb_to_metres(rec["location"])
    e = sb_to_metres(pas["pass"]["end_location"])

    ax.annotate("", xy=e, xytext=r,
                arrowprops=dict(arrowstyle="-|>", color="yellow", lw=2))

    ax.scatter(*r, color='yellow', s=100,
               edgecolors='black', linewidths=1)

    minute = pas.get("minute", "?")
    ax.set_title(f"Failed Pass {idx+1} — Min {minute}",
                 fontsize=11, color='white')

plt.suptitle("Bruno's Failed Ball Recoveries → Pass",
             fontsize=14, fontweight='bold', color='white')

plt.tight_layout()
plt.show()