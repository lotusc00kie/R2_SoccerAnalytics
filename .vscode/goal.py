import json
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

folder = r"C:\Users\jhaya\Desktop\ETH\FS26\Soccer Analytics\statsbomb"

succgoal = []
savedgoal = []

for file in os.listdir(folder):
    if file.endswith(".json"):
        with open(os.path.join(folder, file), encoding="utf-8") as f:
            data = json.load(f)
            for event in data:
                if event["type"]["name"] == "Shot" and event["team"]["name"] != "Pafos":
                    outcome = event["shot"]["outcome"]["name"]
                    if outcome == "Goal":
                        succgoal.append(event["shot"]["end_location"])
                    elif outcome == "Saved":
                        savedgoal.append(event["shot"]["end_location"])

GL, GR, GH = 36, 44, 2.67

fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

for y in np.arange(GL, GR + 0.4, 0.4):
    ax.plot([y, y], [0, GH], color='#dddddd', linewidth=0.5, zorder=1)
for z in np.arange(0, GH + 0.3, 0.3):
    ax.plot([GL, GR], [z, z], color='#dddddd', linewidth=0.5, zorder=1)

post_w = 0.1
ax.add_patch(patches.Rectangle((GL - post_w, 0), post_w, GH, facecolor='#cccccc', zorder=2))
ax.add_patch(patches.Rectangle((GL - post_w, 0), post_w, GH, facecolor='white', linewidth=1.5, edgecolor='#999999', zorder=3))
ax.add_patch(patches.Rectangle((GR, 0), post_w, GH, facecolor='#cccccc', zorder=2))
ax.add_patch(patches.Rectangle((GR, 0), post_w, GH, facecolor='white', linewidth=1.5, edgecolor='#999999', zorder=3))
ax.add_patch(patches.Rectangle((GL - post_w, GH), GR - GL + post_w * 2, post_w, facecolor='white', linewidth=1.5, edgecolor='#999999', zorder=3))


ax.plot([GL - 1, GR + 1], [0, 0], color='black', linewidth=2, zorder=4)


if savedgoal:
    sy = [loc[1] for loc in savedgoal]
    sz = [loc[2] if len(loc) > 2 else 0 for loc in savedgoal]
    ax.scatter(sy, sz, color='#32D962', s=140, zorder=5,
               label=f'Saved ({len(savedgoal)})', alpha=0.9,
               edgecolors='#32D962', linewidths=0.8)

if succgoal:
    gy = [loc[1] for loc in succgoal]
    gz = [loc[2] if len(loc) > 2 else 0 for loc in succgoal]
    ax.scatter(gy, gz, color='#C90E0E', s=160, zorder=6,
               label=f'Goal ({len(succgoal)})', alpha=0.95,
               edgecolors='#C90E0E', linewidths=0.8)

ax.set_xlim(GL - 3, GR + 3)
ax.set_ylim(-0.2, GH + 0.5)
ax.axis('off')
ax.set_aspect('equal')
ax.legend(loc='upper right', fontsize=11)
ax.set_title("Shots at Pafos' Goal: Goals vs Saved", fontsize=13, pad=10)

# --- Divide goal into 3 equal sections ---
width = GR - GL
section = width / 3

x1 = GL + section
x2 = GL + 2 * section

# vertical divider lines
ax.plot([x1, x1], [0, GH], color='black', linewidth=1.2, linestyle='--', zorder=4)
ax.plot([x2, x2], [0, GH], color='black', linewidth=1.2, linestyle='--', zorder=4)

# --- Labels (goalkeeper perspective) ---
label_y = GH + 0.15

ax.text(GL + section/2, label_y, "Right", ha='center', fontsize=10)
ax.text(GL + 1.5*section, label_y, "Middle", ha='center', fontsize=10)
ax.text(GL + 2.5*section, label_y, "Left", ha='center', fontsize=10)

plt.savefig("Goal.png", dpi=300, bbox_inches='tight')

plt.tight_layout()
plt.show()