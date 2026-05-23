import json
import os
import matplotlib.pyplot as plt
import numpy as np

events_folder = #statsbomb

all_success_time = []
all_fail_time = []

for file in os.listdir(events_folder):
    if file.endswith(".json"):

        with open(os.path.join(events_folder, file), encoding="utf-8") as f:
            data = json.load(f)

            for e in data:

                if (
                    e["type"]["name"] == "Ball Recovery"
                    and e.get("team", {}).get("name") == "Pafos"
                ):

                    minute = min(e.get("minute", 0), 90)

                    failed = e.get(
                        "ball_recovery", {}
                    ).get("recovery_failure", False)

                    if failed:
                        all_fail_time.append(minute)
                    else:
                        all_success_time.append(minute)

# ---------------- PLOT ----------------
fig, ax = plt.subplots(figsize=(14, 6), facecolor='#1a1a2e')

ax.set_facecolor('#2a2a3e')

bins = list(range(0, 91, 5))

success_counts, edges = np.histogram(all_success_time, bins=bins)
fail_counts, _ = np.histogram(all_fail_time, bins=bins)

# Successful recoveries
ax.bar(
    edges[:-1],
    success_counts,
    width=4.5,
    color='#00cc44',
    alpha=0.85,
    edgecolor='white',
    linewidth=0.3,
    label='Successful'
)

# Failed recoveries
ax.bar(
    edges[:-1],
    fail_counts,
    width=4.5,
    bottom=success_counts,
    color='#ff4444',
    alpha=0.85,
    edgecolor='white',
    linewidth=0.3,
    label='Failed'
)

# Labels
for x, s, f in zip(edges[:-1], success_counts, fail_counts):

    total = s + f

    if total > 0:
        ax.text(
            x + 2.25,
            total + 0.1,
            str(total),
            color='white',
            fontsize=7,
            ha='center'
        )

# Half time line
ax.axvline(
    x=45,
    color='white',
    linewidth=1.5,
    linestyle='--',
    alpha=0.7
)

# Shade second half
ax.axvspan(45, 90, alpha=0.1, color='white')

ax.set_xlim(0, 90)

ax.set_xlabel("Minute", color='white')
ax.set_ylabel("Number of Recoveries", color='white')

ax.set_title(
    "Pafos Ball Recovery Timing",
    color='white',
    fontsize=14,
    fontweight='bold'
)

ax.tick_params(colors='white')

ax.spines['bottom'].set_color('white')
ax.spines['left'].set_color('white')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.legend(facecolor='#1a1a2e', labelcolor='white')

plt.tight_layout()

plt.savefig(
    "pafos_general_recovery_timing.png",
    dpi=300,
    bbox_inches='tight',
    facecolor=fig.get_facecolor()
)

plt.show()