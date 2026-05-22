import json
import os
import matplotlib.pyplot as plt
import numpy as np

events_folder = #statsbomb

bruno = "Bruno Felipe Souza da Silva"
pepe = "Pedro Filipe Figueiredo Rodrigues"

# Store success and fail times separately
all_success_time = []
all_fail_time = []
bruno_success_time = []
bruno_fail_time = []
pepe_success_time = []
pepe_fail_time = []

for file in os.listdir(events_folder):
    if file.endswith(".json"):
        with open(os.path.join(events_folder, file), encoding="utf-8") as f:
            data = json.load(f)
            for e in data:
                if (e["type"]["name"] == "Ball Recovery" and
                    e.get("team", {}).get("name") == "Pafos" and
                    e.get("player", {}).get("name") == pepe):
                    print(e.get("minute"), e.get("ball_recovery"))

for file in os.listdir(events_folder):
    if file.endswith(".json"):
        with open(os.path.join(events_folder, file), encoding="utf-8") as f:
            data = json.load(f)
            for e in data:
                if (e["type"]["name"] == "Ball Recovery" and
                    e.get("team", {}).get("name") == "Pafos"):

                    minute = min(e.get("minute", 0), 90)
                    failed = e.get("ball_recovery", {}).get("recovery_failure", False)
                    player = e.get("player", {}).get("name", "")

                    if failed:
                        all_fail_time.append(minute)
                        if player == bruno:
                            bruno_fail_time.append(minute)
                        elif player == pepe:
                            pepe_fail_time.append(minute)
                    else:
                        all_success_time.append(minute)
                        if player == bruno:
                            bruno_success_time.append(minute)
                        elif player == pepe:
                            pepe_success_time.append(minute)

# ---------------- PLOT ----------------
fig, axes = plt.subplots(3, 1, figsize=(14, 15), facecolor='#1a1a2e')

bins = list(range(0, 91, 5))

datasets = [
    (all_success_time, all_fail_time, "All Pafos Ball Recoveries"),
    (bruno_success_time, bruno_fail_time, bruno),
    (pepe_success_time, pepe_fail_time, pepe),
]

for idx, (success_times, fail_times, title) in enumerate(datasets):
    ax = axes[idx]
    ax.set_facecolor('#2a2a3e')

    success_counts, edges = np.histogram(success_times, bins=bins)
    fail_counts, _ = np.histogram(fail_times, bins=bins)

    # Stack bars — green for success, red for fail on top
    ax.bar(edges[:-1], success_counts, width=4.5,
           color='#00cc44', alpha=0.85,
           edgecolor='white', linewidth=0.3, label='Successful')
    ax.bar(edges[:-1], fail_counts, width=4.5,
           bottom=success_counts,
           color='#ff4444', alpha=0.85,
           edgecolor='white', linewidth=0.3, label='Failed')

    # Value labels
    for x, s, f in zip(edges[:-1], success_counts, fail_counts):
        total = s + f
        if total > 0:
            ax.text(x + 2.25, total + 0.1, str(total),
                   color='white', fontsize=7, ha='center', va='bottom')

    # Halftime line
    ax.axvline(x=45, color='white', linewidth=1.5,
               linestyle='--', alpha=0.7, label='Half Time')

    # Shade second half
    ax.axvspan(45, 90, alpha=0.1, color='white')

    ax.set_xlim(0, 90)
    ax.set_xlabel("Minute", color='white', fontsize=10)
    ax.set_ylabel("Number of Recoveries", color='white', fontsize=10)
    ax.set_title(title, color='white', fontsize=12, fontweight='bold', pad=8)
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=9)

    max_val = max((success_counts + fail_counts).max(), 1)
    ax.text(22.5, max_val * 0.92, 'First Half',
            color='white', fontsize=9, ha='center', alpha=0.6)
    ax.text(67.5, max_val * 0.92, 'Second Half',
            color='white', fontsize=9, ha='center', alpha=0.6)

plt.suptitle("Ball Recovery Timing Analysis — Pafos",
             color='white', fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.subplots_adjust(hspace=0.5)
plt.savefig("recovery_timing.png",
            dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.show()