
import json
import os
import matplotlib.pyplot as plt
import numpy as np

events_folder = #statsbomb

bruno = "Bruno Felipe Souza da Silva"
pepe = "Pedro Filipe Figueiredo Rodrigues"

# Bruno
bruno_success_time = []
bruno_fail_time = []

# Pepe
pepe_success_time = []
pepe_fail_time = []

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

                    player = e.get("player", {}).get("name", "")

                    # Bruno
                    if player == bruno:

                        if failed:
                            bruno_fail_time.append(minute)
                        else:
                            bruno_success_time.append(minute)

                    # Pepe
                    elif player == pepe:

                        if failed:
                            pepe_fail_time.append(minute)
                        else:
                            pepe_success_time.append(minute)

# ---------------- PLOT ----------------
fig, axes = plt.subplots(2, 1, figsize=(14, 10), facecolor='#1a1a2e')

bins = list(range(0, 91, 5))

datasets = [
    (bruno_success_time, bruno_fail_time, "Bruno"),
    (pepe_success_time, pepe_fail_time, "Pepe")
]

for idx, (success_times, fail_times, title) in enumerate(datasets):

    ax = axes[idx]

    ax.set_facecolor('#2a2a3e')

    success_counts, edges = np.histogram(success_times, bins=bins)
    fail_counts, _ = np.histogram(fail_times, bins=bins)

    # Success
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

    # Fail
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
        f"{title} Ball Recovery Timing",
        color='white',
        fontsize=12,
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
    "pafos_key_players_recovery_timing.png",
    dpi=300,
    bbox_inches='tight',
    facecolor=fig.get_facecolor()
)

plt.show()