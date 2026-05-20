
import pandas as pd
import matplotlib.pyplot as plt
from mplsoccer import Pitch
from matplotlib.colors import LinearSegmentedColormap
import json
import os


folder_path = '/Users/victoriawippel/Documents/pafos_heatmap/league_phase'
all_events = []

for file in os.listdir(folder_path):
    if file.endswith('.json') and 'lineup' not in file:
        with open(os.path.join(folder_path, file)) as f:
            all_events.extend(json.load(f))

df = pd.DataFrame(all_events)

df['x'] = df['location'].apply(lambda loc: loc[0] if isinstance(loc, list) else None)
df['y'] = df['location'].apply(lambda loc: loc[1] if isinstance(loc, list) else None)
df['team_name'] = df['team'].apply(lambda t: t['name'] if isinstance(t, dict) else None)
df['type_name'] = df['type'].apply(lambda t: t['name'] if isinstance(t, dict) else None)

df_sorted = df.sort_values('index').reset_index(drop=True)

pafos_recoveries = df_sorted[
    (df_sorted['team_name'] == 'Pafos') &
    (df_sorted['type_name'] == 'Ball Recovery')
].dropna(subset=['x', 'y'])

custom_map = LinearSegmentedColormap.from_list(
    'custom',
    ['black', 'darkred', 'red', 'darkorange', 'white']
)

pitch = Pitch(pitch_type='statsbomb', pitch_color='black', line_color='white')
fig, ax = pitch.draw(figsize=(12, 8))
fig.set_facecolor('#1a1a1a')

pitch.kdeplot(
    pafos_recoveries.x,
    pafos_recoveries.y,
    ax=ax,
    fill=True,
    levels=100,
    cmap=custom_map,
    alpha=0.8
)

pitch.draw(ax=ax)

ax.axvline(x=40, color='white', linestyle='--', alpha=0.5, linewidth=1)
ax.axvline(x=80, color='white', linestyle='--', alpha=0.5, linewidth=1)

ax.text(20, 76, 'Defensive\nRecoveries', color='white', fontsize=9, ha='center', alpha=0.7)
ax.text(60, 76, 'Middle\nRecoveries', color='white', fontsize=9, ha='center', alpha=0.7)
ax.text(100, 76, 'Attacking\nRecoveries', color='white', fontsize=9, ha='center', alpha=0.7)

plt.title('Pafos: Ball Recovery Locations', color='white', size=20, pad=20)

plt.savefig("Pafos_ball_recovery_locations.png", dpi=300, bbox_inches='tight')
plt.show()