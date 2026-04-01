import pandas as pd
import matplotlib.pyplot as plt
from mplsoccer import Pitch
import json
import os

# --- LOAD DATA ---
folder_path = '/Users/victoriawippel/Library/Mobile Documents/com~apple~CloudDocs/Downloads/league_phase'
all_events = []

for file in os.listdir(folder_path):
    if file.endswith('.json') and 'lineup' not in file:
        with open(os.path.join(folder_path, file)) as f:
            data = json.load(f)
            all_events.extend(data)

df = pd.DataFrame(all_events)

# --- THE "FLATTENING" (This fixes your coordinate problem) ---
df['x'] = df['location'].apply(lambda loc: loc[0] if isinstance(loc, list) else None)
df['y'] = df['location'].apply(lambda loc: loc[1] if isinstance(loc, list) else None)
df['team_name'] = df['team'].apply(lambda t: t['name'] if isinstance(t, dict) else None)
df['type_name'] = df['type'].apply(lambda t: t['name'] if isinstance(t, dict) else None)


# --- FILTER FOR RECOVERIES ---

pafos_recoveries = df[
    (df['team_name'] == 'Pafos') & 
    (df['type_name'] == 'Ball Recovery') #df['team_name'] == 'Ball Recovery'
].dropna(subset=['x', 'y'])

# --- THE PITCH & MAP ---
pitch = Pitch(pitch_type='statsbomb', pitch_color='#1a1a1a', line_color='#c7d5cc')
fig, ax = pitch.draw(figsize=(12, 8))
fig.set_facecolor('#1a1a1a')

# Plot the heatmap
pitch.kdeplot(pafos_recoveries.x, pafos_recoveries.y, ax=ax, fill=True, levels=100, cmap='Reds', alpha=0.8)

plt.title('Pafos: Ball Recovery Heatmap', color='white', size=20, pad=20)
fig.savefig('pafos_recovery_heatmap.png', dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.show()
