import pandas as pd
import matplotlib.pyplot as plt
from mplsoccer import Pitch
import json
import os

#data loading
folder_path = '/Users/victoriawippel/Documents/pafos_heatmap/league_phase'
all_events = []

for file in os.listdir(folder_path):
    if file.endswith('.json') and 'lineup' not in file: #only json file not lieneup  
        with open(os.path.join(folder_path, file)) as f:
            data = json.load(f)
            all_events.extend(data)

df = pd.DataFrame(all_events)

#flattening 
df['x'] = df['location'].apply(lambda loc: loc[0] if isinstance(loc, list) else None)
df['y'] = df['location'].apply(lambda loc: loc[1] if isinstance(loc, list) else None)
df['team_name'] = df['team'].apply(lambda t: t['name'] if isinstance(t, dict) else None)
df['type_name'] = df['type'].apply(lambda t: t['name'] if isinstance(t, dict) else None)

#filter
pafos_recoveries = df[
    (df['team_name'] == 'Pafos') & 
    (df['type_name'] == 'Ball Recovery')
].dropna(subset=['x', 'y'])

#pitch
pitch = Pitch(pitch_type='statsbomb', pitch_color='#1a1a1a', line_color='#c7d5cc')
fig, ax = pitch.draw(figsize=(12, 8))
fig.set_facecolor('#1a1a1a')

from matplotlib.colors import LinearSegmentedColormap

custom_map = LinearSegmentedColormap.from_list('custom', [
    '#1a1a1a',    # background (coldest)
    'red',     # low activity
    'orange',        # medium activity
    'white',     # high activity
    'pink',       # very high
    'purple'       # hottest zone
])

#map
pitch.kdeplot(pafos_recoveries.x, pafos_recoveries.y, ax=ax, fill=True, levels=100, cmap=custom_map, alpha=0.8)

plt.title('Pafos: Ball Recovery Heatmap', color='white', size=20, pad=20)
plt.show()
