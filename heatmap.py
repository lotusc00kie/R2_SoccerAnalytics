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
            data = json.load(f)
            all_events.extend(data)

df = pd.DataFrame(all_events)

#flat
df['x'] = df['location'].apply(lambda loc: loc[0] if isinstance(loc, list) else None)
df['y'] = df['location'].apply(lambda loc: loc[1] if isinstance(loc, list) else None)
df['team_name'] = df['team'].apply(lambda t: t['name'] if isinstance(t, dict) else None)
df['type_name'] = df['type'].apply(lambda t: t['name'] if isinstance(t, dict) else None)

#zones
def assign_zone(x):
    if x < 40:
        return 'Defensive Recoveries'
    elif x < 80:
        return 'Middle Recoveries'
    else:
        return 'Attacking Recoveries'

df['zone'] = df['x'].apply(assign_zone)

#filter
pafos_recoveries = df[
    (df['team_name'] == 'Pafos') &
    (df['type_name'] == 'Ball Recovery')
].dropna(subset=['x', 'y'])


df_sorted = df.sort_values('index').reset_index(drop=True)

positive_outcomes = ['Pass', 'Carry', 'Shot', 'Dribble', 'Foul Won', 'Ball Receipt*']
negative_outcomes = ['Pressure', 'Dispossessed', 'Foul Committed', 'Dribbled Past', 'Error', 'Miscontrol', 'Duel', '50/50']

recovery_indices = df_sorted[
    (df_sorted['team_name'] == 'Pafos') &
    (df_sorted['type_name'] == 'Ball Recovery')
].index

outcomes = []
for idx in recovery_indices:
    if idx + 1 < len(df_sorted):
        next_event = df_sorted.loc[idx + 1, 'type_name']
        if next_event in positive_outcomes:
            outcomes.append('Positive')
        elif next_event in negative_outcomes:
            outcomes.append('Negative')
        else:
            outcomes.append('Neutral')
    else:
        outcomes.append('Unknown')

pafos_recoveries = pafos_recoveries.copy()
pafos_recoveries['outcome'] = outcomes

print(pafos_recoveries['outcome'].value_counts())
print(pafos_recoveries['zone'].value_counts())

#pitch
pitch = Pitch(pitch_type='statsbomb', pitch_color='black', line_color='white')
fig, ax = pitch.draw(figsize=(12, 8))

#lines
ax.axvline(x=40, color='white', linestyle='--', alpha=0.5, linewidth=1)
ax.axvline(x=80, color='white', linestyle='--', alpha=0.5, linewidth=1)

#labels
ax.text(20, 76, 'Defensive\nRecoveries', color='white', fontsize=9, ha='center', alpha=0.7)
ax.text(60, 76, 'Middle\nRecoveries', color='white', fontsize=9, ha='center', alpha=0.7)
ax.text(100, 76, 'Attacking\nRecoveries', color='white', fontsize=9, ha='center', alpha=0.7)

fig.set_facecolor('#1a1a1a')


custom_map = LinearSegmentedColormap.from_list('custom', [
    'black',
    'darkred',
    'red',
    'darkorange',
    'white'
])

#heatmap
pitch.kdeplot(pafos_recoveries.x, pafos_recoveries.y, ax=ax, fill=True, levels=100, cmap=custom_map, alpha=0.8)


positive = pafos_recoveries[pafos_recoveries['outcome'] == 'Positive']
negative = pafos_recoveries[pafos_recoveries['outcome'] == 'Negative']

pitch.scatter(positive.x, positive.y, ax=ax, color='green', s=30, alpha=0.6, label='Positive')
pitch.scatter(negative.x, negative.y, ax=ax, color='red', s=30, alpha=0.6, label='Negative')

ax.legend(facecolor='black', labelcolor='white', loc='lower right')

plt.title('Pafos: Ball Recovery Heatmap & Outcomes', color='white', size=20, pad=20)
plt.show()