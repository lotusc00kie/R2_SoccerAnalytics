import pandas as pd
import matplotlib.pyplot as plt
import json
import os

# ----------------------------
# CONFIG
# ----------------------------
folder_path = '/Users/handeevin/Desktop/league_phase'
output_folder = '/Users/handeevin/SoccerAnalytics_PAFOS'
target_team = 'Pafos'

dead_ball_patterns = {
    'From Throw In',
    'From Free Kick',
    'From Corner',
    'From Goal Kick',
    'From Kick Off'
}

# ----------------------------
# HELPERS
# ----------------------------
def get_name(x):
    if isinstance(x, dict):
        return x.get('name')
    return None


def timestamp_to_seconds(ts):
    if pd.isna(ts):
        return None
    try:
        h, m, s = ts.split(':')
        return int(h) * 3600 + int(m) * 60 + float(s)
    except Exception:
        return None


def get_match_teams(df_match):
    names = set()

    if 'team' in df_match.columns:
        vals = df_match['team'].dropna().apply(get_name).dropna().tolist()
        names.update(vals)

    if 'possession_team' in df_match.columns:
        vals = df_match['possession_team'].dropna().apply(get_name).dropna().tolist()
        names.update(vals)

    return sorted(names)


def build_possession_table(df_match):
    possession_rows = []
    grouped = df_match.groupby('possession', sort=True)

    for possession_id, grp in grouped:
        grp = grp.sort_values('index')
        first_row = grp.iloc[0]
        last_row = grp.iloc[-1]

        team_name = get_name(first_row['possession_team'])
        play_pattern = get_name(first_row['play_pattern'])
        start_time = timestamp_to_seconds(first_row['timestamp'])
        end_time = timestamp_to_seconds(last_row['timestamp'])

        if start_time is None:
            start_time = end_time
        if end_time is None:
            end_time = start_time

        possession_rows.append({
            'possession': possession_id,
            'team': team_name,
            'play_pattern': play_pattern,
            'start_time': start_time,
            'end_time': end_time
        })

    poss_df = pd.DataFrame(possession_rows)
    poss_df = poss_df.sort_values('possession').reset_index(drop=True)
    return poss_df


def compute_regain_sequences(poss_df, target_team, dead_ball_patterns):
    sequences = []
    n = len(poss_df)

    for i in range(n - 1):
        current_team = poss_df.loc[i, 'team']
        next_team = poss_df.loc[i + 1, 'team']

        if current_team == target_team and next_team != target_team:
            loss_time = poss_df.loc[i, 'end_time']
            if loss_time is None:
                continue

            regain_idx = None
            for j in range(i + 1, n):
                if poss_df.loc[j, 'team'] == target_team:
                    regain_idx = j
                    break

            if regain_idx is None:
                continue

            regain_time = poss_df.loc[regain_idx, 'start_time']
            if regain_time is None or regain_time < loss_time:
                continue

            raw_time = regain_time - loss_time
            dead_time = 0.0

            for k in range(i + 1, regain_idx):
                pattern = poss_df.loc[k, 'play_pattern']
                start_k = poss_df.loc[k, 'start_time']
                end_k = poss_df.loc[k, 'end_time']

                if start_k is None or end_k is None:
                    continue

                duration_k = max(0.0, end_k - start_k)

                if pattern in dead_ball_patterns:
                    dead_time += duration_k

            adjusted_time = max(0.0, raw_time - dead_time)

            sequences.append({
                'adjusted_time_sec': adjusted_time
            })

    return pd.DataFrame(sequences)


# ----------------------------
# MAIN LOOP
# ----------------------------
results = []

for file in sorted(os.listdir(folder_path)):  # stable order
    if not file.endswith('.json'):
        continue
    if 'lineup' in file.lower():
        continue

    file_path = os.path.join(folder_path, file)

    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    df_match = pd.DataFrame(data)

    if df_match.empty:
        continue

    needed_cols = ['possession', 'possession_team', 'play_pattern', 'timestamp', 'index']
    if not all(col in df_match.columns for col in needed_cols):
        continue

    all_team_names = get_match_teams(df_match)

    if not any(target_team.lower() in str(name).lower() for name in all_team_names):
        continue

    opponents = [name for name in all_team_names if target_team.lower() not in str(name).lower()]
    opponent = opponents[0] if opponents else 'Unknown'

    df_match = df_match.dropna(subset=['possession', 'possession_team', 'timestamp', 'index']).copy()

    if df_match.empty:
        results.append({'opponent': opponent, 'avg_regain_time_sec': None})
        continue

    poss_df = build_possession_table(df_match)
    seq_df = compute_regain_sequences(poss_df, target_team, dead_ball_patterns)

    avg_regain = seq_df['adjusted_time_sec'].mean() if not seq_df.empty else None

    results.append({
        'opponent': opponent,
        'avg_regain_time_sec': avg_regain
    })


# ----------------------------
# PLOT
# ----------------------------
results_df = pd.DataFrame(results)

plot_df = results_df.dropna(subset=['avg_regain_time_sec']).copy()

if not plot_df.empty:

    plt.figure(figsize=(12, 7))

    # colors (highlight specific teams)
    colors = []
    for opp in plot_df['opponent']:
        if 'Olympiacos' in opp or 'Chelsea' in opp:
            colors.append('#FFF3B0')  # soft yellow
        else:
            colors.append('#4C72B0')  # blue

    bars = plt.bar(
        plot_df['opponent'],
        plot_df['avg_regain_time_sec'],
        color=colors,
        edgecolor='black'
    )

    # labels (ONLY seconds)
    for bar, value in zip(bars, plot_df['avg_regain_time_sec']):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.15,
            f"{value:.1f}s",
            ha='center',
            va='bottom'
        )

    overall_avg = plot_df['avg_regain_time_sec'].mean()

    plt.axhline(
        y=overall_avg,
        linestyle='--',
        color='gray',
        label=f'Overall avg = {overall_avg:.1f}s'
    )

    plt.xlabel('Opponent')
    plt.ylabel('Avg Regain Time (s)')
    plt.title('Pafos: Ball Regain Time by Match')

    plt.xticks(rotation=30, ha='right')
    plt.grid(axis='y', linestyle=':', alpha=0.5)

    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.legend()
    plt.tight_layout()

    output_path = os.path.join(output_folder, 'pafos_regain_times.png')
    plt.savefig(output_path, dpi=300)
    print("Saved to:", output_path)

    plt.show()