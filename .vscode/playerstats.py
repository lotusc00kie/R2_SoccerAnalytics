import json
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SKILLCORNER_PATH = r"C:\Users\jhaya\Desktop\ETH\FS26\Soccer Analytics\skillcorner"
OUTPUT_PATH = "pafos_key_players_report.png"

matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.spines.top"] = False
matplotlib.rcParams["axes.spines.right"] = False
warnings.filterwarnings("ignore")

PLAYERS = {
    16046: {"label": "Pêpê Rodrigues", "short": "Pêpê", "color": "#378ADD"},
    25047: {"label": "Bruno Felipe", "short": "Bruno", "color": "#EF9F27"},
}

TARGET_IDS = set(PLAYERS.keys())

def load_json_players(path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    records = raw["results"] if isinstance(raw, dict) else raw
    return {r["player_id"]: r for r in records if r.get("player_id") in TARGET_IDS}

def find_match_folders(root):
    return [d for d in sorted(root.iterdir()) if d.is_dir() and (d / f"{d.name}_physical.json").exists()]

def load_match(folder):
    mid = folder.name
    meta_path = folder / f"{mid}.json"
    if not meta_path.exists():
        return None

    meta = json.load(open(meta_path, encoding="utf-8"))
    date = meta.get("date_time", "")[:10]
    home = meta.get("home_team", {}).get("short_name", "?")
    away = meta.get("away_team", {}).get("short_name", "?")
    label = f"{home} vs {away}\n{date}"

    rows = {pid: {"match_id": mid, "match_label": label} for pid in TARGET_IDS}

    phys = folder / f"{mid}_physical.json"
    if phys.exists():
        for pid, r in load_json_players(phys).items():
            rows[pid].update({
                "minutes": r.get("minutes_full_all", 0),
                "total_distance": r.get("total_distance_full_all"),
                "hsr_distance": r.get("hsr_distance_full_all"),
                "sprint_distance": r.get("sprint_distance_full_all"),
            })

    oop = folder / f"{mid}_out_of_possession.csv"
    if oop.exists():
        df = pd.read_csv(oop)
        for pid in TARGET_IDS:
            sub = df[df["player_id"] == pid]
            if not sub.empty:
                r = sub.iloc[0]
                rows[pid].update({
                    "pressures": r.get("count_obe_pressure_per_match"),
                    "regains": r.get("count_obe_regains_per_match"),
                })

    valid = {pid: r for pid, r in rows.items() if r.get("minutes", 0) > 0}
    return valid if valid else None

def build_dataframes(root):
    folders = find_match_folders(root)
    all_rows = []

    for f in folders:
        res = load_match(f)
        if not res:
            continue
        for pid, row in res.items():
            row["player_id"] = pid
            row["player_label"] = PLAYERS[pid]["label"]
            all_rows.append(row)

    df = pd.DataFrame(all_rows)

    df["hsr_p90"] = df["hsr_distance"] / df["minutes"].clip(lower=1) * 90
    df["sprint_p90"] = df["sprint_distance"] / df["minutes"].clip(lower=1) * 90

    agg = df.groupby("player_id").mean(numeric_only=True)
    agg["player_label"] = [PLAYERS[i]["label"] for i in agg.index]

    return df, agg

def hbar(ax, labels, a, b, ca, cb, title):
    y = np.arange(len(labels))
    ax.barh(y+0.2, a, 0.4, color=ca)
    ax.barh(y-0.2, b, 0.4, color=cb)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_title(title)

def build_figure(per_match, agg, output_path):
    p = list(PLAYERS.keys())
    c = [PLAYERS[i]["color"] for i in p]

    fig = plt.figure(figsize=(18, 8))
    fig = plt.figure(figsize=(14, 8))
    fig.suptitle("Pafos Key Players Comparison", fontsize=16)
    gs = fig.add_gridspec(2, 3)

    ax0 = fig.add_subplot(gs[0, :])
    ax0.bar([PLAYERS[i]["short"] for i in p], [agg.loc[i, "minutes"] for i in p], color=c)
    ax0.set_title("Minutes")

    ax1 = fig.add_subplot(gs[1, 0])
    hbar(ax1, ["HSR p90", "Sprint p90"],
         [agg.loc[p[0], "hsr_p90"], agg.loc[p[0], "sprint_p90"]],
         [agg.loc[p[1], "hsr_p90"], agg.loc[p[1], "sprint_p90"]],
         c[0], c[1], "Physical")

    ax2 = fig.add_subplot(gs[1, 1])
    hbar(ax2, ["Press", "Regains"],
         [agg.loc[p[0], "pressures"], agg.loc[p[0], "regains"]],
         [agg.loc[p[1], "pressures"], agg.loc[p[1], "regains"]],
         c[0], c[1], "Defensive")

    ax3 = fig.add_subplot(gs[1, 2])
    hbar(ax3, ["Total dist p90"],
         [agg.loc[p[0], "hsr_p90"] + agg.loc[p[0], "sprint_p90"]],
         [agg.loc[p[1], "hsr_p90"] + agg.loc[p[1], "sprint_p90"]],
         c[0], c[1], "Volume")

    plt.tight_layout(h_pad=3, w_pad=2)
    plt.subplots_adjust(top=0.92)
    plt.savefig(output_path, dpi=200)
    plt.show()

root = Path(SKILLCORNER_PATH)
per_match, agg = build_dataframes(root)
build_figure(per_match, agg, OUTPUT_PATH)