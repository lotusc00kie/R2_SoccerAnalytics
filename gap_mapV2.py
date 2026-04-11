import os
import re
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Arc, Rectangle, Circle
from matplotlib.colorbar import ColorbarBase
from scipy.ndimage import gaussian_filter, label as scipy_label

TEAM_KEYWORD = "pafos"
SEARCH_ROOTS = [
    r"C:\Users\arush\OneDrive - ETH Zurich\SoccerAnalytics_PAFOS",
    r"C:\Users\arush\OneDrive - DIG-IT Produktive Umgebung\Desktop\SoccerAnalytics\statsbomb",
]
OUTPUT_FILE = r"C:\Users\arush\OneDrive - ETH Zurich\SoccerAnalytics_PAFOS\pafos_v3_gap_map.png"

SIGMA = 2.5
XBINS = 300
YBINS = 200
PAFOS_DEF    = ["Pressure", "Duel", "Interception", "Block", "Clearance"]
OPPONENT_ATK = ["Carry", "Pass", "Dribble", "Shot"]
BG = "#0a0e17"

def is_pafos(name):
    return name is not None and TEAM_KEYWORD in str(name).lower()

def find_event_files():
    pattern = re.compile(r"^\d+\.json$")
    files = []
    for root in SEARCH_ROOTS:
        if not os.path.exists(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                if pattern.match(fname):
                    files.append(os.path.join(dirpath, fname))
    return sorted(files)

def safe_load(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def build_density(xy, n_matches=1):
    if not xy:
        return np.zeros((YBINS, XBINS))
    x = np.array([p[0] for p in xy], dtype=float)
    y = np.array([p[1] for p in xy], dtype=float)
    mask = (x >= 0) & (x <= 120) & (y >= 0) & (y <= 80)
    x, y = x[mask], y[mask]
    if len(x) == 0:
        return np.zeros((YBINS, XBINS))
    h, _, _ = np.histogram2d(x, y, bins=[XBINS, YBINS],
                              range=[[0, 120], [0, 80]])
    h = h.T / max(n_matches, 1)
    h = gaussian_filter(h, sigma=SIGMA)
    if h.max() > 0:
        h /= h.max()
    return h

def draw_pitch(ax):
    ax.set_facecolor(BG)
    kw = dict(fill=False, ec="#e8e8e8", lw=1.6, alpha=1.0, zorder=50)
    ax.add_patch(Rectangle((0, 0), 120, 80, **kw))
    ax.plot([60, 60], [0, 80], color="#e8e8e8", lw=1.6, zorder=50)
    ax.add_patch(Circle((60, 40), 10, **kw))
    ax.add_patch(Circle((60, 40), 0.8, color="#e8e8e8", zorder=50))
    ax.add_patch(Rectangle((0,  18), 18, 44, **kw))
    ax.add_patch(Rectangle((0,  30),  6, 20, **kw))
    ax.add_patch(Rectangle((-2, 36),  2,  8, **kw))
    ax.add_patch(Circle((12, 40), 0.8, color="#e8e8e8", zorder=50))
    ax.add_patch(Arc((12, 40), 20, 20, angle=0, theta1=310, theta2=50,
                     ec="#e8e8e8", lw=1.6, zorder=50))
    ax.add_patch(Rectangle((102, 18), 18, 44, **kw))
    ax.add_patch(Rectangle((114, 30),  6, 20, **kw))
    ax.add_patch(Rectangle((120, 36),  2,  8, **kw))
    ax.add_patch(Circle((108, 40), 0.8, color="#e8e8e8", zorder=50))
    ax.add_patch(Arc((108, 40), 20, 20, angle=0, theta1=130, theta2=230,
                     ec="#e8e8e8", lw=1.6, zorder=50))
    ax.set_xlim(-3, 123)
    ax.set_ylim(-3, 83)
    ax.set_aspect("equal")
    ax.axis("off")

# ── load ─────────────────────────────────────────────────

print("Loading...")
files = find_event_files()
pafos_xy = []
opponent_xy = []
n_matches = 0

for path in files:
    data = safe_load(path)
    if not isinstance(data, list):
        continue
    teams = {e.get("team", {}).get("name") for e in data if isinstance(e, dict)}
    if not any(is_pafos(t) for t in teams):
        continue
    n_matches += 1
    for event in data:
        if not isinstance(event, dict):
            continue
        loc = event.get("location")
        if not (isinstance(loc, list) and len(loc) >= 2):
            continue
        try:
            x, y = float(loc[0]), float(loc[1])
        except (TypeError, ValueError):
            continue
        if not (0 <= x <= 120 and 0 <= y <= 80):
            continue
        team  = event.get("team", {}).get("name")
        etype = event.get("type", {}).get("name")
        if is_pafos(team) and etype in PAFOS_DEF:
            pafos_xy.append((x, y))
        elif not is_pafos(team) and etype in OPPONENT_ATK:
            opponent_xy.append((x, y))

print(f"  Matches: {n_matches}  |  Pafos def: {len(pafos_xy):,}  |  Opp atk: {len(opponent_xy):,}")

# ── gap ──────────────────────────────────────────────────

def_grid = build_density(pafos_xy,    n_matches)
atk_grid = build_density(opponent_xy, n_matches)
gap      = atk_grid - def_grid

X  = np.linspace(0, 120, XBINS)
Y  = np.linspace(0, 80,  YBINS)
XX, YY = np.meshgrid(X, Y)

# ── colourmap ────────────────────────────────────────────

n_pts = 512
colors_list = []
for i in range(n_pts):
    t = i / (n_pts - 1)
    if t < 0.5:
        f = t / 0.5
        r, g, b = 0.0, 0.75 * f, 0.75 * f
        a = 0.15 + 0.80 * f
    else:
        f = (t - 0.5) / 0.5
        r, g, b = 1.0 * f, 0.42 * f, 0.0
        a = 0.15 + 0.80 * f
    colors_list.append((r, g, b, a))

cmap_custom = mcolors.ListedColormap(colors_list)

# ── figure ───────────────────────────────────────────────

fig   = plt.figure(figsize=(18, 12), facecolor=BG)
ax    = fig.add_axes([0.03, 0.18, 0.86, 0.76])
ax_cb = fig.add_axes([0.91, 0.25, 0.022, 0.58])
ax.set_facecolor(BG)

vabs = max(abs(gap.min()), abs(gap.max()), 0.01)

# Filled topo bands
for i, (lo, hi) in enumerate(zip(
        np.linspace(-vabs, vabs, 25)[:-1],
        np.linspace(-vabs, vabs, 25)[1:])):
    mid   = (lo + hi) / 2
    t     = (mid / vabs + 1) / 2
    rgba  = cmap_custom(t)
    dist  = abs(mid) / vabs
    alpha = 0.18 + 0.78 * (dist ** 0.5)
    ax.contourf(XX, YY, gap, levels=[lo, hi],
                colors=[(rgba[0], rgba[1], rgba[2], alpha)],
                zorder=3 + i * 0.1)

# Contour lines
for lv in np.linspace(-vabs, vabs, 16)[1:-1]:
    dist = abs(lv) / vabs
    lw   = 0.5 + 2.2 * (dist ** 0.7)
    la   = 0.45 + 0.55 * dist
    col  = "#ffaa33" if lv > 0.01 else ("#33ffee" if lv < -0.01 else "#666666")
    if abs(lv) < 0.01:
        lw, la = 0.4, 0.35
    ax.contour(XX, YY, gap, levels=[lv],
               colors=[col], linewidths=[lw], alpha=la, zorder=28)

draw_pitch(ax)

ax.set_title("Pafos FC  —  Defensive Gap Map",
             color="white", fontsize=18, fontweight="bold",
             fontfamily="monospace", pad=16)

ax.text(0.5, -0.04,
        "G(x,y)  =  Â(x,y)  −  D̂(x,y)      "
        "where  Â, D̂  ∈ [0,1]  are independently normalised density surfaces",
        transform=ax.transAxes, ha="center", va="top",
        color="#777799", fontsize=9.5, fontfamily="monospace")

# Colourbar
cb = ColorbarBase(ax_cb, cmap=cmap_custom,
                  norm=mcolors.Normalize(vmin=-1, vmax=1),
                  orientation="vertical")
cb.set_ticks([-1, 0, 1])
cb.set_ticklabels(["Over-\ndefended", "Balanced", "Hole"],
                  fontfamily="monospace")
cb.ax.tick_params(colors="white", labelsize=9, length=3)
cb.outline.set_edgecolor("#2a2a3a")
ax_cb.set_title("G(x,y)", color="#888888", fontsize=9,
                pad=6, fontfamily="monospace")
for lbl in cb.ax.get_yticklabels():
    lbl.set_color("white")

# Legend
ax_leg = fig.add_axes([0.03, 0.01, 0.86, 0.14])
ax_leg.set_xlim(0, 1)
ax_leg.set_ylim(0, 1)
ax_leg.axis("off")
ax_leg.add_patch(Rectangle((0, 0), 1, 1,
    facecolor="#12161f", edgecolor="#2a2a3a",
    linewidth=0.8, transform=ax_leg.transAxes, zorder=1))

items = [
    ("#7a2e00", "#ffaa33", "ORANGE  =  HOLE",
     "Â(x,y) > D̂(x,y)\nOpponents active, Pafos absent"),
    ("#1a1f2e", "#555577", "DARK  =  BALANCED",
     "Â(x,y) ≈ D̂(x,y)\nDefensive response matched threat"),
    ("#003a3a", "#33ffee", "TEAL  =  OVER-DEFENDED",
     "D̂(x,y) > Â(x,y)\nResources committed beyond threat level"),
]

for i, (fill, edge, key, val) in enumerate(items):
    pos = (i + 0.5) / len(items)
    ax_leg.add_patch(Rectangle(
        (pos - 0.09, 0.55), 0.18, 0.33,
        facecolor=fill, edgecolor=edge,
        linewidth=1.8, transform=ax_leg.transAxes, zorder=5))
    ax_leg.text(pos, 0.47, key,
                color="white", fontsize=9.5, fontweight="bold",
                fontfamily="monospace",
                ha="center", va="top", transform=ax_leg.transAxes)
    ax_leg.text(pos, 0.24, val,
                color="#666688", fontsize=8,
                fontfamily="monospace", ha="center", va="top",
                linespacing=1.5, transform=ax_leg.transAxes)

fig.text(0.5, 0.001,
         f"StatsBomb  ·  {n_matches} matches  ·  "
         f"{len(pafos_xy):,} defensive actions  ·  "
         f"{len(opponent_xy):,} opponent attacking actions",
         ha="center", color="#333355", fontsize=8, fontfamily="monospace")

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight", facecolor=BG)
plt.show()
print(f"Saved: {OUTPUT_FILE}")