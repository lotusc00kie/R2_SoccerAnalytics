import os
import re
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Arc, Rectangle, Circle
from scipy.ndimage import gaussian_filter

# =========================================================
#  SETTINGS
# =========================================================

TEAM_KEYWORD = "pafos"

SEARCH_ROOTS = [
    r"C:\Users\arush\OneDrive - ETH Zurich\SoccerAnalytics_PAFOS",
    r"C:\Users\arush\OneDrive - DIG-IT Produktive Umgebung\Desktop\SoccerAnalytics\statsbomb",
]

OUTPUT_FILE = r"C:\Users\arush\OneDrive - ETH Zurich\SoccerAnalytics_PAFOS\pafos_v1_defence.png"

SIGMA     = 2.5   # sharpness — lower = crisper peaks
XBINS     = 300
YBINS     = 200
N_LEVELS  = 10    # number of topo bands
MIN_LEVEL = 0.10  # ignore noise below 10% of peak

# =========================================================
#  ACTION TYPES
# =========================================================

ACTIONS = [
    # ( type,           fill colour,  line colour  )
    ("Pressure",     "#c0392b",    "#ff4444"),
    ("Duel",         "#d35400",    "#ff9900"),
    ("Clearance",    "#1a7a3c",    "#00e64d"),
    ("Block",        "#6c3483",    "#cc44ff"),
    ("Interception", "#1a5276",    "#00ccff"),
]

BG = "#0a0e17"

# =========================================================
#  HELPERS
# =========================================================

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
        return None
    x = np.array([p[0] for p in xy], dtype=float)
    y = np.array([p[1] for p in xy], dtype=float)
    mask = (x >= 0) & (x <= 120) & (y >= 0) & (y <= 80)
    x, y = x[mask], y[mask]
    if len(x) < 5:
        return None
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

# =========================================================
#  LOAD DATA
# =========================================================

print("Loading data...")
files = find_event_files()
print(f"  {len(files)} files found")
if not files:
    raise FileNotFoundError("No event files found — check SEARCH_ROOTS.")

type_xy   = {a[0]: [] for a in ACTIONS}
n_matches = 0
total     = 0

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
        if is_pafos(team) and etype in type_xy:
            type_xy[etype].append((x, y))
            total += 1

print(f"  Matches : {n_matches}  |  Total : {total:,}")
for a, _, _ in ACTIONS:
    print(f"    {a:<16}: {len(type_xy[a]):,}")
if total == 0:
    raise ValueError("No actions found.")

# =========================================================
#  BUILD GRIDS
# =========================================================

X  = np.linspace(0, 120, XBINS)
Y  = np.linspace(0, 80,  YBINS)
XX, YY = np.meshgrid(X, Y)

grids = {}
for action, _, _ in ACTIONS:
    g = build_density(type_xy[action], n_matches)
    if g is not None:
        grids[action] = g

# =========================================================
#  FIGURE
# =========================================================

fig = plt.figure(figsize=(18, 12), facecolor=BG)
ax  = fig.add_axes([0.03, 0.14, 0.94, 0.80])
ax.set_facecolor(BG)

levels = np.linspace(MIN_LEVEL, 1.0, N_LEVELS + 1)

for action, fill_col, line_col in ACTIONS:
    if action not in grids:
        continue
    Z = grids[action]

    r = int(fill_col[1:3], 16) / 255
    g_c = int(fill_col[3:5], 16) / 255
    b = int(fill_col[5:7], 16) / 255

    # Filled bands — opacity ramps steeply from 0.30 → 0.92
    # so even the outermost band is clearly visible
    for i in range(len(levels) - 1):
        lo, hi = levels[i], levels[i + 1]
        alpha = 0.30 + 0.62 * (i / max(len(levels) - 2, 1))
        ax.contourf(XX, YY, Z,
                    levels=[lo, hi],
                    colors=[(r, g_c, b, alpha)],
                    zorder=3 + i * 0.1)

    # Contour lines — thin outer, thick bright inner
    lws   = np.linspace(0.5, 2.5, N_LEVELS)
    alphs = np.linspace(0.55, 1.0, N_LEVELS)
    for lv, lw, la in zip(levels[1:], lws, alphs):
        ax.contour(XX, YY, Z,
                   levels=[lv],
                   colors=[line_col],
                   linewidths=[lw],
                   alpha=la,
                   zorder=20)

draw_pitch(ax)

ax.set_title("Pafos FC  —  Defensive Action Heatmap",
             color="white", fontsize=18, fontweight="bold",
             fontfamily="monospace", pad=16)

# =========================================================
#  LEGEND
# =========================================================

ax_leg = fig.add_axes([0.03, 0.01, 0.94, 0.11])
ax_leg.set_xlim(0, 1)
ax_leg.set_ylim(0, 1)
ax_leg.axis("off")
ax_leg.add_patch(Rectangle((0, 0), 1, 1,
    facecolor="#12161f", edgecolor="#2a2a3a",
    linewidth=0.8, transform=ax_leg.transAxes, zorder=1))

n = len(ACTIONS)
for i, (action, fill_col, line_col) in enumerate(ACTIONS):
    pos   = (i + 0.5) / n
    count = len(type_xy[action])
    ax_leg.add_patch(Rectangle(
        (pos - 0.065, 0.50), 0.13, 0.38,
        facecolor=fill_col, edgecolor=line_col,
        linewidth=2.5, transform=ax_leg.transAxes, zorder=5))
    ax_leg.text(pos, 0.40, action,
                color="white", fontsize=10, fontweight="bold",
                ha="center", va="top", transform=ax_leg.transAxes)
    ax_leg.text(pos, 0.14, f"{count:,} actions",
                color="#666688", fontsize=9,
                ha="center", va="top", transform=ax_leg.transAxes)

fig.text(0.5, 0.001,
         f"StatsBomb  ·  {n_matches} matches  ·  {total:,} actions  "
         f"·  Fill intensity + contour lines = action density",
         ha="center", color="#333355", fontsize=8)

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight", facecolor=BG)
plt.show()
print(f"Saved: {OUTPUT_FILE}")