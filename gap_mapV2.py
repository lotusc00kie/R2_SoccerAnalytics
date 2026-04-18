import os
import re
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Arc, Rectangle, Circle
from matplotlib.colorbar import ColorbarBase
from scipy.ndimage import gaussian_filter, label as scipy_label

# =========================================================
#  SETTINGS
# =========================================================

TEAM_KEYWORD = "pafos"

SEARCH_ROOTS = [
    r"C:\Users\arush\OneDrive - ETH Zurich\SoccerAnalytics_PAFOS",
    r"C:\Users\arush\OneDrive - DIG-IT Produktive Umgebung\Desktop\SoccerAnalytics\statsbomb",
]

OUTPUT_FILE = r"C:\Users\arush\OneDrive - ETH Zurich\SoccerAnalytics_PAFOS\pafos_v3_gap_map.png"

SIGMA     = 2.5
XBINS     = 300
YBINS     = 200

# Progressive pass threshold — same as file 2
PROGRESSIVE_MIN_ADVANCE = 10.0

# Pafos defensive actions — same as file 1
PAFOS_DEF = ["Pressure", "Duel", "Interception", "Block", "Clearance"]

# Opponent attacking actions — same as file 2
OPPONENT_ATK_DIRECT = ["Carry", "Dribble", "Shot"]   # start location
# Passes handled separately below (progressive, end location)

BG = "#0a0e17"

# =========================================================
#  HELPERS  — identical to files 1 and 2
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

def normalise_direction(events_by_period):
    """
    Identical to file 1.
    For each period, flip x if Pafos was defending right-to-left,
    so Pafos goal is always at x = 0 (LEFT).
    """
    result = []
    for period, pts in events_by_period.items():
        if not pts:
            continue
        xs = [p[0] for p in pts]
        median_x = np.median(xs)
        if median_x > 60:
            result.extend([(120 - p[0], p[1]) for p in pts])
        else:
            result.extend(pts)
    return result

def pafos_defends_left_in_period(all_events, period):
    """
    Identical to file 2.
    Returns True if Pafos defends the LEFT goal in this period.
    """
    xs = []
    for e in all_events:
        if not isinstance(e, dict) or e.get("period") != period:
            continue
        if not is_pafos(e.get("team", {}).get("name")):
            continue
        if e.get("type", {}).get("name") not in PAFOS_DEF:
            continue
        loc = e.get("location")
        if isinstance(loc, list) and len(loc) >= 2:
            try:
                xs.append(float(loc[0]))
            except (TypeError, ValueError):
                pass
    return np.median(xs) < 60 if xs else True

def build_density(xy, n_matches=1):
    """
    Identical to files 1 and 2.
    Normalised to [0,1] independently — critical for gap map correctness.
    """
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
    """Identical to files 1 and 2. Pafos goal = LEFT (x=0)."""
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
    ax.text(-2.5, 40, "←\nPafos\ngoal", color="#555577", fontsize=7,
            ha="right", va="center", fontfamily="monospace", zorder=51)
    ax.text(122.5, 40, "→\nOpp.\ngoal", color="#555577", fontsize=7,
            ha="left", va="center", fontfamily="monospace", zorder=51)
    ax.set_xlim(-8, 128)
    ax.set_ylim(-3, 83)
    ax.set_aspect("equal")
    ax.axis("off")

# =========================================================
#  LOAD DATA
#  File 1 logic for Pafos defence (normalise_direction)
#  File 2 logic for opponent attack (pafos_defends_left_in_period)
# =========================================================

print("Loading data...")
files = find_event_files()
print(f"  {len(files)} files found")
if not files:
    raise FileNotFoundError("No event files found.")

# Per-period raw storage for Pafos defensive actions (file 1 approach)
pafos_raw = {}   # { match_id: { period: [(x,y)] } }

# Flat list for opponent attacking actions (file 2 approach)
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
    match_id = os.path.basename(path)

    # Direction map for opponent events (file 2 approach)
    periods    = {e.get("period") for e in data
                  if isinstance(e, dict) and e.get("period")}
    pafos_left = {p: pafos_defends_left_in_period(data, p) for p in periods}

    for event in data:
        if not isinstance(event, dict):
            continue
        team   = event.get("team", {}).get("name")
        etype  = event.get("type", {}).get("name")
        period = event.get("period", 1)
        loc    = event.get("location")

        # ── Pafos defensive actions (file 1 approach) ──────
        if is_pafos(team) and etype in PAFOS_DEF:
            if not (isinstance(loc, list) and len(loc) >= 2):
                continue
            try:
                x, y = float(loc[0]), float(loc[1])
            except (TypeError, ValueError):
                continue
            if not (0 <= x <= 120 and 0 <= y <= 80):
                continue
            if match_id not in pafos_raw:
                pafos_raw[match_id] = {}
            if period not in pafos_raw[match_id]:
                pafos_raw[match_id][period] = []
            pafos_raw[match_id][period].append((x, y))

        # ── Opponent attacking actions (file 2 approach) ───
        elif not is_pafos(team):
            left = pafos_left.get(period, True)

            if etype in OPPONENT_ATK_DIRECT:
                if not (isinstance(loc, list) and len(loc) >= 2):
                    continue
                try:
                    x, y = float(loc[0]), float(loc[1])
                except (TypeError, ValueError):
                    continue
                if not (0 <= x <= 120 and 0 <= y <= 80):
                    continue
                x_plot = 120 - x if left else x
                opponent_xy.append((x_plot, y))

            elif etype == "Pass":
                pd   = event.get("pass", {}) or {}
                eloc = pd.get("end_location")
                if not (isinstance(loc,  list) and len(loc)  >= 2):
                    continue
                if not (isinstance(eloc, list) and len(eloc) >= 2):
                    continue
                try:
                    sx, sy = float(loc[0]),  float(loc[1])
                    ex, ey = float(eloc[0]), float(eloc[1])
                except (TypeError, ValueError):
                    continue
                if not (0 <= ex <= 120 and 0 <= ey <= 80):
                    continue
                sx_plot = 120 - sx if left else sx
                ex_plot = 120 - ex if left else ex
                if sx_plot - ex_plot >= PROGRESSIVE_MIN_ADVANCE:
                    opponent_xy.append((ex_plot, ey))

# Normalise Pafos direction (file 1 approach)
pafos_xy = []
for match_id, periods_dict in pafos_raw.items():
    pafos_xy.extend(normalise_direction(periods_dict))

print(f"  Matches         : {n_matches}")
print(f"  Pafos defence   : {len(pafos_xy):,}")
print(f"  Opponent attack : {len(opponent_xy):,}")

if not pafos_xy:
    raise ValueError("No Pafos defensive actions found.")
if not opponent_xy:
    raise ValueError("No opponent actions found.")

# =========================================================
#  GAP MAP
#  G(x,y) = Â(x,y) − D̂(x,y)
#  Both grids independently normalised to [0,1]
#  Positive = hole, Negative = over-defended
# =========================================================

def_grid = build_density(pafos_xy,    n_matches)
atk_grid = build_density(opponent_xy, n_matches)
gap      = atk_grid - def_grid

print(f"  Gap range: {gap.min():.3f}  to  {gap.max():.3f}")

X  = np.linspace(0, 120, XBINS)
Y  = np.linspace(0, 80,  YBINS)
XX, YY = np.meshgrid(X, Y)

# =========================================================
#  COLOURMAP  —  teal → dark → orange
#  Teal  = over-defended (D̂ > Â)
#  Dark  = balanced
#  Orange = hole (Â > D̂)
# =========================================================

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

# =========================================================
#  FIGURE
# =========================================================

fig   = plt.figure(figsize=(18, 12), facecolor=BG)
ax    = fig.add_axes([0.03, 0.18, 0.94, 0.76])
ax.set_facecolor(BG)

vabs   = max(abs(gap.min()), abs(gap.max()), 0.01)
N_LEVELS = 10   # same as files 1 and 2

# Split gap into two surfaces so we can use the same
# filled-band + contour-line approach as files 1 and 2
# Orange side (holes): positive gap values
# Teal side (over-defended): negative gap values, flipped positive

gap_pos = np.clip(gap,  0, None)          # holes only
gap_neg = np.clip(-gap, 0, None)          # over-defended only

levels = np.linspace(0.10, 1.0, N_LEVELS + 1)

# --- Orange bands + contour lines (holes) ---
r_o, g_o, b_o = 0x7a/255, 0x2e/255, 0x00/255   # fill: #7a2e00
for i in range(len(levels) - 1):
    lo, hi = levels[i], levels[i + 1]
    alpha  = 0.30 + 0.62 * (i / max(len(levels) - 2, 1))
    ax.contourf(XX, YY, gap_pos, levels=[lo, hi],
                colors=[(r_o, g_o, b_o, alpha)], zorder=3 + i * 0.1)

lws   = np.linspace(0.5, 2.5, N_LEVELS)
alphs = np.linspace(0.55, 1.0, N_LEVELS)
for lv, lw, la in zip(levels[1:], lws, alphs):
    ax.contour(XX, YY, gap_pos, levels=[lv],
               colors=["#ffaa33"], linewidths=[lw], alpha=la, zorder=20)

# --- Teal bands + contour lines (over-defended) ---
r_t, g_t, b_t = 0x00/255, 0x3a/255, 0x3a/255   # fill: #003a3a
for i in range(len(levels) - 1):
    lo, hi = levels[i], levels[i + 1]
    alpha  = 0.30 + 0.62 * (i / max(len(levels) - 2, 1))
    ax.contourf(XX, YY, gap_neg, levels=[lo, hi],
                colors=[(r_t, g_t, b_t, alpha)], zorder=3 + i * 0.1)

for lv, lw, la in zip(levels[1:], lws, alphs):
    ax.contour(XX, YY, gap_neg, levels=[lv],
               colors=["#33ffee"], linewidths=[lw], alpha=la, zorder=20)

draw_pitch(ax)

ax.set_title("Pafos FC  —  Defensive Gap Map",
             color="white", fontsize=18, fontweight="bold",
             fontfamily="monospace", pad=16)

ax.text(0.5, -0.04,
        "G(x,y)  =  Â(x,y)  −  D̂(x,y)      "
        "Â, D̂ ∈ [0,1]  independently normalised  ·  Pafos goal = LEFT",
        transform=ax.transAxes, ha="center", va="top",
        color="#777799", fontsize=9.5, fontfamily="monospace")


# =========================================================
#  LEGEND
# =========================================================

ax_leg = fig.add_axes([0.03, 0.01, 0.94, 0.14])
ax_leg.set_xlim(0, 1)
ax_leg.set_ylim(0, 1)
ax_leg.axis("off")
ax_leg.add_patch(Rectangle((0, 0), 1, 1,
    facecolor="#12161f", edgecolor="#2a2a3a",
    linewidth=0.8, transform=ax_leg.transAxes, zorder=1))

items = [
    ("#7a2e00", "#ffaa33",
     "ORANGE  =  HOLE",
     "Â(x,y) > D̂(x,y)\nOpponents active, Pafos absent"),
    ("#1a1f2e", "#555577",
     "DARK  =  BALANCED",
     "Â(x,y) ≈ D̂(x,y)\nDefensive response matched threat"),
    ("#003a3a", "#33ffee",
     "TEAL  =  OVER-DEFENDED",
     "D̂(x,y) > Â(x,y)\nResources beyond threat level"),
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
         f"{len(pafos_xy):,} Pafos defensive actions  ·  "
         f"{len(opponent_xy):,} opponent attacking actions  ·  "
         f"Pafos goal = LEFT in all three maps",
         ha="center", color="#333355", fontsize=8,
         fontfamily="monospace")

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight", facecolor=BG)
plt.show()
print(f"Saved: {OUTPUT_FILE}")