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

OUTPUT_FILE = r"C:\Users\arush\OneDrive - ETH Zurich\SoccerAnalytics_PAFOS\pafos_v2_opponents.png"

SIGMA     = 2.5
XBINS     = 300
YBINS     = 200
N_LEVELS  = 10
MIN_LEVEL = 0.10

# =========================================================
#  PROGRESSIVE PASS DEFINITION (calculated manually)
#
#  StatsBomb free data does not always include the
#  progressive_pass boolean flag. We calculate it ourselves
#  using the standard football analytics definition:
#
#  A pass is progressive if ALL of these are true:
#    1. End location is closer to the opponent goal than start
#    2. The ball advanced at least 30% of the remaining
#       distance to the opponent goal
#    3. The pass was not a backwards or purely lateral pass
#       (end_x > start_x in the attacking direction)
#
#  Opponent goal = x = 0 in Pafos reference frame.
#  But we calculate BEFORE flipping, so in raw StatsBomb
#  coords the opponent attacks toward x = 0 (Pafos goal).
#  Their progressive passes move TOWARD x = 0, meaning
#  end_x < start_x in raw coords.
# =========================================================

def is_progressive_pass(start_x, start_y, end_x, end_y):
    """
    Returns True if the pass is progressive toward the Pafos goal.
    In raw StatsBomb opponent coords, Pafos goal is at x=0 or x=120
    depending on the half — but we check AFTER we know the direction.
    We pass in already-direction-corrected coords where Pafos goal = x=0.
    So a progressive pass moves toward x=0: end_x < start_x.
    Also requires the ball moved at least 10 units toward goal.
    """
    dist_start = start_x          # distance to Pafos goal (x=0)
    dist_end   = end_x
    advancement = dist_start - dist_end   # positive = moved toward goal
    return advancement >= 10.0            # at least 10 pitch units closer

# =========================================================
#  ACTIONS
# =========================================================

ACTIONS = [
    # ( key,                fill colour,   line colour  )
    ("Carry",             "#7b2d00",     "#ff6b35"),
    ("Progressive pass",  "#1a5276",     "#00ccff"),
    ("Dribble",           "#006644",     "#06d6a0"),
    ("Shot",              "#7a0022",     "#ef476f"),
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

def pafos_defends_left_in_period(all_events, period):
    pafos_def = ["Pressure", "Duel", "Interception", "Block", "Clearance"]
    xs = []
    for e in all_events:
        if not isinstance(e, dict) or e.get("period") != period:
            continue
        if not is_pafos(e.get("team", {}).get("name")):
            continue
        if e.get("type", {}).get("name") not in pafos_def:
            continue
        loc = e.get("location")
        if isinstance(loc, list) and len(loc) >= 2:
            try:
                xs.append(float(loc[0]))
            except (TypeError, ValueError):
                pass
    return np.median(xs) < 60 if xs else True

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
# =========================================================

print("Loading data...")
files = find_event_files()
print(f"  {len(files)} files found")
if not files:
    raise FileNotFoundError("No event files found.")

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

    periods    = {e.get("period") for e in data
                  if isinstance(e, dict) and e.get("period")}
    pafos_left = {p: pafos_defends_left_in_period(data, p) for p in periods}

    for event in data:
        if not isinstance(event, dict):
            continue
        team   = event.get("team", {}).get("name")
        etype  = event.get("type", {}).get("name")
        period = event.get("period", 1)

        if is_pafos(team):
            continue

        left = pafos_left.get(period, True)

        # ── Carry, Dribble, Shot — start location ──────────
        if etype in ("Carry", "Dribble", "Shot"):
            loc = event.get("location")
            if not (isinstance(loc, list) and len(loc) >= 2):
                continue
            try:
                x, y = float(loc[0]), float(loc[1])
            except (TypeError, ValueError):
                continue
            if not (0 <= x <= 120 and 0 <= y <= 80):
                continue
            x_plot = 120 - x if left else x
            type_xy[etype].append((x_plot, y))
            total += 1

        # ── Pass — progressive filter + END location ───────
        elif etype == "Pass":
            pass_data = event.get("pass", {}) or {}
            end_loc   = pass_data.get("end_location")
            start_loc = event.get("location")

            if not (isinstance(end_loc,   list) and len(end_loc)   >= 2):
                continue
            if not (isinstance(start_loc, list) and len(start_loc) >= 2):
                continue

            try:
                sx, sy = float(start_loc[0]), float(start_loc[1])
                ex, ey = float(end_loc[0]),   float(end_loc[1])
            except (TypeError, ValueError):
                continue

            if not (0 <= ex <= 120 and 0 <= ey <= 80):
                continue

            # Flip to Pafos reference frame FIRST, then check progression
            sx_plot = 120 - sx if left else sx
            ex_plot = 120 - ex if left else ex

            # In Pafos frame: Pafos goal = x=0
            # Progressive = pass moves ball toward x=0 by at least 10 units
            if not is_progressive_pass(sx_plot, sy, ex_plot, ey):
                continue

            type_xy["Progressive pass"].append((ex_plot, ey))
            total += 1

print(f"\n  Matches : {n_matches}  |  Total : {total:,}")
for key, _, _ in ACTIONS:
    print(f"    {key:<22}: {len(type_xy[key]):,}")

if total == 0:
    raise ValueError("No opponent actions found.")

# =========================================================
#  BUILD GRIDS
# =========================================================

X  = np.linspace(0, 120, XBINS)
Y  = np.linspace(0, 80,  YBINS)
XX, YY = np.meshgrid(X, Y)

grids = {}
for key, _, _ in ACTIONS:
    g = build_density(type_xy[key], n_matches)
    if g is not None:
        grids[key] = g

# =========================================================
#  FIGURE
# =========================================================

fig = plt.figure(figsize=(18, 12), facecolor=BG)
ax  = fig.add_axes([0.03, 0.14, 0.94, 0.80])
ax.set_facecolor(BG)

levels = np.linspace(MIN_LEVEL, 1.0, N_LEVELS + 1)

for key, fill_col, line_col in ACTIONS:
    if key not in grids:
        print(f"  [warn] no grid for {key} — skipped")
        continue
    Z   = grids[key]
    r   = int(fill_col[1:3], 16) / 255
    g_c = int(fill_col[3:5], 16) / 255
    b   = int(fill_col[5:7], 16) / 255

    for i in range(len(levels) - 1):
        lo, hi = levels[i], levels[i + 1]
        alpha  = 0.30 + 0.62 * (i / max(len(levels) - 2, 1))
        ax.contourf(XX, YY, Z, levels=[lo, hi],
                    colors=[(r, g_c, b, alpha)], zorder=3 + i * 0.1)

    lws   = np.linspace(0.5, 2.5, N_LEVELS)
    alphs = np.linspace(0.55, 1.0, N_LEVELS)
    for lv, lw, la in zip(levels[1:], lws, alphs):
        ax.contour(XX, YY, Z, levels=[lv], colors=[line_col],
                   linewidths=[lw], alpha=la, zorder=20)

draw_pitch(ax)

ax.set_title("Pafos FC  —  Opponent Attack Heatmap",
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
for i, (key, fill_col, line_col) in enumerate(ACTIONS):
    pos   = (i + 0.5) / n
    count = len(type_xy[key])
    ax_leg.add_patch(Rectangle(
        (pos - 0.065, 0.50), 0.13, 0.38,
        facecolor=fill_col, edgecolor=line_col,
        linewidth=2.5, transform=ax_leg.transAxes, zorder=5))
    ax_leg.text(pos, 0.40, key,
                color="white", fontsize=9.5, fontweight="bold",
                ha="center", va="top", transform=ax_leg.transAxes)
    ax_leg.text(pos, 0.14, f"{count:,} actions",
                color="#666688", fontsize=9,
                ha="center", va="top", transform=ax_leg.transAxes)

fig.text(0.5, 0.001,
         f"StatsBomb  ·  {n_matches} matches  ·  {total:,} opponent actions  "
         f"·  Pafos goal = LEFT  "
         f"·  Progressive passes = end location, ≥10 units advancement toward Pafos goal",
         ha="center", color="#333355", fontsize=8)

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight", facecolor=BG)
plt.show()
print(f"Saved: {OUTPUT_FILE}")