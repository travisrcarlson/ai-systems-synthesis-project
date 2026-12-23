"""Figure 1 of the paper: the notebook's architecture diagram (section 2, figures/architecture.png) with larger type, so
that it can be read at the paper's page width. The boxes and arrows are the notebook's; some of the text is shorter.

From the repository's root: python docs/architecture_figure.py  (writes figures/architecture_paper.png)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

installed = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next(name for name in ("Arial", "Liberation Sans", "DejaVu Sans") if name in installed)
INK, INK_2, MUTED, LINE = "#0b0b0b", "#3d3c3a", "#6d6b66", "#b9b8ad"
FILL = {"data": "#f0efec", "restricted": "#f7efe6", "twin": "#e6f0fb", "tool": "#ffffff", "person": "#fdf1e6",
        "sim": "#f4f3ef"}
W, H = 6.5, 4.86          # inches: the paper's text width, so every size below is the size on the page
TITLE, BODY = 7.6, 7.0    # points


def box(ax, x, top, w, h, title, body="", kind="tool"):
    ax.add_patch(FancyBboxPatch((x, top - h), w, h, boxstyle="round,pad=0,rounding_size=0.04", linewidth=0.6,
                                edgecolor=LINE, facecolor=FILL[kind]))
    ax.text(x + 0.05, top - 0.045, title, ha="left", va="top", fontsize=TITLE, fontweight="bold", color=INK)
    if body:
        ax.text(x + 0.05, top - 0.175, body, ha="left", va="top", fontsize=BODY, color=INK_2, linespacing=1.12)


def column(ax, x, w, top, gap, items, kind):
    """Boxes stacked down from `top`, each as tall as its text; returns the bottom of the last."""
    y = top
    for title, body in items:
        h = 0.215 + 0.112 * (body.count("\n") + 1)
        box(ax, x, y, w, h, title, body, kind)
        y -= h + gap
    return y + gap


def route(ax, points, text="", at=None, dashed=False, ha="center"):
    style = (0, (4, 3)) if dashed else "-"
    for (x0, y0), (x1, y1) in zip(points[:-2], points[1:-1]):
        ax.plot([x0, x1], [y0, y1], color=INK_2, linewidth=0.8, linestyle=style, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=7, linewidth=0.8,
                                 color=INK_2, linestyle=style, shrinkA=0, shrinkB=0))
    if text:
        ax.text(*at, text, ha=ha, va="center", fontsize=BODY, color=INK_2)


fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
D, T, O, P = 0.03, 1.57, 3.54, 5.36       # left edges of the four columns
wd, wt, wo, wp = 1.33, 1.61, 1.47, 1.11   # their widths
for x, header in [(D, "Data layers"), (T, "The digital twin"), (O, "Overlays: decision tools"), (P, "People (roles)")]:
    ax.text(x, H - 0.03, header, fontsize=8.2, fontweight="bold", color=MUTED, va="top")
top = H - 0.27

bottom = column(ax, D, wd, top, 0.06, [
    ("Hazard history (P3)", "RELand's cells; distance\nto past accidents"),
    ("Land use, population", "RELand's features"),
    ("Victims (P1)", "counts by municipality"),
    ("Demining results (P2)", "by municipality, month")], "data")
data_mid = (top + bottom) / 2
low = column(ax, D, wd, bottom - 0.14, 0.06, [
    ("Access and security", "by zone, weekly: restricted"),
    ("Rainfall season", "days lost: simulated"),
    ("Community consultation", "by zone: restricted"),
    ("Teams", "type, capacity, reports:\nrestricted")], "restricted")
restricted_mid = (bottom - 0.14 + low) / 2

twin_items = [
    ("State model", "municipality > zone (about\n25 areas) > area (2 × 2 cells)\n> task; teams; a 52-week\ncalendar"),
    ("Hazard and work", "each area's status and\nevidence; task orders and\nprogress; every record with\nits date and source"),
    ("One log", "reports received; decisions\napproved, with the role, the\noverlays relied on, the\nevidence and the rule check"),
    ("The twin's own checks", "the rule check R1–R6;\ncomplete dossiers; open zones\nonly; free only when every\nflagged area is resolved")]
frame = FancyBboxPatch((T - 0.07, low), wt + 0.14, top - low, boxstyle="round,pad=0,rounding_size=0.06", linewidth=1,
                       edgecolor="#86b6ef", facecolor="#f5f9fe")
ax.add_patch(frame)
ax.text(T, top - 0.05, "monthly loop: plan; weekly loop: run", fontsize=BODY, color=INK_2, va="top")
column(ax, T, wt, top - 0.21, 0.075, twin_items, "twin")

tools_low = column(ax, O, wo, top, 0.06, [
    ("Risk prioritisation (P3, P2)", "machine learning, baseline\nfirst; learns in the season"),
    ("Season planner (P3, P2)", "integer programming, against\na rule of thumb"),
    ("Completion forecaster (P2)", "Monte Carlo: P50, P90 weeks"),
    ("Report checker (P1)", "coded checks; isolation forest"),
    ("Dossier reviewer (P6)", "LLM agent, evidence register,\ncoded veto"),
    ("Situation report (P5)", "LLM draft, figures checked")], "tool")
ax.text(O, tools_low - 0.05, "Each reads the twin's read-only\nview and answers with evidence,\nuncertainty and limits, or\n"
        "\"insufficient evidence\" (P4).", fontsize=BODY, color=INK_2, va="top", linespacing=1.12)

people_low = column(ax, P, wp, top, 0.16, [
    ("Departmental office", "approves the\nseason plan"),
    ("Operations officer", "approves task orders,\npauses and queries"),
    ("QC reviewer", "signs off each area,\nor overrides with a\nwritten reason"),
    ("National authority", "declares zones and\nmunicipalities free")], "person")

sim_top = 0.6
box(ax, T - 0.07, sim_top, P + wp - T + 0.07, 0.56, "Simulated field (evaluation only)",
    "Teams work day by day, zone surveys flag areas, visits return statements, rain and wind take\n"
    "working days, zones close and scenarios inject faults. It sends the teams' reports. In a season,\n"
    "only it and the evaluation read the labels.", "sim")
box(ax, D, sim_top, wd, 0.56, "RELand's labels", "where clearance found\nmines: the hidden truth", "data")

right = T + wt + 0.07
route(ax, [(D + wd, data_mid), (T - 0.07, data_mid)])
route(ax, [(D + wd, restricted_mid), (T - 0.07, restricted_mid)])
mid = top - 1.42
route(ax, [(right, mid), (O, mid)])
ax.text((right + O) / 2, mid + 0.075, "view", ha="center", va="center", fontsize=BODY, color=INK_2)
route(ax, [(O + wo, mid), (P, mid)])
ax.text((O + wo + P) / 2, mid + 0.075, "advice", ha="center", va="center", fontsize=BODY, color=INK_2)
turn = 1.0
route(ax, [(P + wp / 2, people_low), (P + wp / 2, turn), (T + wt - 0.12, turn), (T + wt - 0.12, low)],
      "decisions: the only write-back", (4.6, turn + 0.08))
route(ax, [(T + 0.35, low), (T + 0.35, sim_top)], "task orders", (T + 0.3, 0.92), ha="right")
route(ax, [(T + 0.72, sim_top), (T + 0.72, low)], "reports, through the checker", (T + 0.77, 0.74), ha="left")
route(ax, [(D + wd, 0.32), (T - 0.07, 0.32)], dashed=True)
fig.savefig("figures/architecture_paper.png", dpi=330, facecolor="white")
