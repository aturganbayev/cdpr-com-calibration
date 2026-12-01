"""Report diagrams: system schematic with notation, and the SPARKY layout to scale."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Rectangle, FancyArrowPatch, Wedge, Arc
from model import Robot

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10})
INK, GREY, BLUE, RED, GREEN, ORANGE = "#1b1f24", "#7a828c", "#1f4e79", "#b03a2e", "#2e7d32", "#c77700"

def arrow(ax, p, q, color=INK, lw=1.4, style="-|>", ls="-", ms=11, z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, linestyle=ls, zorder=z, shrinkA=0, shrinkB=0))

def com_symbol(ax, c, r=0.13):
    ax.add_patch(Circle(c, r, fc="white", ec=INK, lw=1.0, zorder=8))
    for t1, t2 in ((0, 90), (180, 270)): ax.add_patch(Wedge(c, r, t1, t2, fc=INK, ec=INK, lw=0, zorder=9))

# A. schematic
fig, ax = plt.subplots(figsize=(7.6, 5.6)); ax.set_aspect("equal"); ax.axis("off")
ax.set_xlim(-0.3, 13.4); ax.set_ylim(-1.9, 7.75)
def leader(p, q): ax.plot([p[0], q[0]], [p[1], q[1]], color=GREY, lw=0.7, zorder=6)
# floor
ax.plot([0.0, 12.0], [0, 0], color=INK, lw=1.6)
for x in np.arange(0.15, 12.0, 0.35): ax.plot([x, x - 0.22], [0, -0.22], color=GREY, lw=0.6)
# stands, pulleys, winches
stands = {"L": 0.8, "R": 11.2}; H = 6.6; anch = {}
for k, x in stands.items():
    ax.plot([x, x], [0, H], color=GREY, lw=6, solid_capstyle="butt", zorder=2)
    sgn = 1 if k == "L" else -1
    for j, dz in enumerate((0.0, -0.5)):
        anch[(k, j)] = (x + sgn * 0.26, H + dz); ax.add_patch(Circle(anch[(k, j)], 0.13, fc="white", ec=INK, lw=1.1, zorder=6))
    x0 = x + 0.2 if sgn > 0 else x - 0.2 - 0.7
    ax.add_patch(Rectangle((x0, 0.05), 0.7, 0.46, fc="#dfe6ee", ec=INK, lw=1.0, zorder=4)); ax.add_patch(Circle((x0 + 0.35, 0.28), 0.16, fc="white", ec=INK, lw=1.0, zorder=5))
# platform
P0 = np.array([5.9, 3.25]); th = np.deg2rad(13); Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
hw, hh = 1.75, 1.05
C = {k: P0 + Rm @ np.array(v) for k, v in {"TL": (-hw, hh), "TR": (hw, hh), "BR": (hw, -hh), "BL": (-hw, -hh)}.items()}
ax.add_patch(Polygon([C["TL"], C["TR"], C["BR"], C["BL"]], closed=True, fc="#eef3f8", ec=BLUE, lw=1.8, zorder=3))
# cables
for (k, j), cn in {("L", 0): "TL", ("L", 1): "BL", ("R", 0): "TR", ("R", 1): "BR"}.items():
    x = stands[k]; sgn = 1 if k == "L" else -1; a = anch[(k, j)]; xw = (x + 0.55) if sgn > 0 else (x - 0.55)
    ax.plot([xw, a[0]], [0.44, a[1] - 0.12], color=INK, lw=0.7, zorder=3)
    ax.plot([a[0], C[cn][0]], [a[1], C[cn][1]], color=INK, lw=1.1, zorder=4); ax.add_patch(Circle(C[cn], 0.065, fc=INK, ec=INK, zorder=7))
# highlighted cable i
aI, bI = np.array(anch[("R", 0)]), C["TR"]; u = (aI - bI) / np.linalg.norm(aI - bI); mid = (aI + bI) / 2
ax.plot([bI[0], aI[0]], [bI[1], aI[1]], color=RED, lw=2.0, zorder=5)
arrow(ax, bI, bI + 1.35 * u, color=RED, lw=2.6, ms=15, z=9)
ax.text(*(bI + 0.95 * u + [0.16, -0.50]), r"$t_i\,\mathbf{u}_i$", color=RED, ha="left", fontsize=12.5)
ax.text(9.05, 7.32, r"cable vector $\boldsymbol{\ell}_i=\mathbf{r}+\mathbf{R}\mathbf{b}_i-\mathbf{a}_i$,  length $\ell_i=\Vert\boldsymbol{\ell}_i\Vert$", color=RED, ha="center", va="center", fontsize=10.5)
leader((9.3, 7.08), mid + [0.2, 0.14])
ax.text(aI[0] + 0.62, aI[1] + 0.05, r"anchor $\mathbf{a}_i$" + "\n(pulley)", ha="left", va="center", fontsize=10.5, linespacing=1.25)
ax.text(7.3, 5.95, r"attachment $\mathbf{b}_i$", fontsize=10.5, ha="center"); leader((7.3, 5.8), bI + [0.0, 0.1])
# world frame
O = np.array([8.3, 0.0])
arrow(ax, O, O + [1.25, 0], color=INK, lw=1.5); arrow(ax, O, O + [0, 1.25], color=INK, lw=1.5)
ax.text(O[0] + 1.3, 0.16, r"$x_o$", fontsize=11); ax.text(O[0] + 0.12, 1.22, r"$z_o$", fontsize=11); ax.add_patch(Circle(O, 0.06, fc=INK, ec=INK, zorder=9)); ax.text(O[0] - 0.14, -0.4, r"$o$", fontsize=11.5, ha="right")
ax.text(O[0] + 1.75, -0.62, r"inertial frame $\mathcal{F}_o$", ha="center", fontsize=10.5)
arrow(ax, O, P0, color=GREEN, lw=1.5, ls=(0, (5, 3))); ax.text(7.52, 1.05, r"$\mathbf{r}$", color=GREEN, fontsize=13, ha="left")
# platform frame
ex, ez = Rm @ [1, 0], Rm @ [0, 1]
arrow(ax, P0, P0 + 1.15 * ex, color=BLUE, lw=1.5); arrow(ax, P0, P0 + 1.75 * ez, color=BLUE, lw=1.5)
ax.text(*(P0 + 1.2 * ex + [0.0, -0.36]), r"$x_p$", color=BLUE, fontsize=11); ax.text(*(P0 + 1.75 * ez + [-0.42, -0.1]), r"$z_p$", color=BLUE, fontsize=11)
ax.add_patch(Circle(P0, 0.06, fc=BLUE, ec=BLUE, zorder=9)); ax.text(*(P0 + [-0.16, 0.2]), r"$p$", color=BLUE, fontsize=11.5, ha="right")
ax.text(*(P0 + [-0.75, 0.55]), r"$\mathcal{F}_p$", color=BLUE, fontsize=11.5, ha="left", va="center")
# tilt angle between vertical and z_p
ax.plot([P0[0], P0[0]], [P0[1], P0[1] + 2.25], color=GREY, lw=0.8, ls=":")
ax.add_patch(Arc(P0, 3.9, 3.9, theta1=90, theta2=90 + np.rad2deg(th), color=GREY, lw=1.0)); ax.text(P0[0] - 0.3, P0[1] + 2.08, r"$\vartheta$", color=GREY, fontsize=11.5)
# R b_i
arrow(ax, P0, bI, color=ORANGE, lw=1.6); ax.text(*((P0 + bI) / 2 + [0.42, -0.2]), r"$\mathbf{R}\mathbf{b}_i$", color=ORANGE, fontsize=12, ha="center")
# CoM and weight
cm = P0 + Rm @ np.array([-0.95, -0.38])
arrow(ax, P0, cm, color=INK, lw=1.6, ms=10); com_symbol(ax, cm, r=0.15)
ax.text(*((P0 + cm) / 2 + [0.16, -0.36]), r"$\mathbf{c}$", fontsize=13, ha="center")
arrow(ax, cm + [0, -0.17], cm + [0, -2.05], color=INK, lw=2.6, ms=15); ax.text(cm[0] + 0.16, cm[1] - 1.75, r"weight $m\,\mathbf{g}$", fontsize=11, ha="left")
ax.text(2.2, 1.35, "center of mass\n(unknown)", fontsize=10, ha="center", va="center", linespacing=1.25); leader((3.05, 1.6), cm + [-0.14, -0.08])
# platform / pose label
ax.text(3.95, 5.8, "platform (6 DOF)\n" + r"pose $\boldsymbol{\rho}=[\,\mathbf{r}^{\mathsf{T}}\ \ \boldsymbol{\theta}^{\mathsf{T}}\,]^{\mathsf{T}}$" + "\n" + r"rotation $\mathbf{R}(\boldsymbol{\theta})$", fontsize=10, ha="center", va="center", linespacing=1.35)
leader((4.35, 5.18), C["TL"] + [0.75, 0.12])
# winch + measurements
ax.text(0.15, -0.6, "winch: motor, 10:1 gearbox, drum\n" + r"encoder $\rightarrow$ cable length $\tilde{\ell}_i$" + "\n" + r"motor current $\rightarrow$ tension $\tilde{t}_i$", fontsize=9.8, ha="left", va="top", linespacing=1.4)
leader((1.35, 0.05), (1.35, -0.52))
# Vicon camera
cam = np.array([4.75, 7.3])
ax.add_patch(Rectangle(cam + [-0.34, -0.18], 0.68, 0.36, fc="#dfe6ee", ec=INK, lw=1.0)); ax.add_patch(Polygon([cam + [-0.12, -0.18], cam + [0.12, -0.18], cam + [0.24, -0.44], cam + [-0.24, -0.44]], fc="white", ec=INK, lw=1.0))
ax.text(cam[0] - 0.5, cam[1] - 0.02, "Vicon motion capture\n(validation only)", fontsize=9.6, va="center", ha="right", linespacing=1.25)
fig.savefig("output/diag_schematic.pdf", bbox_inches="tight", pad_inches=0.03); fig.savefig("output/diag_schematic.png", dpi=110, bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# B. SPARKY layout to scale
robot = Robot.from_config("../SPARKY/sparky_config.json"); A, B = robot.anchors, robot.attachments
pos = np.array([0.25, 0.20, 1.0]); Bw = pos + B; top = B[:, 2] > 0
fig, axs = plt.subplots(1, 2, figsize=(7.6, 4.1), gridspec_kw={"width_ratios": [1.0, 1.0]})
xs, ys = A[:, 0], A[:, 1]
def cable(ax, p, q, i):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=RED if top[i] else BLUE, lw=1.0, ls="-" if top[i] else (0, (4, 2)), zorder=3)
# top view
ax = axs[0]; ax.set_aspect("equal")
for i in range(8): cable(ax, A[i, :2], Bw[i, :2], i)
order = np.argsort(np.arctan2(B[:, 1], B[:, 0])); ax.add_patch(Polygon(Bw[order][:, :2], closed=True, fc="#eef3f8", ec=INK, lw=1.2, zorder=4))
ax.plot(A[:, 0], A[:, 1], "s", color=INK, ms=4.5, zorder=5)
ctr = A[:, :2].mean(0)
for st in range(4):
    cc = A[2 * st:2 * st + 2, :2].mean(0); d = (cc - ctr) / np.linalg.norm(cc - ctr)
    ax.text(*(cc + [0.0, 0.34 * np.sign(d[1])]), f"stand {st+1}: cables {2*st+1}, {2*st+2}", fontsize=8.3, ha="center", va="center")
ax.plot(0, 0, "o", color=GREEN, ms=4, zorder=6); arrow(ax, (0, 0), (0.6, 0), color=GREEN, lw=1.2, ms=8, z=7); arrow(ax, (0, 0), (0, 0.6), color=GREEN, lw=1.2, ms=8, z=7)
ax.text(0.66, -0.05, r"$x_o$", color=GREEN, fontsize=9.5, va="top"); ax.text(-0.08, 0.62, r"$y_o$", color=GREEN, fontsize=9.5, ha="right")
yb = ys.min() - 0.75; xl = xs.min() - 0.3
ax.annotate("", xy=(xs.min(), yb), xytext=(xs.max(), yb), arrowprops=dict(arrowstyle="<|-|>", color=GREY, lw=0.8)); ax.text((xs.min() + xs.max()) / 2, yb - 0.1, f"{np.ptp(xs):.2f} m", fontsize=8.8, ha="center", va="top", color=GREY)
ax.annotate("", xy=(xl, ys.min()), xytext=(xl, ys.max()), arrowprops=dict(arrowstyle="<|-|>", color=GREY, lw=0.8)); ax.text(xl - 0.1, (ys.min() + ys.max()) / 2, f"{np.ptp(ys):.2f} m", fontsize=8.8, ha="right", va="center", rotation=90, color=GREY)
ax.set_xlim(xs.min() - 0.85, xs.max() + 0.75); ax.set_ylim(ys.min() - 1.25, ys.max() + 0.75); ax.axis("off"); ax.set_title("top view", fontsize=10.5, pad=2)
# side view (x-z)
ax = axs[1]; ax.set_aspect("equal")
ax.plot([xs.min() - 0.5, xs.max() + 0.5], [0, 0], color=INK, lw=1.4)
for x in np.arange(xs.min() - 0.45, xs.max() + 0.5, 0.16): ax.plot([x, x - 0.09], [0, -0.09], color=GREY, lw=0.5)
for st in range(4): ax.plot([A[2 * st:2 * st + 2, 0].mean()] * 2, [0, A[0, 2]], color=GREY, lw=3.2, solid_capstyle="butt", zorder=2)
for i in range(8): cable(ax, A[i, [0, 2]], Bw[i, [0, 2]], i)
ax.add_patch(Rectangle((pos[0] + B[:, 0].min(), pos[2] + B[:, 2].min()), np.ptp(B[:, 0]), np.ptp(B[:, 2]), fc="#eef3f8", ec=INK, lw=1.2, zorder=4))
ax.plot(A[:, 0], A[:, 2], "s", color=INK, ms=4.5, zorder=5)
xr = xs.max() + 0.3
ax.annotate("", xy=(xr, 0), xytext=(xr, A[0, 2]), arrowprops=dict(arrowstyle="<|-|>", color=GREY, lw=0.8)); ax.text(xr + 0.1, A[0, 2] / 2, f"{A[0,2]:.2f} m", fontsize=8.8, rotation=90, va="center", color=GREY)
ax.text(pos[0] - 0.55, 0.5, f"platform, {robot.mass:.1f} kg", fontsize=8.8, ha="right", va="center"); ax.plot([pos[0] - 0.52, pos[0] - 0.15], [0.53, pos[2] - 0.17], color=GREY, lw=0.7)
ax.plot(0, 0, "o", color=GREEN, ms=4, zorder=6); arrow(ax, (0, 0), (0.6, 0), color=GREEN, lw=1.2, ms=8, z=7); arrow(ax, (0, 0), (0, 0.6), color=GREEN, lw=1.2, ms=8, z=7)
ax.text(0.5, -0.12, r"$x_o$", color=GREEN, fontsize=9.5, va="top"); ax.text(-0.08, 0.62, r"$z_o$", color=GREEN, fontsize=9.5, ha="right")
ax.plot([], [], color=RED, lw=1.0, label="cable to an upper attachment point"); ax.plot([], [], color=BLUE, lw=1.0, ls=(0, (4, 2)), label="cable to a lower attachment point"); ax.plot([], [], "s", color=INK, ms=4.5, label="anchor (pulley at the top of a stand)")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=1, frameon=False, handlelength=2.6)
ax.set_xlim(xs.min() - 0.6, xs.max() + 0.75); ax.set_ylim(-0.45, A[0, 2] + 0.3); ax.axis("off"); ax.set_title("side view", fontsize=10.5, pad=2)
fig.tight_layout(w_pad=0.4); fig.savefig("output/diag_sparky_layout.pdf", bbox_inches="tight", pad_inches=0.03); fig.savefig("output/diag_sparky_layout.png", dpi=110, bbox_inches="tight", pad_inches=0.03); plt.close(fig)
print("anchor footprint: %.2f x %.2f m, height %.3f m; attachments span %.3f x %.3f x %.3f m" % (np.ptp(A[:,0]), np.ptp(A[:,1]), A[0,2], np.ptp(B[:,0]), np.ptp(B[:,1]), np.ptp(B[:,2])))
