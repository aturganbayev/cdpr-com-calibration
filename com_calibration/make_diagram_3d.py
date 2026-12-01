"""3D schematic of the eight-cable platform (orthographic projection, platform enlarged for clarity)."""
import itertools
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Polygon, FancyArrowPatch, Circle, Wedge, FancyBboxPatch
from scipy.spatial.transform import Rotation
from model import Robot

plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath,amssymb,bm}", "font.family": "serif", "font.size": 11})
INK, GREY, LIGHT, BLUE, RED, GREEN, ORANGE = "#1b1f24", "#8a929c", "#b4bac2", "#1f4e79", "#b03a2e", "#2e7d32", "#c77700"
HALO = [pe.withStroke(linewidth=3.0, foreground="white")]

AZ, EL = np.deg2rad(-75.0), np.deg2rad(21.0)
n = np.array([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)])
e1 = np.array([-np.sin(AZ), np.cos(AZ), 0.0]); e2 = np.cross(n, e1)
P = lambda x: np.array([np.dot(x, e1), np.dot(x, e2)]); depth = lambda x: float(np.dot(x, n))

robot = Robot.from_config("../SPARKY/sparky_config.json"); A, B = robot.anchors, robot.attachments
h = 0.52                                                            # cube half-size (platform enlarged about 3x)
p = np.array([0.48, 0.50, 1.32]); R = Rotation.from_euler("xyz", [6, 9, 0], degrees=True).as_matrix()
Bw = p + (h * np.sign(B)) @ R.T                                     # each cable goes to the cube corner on its side
I = 4; o = np.zeros(3)
corner = {sg: p + R @ (h * np.array(sg)) for sg in itertools.product((-1, 1), repeat=3)}
faces = []
for ax_i in range(3):
    for sgn in (-1, 1):
        v = [sg for sg in corner if sg[ax_i] == sgn]; a2, a3 = [k for k in range(3) if k != ax_i]
        v.sort(key=lambda sg: np.arctan2(sg[a3], sg[a2])); nrm = R[:, ax_i] * sgn
        faces.append((v, np.dot(nrm, n) > 0))

fig, ax = plt.subplots(figsize=(7.2, 6.4)); ax.set_aspect("equal"); ax.axis("off")
def line(a, b, z, **kw): ax.plot(*np.array([P(a), P(b)]).T, zorder=z, solid_capstyle="round", **kw)
def arrow(a, b, z, color=INK, lw=1.5, ls="-", ms=12):
    ax.add_patch(FancyArrowPatch(P(a), P(b), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, linestyle=ls, zorder=z, shrinkA=0, shrinkB=0, joinstyle="miter"))
def label(x, txt, dx=0, dy=0, color=INK, fs=13, ha="center"):
    ax.annotate(txt, P(x), xytext=(dx, dy), textcoords="offset points", color=color, fontsize=fs, ha=ha, va="center", zorder=60, path_effects=HALO)
def mid_label(a, b, txt, frac=0.5, side=1, dist=12, **kw):
    pa, pb = P(a), P(b); t = (pb - pa) / np.linalg.norm(pb - pa); nn = np.array([-t[1], t[0]]) * side
    ax.annotate(txt, pa + frac * (pb - pa), xytext=tuple(dist * nn), textcoords="offset points", ha="center", va="center", zorder=60, path_effects=HALO, **kw)
def dot(x, z, r=0.024, color=INK): ax.add_patch(Circle(P(x), r, fc=color, ec=color, zorder=z))
def callout(target, xy, txt, ha="left"):
    """Text at the 2D point xy with a leader to the 3D point target."""
    t = P(target) if len(target) == 3 else np.asarray(target)
    ax.annotate(txt, t, xytext=xy, textcoords="data", fontsize=12.5, ha=ha, va="center", color="#30363d", zorder=70,
                linespacing=1.25, path_effects=HALO, arrowprops=dict(arrowstyle="-", color="#6e7781", lw=0.7, shrinkA=3, shrinkB=1.5))
    ax.add_patch(Circle(t, 0.016, fc="#6e7781", ec="none", zorder=69))

# floor
xs, ys = A[:, 0], A[:, 1]; mg = 0.4
fl = np.array([[xs.min() - mg, ys.min() - mg, 0], [xs.max() + mg, ys.min() - mg, 0], [xs.max() + mg, ys.max() + mg, 0], [xs.min() - mg, ys.max() + mg, 0]])
ax.add_patch(Polygon([P(v) for v in fl], closed=True, fc="#f3f5f7", ec=LIGHT, lw=0.8, zorder=1))
# stands and cables, behind or in front of the platform
zp = depth(p); WIN = {}
for s in range(4):
    c = A[2 * s:2 * s + 2].mean(0); base = np.array([c[0], c[1], 0.0]); z = 8 if depth(base) < zp else 40
    line(base, np.array([c[0], c[1], A[0, 2]]), z, color=GREY, lw=3.4)
    for i in (2 * s, 2 * s + 1): dot(A[i], z + 1)
    wb = P(base); WIN[s] = wb
    ax.add_patch(FancyBboxPatch(wb + [-0.13, 0.0], 0.26, 0.15, boxstyle="round,pad=0,rounding_size=0.02", fc="#dfe6ee", ec=INK, lw=0.9, zorder=z + 2))
    ax.add_patch(Circle(wb + [0, 0.075], 0.045, fc="white", ec=INK, lw=0.8, zorder=z + 3))
for i in range(8):
    if i != I: line(A[i], Bw[i], 9 if depth(A[i]) < zp else 41, color=INK, lw=0.8)
# platform cube: hidden edges dashed, visible faces filled, visible edges solid
edge_vis = {}
for v, visible in faces:
    for k in range(4):
        key = frozenset((v[k], v[(k + 1) % 4])); edge_vis[key] = edge_vis.get(key, False) or visible
for key, visible in edge_vis.items():
    a, b = [corner[sg] for sg in key]
    if not visible: line(a, b, 20, color=BLUE, lw=0.7, ls=(0, (3, 2.5)), alpha=0.7)
for v, visible in faces:
    if visible: ax.add_patch(Polygon([P(corner[sg]) for sg in v], closed=True, fc=(0.90, 0.93, 0.97, 0.6), ec="none", zorder=22))
for key, visible in edge_vis.items():
    a, b = [corner[sg] for sg in key]
    if visible: line(a, b, 30, color=BLUE, lw=1.5)
# frames
for d in np.eye(3): arrow(o, o + 0.55 * d, 34, lw=1.3, ms=10)
dot(o, 35)
for j in range(3): arrow(p, p + 0.62 * R[:, j], 50, color=BLUE, lw=1.3, ms=10)
dot(p, 52, color=BLUE)
# vectors
arrow(o, p, 48, color=GREEN, lw=1.7, ls=(0, (5, 3))); mid_label(o, p, r"$\mathbf{r}$", frac=0.4, side=-1, dist=12, color=GREEN, fontsize=16)
arrow(o, A[I], 36, lw=1.3, ls=(0, (2, 2.2))); mid_label(o, A[I], r"$\mathbf{a}_i$", frac=0.5, side=-1, dist=13, color=INK, fontsize=16)
sI = I // 2; ax.plot([WIN[sI][0] + 0.05, P(A[I])[0] + 0.05], [WIN[sI][1] + 0.12, P(A[I])[1]], color=RED, lw=1.0, ls=(0, (3, 2)), zorder=44)
arrow(A[I], Bw[I], 55, color=RED, lw=2.3, ms=15); mid_label(A[I], Bw[I], r"$\bm{\ell}_i$", frac=0.45, side=1, dist=13, color=RED, fontsize=17)
arrow(p, Bw[I], 54, color=ORANGE, lw=1.8); mid_label(p, Bw[I], r"$\mathbf{R}\mathbf{b}_i$", frac=0.72, side=1, dist=40, color=ORANGE, fontsize=15)
dot(Bw[I], 56)
# center of mass and weight
cm = p + R @ np.array([0.30, -0.30, -0.20])
arrow(p, cm, 53, lw=1.7, ms=10); mid_label(p, cm, r"$\mathbf{c}$", frac=0.6, side=1, dist=12, color=INK, fontsize=16)
pc = P(cm); ax.add_patch(Circle(pc, 0.055, fc="white", ec=INK, lw=1.0, zorder=57))
for t1, t2 in ((0, 90), (180, 270)): ax.add_patch(Wedge(pc, 0.055, t1, t2, fc=INK, ec=INK, lw=0, zorder=58))
wend = cm + np.array([0, 0, -1.0]); arrow(cm + [0, 0, -0.055], wend, 53, lw=2.4, ms=15); label(wend, r"$m\mathbf{g}$", 17, 9, fs=16)

# callouts
callout(A[I], (-1.72, 2.75), "anchor $\\mathbf{a}_i$: pulley at the\ntop of a stand (fixed)", ha="right")
callout(np.array([A[I][0], A[I][1], 0.75 * A[I][2]]), (-1.72, 1.55), "stand: 4 stands,\n2 cables each", ha="right")
callout(WIN[sI] + [-0.13, 0.07], (-1.72, 0.25), "winch: motor turns a drum\nto reel the cable in or out;\nencoder $\\rightarrow$ cable length $\\ell_i$\nmotor current $\\rightarrow$ tension $t_i$", ha="right")
callout(A[I] + 0.3 * (Bw[I] - A[I]), (-0.75, 3.45), "cable $i$ of 8: pulls on the platform,\nit can pull but never push", ha="center")
callout(Bw[I], (1.25, 3.05), "attachment point of cable $i$\non the platform", ha="left")
callout(p + 0.62 * R[:, 0], (2.5, 1.25), "platform frame $\\mathcal{F}_p$:\nmoves with the platform", ha="left")
callout((1.2, 1.6), (2.5, 2.15), "platform (end effector):\nmoves in 6 DOF, position $\\mathbf{r}$\nand orientation $\\mathbf{R}$", ha="left")
callout(cm + [0.03, 0.0, 0.0], (2.5, 0.4), "center of mass: unknown,\nestimated in this project", ha="left")
callout(o, (-0.3, -0.45), "inertial frame $\\mathcal{F}_o$:\nfixed to the floor", ha="right")

pts = np.array([P(v) for v in np.vstack([fl, A, list(corner.values()), [wend]])])
ax.set_xlim(pts[:, 0].min() - 0.12, pts[:, 0].max() + 0.12); ax.set_ylim(pts[:, 1].min() - 0.12, pts[:, 1].max() + 0.2)
fig.savefig("output/diag_3d.pdf", bbox_inches="tight", pad_inches=0.03); fig.savefig("output/diag_3d_preview.png", dpi=115, bbox_inches="tight", pad_inches=0.03)
print("saved")
