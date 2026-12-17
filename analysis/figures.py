"""Build the seven vector figures of the revised manuscript.

Inputs: results/project3_results.json (project3.mjs), results/convergence.json
(convergence.mjs), results/baseline.json (baseline.py), results/sensitivity.json
(sensitivity.py), the saved Project 2 module summaries in data/ and the two MAT files.

python analysis/figures.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy.io import loadmat
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, OUT = ROOT / "data", ROOT / "results", ROOT / "figures"
OUT.mkdir(exist_ok=True)
load = lambda name: json.loads((RES / name).read_text(encoding="utf-8-sig"))
g, base, sens, conv = load("project3_results.json"), load("baseline.json"), load("sensitivity.json"), load("convergence.json")
nodes = pd.DataFrame(g["neighborhoods"])

teal, rust, navy, gray, steel, ochre = "#007D79", "#B15327", "#18384E", "#57717C", "#3B6E8F", "#9A7420"
pale, light = "#F0F5F4", "#A9C8C7"
cmap = LinearSegmentedColormap.from_list("overlap", [pale, "#65ADAA", "#075858"])
cmap_r = LinearSegmentedColormap.from_list("coact", ["#FBF3EE", "#D99A78", "#8C3A16"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
                     "axes.titleweight": "bold", "axes.titlecolor": navy, "axes.labelcolor": navy,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#91A2A6",
                     "axes.linewidth": 0.6, "xtick.color": gray, "ytick.color": gray, "pdf.fonttype": 42,
                     "legend.frameon": False})


def title(ax, letter, label):
    ax.set_title(f"{letter}   {label}", loc="left", pad=8)


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.055)
    fig.savefig(OUT / (name + ".png"), bbox_inches="tight", pad_inches=0.055, dpi=200)
    plt.close(fig)


rest, co = loadmat(DATA / "GroupAverage_rsfMRI_matrix.mat"), loadmat(DATA / "Coactivation_matrix.mat")
indices = np.array(g["atlasIndices"])
coords = rest["Coord"][indices]
AR = rest["GroupAverage_rsfMRI"][np.ix_(indices, indices)] > 0
AC = co["Coactivation_matrix"][np.ix_(indices, indices)] > 0
n = len(indices)

# ---------------------------------------------------------------------------
# Figure 1. Schematic of the analysis pipeline.
f = plt.figure(figsize=(7.15, 3.2))
ax = f.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
stages = [("Input", "Matched atlas", navy,
           ["634 regions, both graphs", "Rest: 18,624 edges", "Coact.: 18,556 edges"]),
          ("Stage 1", "Topology & hubs", steel,
           ["C, L, E vs. three null", "families (Project 1)", "Top-5% betweenness hubs"]),
          ("Stage 2", "Modules & transfer", teal,
           ["Leiden, 100 starts × 13 γ", "Consensus, adjusted Rand", "Cross-network Q transfer"]),
          ("Stage 3", "Edges vs. nulls", rust,
           ["Overlap $S$ by distance", "Stratified expectations", "Degree + geometry swaps"]),
          ("Stage 4", "Regional retention", ochre,
           ["Shared neighbors $s_i$", "Retention $s_i/k_i^R$", "Regional Jaccard"])]
questions = ["Same regions,\nsame density?", "Do global properties\nand hubs agree?", "Are systems\nshared?",
             "Which edges recur\nbeyond constraints?", "How much of a\nneighborhood transfers?"]
w, gap, x0, y0, h = 0.178, 0.0225, 0.012, 0.235, 0.72
for k, (stage, name, color, lines) in enumerate(stages):
    x = x0 + k * (w + gap)
    card = FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=0.018", fc="white", ec="none")
    ax.add_patch(card)
    header = plt.Rectangle((x, y0 + h - 0.13), w, 0.13, fc=color, ec="none")
    ax.add_patch(header); header.set_clip_path(card)
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=0.018", fc="none", ec=color, lw=1.1))
    ax.text(x + 0.012, y0 + h - 0.042, stage.upper(), color="white", fontsize=6.0, weight="bold", va="center")
    ax.text(x + 0.012, y0 + h - 0.096, name, color="white", fontsize=7.4, weight="bold", va="center")
    ax.text(x + w / 2, y0 + h - 0.175, questions[k], color=color, fontsize=6.3, style="italic",
            ha="center", va="top", linespacing=1.15)
    for j, line in enumerate(lines):
        ax.text(x + 0.012, y0 + 0.112 - j * 0.04, line, fontsize=5.9, color=navy, va="center")
    if k < 4:
        ax.add_patch(FancyArrowPatch((x + w + 0.002, y0 + h / 2), (x + w + gap - 0.002, y0 + h / 2),
                                     arrowstyle="-|>", mutation_scale=9, color="#7D9399", lw=1.1))
    ax.plot([x + 0.012, x + w - 0.012], [y0 + 0.146] * 2, color=color, lw=0.5, alpha=.5)

# Mini illustrations (inset axes in figure coordinates).
def inset(k, rect):
    x = x0 + k * (w + gap)
    return f.add_axes([x + rect[0] * w, y0 + rect[1], rect[2] * w, rect[3]])

for j, (M, cm, lab) in enumerate([(AR, cmap, "Rest"), (AC, cmap_r, "Coact.")]):
    a = inset(0, [0.06 + j * 0.47, 0.21, 0.41, 0.19])
    a.imshow(M[:40, :40], cmap=cm, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(True); sp.set_color("#C9D5D6"); sp.set_linewidth(.5)
    a.set_title(lab, fontsize=6.3, color=navy, pad=2, weight="normal")

a = inset(1, [0.08, 0.17, 0.84, 0.24]); a.axis("off"); a.set_aspect("equal")
theta = np.linspace(0, 2 * np.pi, 14, endpoint=False); px, py = np.cos(theta), np.sin(theta)
for i in range(14):
    for d in (1, 2):
        a.plot([px[i], px[(i + d) % 14]], [py[i], py[(i + d) % 14]], color="#B9C7CA", lw=.6, zorder=1)
for i, j in [(0, 7), (3, 10), (5, 11)]:
    a.plot([px[i], px[j]], [py[i], py[j]], color=steel, lw=.8, zorder=1)
sizes = np.full(14, 14.); sizes[[0, 7]] = 60
a.scatter(px, py, s=sizes, c=[steel if s > 20 else "#8FA3A8" for s in sizes], zorder=2, linewidths=0)
a.set_xlim(-1.25, 1.25); a.set_ylim(-1.25, 1.25)

a = inset(2, [0.2, 0.17, 0.6, 0.24])
rng = np.random.default_rng(3)
blocks = np.repeat(np.arange(3), [9, 7, 8]); P = (blocks[:, None] == blocks[None]) * .8 + rng.uniform(0, .25, (24, 24))
a.imshow((P + P.T) / 2, cmap=cmap, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
for sp in a.spines.values(): sp.set_visible(True); sp.set_color("#C9D5D6"); sp.set_linewidth(.5)

a = inset(3, [0.05, 0.17, 0.9, 0.24]); a.axis("off"); a.set_xlim(0, 3.2); a.set_ylim(-.25, 1.25)
pts = {"a": (0.1, 1), "b": (1.0, 1), "c": (0.1, 0), "d": (1.0, 0)}
for u, v in [("a", "b"), ("c", "d")]:
    a.plot(*zip(pts[u], pts[v]), color=rust, lw=1.3)
for u, v in [("a", "d"), ("c", "b")]:
    a.plot(*zip((pts[u][0] + 2.1, pts[u][1]), (pts[v][0] + 2.1, pts[v][1])), color=rust, lw=1.3)
for lab, (px_, py_) in pts.items():
    for dx in (0, 2.1):
        a.scatter(px_ + dx, py_, s=22, c="white", edgecolors=navy, linewidths=.8, zorder=3)
a.annotate("", (2.0, .5), (1.15, .5), arrowprops=dict(arrowstyle="-|>", color=gray, lw=.8))
a.text(1.57, .7, "swap", fontsize=5.6, color=gray, ha="center")

a = inset(4, [0.1, 0.17, 0.8, 0.24]); a.axis("off"); a.set_aspect("equal")
a.add_patch(Circle((-.42, 0), .7, fc=teal, alpha=.28, ec=teal, lw=.8))
a.add_patch(Circle((.42, 0), .7, fc=rust, alpha=.28, ec=rust, lw=.8))
a.text(-.78, 0, "$k_i^R$", ha="center", va="center", fontsize=7, color=navy)
a.text(.78, 0, "$k_i^C$", ha="center", va="center", fontsize=7, color=navy)
a.text(0, 0, "$s_i$", ha="center", va="center", fontsize=7.5, color=navy, weight="bold")
a.set_xlim(-1.25, 1.25); a.set_ylim(-.8, .8)

# Sensitivity strip under stages 3 and 4.
sx = x0 + 3 * (w + gap)
ax.add_patch(FancyBboxPatch((x0, 0.035), 5 * w + 4 * gap, 0.15, boxstyle="round,pad=0,rounding_size=0.015",
                            fc="#F4F7F7", ec="#C9D5D6", lw=.7))
ax.text(x0 + 0.012, 0.11, "SENSITIVITY CHECKS", fontsize=6.3, weight="bold", color=navy, va="center")
checks = [("Homotopic (mirror-symmetric) pairs", teal), ("Original edge weights (Mann–Whitney U)", rust),
          ("Chains extended to 5,000 proposals/edge", steel)]
for j, (txt, col) in enumerate(checks):
    cx = x0 + 0.172 + j * 0.268
    ax.scatter(cx, 0.11, s=16, c=col, transform=ax.transAxes)
    ax.text(cx + 0.012, 0.11, txt, fontsize=6.1, color=navy, va="center")
ax.add_patch(FancyArrowPatch((sx + w / 2, y0 - 0.002), (sx + w / 2, 0.188), arrowstyle="-|>",
                             mutation_scale=7, color="#9FB1B5", lw=.8))
save(f, "fig1_pipeline")

# ---------------------------------------------------------------------------
# Figure 2. Global topology and hub divergence (Project 1 baseline on the matched graphs).
f = plt.figure(figsize=(7.15, 3.85), layout="constrained")
gs = f.add_gridspec(2, 3, height_ratios=[1, 1.4])
ref = base["references"]
nets = [("Rest", teal), ("Coactivation", rust)]
markers = [("gnm", "o", "G(n,m)"), ("random", "s", "Random*"), ("lattice", "^", "Lattice*")]
for col, (metric, label, lim) in enumerate([("clustering", "Clustering coefficient C", (0, .8)),
                                             ("path_length", "Characteristic path length L", (1.8, 2.8))]):
    a = f.add_subplot(gs[0, col])
    for i, (nm, color) in enumerate(nets):
        y = 1 - i
        vals = [ref[f"{nm}/{fam}/{metric}"]["mean"] for fam, _, _ in markers]
        obs = base["networks"][nm][metric]
        a.plot([min(vals + [obs]), max(vals + [obs])], [y, y], color="#D5DEDF", lw=4, solid_capstyle="round", zorder=1)
        for (fam, mk, lab), v in zip(markers, vals):
            a.scatter(v, y, marker=mk, s=26, facecolors="white", edgecolors=gray, linewidths=.9, zorder=2,
                      label=lab if i == 0 else None)
        a.scatter(obs, y, marker="D", s=40, c=color, zorder=3, label=None)
        a.text(obs, y + .2, f"{obs:.3f}" if metric == "clustering" else f"{obs:.2f}", ha="center",
               fontsize=6.6, color=color, weight="bold")
    a.set(yticks=[1, 0], yticklabels=["Rest", "Coact."], ylim=(-.6, 1.6), xlim=lim, xlabel=label)
    a.tick_params(axis="y", length=0)
    title(a, "AB"[col], ["Clustering vs. references", "Path length vs. references"][col])
    if col == 0:
        a.legend(fontsize=6, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.02), handletextpad=.2, columnspacing=.8)
    else:
        sw = base["small_world"]
        a.text(.98, .04, f"σ = {sw['Rest']['sigma']:.2f} | {sw['Coactivation']['sigma']:.2f}\n"
                         f"φ = {sw['Rest']['phi']:.2f} | {sw['Coactivation']['phi']:.2f}",
               transform=a.transAxes, ha="right", va="bottom", fontsize=6.4, color=navy)
a = f.add_subplot(gs[0, 2])
ks = np.arange(0, 200)
for nm, color in nets:
    deg = np.array(base["networks"][nm]["degree"])
    a.step(ks, [(deg >= k).mean() for k in ks], where="post", color=color, lw=1.3,
           label=f"{'Coact.' if nm != 'Rest' else 'Rest'} (SD {deg.std():.1f})")
p = base["networks"]["Rest"]["density"]
a.plot(ks, binom.sf(ks - 1, n - 1, p), color=gray, ls="--", lw=.9, label="G(n,m) expectation")
a.set(xlabel="Degree k", ylabel="Fraction of regions ≥ k", xlim=(0, 195), ylim=(0, 1.02))
a.legend(fontsize=6, loc="upper right"); title(a, "C", "Degree distributions")

a = f.add_subplot(gs[1, 0])
kr, kc = np.array(base["networks"]["Rest"]["degree"]), np.array(base["networks"]["Coactivation"]["degree"])
hr, hc = set(base["networks"]["Rest"]["hubs"]), set(base["networks"]["Coactivation"]["hubs"])
sh = hr & hc
other = [i for i in range(n) if i not in hr | hc]
a.scatter(kr[other], kc[other], s=6, c="#B7C5C8", linewidths=0)
for hubs, color, lab in [(hr - sh, teal, "Rest hub"), (hc - sh, rust, "Coact. hub")]:
    hubs = list(hubs); a.scatter(kr[hubs], kc[hubs], s=14, c=color, linewidths=0, label=lab)
a.scatter(kr[list(sh)], kc[list(sh)], s=24, facecolors="none", edgecolors="black", linewidths=1, label="Hub in both")
r = base["comparison"]["degree_pearson"]; rho = base["comparison"]["degree_spearman"]
a.text(.97, .97, f"Pearson r = {r:.3f}\nSpearman ρ = {rho:.2f}", transform=a.transAxes, ha="right", va="top",
       fontsize=6.5, color=navy)
a.set(xlabel="Rest degree", ylabel="Coactivation degree")
a.legend(fontsize=5.8, loc="upper right", bbox_to_anchor=(1, .8), handletextpad=.1, borderaxespad=.2)
title(a, "D", "Regional degree across maps")
for col, (nm, color) in enumerate(nets, start=1):
    a = f.add_subplot(gs[1, col])
    bc = np.array(base["networks"][nm]["betweenness"]); hubs = base["networks"][nm]["hubs"]
    a.scatter(coords[:, 0], coords[:, 1], s=4, c="#C8D3D5", linewidths=0)
    a.scatter(coords[hubs, 0], coords[hubs, 1], s=12 + 2600 * bc[hubs], c=color, alpha=.85, linewidths=0)
    shared = [h for h in hubs if h in sh]
    a.scatter(coords[shared, 0], coords[shared, 1], s=16 + 2600 * bc[shared], facecolors="none",
              edgecolors="black", linewidths=1)
    a.set_aspect("equal"); a.set(xlabel="Left–right (mm)", xlim=(-75, 78), ylim=(-112, 78))
    if col == 1: a.set_ylabel("Posterior–anterior (mm)")
    title(a, "EF"[col - 1], f"{'Rest' if nm == 'Rest' else 'Coactivation'} betweenness hubs")
save(f, "fig2_baseline")

# ---------------------------------------------------------------------------
# Figure 3. Community structure (saved Project 2 summaries).
f = plt.figure(figsize=(7.15, 3.0), layout="constrained")
gs = f.add_gridspec(2, 3, width_ratios=[1.12, 1, 1])
ax = f.add_subplot(gs[:, 0])
mat = pd.read_csv(DATA / "consensus_overlap.csv").pivot(index="rest_module", columns="coactivation_module", values="nodes").to_numpy()
frac = mat / mat.sum(axis=1, keepdims=True)
ax.imshow(frac, cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i, j in np.ndindex(mat.shape):
    ax.text(j, i, str(int(mat[i, j])), ha="center", va="center", color="white" if frac[i, j] > .55 else navy, fontsize=8.5)
ax.set_xticks(range(4), ["C1", "C2", "C3", "C4"]); ax.set_yticks(range(6), [f"R{i}" for i in range(1, 7)])
ax.set(xlabel="Coactivation consensus module", ylabel="Rest consensus module"); title(ax, "A", "Regional membership")
ax.spines[:].set_visible(False)
ax = f.add_subplot(gs[0, 1]); q = pd.read_csv(DATA / "null_comparison.csv").set_index("network").loc[["Rest", "Coactivation"]]
for i, (nm, row) in enumerate(q.iterrows()):
    ax.plot([row.null_mean, row.observed_q], [i, i], color="#ABC1C1", lw=2)
    ax.scatter(row.null_mean, i, c=gray, label="Degree-null mean" if i == 0 else None)
    ax.scatter(row.observed_q, i, c=[teal, rust][i], marker="D", label="Observed" if i == 0 else None)
    ax.text((row.null_mean + row.observed_q) / 2, i + .17, f"ΔQ = {row.delta_q:.3f}", ha="center", fontsize=6.2, color=gray)
ax.set(yticks=[0, 1], yticklabels=["Rest", "Coact."], xlim=(0, .52), ylim=(-.5, 2.0), xlabel="Modularity Q")
title(ax, "B", "Modularity above nulls")
ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.07))
ax = f.add_subplot(gs[1, 1]); d = pd.read_csv(DATA / "transfer.csv").query("method=='consensus_0.5'")
v = d.excess_q_retention.to_numpy() * 100
ax.barh([0, 1], v, color=[rust, teal], height=.5)
for i, y in enumerate(v): ax.text(y - 3, i, f"{y:.1f}%", va="center", ha="right", color="white", weight="bold")
ax.set(yticks=[0, 1], yticklabels=["Rest → Coact.", "Coact. → Rest"], xlim=(0, 100), xlabel="Destination excess Q retained (%)")
title(ax, "C", "Partition transfer")
ax = f.add_subplot(gs[:, 2]); dr = pd.read_csv(DATA / "dense_resolution.csv")
ax.fill_between(dr.gamma, dr.cross_lo, dr.cross_hi, color=navy, alpha=.13, lw=0)
ax.plot(dr.gamma, dr.cross_median, "o-", color=navy, ms=3, lw=1.2, label="Rest vs. Coact.")
ax.plot(dr.gamma, dr.Rest_within_median, "-", color=teal, lw=1.2, label="Rest vs. Rest")
ax.plot(dr.gamma, dr.Coactivation_within_median, "-", color=rust, lw=1.2, label="Coact. vs. Coact.")
ax.plot(dr.gamma, dr.shuffle_hi, ":", color=gray, lw=1, label="Shuffled 97.5th pct.")
ax.axvline(1, color="#C9D5D6", lw=.8, zorder=0)
ax.set(xlabel="Resolution γ", ylabel="Median adjusted Rand index", ylim=(-.03, 1.05), xticks=[.5, 1, 1.5, 2])
ax.legend(fontsize=6, loc="lower right", bbox_to_anchor=(1, .05)); title(ax, "D", "Agreement across resolution")
save(f, "fig3_modules")

# ---------------------------------------------------------------------------
# Figure 4. Distance and overlap.
D = np.array([g["distanceClasses"][str(i)] for i in range(1, 11)])
N, R, C, S = D.T; dec = np.arange(1, 11)
cuts = np.r_[0, g["distanceCutpoints"]]
f, axes = plt.subplots(1, 3, figsize=(7.15, 2.6), layout="constrained")
a, b, c = axes
a.bar(dec, S, color=[teal] + ["#78B6B1"] * 9); a.set_ylabel("Shared edges"); title(a, "A", "Shared-edge count")
a.text(1.6, S[0] * .97, f"{S[0]:,} of {S.sum():,}\n({100 * S[0] / S.sum():.1f}%)", fontsize=6.4, color=navy, va="top")
b.plot(dec, 100 * S / R, "o-", c=teal, ms=4, label="Among Rest edges")
b.plot(dec, 100 * C / N, "s--", c=gray, ms=3, label="Among all pairs")
b.set_ylabel("Coactivation present (%)"); b.legend(fontsize=6.5); title(b, "B", "Absolute recurrence")
b.annotate(f"{100 * S[0] / R[0]:.1f}%", (1, 100 * S[0] / R[0]), (1.6, 55), fontsize=6.4, color=teal)
b.annotate(f"{100 * S[-1] / R[-1]:.1f}%", (10, 100 * S[-1] / R[-1]), (8.3, 15), fontsize=6.4, color=teal)
enr = S * N / (R * C)
c.plot(dec, enr, "o-", c=rust, ms=4); c.axhline(1, c=gray, lw=.8, ls="--"); c.set_ylabel("Observed / expected")
c.set_ylim(0, 9.4); title(c, "C", "Within-bin enrichment")
c.text(1.25, enr[0] - .75, f"{enr[0]:.2f}×", fontsize=6.4, color=rust); c.text(8.6, enr[-1] + .45, f"{enr[-1]:.2f}×", fontsize=6.4, color=rust)
c.text(10, 1.25, "density expectation", fontsize=6, color=gray, ha="right")
for ax_ in axes:
    ax_.set_xticks([1, 4, 7, 10], [f"1\n≤{cuts[1]:.0f}", f"4\n{cuts[3]:.0f}–{cuts[4]:.0f}", f"7\n{cuts[6]:.0f}–{cuts[7]:.0f}", f"10\n>{cuts[9]:.0f}"])
    ax_.set_xlabel("Distance decile (range in mm)"); ax_.grid(axis="y", lw=.3, alpha=.4); ax_.set_axisbelow(True)
save(f, "fig4_distance")

# ---------------------------------------------------------------------------
# Figure 5. Overlap under degree and spatial constraints, with extended chains.
chains = conv["chains"]; budgets = np.array(conv["spatialBudgets"])
sp = np.array([[x["overlap"] for x in v["degreeAndGeometry"]] for v in chains])
ret = np.array([[x["retained"] for x in v["degreeAndGeometry"]] for v in chains]) / conv["edges"]
de = np.array([[x["overlap"] for x in v["degree"]] for v in chains])
obs = g["global"]["counts"]["all"][3]
i500 = list(budgets).index(500)
f = plt.figure(figsize=(7.15, 2.85), layout="constrained")
gs = f.add_gridspec(1, 3, width_ratios=[1.25, 1.1, .75])
a = f.add_subplot(gs[0])
ys = [g["global"]["expected"], de[:, 1].mean(), g["spatial"]["expected"], sp[:, i500].mean(), g["degreeStrata"][-1]["expected"], obs]
names = ["Density only", "Exact degree", "Geometry strata", "Degree + geometry swaps", "Fine dyad strata", "Observed"]
a.barh(range(6), ys, color=[gray, teal, gray, teal, gray, rust], height=.65)
for i, v in enumerate(ys):
    a.text(v + 110, i, f"{v:,.0f}" + (f"   ({sp[:, -1].mean():,.0f} at 5,000/edge)" if i == 3 else ""), va="center", fontsize=7 if i != 3 else 6.4)
a.set(yticks=range(6), yticklabels=names, xlim=(0, 9450), xlabel="Shared edges"); a.invert_yaxis()
a.tick_params(axis="y", labelsize=7); title(a, "A", "Overlap under constraints")
b = f.add_subplot(gs[1])
for row in sp: b.plot(budgets, row, c=light, alpha=.6, lw=.6)
b.plot(budgets, sp.mean(axis=0), "o-", color=teal, ms=3.2, label="Constrained mean (20 chains)")
b.axhline(de[:, -1].mean(), ls="--", color=gray, lw=1, label="Degree-only mean")
b.axhline(obs, ls=":", color=rust, lw=1, label="Observed")
b.axvline(500, color="#C9D5D6", lw=.8, zorder=0); b.text(540, 2300, "original\nbudget", fontsize=5.8, color=gray)
b.set_xscale("log"); b.set(xlabel="Proposals per Coactivation edge", ylabel="Shared edges", ylim=(1600, 8500),
                           xticks=[10, 100, 1000, 5000], xticklabels=["10", "100", "1,000", "5,000"])
b.legend(fontsize=6, loc="upper right", bbox_to_anchor=(1, .93)); title(b, "B", "Chain trajectories")
c = f.add_subplot(gs[2])
c.plot(budgets, 100 * ret.mean(0), "o-", color=steel, ms=3)
c.fill_between(budgets, 100 * ret.min(0), 100 * ret.max(0), color=steel, alpha=.15, lw=0)
c.set_xscale("log"); c.set(xlabel="Proposals per edge", ylabel="Original Coact. edges kept (%)", ylim=(0, 80),
                           xticks=[10, 100, 1000, 5000], xticklabels=["10", "100", "1k", "5k"])
c.text(5000, 100 * ret.mean(0)[-1] + 5, f"{100 * ret.mean(0)[-1]:.1f}%", ha="right", fontsize=6.4, color=steel)
title(c, "C", "Mixing")
save(f, "fig5_nulls")

# ---------------------------------------------------------------------------
# Figure 6. Neighborhood retention.
f = plt.figure(figsize=(7.15, 3.35), layout="constrained"); gs = f.add_gridspec(2, 2, width_ratios=[1, 1.5])
ax = f.add_subplot(gs[:, 0]); im = ax.scatter(coords[:, 0], coords[:, 1], c=nodes.jaccard, cmap=cmap, s=11, alpha=.9, vmin=0, vmax=.6, linewidths=0)
ax.set_aspect("equal"); ax.set(xlabel="Left–right coordinate (mm)", ylabel="Posterior–anterior coordinate (mm)")
f.colorbar(im, ax=ax, orientation="horizontal", shrink=.85, pad=.08, label="Regional Jaccard overlap"); title(ax, "A", "Neighborhood agreement")
for k, (var, lab, color) in enumerate([("shared", "Shared neighbors", teal), ("retention", "Retained (%)", rust)]):
    ax = f.add_subplot(gs[k, 1]); groups = [nodes.loc[nodes.restGroup == s, var].to_numpy() * (100 if k else 1) for s in range(1, 5)]
    for j, vals in enumerate(groups, 1):
        y = np.quantile(vals, [.1, .25, .5, .75, .9]); ax.plot([j, j], y[[0, 4]], lw=1, c=color)
        ax.plot([j, j], y[[1, 3]], lw=7, c=color, solid_capstyle="butt"); ax.scatter(j, y[2], s=16, c="white", edgecolors=color, zorder=3)
        ax.text(j + .13, y[2], f"{y[2]:.0f}" + ("%" if k else ""), fontsize=6.4, color=navy, va="center")
    ax.set(ylabel=lab, xticks=[1, 2, 3, 4], xticklabels=["1–21", "22–53", "54–85", "86–188"], xlim=(.55, 4.6))
    if k: ax.set_xlabel("Resting-state degree (quartile)")
    title(ax, "BC"[k], ["Absolute retention: how many partners", "Fractional retention: what share of partners"][k])
save(f, "fig7_neighbors")

# ---------------------------------------------------------------------------
# Figure 7. Why edges are conserved: homotopy and edge strength.
h, wt = sens["homotopy"], sens["weights"]
f = plt.figure(figsize=(7.15, 3.95), layout="constrained")
gs = f.add_gridspec(2, 3, width_ratios=[.82, 1, 1])
iu = np.triu_indices(n, 1)
mutual = np.array(sens["mutual_pairs"])
dist = np.linalg.norm(coords[:, None] - coords[None], axis=2)
cut9 = g["distanceCutpoints"][-1]
for row in range(2):
    ax = f.add_subplot(gs[row, 0])
    ax.scatter(coords[:, 0], coords[:, 1], s=3, c="#C8D3D5", linewidths=0, zorder=1)
    if row == 0:
        for i, j in mutual:
            both = AR[i, j] and AC[i, j]
            ax.plot(coords[[i, j], 0], coords[[i, j], 1], color=teal if both else "#6F8287", lw=.6 if both else .8,
                    alpha=.7 if both else .95, zorder=2 if both else 3, ls="-" if both else (0, (2.5, 1.2)))
        title(ax, "A", f"{h['mutual_pairs']} homotopic pairs")
    else:
        li, lj = np.where(np.triu(AR & AC & (dist > cut9), 1))
        opp_ = coords[li, 0] * coords[lj, 0] < 0
        for i, j, o in zip(li, lj, opp_):
            ax.plot(coords[[i, j], 0], coords[[i, j], 1], color=rust if o else navy, lw=.55, alpha=.65, zorder=2)
        title(ax, "B", "Longest shared edges")
    ax.set_aspect("equal"); ax.set(xlim=(-70, 72), ylim=(-104, 70), xticks=[-50, 0, 50], yticks=[-100, -50, 0, 50])
    ax.set_ylabel("Posterior–anterior (mm)", fontsize=7)
    if row == 1: ax.set_xlabel("Left–right (mm)", fontsize=7)
cls = [("near10", "Near-homotopic (≤10 mm)", teal, "o-"), ("same", "Same hemisphere", navy, "s-"),
       ("heterotopic", "Opposite, heterotopic", rust, "^-")]
ax = f.add_subplot(gs[0, 1])
for key, lab, color, st in cls:
    ax.plot(dec, [100 * d[key]["recurrence"] for d in h["by_decile"]], st, color=color, ms=3, lw=1.1, label=lab)
ax.set(xticks=[1, 4, 7, 10], xlabel="Distance decile", ylabel="Rest edges recurring (%)", ylim=(0, 100))
ax.legend(fontsize=5.8, loc="center", bbox_to_anchor=(.6, .62)); title(ax, "C", "Recurrence by pair type")
ax = f.add_subplot(gs[0, 2])
for key, lab, color, st in cls:
    ax.plot(dec, [d[key]["enrichment"] for d in h["by_decile"]], st, color=color, ms=3, lw=1.1, label=lab)
ax.axhline(1, color=gray, lw=.8, ls="--")
ax.set(xticks=[1, 4, 7, 10], xlabel="Distance decile", ylabel="Observed / expected", ylim=(0, 11.8))
ax.text(1, 10.9, f"Decile 10 without near-homotopic\npairs: {h['longest']['excluding_near10']['enrichment']:.2f}× "
        f"(all pairs: {h['longest']['all']['enrichment']:.2f}×)", fontsize=5.8, ha="left", va="top", color=navy)
title(ax, "D", "Enrichment by pair type")
ax = f.add_subplot(gs[1, 1])
WRm = rest["GroupAverage_rsfMRI"][np.ix_(indices, indices)]
wr, dpair = WRm[iu], dist[iu]
decs = np.searchsorted(g["distanceCutpoints"], dpair, side="left")
Rv, Cv = wr > 0, AC[iu]
for key, mask, color, off, lab in [("shared", Rv & Cv, teal, -.17, "Shared"), ("other", Rv & ~Cv, gray, .17, "Rest only")]:
    for b_ in range(10):
        q1, q3 = np.quantile(wr[mask & (decs == b_)], [.25, .75])
        ax.plot([b_ + 1 + off] * 2, [q1, q3], color=color, lw=1.6, alpha=.6)
    ax.plot(dec + off, [dd["median_" + key] for dd in wt["rest_by_decile"]], "o", color=color, ms=3.4, label=lab)
aucs = [dd["auc"] for dd in wt["rest_by_decile"]]
ax.text(.97, .97, f"AUC {min(aucs):.2f}–{max(aucs):.2f} in every decile", transform=ax.transAxes, fontsize=5.9,
        ha="right", va="top", color=navy)
ax.set(xticks=[1, 4, 7, 10], xlabel="Distance decile", ylabel="Resting weight (Fisher z)", ylim=(.58, 1.06))
ax.legend(fontsize=5.8, loc="upper right", bbox_to_anchor=(1, .9), ncol=2, columnspacing=.8)
title(ax, "E", "Shared edges are stronger")
ax = f.add_subplot(gs[1, 2])
qd = np.array(wt["recurrence_by_quintile_decile"]) * 100
for row in qd: ax.plot(range(1, 6), row, color=light, lw=.7)
ax.plot(range(1, 6), 100 * np.array(wt["recurrence_by_quintile"]), "o-", color=teal, ms=3.6, lw=1.5, label="All deciles")
ax.plot([], [], color=light, lw=.8, label="Each decile")
for k, v in enumerate(wt["recurrence_by_quintile"]):
    if k in (0, 4): ax.text(k + 1 + (.15 if k == 0 else -.15), 100 * v + 4, f"{100 * v:.1f}%", fontsize=6.2, color=teal,
                            ha="left" if k == 0 else "right")
ax.set(xticks=range(1, 6), xticklabels=["Weakest", "2", "3", "4", "Strongest"], xlabel="Resting weight quintile within decile",
       ylabel="Rest edges recurring (%)", ylim=(0, 100))
ax.legend(fontsize=5.8, loc="upper left"); title(ax, "F", "Stronger edges recur more")
save(f, "fig6_conserved")
print("figures written to", OUT)
