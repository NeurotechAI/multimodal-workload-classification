"""Figures that replace the manuscript tables (cases, behavior, main results, ablation).
Nature style: Okabe-Ito palette, serif font, 300 DPI, 190 mm / 90 mm widths."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np

OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73",
          yellow="#F0E442", blue="#0072B2", verm="#D55E00", purple="#CC79A7", grey="#BBBBBB")
plt.rcParams.update({
    "font.family": "serif", "pdf.use14corefonts": True,
    "font.serif": ["Times", "Times New Roman", "DejaVu Serif"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "savefig.dpi": 300, "savefig.bbox": "tight"})
MM = 1 / 25.4
TRAIN, TEST, OFF = OI["blue"], OI["verm"], "#E6E6E6"

def save(fig, name):
    fig.savefig(f"{name}.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Table 2
CASES = [
    ("Case 1", "Within subject\nwithin session", "1"),
    ("Case 2", "Within subject\nacross sessions", "2"),
    ("Case 3", "Across subjects\nwithin session", "3"),
    ("Case 4", "Across subjects\nacross sessions", "4"),
    ("Case 5", "Across subjects\nboth sessions", "5"),
]
def cell(ax, x, y, w, h, c, hatch=None):
    ax.add_patch(Rectangle((x, y), w, h, fc=c, ec="white", lw=0.8, hatch=hatch))

def grid_case(ax, k):
    nsub = 5  # S1..S4 + "..." + S22 shown as 5 rows; row 0 = test subject
    ax.set_xlim(-1.6, 2.05); ax.set_ylim(-0.9, nsub + 0.15); ax.axis("off")
    labels = ["New", "S2", "S3", "…", "S22"] if k >= 3 else ["S1", "S2", "S3", "…", "S22"]
    for r in range(nsub):
        y = nsub - 1 - r
        ax.text(-0.12, y + 0.45, labels[r], ha="right", va="center", fontsize=6)
        for s in range(2):
            if r == 3:
                continue
            if k == 1:
                # same subject & session: blocks split into folds
                if r == 0 and s == 0:
                    for b in range(3):
                        cell(ax, s + b / 3, y, 1 / 3, 0.9, TEST if b == 2 else TRAIN)
                else:
                    cell(ax, s, y, 1, 0.9, OFF)
            elif k == 2:
                if r == 0:
                    cell(ax, s, y, 1, 0.9, TRAIN if s == 0 else TEST)
                else:
                    cell(ax, s, y, 1, 0.9, OFF)
            elif k == 3:
                cell(ax, s, y, 1, 0.9, (TEST if r == 0 else TRAIN) if s == 0 else OFF)
            elif k == 4:
                if r == 0:
                    cell(ax, s, y, 1, 0.9, TEST if s == 1 else OFF)
                else:
                    cell(ax, s, y, 1, 0.9, TRAIN if s == 0 else OFF)
            else:
                cell(ax, s, y, 1, 0.9, TEST if r == 0 else TRAIN)
    ax.text(0.5, -0.35, "N", ha="center", va="center", fontsize=6.5)
    ax.text(1.5, -0.35, "E", ha="center", va="center", fontsize=6.5)

fig, axs = plt.subplots(1, 5, figsize=(190 * MM, 52 * MM))
for k, (ax, (t, sub, _)) in enumerate(zip(axs, CASES), start=1):
    grid_case(ax, k)
    ax.set_title(f"{t}\n{sub}", fontsize=7, linespacing=1.15)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc=TRAIN, label="Training"), Patch(fc=TEST, label="Test"),
                    Patch(fc=OFF, label="Not used")], loc="lower center", ncol=3,
           frameon=False, bbox_to_anchor=(0.5, -0.06))
save(fig, "T2_optionA_grids")

# Option B: 2-D map of generalization
fig, ax = plt.subplots(figsize=(90 * MM, 70 * MM))
ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.5, 1.5)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Same session", "Other session", "Both sessions"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Same\nparticipant", "New\nparticipant"])
ax.set_xlabel("Test session relative to training"); ax.set_ylabel("Test participant")
pos = {1: (0, 0), 2: (1, 0), 3: (0, 1), 4: (1, 1), 5: (2, 1)}
desc = {1: "3-fold CV\nover blocks", 2: "Train one session,\ntest the other",
        3: "LOSO,\none session", 4: "LOSO, train one\nsession, test other", 5: "LOSO,\nboth sessions"}
col = {1: OI["sky"], 2: OI["sky"], 3: OI["orange"], 4: OI["orange"], 5: OI["orange"]}
for c, (x, y) in pos.items():
    ax.add_patch(Rectangle((x - 0.42, y - 0.36), 0.84, 0.72, fc=col[c], alpha=0.35, ec=col[c], lw=0.8))
    ax.text(x, y + 0.14, f"Case {c}", ha="center", va="center", fontsize=7.5, weight="bold")
    ax.text(x, y - 0.14, desc[c], ha="center", va="center", fontsize=6)
ax.add_patch(Rectangle((2 - 0.42, -0.36), 0.84, 0.72, fc="none", ec=OI["grey"], lw=0.6, ls="--"))
ax.text(2, 0, "not\nevaluated", ha="center", va="center", fontsize=6, color="0.5")
for a, b in [((0.45, 0), (0.55, 0)), ((0, 0.4), (0, 0.6)), ((0.45, 1), (0.55, 1)), ((1.45, 1), (1.55, 1))]:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, color="0.35", lw=0.7))
ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
ax.tick_params(length=0)
save(fig, "T2_optionB_map")

# ---------------------------------------------------------------- Table 3
lev = np.array([1, 2, 3])
beh = {  # median, q1, q3
    ("Neutral", "dprime"): ([3.60, 2.77, 1.90], [3.25, 2.64, 1.65], [3.60, 2.93, 2.04]),
    ("Ecological", "dprime"): ([3.48, 3.02, 2.07], [3.36, 2.74, 1.70], [3.60, 3.23, 2.22]),
    ("Neutral", "bedford"): ([2.0, 4.5, 6.0], [2.0, 3.3, 5.4], [2.3, 5.0, 6.9]),
    ("Ecological", "bedford"): ([2.6, 4.7, 6.7], [2.1, 4.0, 6.1], [3.0, 5.6, 7.4]),
}
fig, axs = plt.subplots(1, 2, figsize=(90 * MM, 45 * MM))
for ax, (m, lab, lim) in zip(axs, [("dprime", "Sensitivity $d'$", (0, 4)), ("bedford", "Bedford rating", (1, 10))]):
    for j, (ses, c) in enumerate([("Neutral", OI["blue"]), ("Ecological", OI["verm"])]):
        md, q1, q3 = map(np.array, beh[(ses, m)])
        x = lev + (j - 0.5) * 0.12
        ax.errorbar(x, md, yerr=[md - q1, q3 - md], fmt="o-", ms=3.5, lw=1, capsize=2, color=c, label=ses)
    ax.set_xticks(lev); ax.set_xticklabels(["1-back", "2-back", "3-back"]); ax.set_ylim(*lim); ax.set_ylabel(lab)
axs[1].legend(frameon=False, loc="upper left")
fig.tight_layout()
save(fig, "T3_behavior_lines")

# ---------------------------------------------------------------- Table 4
models = ["LR", "SVM", "RF", "XGB", "KNN", "NB", "BiGRU", "Attn."]
auc = np.array([
    [0.715, 0.681, 0.787, 0.782, 0.815], [0.708, 0.685, 0.806, 0.752, 0.806],
    [0.711, 0.733, 0.782, 0.734, 0.788], [0.668, 0.696, 0.783, 0.707, 0.778],
    [0.716, 0.733, 0.777, 0.750, 0.766], [0.669, 0.638, 0.680, 0.639, 0.736],
    [0.638, 0.588, 0.825, 0.787, 0.843], [0.642, 0.605, 0.763, 0.751, 0.820]])
lo = np.array([
    [0.628, 0.625, 0.723, 0.729, 0.766], [0.624, 0.612, 0.745, 0.690, 0.750],
    [0.627, 0.677, 0.729, 0.669, 0.729], [0.583, 0.632, 0.727, 0.652, 0.709],
    [0.619, 0.659, 0.717, 0.702, 0.710], [0.588, 0.571, 0.616, 0.590, 0.664],
    [0.560, 0.519, 0.766, 0.733, 0.785], [0.583, 0.533, 0.696, 0.695, 0.746]])
hi = np.array([
    [0.797, 0.738, 0.848, 0.830, 0.862], [0.789, 0.751, 0.865, 0.810, 0.859],
    [0.790, 0.785, 0.831, 0.795, 0.842], [0.746, 0.758, 0.838, 0.762, 0.841],
    [0.804, 0.800, 0.834, 0.799, 0.821], [0.748, 0.707, 0.741, 0.685, 0.801],
    [0.717, 0.661, 0.881, 0.838, 0.896], [0.701, 0.678, 0.830, 0.805, 0.887]])
mcol = [OI["black"], OI["blue"], OI["green"], OI["sky"], OI["purple"], OI["yellow"], OI["verm"], OI["orange"]]
fig, axs = plt.subplots(1, 5, figsize=(190 * MM, 62 * MM), sharey=True)
y = np.arange(len(models))[::-1]
for c, ax in enumerate(axs):
    ax.axvline(0.5, color="0.75", lw=0.6, ls="--")
    for i in range(len(models)):
        ax.plot([lo[i, c], hi[i, c]], [y[i], y[i]], color=mcol[i], lw=1.1)
        ax.plot(auc[i, c], y[i], "o", color=mcol[i], ms=4 if i else 5, mec="black" if i == 0 else mcol[i], mew=0.6)
    ax.set_xlim(0.4, 1.0); ax.set_xticks([0.5, 0.75, 1.0])
    ax.set_title(f"Case {c+1}" + ("\n(within subject)" if c < 2 else "\n(across subjects)"))
    ax.set_xlabel("AUC")
axs[0].set_yticks(y); axs[0].set_yticklabels(models)
fig.tight_layout()
save(fig, "T4_optionA_forest")

fig, ax = plt.subplots(figsize=(90 * MM, 70 * MM))
im = ax.imshow(auc, cmap="Blues", vmin=0.5, vmax=0.9, aspect="auto")
for i in range(auc.shape[0]):
    for j in range(auc.shape[1]):
        ax.text(j, i, f"{auc[i,j]:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if auc[i, j] > 0.76 else "black", weight="bold" if i == 0 else "normal")
ax.set_xticks(range(5)); ax.set_xticklabels([f"Case {c}" for c in range(1, 6)])
ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
ax.spines[:].set_visible(False); ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("AUC"); cb.outline.set_visible(False)
save(fig, "T4_optionB_heatmap")

# ---------------------------------------------------------------- Table 5
pools = ["All modalities", "EEG", "Eye tracking", "ECG", "EEG + ECG", "Eye tracking\nwithout pupil",
         "All without pupil", "Pupil only"]
abl = np.array([[0.787, 0.782, 0.815], [0.686, 0.707, 0.705], [0.759, 0.759, 0.786], [0.698, 0.651, 0.672],
                [0.727, 0.722, 0.740], [0.624, 0.585, 0.614], [0.751, 0.729, 0.757], [0.801, 0.790, 0.803]])
sig = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1, 1], [0, 0, 0], [1, 1, 1], [0, 0, 0], [0, 0, 0]])
order = [0, 7, 2, 6, 4, 1, 3, 5]
fig, ax = plt.subplots(figsize=(90 * MM, 70 * MM))
yy = np.arange(len(order))[::-1]
ccol = [OI["blue"], OI["verm"], OI["green"]]; mk = ["o", "s", "D"]
for r, i in enumerate(order):
    ax.plot([abl[i].min(), abl[i].max()], [yy[r]] * 2, color="0.8", lw=2, zorder=1)
    for c in range(3):
        ax.scatter(abl[i, c], yy[r] + (c - 1) * 0.18, color=ccol[c], marker=mk[c], s=14,
                   edgecolor="black" if sig[i, c] else "none", lw=0.7, zorder=3,
                   label=f"Case {c+3}" if r == 0 else None)
ax.axvline(0.5, color="0.75", lw=0.6, ls="--")
ax.axvspan(0.782, 0.815, color=OI["sky"], alpha=0.15, lw=0)
ax.set_yticks(yy); ax.set_yticklabels([pools[i] for i in order])
ax.set_xlim(0.45, 0.9); ax.set_xlabel("AUC (logistic regression)")
ax.legend(frameon=False, loc="lower right")
save(fig, "T5_ablation_dots")
print("ok")
