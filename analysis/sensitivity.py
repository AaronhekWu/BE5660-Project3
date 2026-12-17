"""Sensitivity analyses added in the revision: homotopy and edge weights.

1. Homotopic pairs. Each centroid is mirrored across the midsagittal plane (x -> -x).
   A left/right pair is homotopic when each region is the other's nearest mirror
   neighbor (mutual nearest neighbors). A looser criterion keeps every
   opposite-hemisphere pair whose mirror distance is at most 10 mm.
2. Weights. Original resting-state weights (Fisher z) of shared edges are compared with
   those of Rest-only edges, overall and within each distance decile, by a two-sided
   Mann-Whitney U test. AUC = U / (n1 n2) is the probability that a randomly chosen
   shared edge is stronger than a randomly chosen Rest-only edge. Edges are not
   independent observations, so p values are descriptive.

python analysis/sensitivity.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "results"
g = json.loads((OUT / "project3_results.json").read_text(encoding="utf-8-sig"))
idx, cuts = np.array(g["atlasIndices"]), np.array(g["distanceCutpoints"])
rest, coact = loadmat(DATA / "GroupAverage_rsfMRI_matrix.mat"), loadmat(DATA / "Coactivation_matrix.mat")
WR = rest["GroupAverage_rsfMRI"][np.ix_(idx, idx)]
WC = coact["Coactivation_matrix"][np.ix_(idx, idx)]
X = rest["Coord"][idx]
n = len(idx)
iu = np.triu_indices(n, 1)
wr, wc = WR[iu], WC[iu]
R, C = wr > 0, wc > 0
S = R & C
dist = cdist(X, X)[iu]
dec = np.searchsorted(cuts, dist, side="left")  # same rule as project3.mjs: value <= cut
opp = X[iu[0], 0] * X[iu[1], 0] < 0
assert (R.sum(), C.sum(), S.sum(), opp.sum()) == (18624, 18556, 8034, 100485)


def counts(mask):
    N, r, c, s = int(mask.sum()), int(R[mask].sum()), int(C[mask].sum()), int(S[mask].sum())
    return {"pairs": N, "rest": r, "coactivation": c, "shared": s,
            "recurrence": s / r if r else None, "baseline": c / N if N else None,
            "enrichment": (s / r) / (c / N) if r and c else None}


# 1. Homotopy -----------------------------------------------------------------
mirror = X.copy()
mirror[:, 0] *= -1
DM = cdist(mirror, X)  # DM[i, j]: distance from region i's mirror image to region j
left, right = np.where(X[:, 0] < 0)[0], np.where(X[:, 0] > 0)[0]
sub = DM[np.ix_(left, right)]
best_right, best_left = right[sub.argmin(1)], left[sub.argmin(0)]
pos = {r: k for k, r in enumerate(right)}
mutual = [(int(i), int(j)) for i, j in zip(left, best_right) if best_left[pos[j]] == i]
H = np.zeros((n, n), bool)
for i, j in mutual:
    H[i, j] = H[j, i] = True
hom = H[iu]
mirror_dist = DM[iu]
near = opp & (mirror_dist <= 10)
nn_spacing = cdist(X, X) + np.diag(np.full(n, np.inf))

longest = dec == 9
homotopy = {
    "left_regions": int(len(left)), "right_regions": int(len(right)),
    "median_nearest_neighbor_spacing_mm": float(np.median(nn_spacing.min(1))),
    "mutual_pairs": len(mutual),
    "median_mirror_distance_mutual_mm": float(np.median([DM[i, j] for i, j in mutual])),
    "homotopic": counts(hom), "near_homotopic_10mm": counts(near),
    "heterotopic_opposite": counts(opp & ~hom), "same_hemisphere": counts(~opp),
    "opposite": counts(opp),
    "shared_opposite_homotopic_fraction": float(S[hom].sum() / S[opp].sum()),
    "shared_opposite_near10_fraction": float(S[near].sum() / S[opp].sum()),
    "homotopic_by_decile": np.bincount(dec[hom], minlength=10).tolist(),
    "longest": {"all": counts(longest), "opposite": counts(longest & opp),
                "same": counts(longest & ~opp), "homotopic": counts(longest & hom),
                "near10": counts(longest & near),
                "excluding_near10": counts(longest & ~near),
                "excluding_mutual": counts(longest & ~hom)},
    "by_decile": [{"same": counts((dec == b) & ~opp), "opposite": counts((dec == b) & opp),
                   "heterotopic": counts((dec == b) & opp & ~near),
                   "near10": counts((dec == b) & near)} for b in range(10)],
}
i9, j9 = iu[0][longest & S], iu[1][longest & S]
homotopy["longest"]["anterior_posterior_shared"] = int(
    ((np.maximum(X[i9, 1], X[j9, 1]) > 10) & (np.minimum(X[i9, 1], X[j9, 1]) < -40)).sum())

# 2. Weights ------------------------------------------------------------------
def compare(a, b):
    u = mannwhitneyu(a, b, alternative="two-sided")
    return {"n_shared": int(len(a)), "n_other": int(len(b)),
            "median_shared": float(np.median(a)), "median_other": float(np.median(b)),
            "U": float(u.statistic), "auc": float(u.statistic / (len(a) * len(b))), "p": float(u.pvalue)}


weights = {
    "rest_all": compare(wr[S], wr[R & ~C]),
    "coactivation_all": compare(wc[S], wc[C & ~R]),
    "rest_by_decile": [compare(wr[S & (dec == b)], wr[R & ~C & (dec == b)]) for b in range(10)],
    "coactivation_by_decile": [compare(wc[S & (dec == b)], wc[C & ~R & (dec == b)]) for b in range(10)],
    "rest_weight_distance_spearman": float(spearmanr(dist[R], wr[R]).statistic),
    "shared_weight_spearman": float(spearmanr(wr[S], wc[S]).statistic),
    "rest_min_weight": float(wr[R].min()),
}
# Recurrence by within-decile quintile of resting weight (dose-response).
quint = np.full(len(wr), -1)
for b in range(10):
    m = (dec == b) & R
    quint[m] = np.searchsorted(np.quantile(wr[m], [.2, .4, .6, .8]), wr[m], side="right")
weights["recurrence_by_quintile"] = [float(C[R & (quint == k)].mean()) for k in range(5)]
weights["recurrence_by_quintile_decile"] = [[float(C[R & (quint == k) & (dec == b)].mean()) for k in range(5)]
                                            for b in range(10)]
weights["quintile_sizes"] = [int((R & (quint == k)).sum()) for k in range(5)]

out = {"homotopy": homotopy, "weights": weights, "mutual_pairs": mutual}
(OUT / "sensitivity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
h = homotopy
print("mutual pairs", h["mutual_pairs"], h["homotopic"])
print("heterotopic", h["heterotopic_opposite"])
print("shared opp homotopic frac", h["shared_opposite_homotopic_fraction"], "near10", h["shared_opposite_near10_fraction"], h["near_homotopic_10mm"])
print("longest", {k: v for k, v in h["longest"].items()})
print("weights rest", weights["rest_all"], "\ncoact", weights["coactivation_all"])
print("auc by decile", [round(x["auc"], 3) for x in weights["rest_by_decile"]], max(x["p"] for x in weights["rest_by_decile"]))
print("coact auc by decile", [round(x["auc"], 3) for x in weights["coactivation_by_decile"]], max(x["p"] for x in weights["coactivation_by_decile"]))
print("quintiles", weights["recurrence_by_quintile"], weights["quintile_sizes"])
