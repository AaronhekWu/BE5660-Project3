"""Recompute the Project 1 baseline on the matched 634-region graphs.

Writes results/baseline.json with global topology (clustering, path length, efficiency),
degree statistics, cross-network degree and betweenness correlations, top-5% betweenness
hubs and their overlap, and the reference-network summaries saved from Project 1.

python analysis/baseline.py
"""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "results"
g = json.loads((OUT / "project3_results.json").read_text(encoding="utf-8-sig"))
idx = np.array(g["atlasIndices"])
rest = loadmat(DATA / "GroupAverage_rsfMRI_matrix.mat")
coact = loadmat(DATA / "Coactivation_matrix.mat")
X = rest["Coord"][idx]
A = {"Rest": (rest["GroupAverage_rsfMRI"][np.ix_(idx, idx)] > 0).astype(int),
     "Coactivation": (coact["Coactivation_matrix"][np.ix_(idx, idx)] > 0).astype(int)}
n = len(idx)
iu = np.triu_indices(n, 1)
dist = cdist(X, X)[iu]
hub_count = int(round(0.05 * n))  # top 5% of 634 regions = 32

out = {"n": n, "hub_count": hub_count, "networks": {}}
bc = {}
for name, M in A.items():
    G = nx.from_numpy_array(M)
    k = M.sum(1)
    b = nx.betweenness_centrality(G, normalized=True)
    bc[name] = np.array([b[i] for i in range(n)])
    hubs = np.argsort(-bc[name], kind="stable")[:hub_count]
    out["networks"][name] = {
        "edges": int(M[iu].sum()), "density": float(M[iu].mean()),
        "clustering": nx.average_clustering(G),
        "path_length": nx.average_shortest_path_length(G),
        "efficiency": nx.global_efficiency(G),
        "degree_mean": float(k.mean()), "degree_sd": float(k.std()),
        "degree_min": int(k.min()), "degree_max": int(k.max()),
        "mean_edge_length_mm": float(dist[M[iu] > 0].mean()),
        "degree_betweenness_spearman": float(spearmanr(k, bc[name]).statistic),
        "hubs": [int(h) for h in hubs], "hub_degrees": [int(k[h]) for h in hubs],
        "degree": [int(v) for v in k], "betweenness": [float(v) for v in bc[name]],
    }

kr, kc = A["Rest"].sum(1), A["Coactivation"].sum(1)
hr, hc = set(out["networks"]["Rest"]["hubs"]), set(out["networks"]["Coactivation"]["hubs"])
shared = A["Rest"] * A["Coactivation"]
s = shared.sum(1)
deg_hubs = {nm: set(np.argsort(-M.sum(1), kind="stable")[:hub_count]) for nm, M in A.items()}
out["comparison"] = {
    "degree_pearson": float(pearsonr(kr, kc).statistic),
    "degree_spearman": float(spearmanr(kr, kc).statistic),
    "betweenness_spearman": float(spearmanr(bc["Rest"], bc["Coactivation"]).statistic),
    "shared_hubs": sorted(int(h) for h in hr & hc),
    "expected_shared_hubs": hub_count ** 2 / n,
    "shared_degree_hubs": len(deg_hubs["Rest"] & deg_hubs["Coactivation"]),
    "rest_hub_median_retention": float(np.median(s[list(hr)] / kr[list(hr)])),
    "shared_edges": int(shared[iu].sum()),
    "mean_shared_edge_length_mm": float(dist[shared[iu] > 0].mean()),
    "mean_pair_distance_mm": float(dist.mean()),
}

# Check the recomputed values against the node tables saved by Project 1.
for name, file in [("Rest", "project1_rest_nodes.csv"), ("Coactivation", "project1_coactivation_nodes.csv")]:
    p1 = pd.read_csv(DATA / file)
    assert np.array_equal(p1.degree.to_numpy(), A[name].sum(1)), name
    assert np.allclose(p1.betweenness.to_numpy(), bc[name]), name
    assert np.allclose(p1[["x", "y", "z"]].to_numpy(), X), name

# Reference families (20 graphs each, five rewiring iterations per edge) from Project 1.
ref = pd.read_csv(DATA / "project1_reference_summary.csv")
ref = ref[ref.itr == 5]
out["references"] = {f"{r.network}/{r.family}/{r.metric}": {"mean": r["mean"], "min": r.minimum, "max": r.maximum}
                     for _, r in ref.iterrows()}
derived = json.loads((DATA / "project1_derived.json").read_text(encoding="utf-8"))
out["small_world"] = {nm: {"sigma": derived[nm]["itr5"]["sigma"], "gamma": derived[nm]["itr5"]["gamma"],
                           "lambda": derived[nm]["itr5"]["lambda_"], "phi": derived[nm]["itr5"]["swp"]["phi"]}
                      for nm in ("Rest", "Coactivation")}
(OUT / "baseline.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in out["comparison"].items()}, indent=1))
for nm, v in out["networks"].items():
    print(nm, {k: v[k] for k in ("clustering", "path_length", "efficiency", "degree_sd", "mean_edge_length_mm")})
print(out["small_world"])
