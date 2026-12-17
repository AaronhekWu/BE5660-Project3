"""Robustness analyses added after the first revision.

1. Chain mixing. Pairwise edge overlap between the 20 final degree- and geometry-preserving
   swap graphs (5,000 proposals per edge; chain_graphs.mjs), compared with the fraction of
   original Coactivation edges each chain retains and with the overlap expected for two
   independent random placements within the 20 distance-decile x hemisphere strata.
2. Regional null (Stage 4). Shared neighbors s_i, fractional retention s_i/k_i^R, regional
   Jaccard and the Szymkiewicz-Simpson overlap coefficient s_i/min(k_i^R, k_i^C), observed
   and averaged over the 20 swap graphs, by resting-degree quartile; plus the mechanical
   ceiling min(k_i^R, k_i^C)/k_i^R on fractional retention.
3. Density sweep. Both weighted matrices thresholded at the same proportional densities
   (2.5, 5.0, 7.5% and all released edges): overlap, Jaccard, decile 1 and 10 recurrence and
   enrichment, and the ratio of observed overlap to the 20-stratum geometry expectation.
4. Global efficiency of the reference families (Project 1 summaries), the latticized-reference
   budget check (5 to 100 rewiring iterations per edge), and between-module edge fractions.
5. Functional cartography. Participation coefficient P_i and within-module degree z-score z_i
   on each graph's consensus partition (gamma = 1).
6. System labels. Each centroid takes the Yeo-7 network of the Schaefer-400 parcel containing
   it, or of the nearest parcel voxel within 3 mm; centroids farther from cortex are labeled
   Subcortical. Labels summarize modules, hubs and the longest shared edges.

python analysis/rigor.py   (after chain_graphs.mjs)
"""
import gzip
import json
import struct
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT / "data", ROOT / "results"
load = lambda p: json.loads(p.read_text(encoding="utf-8-sig"))
g, base = load(RES / "project3_results.json"), load(RES / "baseline.json")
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
dec = np.searchsorted(cuts, dist, side="left")
opp = X[iu[0], 0] * X[iu[1], 0] < 0
stratum = dec + 10 * opp
N_pairs, m_C = len(wr), int(C.sum())
assert (R.sum(), m_C, S.sum()) == (18624, 18556, 8034)
AR = (WR > 0).astype(np.int32)
AC = (WC > 0).astype(np.int32)
kR, kC = AR.sum(1), AC.sum(1)
s_obs = (AR * AC).sum(1)
quart = np.array([v["restGroup"] for v in g["neighborhoods"]])
out = {}


def q(v):
    return {"median": float(np.median(v)), "q25": float(np.quantile(v, .25)), "q75": float(np.quantile(v, .75))}


# 1. Chain mixing ---------------------------------------------------------------
E = np.load(RES / "spatial_chain_edges.npy")
meta = load(RES / "spatial_chain_edges.json")
pid = iu[0] * n + iu[1]
G = np.zeros((len(E), N_pairs), bool)
for k, e in enumerate(E):
    mask = np.zeros(n * n, bool); mask[e] = True
    G[k] = mask[pid]
    assert G[k].sum() == m_C
    assert int((G[k] & R).sum()) == meta["chains"][k]["overlap"]
    assert int((G[k] & C).sum()) == meta["chains"][k]["retained"]
    assert np.array_equal(np.bincount(stratum[G[k]], minlength=20), np.bincount(stratum[C], minlength=20))
retained = (G & C).sum(1) / m_C
between = np.array([(G[a] & G[b]).sum() / m_C for a, b in combinations(range(len(G)), 2)])
Nb, Cb = np.bincount(stratum, minlength=20), np.bincount(stratum[C], minlength=20)
out["mixing"] = {
    "chains": len(G), "pairs": len(between),
    "between_mean": float(between.mean()), "between_min": float(between.min()), "between_max": float(between.max()),
    "retained_mean": float(retained.mean()), "retained_min": float(retained.min()), "retained_max": float(retained.max()),
    "stratum_random_expected": float((Cb ** 2 / Nb).sum() / m_C),
    "density_random_expected": m_C / N_pairs,
    "rest_overlap_mean": float((G & R).sum(1).mean()),
}

# 2. Regional null --------------------------------------------------------------
s_null = np.zeros((len(G), n))
for k in range(len(G)):
    M = np.zeros((n, n), np.int32); M[iu] = G[k]; M = M + M.T
    assert np.array_equal(M.sum(1), kC)
    s_null[k] = (AR * M).sum(1)
mn = np.minimum(kR, kC)
measures = {
    "shared": (s_obs, s_null),
    "retention": (s_obs / kR, s_null / kR),
    "jaccard": (s_obs / (kR + kC - s_obs), s_null / (kR + kC - s_null)),
    "overlap_coefficient": (s_obs / mn, s_null / mn),
}
regional = {"quartile_sizes": [int((quart == j).sum()) for j in range(1, 5)]}
for name, (o, nl) in measures.items():
    nmean = nl.mean(0)
    regional[name] = {
        "observed": [q(o[quart == j]) for j in range(1, 5)],
        "null": [q(nmean[quart == j]) for j in range(1, 5)],
        "excess_median": [float(np.median((o - nmean)[quart == j])) for j in range(1, 5)],
        "ratio_of_medians": [float(np.median(o[quart == j]) / np.median(nmean[quart == j])) for j in range(1, 5)],
        "observed_all": q(o), "null_all": q(nmean),
        "regions_above_all_chains": int((o > nl.max(0)).sum()),
    }
regional["ceiling"] = [q((mn / kR)[quart == j]) for j in range(1, 5)]
regional["ceiling_binding_fraction"] = [float((kC < kR)[quart == j].mean()) for j in range(1, 5)]
hubs_R = base["networks"]["Rest"]["hubs"]
regional["rest_hub_overlap_coefficient_median"] = float(np.median((s_obs / mn)[hubs_R]))
out["regional_null"] = regional

# 3. Density sweep -------------------------------------------------------------
def threshold(w, m):
    if m is None:
        return w > 0
    cut = np.sort(w)[::-1][m - 1]
    return w >= cut


def overlap_stats(Rb, Cb_):
    Sb = Rb & Cb_
    mR, mC, s = int(Rb.sum()), int(Cb_.sum()), int(Sb.sum())
    exp_strata = sum(Rb[stratum == b].sum() * Cb_[stratum == b].sum() / (stratum == b).sum() for b in range(20))
    rec = [Sb[dec == b].sum() / Rb[dec == b].sum() for b in range(10)]
    base_ = [Cb_[dec == b].mean() for b in range(10)]
    return {"rest_edges": mR, "coactivation_edges": mC, "density_rest": mR / N_pairs, "density_coactivation": mC / N_pairs,
            "shared": s, "recurrence": s / mR, "jaccard": s / (mR + mC - s),
            "density_expected": mR * mC / N_pairs, "fold_over_density": s / (mR * mC / N_pairs),
            "strata_expected": float(exp_strata), "fold_over_strata": float(s / exp_strata),
            "recurrence_by_decile": [float(v) for v in rec],
            "enrichment_by_decile": [float(r_ / b_) for r_, b_ in zip(rec, base_)],
            "shared_by_decile": [int(Sb[dec == b].sum()) for b in range(10)],
            "coactivation_density_by_decile": [float(v) for v in base_],
            "shared_in_decile1_fraction": float(Sb[dec == 0].sum() / s)}


sweep = []
for target in (0.025, 0.05, 0.075, None):
    m = None if target is None else int(round(target * N_pairs))
    row = overlap_stats(threshold(wr, m), threshold(wc, m))
    row["target_density"] = target
    sweep.append(row)
assert sweep[-1]["shared"] == 8034
out["density_sweep"] = sweep

# 4. Efficiency, lattice budget, between-module edges ----------------------------
ref = pd.read_csv(DATA / "project1_reference_summary.csv")
lat = pd.read_csv(DATA / "project1_lattice_budget.csv")
eff = {}
for nm in ("Rest", "Coactivation"):
    r5 = ref[(ref.network == nm) & (ref.itr == 5)]
    pick = lambda fam, met: float(r5[(r5.family == fam) & (r5.metric == met)]["mean"].iloc[0])
    obs = base["networks"][nm]
    budget = {int(itr): {met: float(grp[met].mean()) for met in ("clustering", "path_length", "efficiency")}
              for itr, grp in lat[lat.network == nm].groupby("itr")}
    budget[5] = {met: pick("lattice", met) for met in ("clustering", "path_length", "efficiency")}
    budget[10] = {met: float(ref[(ref.network == nm) & (ref.itr == 10) & (ref.family == "lattice") & (ref.metric == met)]["mean"].iloc[0])
                  for met in ("clustering", "path_length", "efficiency")}
    Cr, Lr = pick("random", "clustering"), pick("random", "path_length")

    def phi(Cl, Ll):
        dc = min(max((Cl - obs["clustering"]) / (Cl - Cr), 0), 1)
        dl = min(max((obs["path_length"] - Lr) / (Ll - Lr), 0), 1)
        return 1 - np.sqrt((dc ** 2 + dl ** 2) / 2)
    eff[nm] = {"observed": obs["efficiency"], "gnm": pick("gnm", "efficiency"), "random": pick("random", "efficiency"),
               "lattice": pick("lattice", "efficiency"), "lattice_budget": {str(k): budget[k] for k in sorted(budget)},
               "phi_itr5": float(phi(budget[5]["clustering"], budget[5]["path_length"])),
               "phi_itr20": float(phi(budget[20]["clustering"], budget[20]["path_length"]))}
labels = pd.read_csv(DATA / "consensus_labels.csv")
assert np.array_equal(labels.atlas_index, idx)
lab = {"Rest": labels.rest_module.to_numpy(), "Coactivation": labels.coactivation_module.to_numpy()}
assert pd.crosstab(lab["Rest"], lab["Coactivation"]).to_numpy().sum() == n
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

for nm, A in (("Rest", R), ("Coactivation", C)):
    li, lj = lab[nm][iu[0]][A], lab[nm][iu[1]][A]
    eff[nm]["between_module_edge_fraction"] = float((li != lj).mean())
    eff[nm]["modules"] = int(lab[nm].max())
    M = np.zeros((n, n)); M[iu] = A; M = M + M.T
    D = shortest_path(csr_matrix(M), unweighted=True, directed=False)[iu]
    same = lab[nm][iu[0]] == lab[nm][iu[1]]
    assert np.isclose(D.mean(), base["networks"][nm]["path_length"])
    eff[nm]["path_within_modules"] = float(D[same].mean())
    eff[nm]["path_between_modules"] = float(D[~same].mean())
out["efficiency"] = eff

# 5. Functional cartography ----------------------------------------------------
carto = {}
for nm, A in (("Rest", AR), ("Coactivation", AC)):
    L = lab[nm]
    onehot = (L[:, None] == np.arange(1, L.max() + 1)[None]).astype(int)
    kis = A @ onehot
    k = A.sum(1)
    P = 1 - ((kis / k[:, None]) ** 2).sum(1)
    kin = kis[np.arange(n), L - 1]
    z = np.zeros(n)
    for u in np.unique(L):
        mm = L == u
        z[mm] = (kin[mm] - kin[mm].mean()) / kin[mm].std(ddof=1)
    top = np.argsort(-P, kind="stable")[:32]
    # Connector hubs: the 32 regions with the highest P among regions of at least median degree,
    # so that low-degree regions whose few edges reach several modules are not counted as hubs.
    pool = np.where(k >= np.median(k))[0]
    conn = pool[np.argsort(-P[pool], kind="stable")[:32]]
    carto[nm] = {"P": P.tolist(), "z": z.tolist(), "top_P": [int(i) for i in top],
                 "pool": [int(i) for i in pool], "connector_hubs_ranked": [int(i) for i in conn],
                 "connector_degree_min": int(k[conn].min()), "connector_P_min": float(P[conn].min()),
                 "top_P_below20": int((k[top] < 20).sum()),
                 "bridge_hub_roles": {str(h): {"k": int(k[h]), "P": float(P[h]), "z": float(z[h])}
                                      for h in base["networks"][nm]["hubs"] if k[h] < 25},
                 "top_P_degree_min": int(k[top].min()), "top_P_degree_median": float(np.median(k[top])),
                 "top_P_degrees": sorted(int(v) for v in k[top]), "top_P_min_value": float(P[top].min()),
                 "betweenness_hub_P_median": float(np.median(P[base["networks"][nm]["hubs"]])),
                 "P_median": float(np.median(P)),
                 "P_degree_spearman": float(spearmanr(P, k).statistic),
                 "connector_hubs": [int(i) for i in np.where((z >= 1) & (P >= np.quantile(P, .5)))[0]],
                 "ga_hubs_z25": int((z >= 2.5).sum()),
                 "bridge_hub_P": {str(h): float(P[h]) for h in base["networks"][nm]["hubs"] if k[h] < 20}}
PR, PC = np.array(carto["Rest"]["P"]), np.array(carto["Coactivation"]["P"])
zR, zC = np.array(carto["Rest"]["z"]), np.array(carto["Coactivation"]["z"])
topR, topC = set(carto["Rest"]["top_P"]), set(carto["Coactivation"]["top_P"])
poolR, poolC = set(carto["Rest"]["pool"]), set(carto["Coactivation"]["pool"])
connR, connC = set(carto["Rest"]["connector_hubs_ranked"]), set(carto["Coactivation"]["connector_hubs_ranked"])
carto["comparison"] = {"P_spearman": float(spearmanr(PR, PC).statistic), "z_spearman": float(spearmanr(zR, zC).statistic),
                       "top_P_shared": sorted(int(i) for i in topR & topC), "top_P_expected": 32 ** 2 / n,
                       "connector_shared": sorted(int(i) for i in connR & connC),
                       "connector_expected": 32 * 32 * len(poolR & poolC) / (len(poolR) * len(poolC)),
                       "degree_spearman": base["comparison"]["degree_spearman"],
                       "betweenness_spearman": base["comparison"]["betweenness_spearman"]}
out["cartography"] = carto

# 6. Yeo-7 system labels ---------------------------------------------------------
def read_nifti(path):
    raw = gzip.decompress(path.read_bytes())
    dim = struct.unpack("<8h", raw[40:56])
    dtype = struct.unpack("<h", raw[70:72])[0]
    offset = int(struct.unpack("<f", raw[108:112])[0])
    assert struct.unpack("<h", raw[254:256])[0] > 0, "sform required"
    srow = np.array(struct.unpack("<12f", raw[280:328])).reshape(3, 4)
    dt = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 512: np.uint16}[dtype]
    vol = np.frombuffer(raw, dtype=dt, offset=offset, count=int(np.prod(dim[1:4]))).reshape(dim[1:4], order="F")
    return vol, np.vstack([srow, [0, 0, 0, 1]])


atlas = DATA / "atlas"
vol, aff = read_nifti(atlas / "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz")
names = pd.read_csv(atlas / "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv")
parcel = dict(zip(names["ROI Label"], names["ROI Name"]))
vox = np.rint((np.linalg.inv(aff) @ np.c_[X, np.ones(n)].T)[:3].T).astype(int)
d_mm, nearest = distance_transform_edt(vol == 0, return_indices=True, sampling=np.abs(np.diag(aff)[:3]))
at = tuple(vox.T)
near_label = vol[nearest[0][at], nearest[1][at], nearest[2][at]]
gap = d_mm[at]
NET = {"Vis": "Visual", "SomMot": "Somatomotor", "DorsAttn": "Dorsal attention", "SalVentAttn": "Salience/ventral attention",
       "Limbic": "Limbic", "Cont": "Frontoparietal control", "Default": "Default mode"}
network = np.array(["Subcortical" if gp > 3 else NET[parcel[int(lb)].split("_")[2]] for lb, gp in zip(near_label, gap)])
parcel_name = np.array(["" if gp > 3 else parcel[int(lb)].replace("7Networks_", "") for lb, gp in zip(near_label, gap)])
pd.DataFrame({"region": np.arange(n), "atlas_index": idx, "x": X[:, 0], "y": X[:, 1], "z": X[:, 2],
              "distance_to_cortex_mm": gap, "yeo7": network, "schaefer400_parcel": parcel_name,
              "rest_module": lab["Rest"], "coactivation_module": lab["Coactivation"],
              "participation_rest": PR, "participation_coactivation": PC}).to_csv(RES / "region_labels.csv", index=False)


def composition(mask):
    c = Counter(network[mask])
    tot = int(mask.sum())
    return {"n": tot, "counts": dict(c.most_common()), "top": c.most_common(1)[0][0],
            "top_fraction": c.most_common(1)[0][1] / tot, "mean_y": float(X[mask, 1].mean())}


systems = {"overall": dict(Counter(network).most_common()), "inside_parcel": int((gap == 0).sum()),
           "subcortical": int((network == "Subcortical").sum())}
systems["rest_modules"] = {str(u): composition(lab["Rest"] == u) for u in range(1, 7)}
systems["coactivation_modules"] = {str(u): composition(lab["Coactivation"] == u) for u in range(1, 5)}
systems["pairs"] = {f"R{a}C{b}": composition((lab["Rest"] == a) & (lab["Coactivation"] == b))
                    for a, b in ((4, 4), (3, 3), (1, 1), (1, 2), (2, 2), (2, 3), (5, 1))}
shared_hubs = base["comparison"]["shared_hubs"]
systems["shared_betweenness_hubs"] = [{"region": h, "yeo7": network[h], "parcel": parcel_name[h],
                                       "xyz": X[h].round(1).tolist(), "kR": int(kR[h]), "kC": int(kC[h])} for h in shared_hubs]
systems["shared_connector_hubs"] = [{"region": h, "yeo7": network[h], "parcel": parcel_name[h], "xyz": X[h].round(1).tolist(),
                                     "kR": int(kR[h]), "kC": int(kC[h]), "PR": float(PR[h]), "PC": float(PC[h])}
                                    for h in carto["comparison"]["connector_shared"]]
systems["connector_hub_systems"] = {nm: dict(Counter(network[carto[nm]["connector_hubs_ranked"]]).most_common())
                                    for nm in ("Rest", "Coactivation")}
systems["betweenness_hub_systems"] = {nm: dict(Counter(network[base["networks"][nm]["hubs"]]).most_common())
                                      for nm in ("Rest", "Coactivation")}
long_ = S & (dec == 9)
pair_sys = Counter(" - ".join(sorted((network[i], network[j]))) for i, j in zip(iu[0][long_], iu[1][long_]))
systems["longest_shared_pairs"] = dict(pair_sys.most_common())
systems["longest_shared_endpoints"] = dict(Counter(list(network[iu[0][long_]]) + list(network[iu[1][long_]])).most_common())
systems["longest_shared_count"] = int(long_.sum())
# Same breakdown for all Rest edges in the longest decile, for comparison.
long_r = R & (dec == 9)
systems["longest_rest_endpoints"] = dict(Counter(list(network[iu[0][long_r]]) + list(network[iu[1][long_r]])).most_common())
systems["longest_recurrence_by_endpoint_system"] = {
    s_: float(S[long_r & ((network[iu[0]] == s_) | (network[iu[1]] == s_))].sum() /
             max(1, (long_r & ((network[iu[0]] == s_) | (network[iu[1]] == s_))).sum())) for s_ in NET.values()}
out["systems"] = systems

(RES / "rigor.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

# Console summary ---------------------------------------------------------------
mx = out["mixing"]
print(f"[mixing] between-chain {mx['between_mean']:.4f} ({mx['between_min']:.4f}-{mx['between_max']:.4f}); "
      f"retained {mx['retained_mean']:.4f} ({mx['retained_min']:.4f}-{mx['retained_max']:.4f}); "
      f"stratum-random {mx['stratum_random_expected']:.4f}; density {mx['density_random_expected']:.4f}")
for name in measures:
    r_ = regional[name]
    print(f"[regional] {name}: obs", [round(v["median"], 3) for v in r_["observed"]], "null", [round(v["median"], 3) for v in r_["null"]],
          "excess", [round(v, 3) for v in r_["excess_median"]], "ratio", [round(v, 2) for v in r_["ratio_of_medians"]], "all", round(r_["observed_all"]["median"], 3), round(r_["null_all"]["median"], 3),
          "above all chains", r_["regions_above_all_chains"])
print("[regional] ceiling", [round(v["median"], 3) for v in regional["ceiling"]], "kC<kR", [round(v, 2) for v in regional["ceiling_binding_fraction"]],
      "hub OC", round(regional["rest_hub_overlap_coefficient_median"], 3))
for row in sweep:
    print(f"[sweep] {row['target_density']}: mR {row['rest_edges']} mC {row['coactivation_edges']} S {row['shared']} rec {row['recurrence']:.3f} "
          f"J {row['jaccard']:.3f} x{row['fold_over_density']:.2f} strata x{row['fold_over_strata']:.2f} "
          f"d1 rec {row['recurrence_by_decile'][0]:.3f} enr {row['enrichment_by_decile'][0]:.2f} d10 rec {row['recurrence_by_decile'][9]:.3f} "
          f"enr {row['enrichment_by_decile'][9]:.2f} d1 share {row['shared_in_decile1_fraction']:.3f}")
    print("        enrichment", [round(v, 2) for v in row["enrichment_by_decile"]], "shared/decile", row["shared_by_decile"],
          "coact density d10", round(row["coactivation_density_by_decile"][9], 4))
for nm, v in eff.items():
    print(f"[eff] {nm}: E {v['observed']:.3f} gnm {v['gnm']:.3f} rand {v['random']:.3f} latt {v['lattice']:.3f} "
          f"phi5 {v['phi_itr5']:.3f} phi20 {v['phi_itr20']:.3f} between-module {v['between_module_edge_fraction']:.3f} "
          f"L within {v['path_within_modules']:.3f} between {v['path_between_modules']:.3f}")
    print("      lattice budget", {k: {m: round(x, 3) for m, x in b.items()} for k, b in v["lattice_budget"].items()})
cc = carto["comparison"]
print(f"[carto] P rho {cc['P_spearman']:.3f} z rho {cc['z_spearman']:.3f} top-P shared {len(cc['top_P_shared'])} (exp {cc['top_P_expected']:.1f})")
for nm in ("Rest", "Coactivation"):
    c_ = carto[nm]
    print(f"        {nm}: top-P degree min {c_['top_P_degree_min']} median {c_['top_P_degree_median']}, P~k rho {c_['P_degree_spearman']:.2f}, "
          f"z>=2.5 {c_['ga_hubs_z25']}, bridge hubs P {c_['bridge_hub_P']}, top-P degrees {c_['top_P_degrees']}, "
          f"min top P {c_['top_P_min_value']:.3f}, betweenness-hub P median {c_['betweenness_hub_P_median']:.3f}, P median {c_['P_median']:.3f}")
    print("        betweenness hub degrees", base["networks"][nm]["hub_degrees"])
print("[systems]", systems["overall"], "inside", systems["inside_parcel"])
for key in ("rest_modules", "coactivation_modules", "pairs"):
    for u, v in systems[key].items():
        print(f"   {key} {u}: n={v['n']} top={v['top']} ({v['top_fraction']:.2f}) y={v['mean_y']:.0f} {v['counts']}")
print("   shared hubs", systems["shared_betweenness_hubs"])
print(f"[carto] connector hubs shared {len(cc['connector_shared'])} (exp {cc['connector_expected']:.2f})",
      {nm: (carto[nm]["connector_degree_min"], round(carto[nm]["connector_P_min"], 3), carto[nm]["top_P_below20"], carto[nm]["bridge_hub_roles"])
       for nm in ("Rest", "Coactivation")})
print("   shared connector hubs", systems["shared_connector_hubs"])
print("   connector systems", systems["connector_hub_systems"], "\n   betweenness systems", systems["betweenness_hub_systems"])
print("   longest shared pairs", systems["longest_shared_pairs"])
print("   longest endpoints shared", systems["longest_shared_endpoints"], "rest", systems["longest_rest_endpoints"])
print("   longest recurrence by system", {k: round(v, 3) for k, v in systems["longest_recurrence_by_endpoint_system"].items()})
