"""Check that the key numbers quoted in main.tex match the saved results.

Each value is recomputed from results/*.json (and the saved Project 2 CSVs) and
formatted as it appears in the text; the script fails if any string is missing.
python analysis/verify_numbers.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
tex = (ROOT / "main.tex").read_text(encoding="utf-8")
load = lambda n: json.loads((ROOT / "results" / n).read_text(encoding="utf-8-sig"))
g, b, s, c = load("project3_results.json"), load("baseline.json"), load("sensitivity.json"), load("convergence.json")
D = {k: v for k, v in g["distanceClasses"].items()}
N, R, C, S = zip(*[D[str(i)] for i in range(1, 11)])
nb = pd.DataFrame(g["neighborhoods"])
sp = [[t["overlap"] for t in ch["degreeAndGeometry"]] for ch in c["chains"]]
mean = lambda col: sum(r[col] for r in sp) / len(sp)
B = c["spatialBudgets"]
h, w = s["homotopy"], s["weights"]
rest, co = b["networks"]["Rest"], b["networks"]["Coactivation"]
pct = lambda x, d=1: f"{100 * x:.{d}f}\\%"
checks = {
    "edges": [f"{g['global']['counts']['all'][1]:,}", f"{g['global']['counts']['all'][2]:,}", f"{sum(S):,}"],
    "clustering": [f"{rest['clustering']:.3f}", f"{co['clustering']:.3f}"],
    "path length": [f"{rest['path_length']:.2f}", f"{co['path_length']:.2f}"],
    "small world": [f"{b['small_world']['Rest']['sigma']:.2f}", f"{b['small_world']['Coactivation']['sigma']:.2f}",
                    f"{b['small_world']['Rest']['phi']:.2f}", f"{b['small_world']['Coactivation']['phi']:.2f}"],
    "degree": [f"{rest['degree_sd']:.1f}", f"{co['degree_sd']:.1f}", f"{b['comparison']['degree_pearson']:.3f}",
               f"{b['comparison']['degree_spearman']:.2f}", f"{rest['mean_edge_length_mm']:.1f}", f"{co['mean_edge_length_mm']:.1f}"],
    "hubs": [f"{len(b['comparison']['shared_hubs'])} of the 32", f"{b['comparison']['expected_shared_hubs']:.1f}",
             pct(b["comparison"]["rest_hub_median_retention"])],
    "distance": [f"{S[0]:,}", pct(S[0] / sum(S)), pct(S[0] / R[0]), pct(S[-1] / R[-1]), pct(C[0] / N[0]),
                 pct(C[-1] / N[-1], 2), f"{S[0] * N[0] / (R[0] * C[0]):.2f}", f"{S[-1] * N[-1] / (R[-1] * C[-1]):.2f}",
                 f"{min(S[k] / R[k] for k in range(1, 9)) * 100:.1f}", f"{max(S[k] / R[k] for k in range(1, 9)) * 100:.1f}"],
    "strata": [f"{g['global']['expected']:,.0f}", f"{g['spatial']['expected']:,.0f}"]
              + [f"{m['expected']:,.0f}" for m in g["degreeStrata"]] + [f"{g['degreeStrata'][-1]['strata']:,}"],
    "swaps": [f"{mean(B.index(500)):,.0f}", f"{mean(B.index(100)):,.0f}", f"{min(mean(B.index(x)) for x in B[5:]):,.0f}",
              f"{max(mean(B.index(x)) for x in B[5:]):,.0f}", pct(mean(B.index(500)) / sum(S)),
              f"{sum(ch['degree'][1]['overlap'] for ch in c['chains']) / 20:,.0f}"],
    "homotopy": [str(h["mutual_pairs"]), str(h["homotopic"]["rest"]), str(h["homotopic"]["shared"]),
                 pct(h["homotopic"]["recurrence"]), pct(h["heterotopic_opposite"]["recurrence"]),
                 pct(h["shared_opposite_homotopic_fraction"]), pct(h["shared_opposite_near10_fraction"]),
                 f"{h['longest']['excluding_near10']['enrichment']:.2f}", str(h["longest"]["near10"]["shared"]),
                 str(h["longest"]["anterior_posterior_shared"]), f"{h['median_mirror_distance_mutual_mm']:.1f}"],
    "weights": [f"{w['rest_all']['median_shared']:.3f}", f"{w['rest_all']['median_other']:.3f}", f"{w['rest_all']['auc']:.2f}",
                f"{min(x['auc'] for x in w['rest_by_decile']):.2f}--{max(x['auc'] for x in w['rest_by_decile']):.2f}",
                pct(w["recurrence_by_quintile"][0]), pct(w["recurrence_by_quintile"][4]),
                f"{w['rest_weight_distance_spearman']:.2f}"],
    "neighborhoods": [f"median 24", f"{nb.jaccard.median():.3f}"]
                     + [pct(v) for v in nb.groupby("restGroup").retention.median()],
}
q = pd.read_csv(ROOT / "data" / "null_comparison.csv").set_index("network")
t = pd.read_csv(ROOT / "data" / "transfer.csv").query("method=='consensus_0.5'").set_index("source")
checks["modules"] = [f"{q.loc['Rest', 'observed_q']:.3f}", f"{q.loc['Coactivation', 'observed_q']:.3f}",
                     f"{q.loc['Rest', 'null_mean']:.3f}", f"{q.loc['Coactivation', 'null_mean']:.3f}",
                     pct(t.loc["Coactivation", "excess_q_retention"]), pct(t.loc["Rest", "excess_q_retention"])]
# Robustness analyses added after the first revision (rigor.py).
r = load("rigor.json")
e, mx, rn, ca, sy = r["efficiency"], r["mixing"], r["regional_null"], r["cartography"], r["systems"]
er, ec = e["Rest"], e["Coactivation"]
checks["efficiency"] = [f"{er['observed']:.3f}", f"{ec['observed']:.3f}", f"{er['gnm']:.3f}", f"{ec['random']:.3f}",
                        f"{er['random']:.3f}", f"$L={er['lattice_budget']['5']['path_length']:.2f}$",
                        f"$E={er['lattice']:.3f}$", f"$L={er['lattice_budget']['20']['path_length']:.2f}$",
                        f"$E={er['lattice_budget']['20']['efficiency']:.3f}$", f"$L={er['lattice_budget']['100']['path_length']:.2f}$",
                        f"{er['phi_itr20']:.2f} with the 20-iteration", f"(0.51 and {ec['phi_itr20']:.2f})",
                        pct(er["between_module_edge_fraction"]), pct(ec["between_module_edge_fraction"]),
                        f"{er['path_between_modules']:.2f} edges", f"{er['path_within_modules']:.2f} within"]
cc = ca["comparison"]
bridge = next(v for v in ca["Rest"]["bridge_hub_roles"].values() if v["k"] == 4)
conn = sy["connector_hub_systems"]
checks["cartography"] = [f"$\\rho={cc['P_spearman']:.2f}$", f"$\\rho={cc['z_spearman']:.2f}$",
                         f"{len(cc['connector_shared'])} of the 32 with the highest", f"({cc['connector_expected']:.1f} expected)",
                         f"$P={bridge['P']:g}$", f"$z={bridge['z']:.2f}$",
                         f"{ca['Rest']['top_P_below20']} of the 32 highest-$P$ Rest regions",
                         f"{conn['Rest']['Dorsal attention']} and {conn['Coactivation']['Dorsal attention']} of the 32 connector"]
assert all(x["yeo7"] == "Dorsal attention" for x in sy["shared_connector_hubs"])
assert all(x["xyz"][0] < 0 for x in sy["shared_betweenness_hubs"])
rm, cm = sy["rest_modules"], sy["coactivation_modules"]
frac = lambda d, k: d["counts"][k] / d["n"]
checks["systems"] = [f"({pct(frac(rm['4'], 'Visual'), 0)} and {pct(frac(cm['4'], 'Visual'), 0)} visual)",
                     f"{pct(frac(rm['1'], 'Default mode'), 0)} default mode", f"{pct(frac(sy['pairs']['R1C2'], 'Frontoparietal control'), 0)} frontoparietal",
                     f"{sy['pairs']['R2C3']['counts']['Subcortical']} of its {rm['2']['counts']['Subcortical']} subcortical",
                     f"({sy['inside_parcel']} regions)", f"({634 - sy['inside_parcel'] - sy['subcortical']} regions just outside",
                     f"other {sy['subcortical']} centroids",
                     f"({sy['longest_shared_pairs']['Default mode - Default mode']})",
                     pct(sy["longest_shared_endpoints"]["Default mode"] / (2 * sy["longest_shared_count"]), 0),
                     pct(sy["longest_rest_endpoints"]["Default mode"] / sum(sy["longest_rest_endpoints"].values()), 0),
                     pct(sy["longest_recurrence_by_endpoint_system"]["Visual"])]
checks["mixing"] = [pct(mx["between_mean"]), f"{100 * mx['between_min']:.1f}--{100 * mx['between_max']:.1f}\\%",
                    pct(mx["retained_mean"]), pct(mx["stratum_random_expected"]), f"over {mx['pairs']} pairs"]
ret, oc = rn["retention"], rn["overlap_coefficient"]
checks["regional null"] = [pct(rn["ceiling"][3]["median"]), pct(rn["ceiling_binding_fraction"][3], 0),
                           ", ".join(pct(x["median"]) for x in oc["observed"][:3]) + f" and {pct(oc['observed'][3]['median'])}",
                           f"{100 * min(x['median'] for x in ret['null']):.1f}--{pct(max(x['median'] for x in ret['null']))}",
                           ", ".join(f"{100 * x:.1f}" for x in ret["excess_median"][:3]) + f" and {100 * ret['excess_median'][3]:.1f}",
                           f"{ret['regions_above_all_chains']} of 634"]
sw = r["density_sweep"]
checks["density sweep"] = [f"{x['shared']:,} & {x['jaccard']:.3f} & {x['fold_over_strata']:.2f} & "
                           f"{100 * x['recurrence_by_decile'][0]:.1f} & {100 * x['recurrence_by_decile'][9]:.1f} & "
                           f"{x['enrichment_by_decile'][0]:.2f} & {x['enrichment_by_decile'][9]:.3g}" for x in sw]
checks["density sweep"] += [f"{min(x['jaccard'] for x in sw):.3f}--{max(x['jaccard'] for x in sw):.3f}",
                            f"{sw[-1]['fold_over_strata']:.2f}- to {sw[0]['fold_over_strata']:.2f}-fold",
                            ", ".join(str(x["shared_by_decile"][9]) for x in sw[:3]) + f" and {sw[3]['shared_by_decile'][9]}"]
assert all(x["shared_by_decile"][0] == max(x["shared_by_decile"]) for x in sw)
assert all(x["enrichment_by_decile"][9] == max(x["enrichment_by_decile"]) for x in sw)
missing = [(k, v) for k, vals in checks.items() for v in vals if v not in tex]
total = sum(len(v) for v in checks.values())
if missing:
    raise SystemExit(f"{len(missing)} of {total} values not found in main.tex: {missing}")
print(f"all {total} checked values appear in main.tex")
