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
missing = [(k, v) for k, vals in checks.items() for v in vals if v not in tex]
total = sum(len(v) for v in checks.values())
if missing:
    raise SystemExit(f"{len(missing)} of {total} values not found in main.tex: {missing}")
print(f"all {total} checked values appear in main.tex")
