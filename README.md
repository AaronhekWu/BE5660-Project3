# Which functional connections are shared between rest and task coactivation?

Code, data and manuscript source for the revised BE 5660 final research paper (Aaron Wu, December 2026). The paper compares a group-level resting-state fMRI network with a meta-analytic task coactivation network on the same 634 atlas regions. The comparison runs at four scales: global topology and hubs, modules, individual edges against spatial and degree-preserving null models, and regional neighborhoods. Sensitivity checks cover homotopic pairs, edge weights and null-model convergence.

`Project3_Paper_Revised.pdf` is the compiled manuscript.

## Contents

| Path | What it is |
| --- | --- |
| `data/GroupAverage_rsfMRI_matrix.mat`, `data/Coactivation_matrix.mat` | Source matrices and 638 atlas centroids from Crossley et al. (2013), *PNAS* 110:11583, distributed with the Brain Connectivity Toolbox ([FieldTrip copy](https://github.com/fieldtrip/fieldtrip/tree/master/external/bct)) |
| `data/consensus_overlap.csv`, `null_comparison.csv`, `transfer.csv`, `dense_resolution.csv` | Saved summaries of the Project 2 Leiden module analysis (Fig. 3) |
| `data/project1_*.csv`, `data/project1_derived.json` | Saved Project 1 node tables, reference-network summaries and small-world indices (Fig. 2) |
| `analysis/project3.mjs` | Edge overlap, distance and degree strata, degree- and geometry-preserving swap chains, neighborhoods |
| `analysis/convergence.mjs` | The same 20 swap chains extended to 5,000 proposals per edge |
| `analysis/baseline.py` | Recomputes global topology and hubs on the matched graphs and checks them against Project 1 |
| `analysis/sensitivity.py` | Homotopic-pair and edge-weight analyses |
| `analysis/figures.py` | Builds all seven figures (PDF and PNG) |
| `analysis/verify_numbers.py` | Checks that 72 numbers quoted in `main.tex` match the saved results |
| `analysis/order_refs.py` | Orders the bibliography by first citation and checks every key |
| `results/` | All numerical outputs (JSON) |
| `figures/` | Figures 1–7 |
| `main.tex`, `pnas-new.cls`, `*.sty`, `repo_url.tex` | Manuscript source (PNAS template) |

## Rebuild

Requirements: Node.js 20 or newer, Python 3 with numpy, scipy, pandas, matplotlib and networkx, and a XeLaTeX engine such as [Tectonic](https://tectonic-typesetting.github.io/). From this folder:

```
node analysis/project3.mjs data/GroupAverage_rsfMRI_matrix.mat data/Coactivation_matrix.mat > results/project3_results.json
node analysis/convergence.mjs data/GroupAverage_rsfMRI_matrix.mat data/Coactivation_matrix.mat > results/convergence.json
python analysis/baseline.py
python analysis/sensitivity.py
python analysis/figures.py
python analysis/verify_numbers.py
tectonic main.tex
```

Redirect the JSON as UTF-8 (PowerShell 7+ or a POSIX shell). On Windows, `export_pdf.bat` compiles the manuscript into `Project3_Paper_Revised.pdf`. The analysis takes about 15 s and the extended chains about 2 min.

The swap chains use fixed seeds (`1729 + 7919k`, k = 0…19). The checkpoints up to 500 proposals per edge in `convergence.json` reproduce those in `project3_results.json` exactly. The module analysis (Leiden, igraph 1.0.0, leidenalg 0.12.0) and the reference networks for Fig. 2 come from the Project 1 and Project 2 pipelines; their saved summaries are included so every figure can be rebuilt from this folder.

## Notes

- Both source matrices contain only positive entries (Rest Fisher z ≥ 0.60), so the binary graphs set A_ij = 1 for W_ij > 0. Both are restricted to the 634 regions of the largest connected Rest component.
- Output `atlasIndices` are zero-based positions in the 638-region atlas.
- No subject-level time series are used. Each network is a single aggregate, so P values in the paper are descriptive.
