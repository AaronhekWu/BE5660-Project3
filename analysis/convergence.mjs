// Extend the Project 3 swap chains to test whether the constrained reference has converged.
// Uses the same seeds, proposal rule and invariant checks as project3.mjs. Because the
// random streams are identical, the checkpoints up to 500 proposals per edge reproduce
// the traces stored in project3_results.json exactly.
// node convergence.mjs GroupAverage_rsfMRI_matrix.mat Coactivation_matrix.mat > convergence.json
import {readMat, prepare, swapChain} from './project3.mjs';

const [rPath, cPath] = process.argv.slice(2);
if (!rPath || !cPath) throw Error('Pass the Rest and Coactivation MAT files in that order');
const rest = readMat(rPath), co = readMat(cPath), coords = rest.get('Coord');
const g = prepare(rest.get('GroupAverage_rsfMRI'), co.get('Coactivation_matrix'), coords);
if (g.n !== 634 || g.edges.length !== 18556) throw Error('Unexpected input data');

const spatialBudgets = [10, 50, 100, 250, 500, 1000, 2000, 3000, 4000, 5000];
const degreeBudgets = [10, 50, 100, 250, 500];
const chains = [];
for (let k = 0; k < 20; k++) {
  const seed = 1729 + 7919 * k;
  chains.push({
    seed,
    degree: swapChain(g, seed, false, degreeBudgets),
    degreeAndGeometry: swapChain(g, seed, true, spatialBudgets),
  });
  console.error(`chain ${k + 1}/20 done`);
}
console.log(JSON.stringify({spatialBudgets, degreeBudgets, edges: g.edges.length, chains}, null, 2));
