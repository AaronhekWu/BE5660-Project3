// Save the final graphs of the 20 degree- and geometry-preserving swap chains at
// 5,000 proposals per Coactivation edge, for the between-chain mixing check and the
// regional (Stage 4) null in rigor.py. Same seeds and proposal rule as convergence.mjs;
// checkpoints do not consume random numbers, so each final graph is the state that
// convergence.mjs reports at 5,000 proposals per edge (checked below).
// node chain_graphs.mjs GroupAverage_rsfMRI_matrix.mat Coactivation_matrix.mat ../results
// Writes spatial_chain_edges.npy (uint32, 20 x 18,556 sorted pair indices i*634+j, i<j)
// and spatial_chain_edges.json (seeds and checkpoint values).
import {readFileSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {readMat, prepare, swapChain} from './project3.mjs';

const [rPath, cPath, outDir] = process.argv.slice(2);
if (!rPath || !cPath || !outDir) throw Error('Pass the Rest and Coactivation MAT files and an output folder');
const rest = readMat(rPath), co = readMat(cPath), coords = rest.get('Coord');
const g = prepare(rest.get('GroupAverage_rsfMRI'), co.get('Coactivation_matrix'), coords);
if (g.n !== 634 || g.edges.length !== 18556) throw Error('Unexpected input data');

const conv = JSON.parse(readFileSync(join(outDir, 'convergence.json'), 'utf8').replace(/^﻿/, ''));
const m = g.edges.length, rows = [], summary = [];
for (let k = 0; k < 20; k++) {
  const seed = 1729 + 7919 * k;
  const trace = swapChain(g, seed, true, [5000], true);
  const ref = conv.chains[k].degreeAndGeometry.at(-1);
  const last = trace.at(-1);
  if (ref.budget !== 5000 || ref.overlap !== last.overlap || ref.retained !== last.retained || ref.accepted !== last.accepted)
    throw Error(`Chain ${k} does not reproduce convergence.json`);
  rows.push(trace.finalEdges);
  summary.push({seed, ...last});
  console.error(`chain ${k + 1}/20 done`);
}

// Minimal .npy writer (format version 1.0).
const header = `{'descr': '<u4', 'fortran_order': False, 'shape': (20, ${m}), }`;
const pad = 64 - ((10 + header.length + 1) % 64);
const text = header + ' '.repeat(pad % 64) + '\n';
const prefix = Buffer.alloc(10);
prefix.write('\x93NUMPY', 0, 'latin1'); prefix[6] = 1; prefix[7] = 0; prefix.writeUInt16LE(text.length, 8);
const body = Buffer.alloc(20 * m * 4);
rows.forEach((row, k) => row.forEach((v, j) => body.writeUInt32LE(v, (k * m + j) * 4)));
writeFileSync(join(outDir, 'spatial_chain_edges.npy'), Buffer.concat([prefix, Buffer.from(text, 'latin1'), body]));
writeFileSync(join(outDir, 'spatial_chain_edges.json'), JSON.stringify({n: g.n, edges: m, budget: 5000, chains: summary}, null, 1));
