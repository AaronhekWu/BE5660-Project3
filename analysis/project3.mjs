// Reproduce the new edge, distance, null-model and neighborhood analyses in Project 3.
// Save as project3.mjs. Use Node.js 20+ and the two Crossley MATLAB files from
// https://github.com/fieldtrip/fieldtrip/tree/master/external/bct
// node project3.mjs GroupAverage_rsfMRI_matrix.mat Coactivation_matrix.mat > project3_results.json
// The community estimates in Figure 3 come from the existing Project 2 analysis.
// The functions are exported so that convergence.mjs can extend the same swap chains.
import {readFileSync} from 'node:fs';
import {inflateSync} from 'node:zlib';
import {pathToFileURL} from 'node:url';

export function readMat(path) {
  const file = readFileSync(path), matrices = new Map();
  if (file.toString('ascii',126,128)!=='IM') throw Error('Expected little-endian MATLAB v5 file');
  for (let offset=128; offset<file.length;) {
    const type=file.readUInt32LE(offset), length=file.readUInt32LE(offset+4);
    if (type!==15) throw Error('Expected compressed matrix');
    const data=inflateSync(file.subarray(offset+8,offset+8+length));
    const parts=[];
    for (let p=8; p<data.length;) {
      const tag=data.readUInt32LE(p), small=tag>>>16;
      const bytes=small||data.readUInt32LE(p+4), start=p+(small?4:8);
      parts.push(data.subarray(start,start+bytes));
      p=small?p+8:start+8*Math.ceil(bytes/8);
    }
    const array=parts[3], values=new Float64Array(array.length/8);
    for (let i=0;i<values.length;i++) values[i]=array.readDoubleLE(i*8);
    matrices.set(parts[2].toString('ascii'),values);
    offset+=length+8;
  }
  return matrices;
}

function quantile(values, fraction) {
  const position = (values.length - 1) * fraction;
  const low = Math.floor(position);
  return values[low] + (position - low) * (values[Math.ceil(position)] - values[low]);
}
function cutpoints(values, groups) {
  const sorted = Array.from(values).sort((a, b) => a - b);
  return Array.from({length: groups - 1}, (_, i) => quantile(sorted, (i + 1) / groups));
}
function category(value, cuts) {
  const index = cuts.findIndex(cut => value <= cut);
  return index < 0 ? cuts.length : index;
}
function largestComponent(A, n) {
  const seen = new Uint8Array(n);
  let largest = [];
  for (let i = 0; i < n; i++) {
    if (seen[i]) continue;
    const nodes = [i];
    seen[i] = 1;
    for (let k = 0; k < nodes.length; k++) {
      for (let j = 0; j < n; j++) {
        if (A[nodes[k] * n + j] > 0 && !seen[j]) {
          seen[j] = 1;
          nodes.push(j);
        }
      }
    }
    if (nodes.length > largest.length) largest = nodes;
  }
  return largest.sort((a, b) => a - b);
}
export function prepare(rest, coactivation, coords) {
  const atlasSize = Math.sqrt(rest.length);
  const ids = largestComponent(rest, atlasSize), n = ids.length;
  const R = new Uint8Array(n*n), C = new Uint8Array(n*n);
  const degrees = [new Uint16Array(n), new Uint16Array(n)], shared = new Uint16Array(n);
  const pairs = [], edges = [];
  for (let i = 0; i < n; i++) {
    for (let j = i+1; j < n; j++) {
      const a = ids[i], b = ids[j], ij = i*n+j;
      const r = Number(rest[a*atlasSize+b] > 0), c = Number(coactivation[a*atlasSize+b] > 0);
      R[ij] = R[j*n+i] = r;
      C[ij] = C[j*n+i] = c;
      if (c) edges.push(ij);
      degrees[0][i] += r; degrees[0][j] += r;
      degrees[1][i] += c; degrees[1][j] += c;
      shared[i] += r*c; shared[j] += r*c;
      const distance = Math.hypot(...[0,1,2].map(k => coords[k*atlasSize+a]-coords[k*atlasSize+b]));
      const opposite = Number(coords[a]*coords[b] < 0);
      pairs.push({i,j,r,c,distance,opposite});
    }
  }
  const distances = pairs.map(pair => pair.distance);
  const deciles = cutpoints(distances,10), twentieths = cutpoints(distances,20);
  const bins = new Uint8Array(n*n);
  for (const p of pairs) {
    p.bin10 = category(p.distance, deciles);
    p.bin20 = category(p.distance, twentieths);
    bins[p.i*n+p.j] = bins[p.j*n+p.i] = p.bin10 + 10*p.opposite;
  }
  return {n,ids,R,C,degrees,shared,pairs,edges,bins,deciles};
}
function stratified(pairs, key) {
  const strata = new Map();
  for (const p of pairs) {
    const id = key(p);
    if (!strata.has(id)) strata.set(id, [0,0,0,0]);
    const s = strata.get(id);
    s[0]++; s[1] += p.r; s[2] += p.c; s[3] += p.r*p.c;
  }
  let expected = 0;
  for (const [N,R,C] of strata.values()) expected += R*C/N;
  return {expected, groups:strata.size, counts:Object.fromEntries(strata)};
}
function observed(g) {
  const group = k => {
    const boundaries = cutpoints(g.degrees[1],k);
    return Array.from(g.degrees[1],d => category(d,boundaries));
  };
  const models = [[10,4],[10,8],[20,8]].map(([nb,k]) => {
    const labels = group(k);
    const result = stratified(g.pairs,p => {
      const a = labels[p.i], b = labels[p.j];
      return [nb===10?p.bin10:p.bin20,p.opposite,Math.min(a,b),Math.max(a,b)].join('/');
    });
    return {distanceBins:nb,degreeGroups:k,expected:result.expected,strata:result.groups};
  });
  const rd = g.degrees[0], cd = g.degrees[1], cuts = cutpoints(rd,4);
  const neighborhoods = Array.from(g.shared,(s,i) => ({
    restDegree:rd[i], coactivationDegree:cd[i], shared:s,
    retention:s/rd[i], jaccard:s/(rd[i]+cd[i]-s), restGroup:category(rd[i],cuts)+1
  }));
  return {
    atlasIndices:g.ids, n:g.n, dyads:g.pairs.length, global:stratified(g.pairs,()=>'all'),
    spatial:stratified(g.pairs,p=>p.bin10+10*p.opposite),
    distanceClasses:stratified(g.pairs,p=>p.bin10+1).counts,
    distanceCutpoints:g.deciles, degreeStrata:models, neighborhoods
  };
}
// With keepEdges, the returned trace also carries the final graph as trace.finalEdges
// (sorted pair indices i*n+j with i<j); JSON output of the trace is unchanged.
export function swapChain(g, seed, spatial, budgets = spatial ? [10,50,100,250,500] : [10,50], keepEdges = false) {
  const {n,R,C,edges,bins} = g, m = edges.length;
  const graph = new Uint8Array(C), edgeList = edges.slice();
  let state = seed >>> 0, accepted = 0;
  function random() {
    state ^= state<<13; state ^= state>>>17; state ^= state<<5;
    return (state>>>0)/4294967296;
  }
  const transpose = e => (e%n)*n+Math.floor(e/n);
  const checkpoints = new Set(budgets.map(x=>x*m)), trace = [];
  for (let step=1; step<=budgets.at(-1)*m; step++) {
    const u=Math.floor(random()*m), v=Math.floor(random()*m);
    const e=edgeList[u], f=edgeList[v], i=Math.floor(e/n), j=e%n;
    let s=Math.floor(f/n), t=f%n;
    if (random()<0.5) [s,t]=[t,s];
    const x=i*n+s, y=j*n+t;
    const fourDistinct = i!==s && i!==t && j!==s && j!==t;
    const validBins = !spatial || (bins[e]===bins[x] && bins[f]===bins[y]) ||
                                  (bins[e]===bins[y] && bins[f]===bins[x]);
    if (fourDistinct && !graph[x] && !graph[y] && validBins) {
      graph[e]=graph[transpose(e)]=graph[f]=graph[transpose(f)]=0;
      graph[x]=graph[transpose(x)]=graph[y]=graph[transpose(y)]=1;
      edgeList[u]=x; edgeList[v]=y; accepted++;
    }
    if (!checkpoints.has(step)) continue;
    const deg=new Uint16Array(n), oldBins=new Uint16Array(20), newBins=new Uint16Array(20);
    const unique=new Set();
    let overlap=0, retained=0;
    for (let k=0; k<m; k++) {
      const e=edgeList[k]; deg[Math.floor(e/n)]++; deg[e%n]++;
      unique.add(Math.min(e,transpose(e)));
      if (!graph[e] || !graph[transpose(e)]) throw Error('Edge list mismatch');
      oldBins[bins[edges[k]]]++; newBins[bins[e]]++;
      overlap+=R[e]; retained+=C[e];
    }
    if (unique.size!==m || !deg.every((v,i)=>v===g.degrees[1][i]) ||
        (spatial && !newBins.every((v,i)=>v===oldBins[i]))) throw Error('Invariant failed');
    trace.push({budget:step/m,overlap,retained,accepted});
  }
  if (keepEdges) {
    trace.finalEdges = Uint32Array.from(edgeList, e => Math.min(e, transpose(e))).sort();
  }
  return trace;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [rPath,cPath]=process.argv.slice(2);
  if (!rPath||!cPath) throw Error('Pass the Rest and Coactivation MAT files in that order');
  const rest=readMat(rPath), co=readMat(cPath), coords=rest.get('Coord');
  if (!coords.every((x,i)=>x===co.get('Coord')[i])) throw Error('Coordinate arrays differ');
  const g=prepare(rest.get('GroupAverage_rsfMRI'),co.get('Coactivation_matrix'),coords);
  const results=observed(g);
  if (results.n!==634 || results.global.counts.all.join(',')!=='200661,18624,18556,8034') throw Error('Unexpected input data');
  results.nullChains=[];
  for (let i=0;i<20;i++){
    const seed=1729+7919*i;
    results.nullChains.push({seed,degree:swapChain(g,seed,false),degreeAndGeometry:swapChain(g,seed,true)});
  }
  console.log(JSON.stringify(results,null,2));
}
