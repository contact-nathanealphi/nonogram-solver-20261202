// Nonogram solver: exact line-DP propagation + belief-propagation decimation,
// probing and line branching inside a restart DFS. Work is budgeted in line-DP
// evaluations (never the clock) so two runs write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- line automaton ----------
// States: gap j (0..k), run (j, r=1..b[j]). nE/nF: next state on empty/filled cell (-1 none).
function buildLine(clue) {
  const k = clue.length;
  const prefix = [0];
  for (let j = 0; j < k; j++) prefix.push(prefix[j] + clue[j]);
  const S = k + 1 + prefix[k];
  const nE = new Int32Array(S).fill(-1);
  const nF = new Int32Array(S).fill(-1);
  const acc = new Uint8Array(S);
  const run = (j, r) => k + 1 + prefix[j] + r - 1;
  for (let j = 0; j <= k; j++) {
    nE[j] = j;
    if (j < k) nF[j] = run(j, 1);
  }
  for (let j = 0; j < k; j++) {
    for (let r = 1; r <= clue[j]; r++) {
      const s = run(j, r);
      if (r === clue[j]) nE[s] = j + 1;
      else nF[s] = run(j, r + 1);
    }
  }
  acc[k] = 1;
  if (k > 0) acc[run(k - 1, clue[k - 1])] = 1;
  return { S, nE, nF, acc };
}

let work = 0;
let ops = 0;
const OPS_GLOBAL = 2500000000;
const act = new Int32Array(72 * 160);
const actN = new Int32Array(72);
const mark = new Uint8Array(160);
const canF = new Uint8Array(72);
const canE = new Uint8Array(72);
const FF = new Float64Array(72 * 160);
let Bnext = new Float64Array(160);
let Bcur = new Float64Array(160);
const marg = new Float64Array(72);
const bwdSet = new Uint8Array(72 * 160);

// Boolean line solve: fills canF/canE for cells 0..L-1. Returns false on contradiction.
function lineBool(line, cells, L) {
  const { S, nE, nF, acc } = line;
  act[0] = 0; actN[0] = 1;
  for (let i = 0; i < L; i++) {
    const c = cells[i];
    let n = 0;
    const ab = i * 160, anb = ab + 160;
    ops += actN[i] * 2;
    for (let a = 0; a < actN[i]; a++) {
      const s = act[ab + a];
      if (c !== 1) { const e = nE[s]; if (e >= 0 && !mark[e]) { mark[e] = 1; act[anb + n++] = e; } }
      if (c !== 2) { const f = nF[s]; if (f >= 0 && !mark[f]) { mark[f] = 1; act[anb + n++] = f; } }
    }
    for (let a = 0; a < n; a++) mark[act[anb + a]] = 0;
    actN[i + 1] = n;
    if (n === 0) return false;
  }
  let ok = false;
  for (let a = 0; a < actN[L]; a++) if (acc[act[L * 160 + a]]) { ok = true; break; }
  if (!ok) return false;
  for (let s = 0; s < S; s++) Bnext[s] = acc[s];
  for (let i = L - 1; i >= 0; i--) {
    const c = cells[i];
    const ab = i * 160;
    ops += actN[i] * 2;
    let cf = 0, ce = 0;
    for (let a = 0; a < actN[i]; a++) {
      const s = act[ab + a];
      const f = nF[s], e = nE[s];
      const okF = c !== 2 && f >= 0 && Bnext[f];
      const okE = c !== 1 && e >= 0 && Bnext[e];
      if (okF) cf = 1;
      if (okE) ce = 1;
      Bcur[s] = okF || okE ? 1 : 0;
    }
    canF[i] = cf; canE[i] = ce;
    if (!cf && !ce) return false;
    const t = Bnext; Bnext = Bcur; Bcur = t;
  }
  return true;
}

// Weighted line DP: fills marg[] with filled weight mass per cell. Returns total weight.
function lineFloat(line, cells, L, wf, we) {
  const { S, nE, nF, acc } = line;
  FF[0] = 1;
  act[0] = 0; actN[0] = 1;
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = base + S;
    let n = 0;
    const ab = i * 160, anb = ab + 160;
    const wfv = wf[i], wev = we[i];
    ops += actN[i] * 2;
    for (let a = 0; a < actN[i]; a++) {
      const s = act[ab + a];
      const v = FF[base + s];
      if (v === 0) continue;
      const e = nE[s];
      if (e >= 0 && wev !== 0) { if (!mark[e]) { mark[e] = 1; FF[nb + e] = 0; act[anb + n++] = e; } FF[nb + e] += v * wev; }
      const f = nF[s];
      if (f >= 0 && wfv !== 0) { if (!mark[f]) { mark[f] = 1; FF[nb + f] = 0; act[anb + n++] = f; } FF[nb + f] += v * wfv; }
    }
    for (let a = 0; a < n; a++) mark[act[anb + a]] = 0;
    actN[i + 1] = n;
    if (n === 0) return 0;
  }
  const last = L * S;
  let total = 0;
  for (let s = 0; s < S; s++) Bnext[s] = acc[s];
  for (let a = 0; a < actN[L]; a++) { const s = act[L * 160 + a]; total += FF[last + s] * acc[s]; }
  if (total === 0) return 0;
  for (let i = L - 1; i >= 0; i--) {
    const base = i * S, ab = i * 160;
    ops += actN[i] * 2;
    const wfv = wf[i], wev = we[i];
    let m = 0;
    for (let a = 0; a < actN[i]; a++) {
      const s = act[ab + a];
      const f = nF[s];
      if (f >= 0) m += FF[base + s] * wfv * Bnext[f];
    }
    marg[i] = m;
    for (let a = 0; a < actN[i]; a++) {
      const s = act[ab + a];
      const e = nE[s], f = nF[s];
      Bcur[s] = (e >= 0 ? wev * Bnext[e] : 0) + (f >= 0 ? wfv * Bnext[f] : 0);
    }
    const t = Bnext; Bnext = Bcur; Bcur = t;
  }
  return total;
}

// Enumerate a line's arrangements (at most cap). Returns array of Int8Array(L) values, or null if > cap.
function enumerateLine(line, cells, L, cap) {
  ops += L * line.S;
  const { S, nE, nF, acc } = line;
  act[0] = 0; actN[0] = 1;
  for (let i = 0; i < L; i++) {
    const c = cells[i];
    let n = 0;
    const ab = i * 160, anb = ab + 160;
    for (let a = 0; a < actN[i]; a++) {
      const s = act[ab + a];
      if (c !== 1) { const e = nE[s]; if (e >= 0 && !mark[e]) { mark[e] = 1; act[anb + n++] = e; } }
      if (c !== 2) { const f = nF[s]; if (f >= 0 && !mark[f]) { mark[f] = 1; act[anb + n++] = f; } }
    }
    for (let a = 0; a < n; a++) mark[act[anb + a]] = 0;
    actN[i + 1] = n;
    if (n === 0) return [];
  }
  for (let i = 0; i <= L; i++) for (let s = 0; s < S; s++) bwdSet[i * 160 + s] = 0;
  for (let s = 0; s < S; s++) bwdSet[L * 160 + s] = acc[s];
  for (let i = L - 1; i >= 0; i--) {
    const c = cells[i];
    const ab = i * 160;
    for (let a = 0; a < actN[i]; a++) {
      const s = act[ab + a];
      const f = nF[s], e = nE[s];
      if ((c !== 2 && f >= 0 && bwdSet[(i + 1) * 160 + f]) || (c !== 1 && e >= 0 && bwdSet[(i + 1) * 160 + e])) bwdSet[ab + s] = 1;
    }
  }
  if (!bwdSet[0]) return [];
  const out = [];
  const cur = new Int8Array(L);
  const rec = (i, s) => {
    if (out.length > cap) return;
    if (i === L) { out.push(cur.slice()); return; }
    const c = cells[i];
    const e = nE[s], f = nF[s];
    if (c !== 1 && e >= 0 && bwdSet[(i + 1) * 160 + e]) { cur[i] = 2; rec(i + 1, e); }
    if (c !== 2 && f >= 0 && bwdSet[(i + 1) * 160 + f]) { cur[i] = 1; rec(i + 1, f); }
  };
  rec(0, 0);
  return out.length > cap ? null : out;
}

// ---------- puzzle solver ----------
function solvePuzzle(W, H, rows, cols, budget, attemptStart) {
  const N = W * H;
  const rowLines = rows.map(buildLine);
  const colLines = cols.map(buildLine);
  const lc = new Int8Array(Math.max(W, H));
  const wf = new Float64Array(Math.max(W, H));
  const we = new Float64Array(Math.max(W, H));
  const startWork = ops;
  let attemptCap = budget;
  const over = () => ops - startWork > attemptCap || ops > OPS_GLOBAL;

  let failLine = null;
  const conflictCells = new Set();
  let backboneFixed = null;
  const reasonLine = new Int32Array(N);
  // Walk the deduction reasons from the failing line back to the backbone
  // cells that forced the contradiction.
  function collectConflict() {
    if (!failLine || !backboneFixed) return;
    const visited = new Set();
    const queue = [failLine.isRow ? failLine.idx : H + failLine.idx];
    while (queue.length > 0 && visited.size < 48) {
      const L = queue.pop();
      if (visited.has(L)) continue;
      visited.add(L);
      if (L < H) {
        for (let x = 0; x < W; x++) {
          const i = L * W + x;
          if (backboneFixed[i]) conflictCells.add(i);
          else if (reasonLine[i] >= 0) queue.push(reasonLine[i]);
        }
      } else {
        const x = L - H;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (backboneFixed[i]) conflictCells.add(i);
          else if (reasonLine[i] >= 0) queue.push(reasonLine[i]);
        }
      }
    }
  }
  function propagate(g, dirtyR, dirtyC) {
    for (let i = 0; i < N; i++) if (g[i] !== 0) reasonLine[i] = -1;
    const dR = dirtyR ?? new Uint8Array(H).fill(1);
    const dC = dirtyC ?? new Uint8Array(W).fill(1);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!dR[y]) continue;
        dR[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) { lc[x] = g[y * W + x]; if (lc[x] === 0) unk++; }
        if (unk === 0) continue;
        if (!lineBool(rowLines[y], lc, W)) { failLine = { isRow: true, idx: y }; return -1; }
        for (let x = 0; x < W; x++) {
          if (lc[x] !== 0) continue;
          if (!canF[x]) { g[y * W + x] = 2; reasonLine[y * W + x] = y; dC[x] = 1; more = true; }
          else if (!canE[x]) { g[y * W + x] = 1; reasonLine[y * W + x] = y; dC[x] = 1; more = true; }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!dC[x]) continue;
        dC[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) { lc[y] = g[y * W + x]; if (lc[y] === 0) unk++; }
        if (unk === 0) continue;
        if (!lineBool(colLines[x], lc, H)) { failLine = { isRow: false, idx: x }; return -1; }
        for (let y = 0; y < H; y++) {
          if (lc[y] !== 0) continue;
          if (!canF[y]) { g[y * W + x] = 2; reasonLine[y * W + x] = H + x; dR[y] = 1; more = true; }
          else if (!canE[y]) { g[y * W + x] = 1; reasonLine[y * W + x] = H + x; dR[y] = 1; more = true; }
        }
      }
    }
    for (let i = 0; i < N; i++) if (g[i] === 0) return 0;
    if (verify(g)) return 1;
    failLine = null;
    return -1;
  }

  function verify(g) {
    const same = (get, len, clue) => {
      let j = 0, run = 0;
      for (let i = 0; i < len; i++) {
        if (get(i) === 1) run++;
        else if (run > 0) { if (clue[j++] !== run) return false; run = 0; }
      }
      if (run > 0 && clue[j++] !== run) return false;
      return j === clue.length;
    };
    for (let y = 0; y < H; y++) if (!same((i) => g[y * W + i], W, rows[y])) return false;
    for (let x = 0; x < W; x++) if (!same((i) => g[i * W + x], H, cols[x])) return false;
    return true;
  }

  let bpDamp = 0.5;
  function bp(g, msgR, msgC, belief, rounds) {
    for (let r = 0; r < rounds; r++) {
      let maxChange = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const i = y * W + x, c = g[i];
          lc[x] = c;
          if (c === 1) { wf[x] = 1; we[x] = 0; }
          else if (c === 2) { wf[x] = 0; we[x] = 1; }
          else { const m = msgC[i]; wf[x] = m; we[x] = 1 - m; }
        }
        const tot = lineFloat(rowLines[y], lc, W, wf, we);
        if (tot === 0) return false;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (g[i] !== 0) continue;
          let m = marg[x] / tot;
          if (m < 1e-12) m = 1e-12; else if (m > 1 - 1e-12) m = 1 - 1e-12;
          const prior = msgC[i];
          const o = (m / (1 - m)) / (prior / (1 - prior));
          const damped = msgR[i] * bpDamp + (o / (1 + o)) * (1 - bpDamp);
          const ch = Math.abs(damped - msgR[i]);
          if (ch > maxChange) maxChange = ch;
          msgR[i] = damped;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          const i = y * W + x, c = g[i];
          lc[y] = c;
          if (c === 1) { wf[y] = 1; we[y] = 0; }
          else if (c === 2) { wf[y] = 0; we[y] = 1; }
          else { const m = msgR[i]; wf[y] = m; we[y] = 1 - m; }
        }
        const tot = lineFloat(colLines[x], lc, H, wf, we);
        if (tot === 0) return false;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (g[i] !== 0) continue;
          let m = marg[y] / tot;
          if (m < 1e-12) m = 1e-12; else if (m > 1 - 1e-12) m = 1 - 1e-12;
          const prior = msgR[i];
          const o = (m / (1 - m)) / (prior / (1 - prior));
          const damped = msgC[i] * bpDamp + (o / (1 + o)) * (1 - bpDamp);
          const ch = Math.abs(damped - msgC[i]);
          if (ch > maxChange) maxChange = ch;
          msgC[i] = damped;
        }
      }
      if (maxChange < 1e-4) break;
    }
    for (let i = 0; i < N; i++) {
      if (g[i] === 1) belief[i] = 1;
      else if (g[i] === 2) belief[i] = 0;
      else {
        const a = msgR[i] * msgC[i], b = (1 - msgR[i]) * (1 - msgC[i]);
        belief[i] = a / (a + b);
      }
    }
    return true;
  }

  // Arrangement counts per line (exact counting DP). Fills rowArr/colArr.
  const rowArr = new Float64Array(H);
  const colArr = new Float64Array(W);
  // Arrangement count capped at COUNT_CAP+1 (forward counting DP only).
  const COUNT_CAP = 4096;
  const cntA = new Float64Array(160);
  const cntB = new Float64Array(160);
  function countArr(line, cells, L) {
    const { S, nE, nF, acc } = line;
    for (let s = 0; s < S; s++) cntA[s] = 0;
    cntA[0] = 1;
    let cur = cntA, nxt = cntB;
    act[0] = 0; actN[0] = 1;
    for (let i = 0; i < L; i++) {
      const c = cells[i];
      let n = 0;
      const ab = i * 160, anb = ab + 160;
      ops += actN[i];
      for (let a = 0; a < actN[i]; a++) {
        const st = act[ab + a];
        const v = cur[st];
        if (v === 0) continue;
        if (c !== 1) { const e = nE[st]; if (e >= 0) { if (!mark[e]) { mark[e] = 1; nxt[e] = 0; act[anb + n++] = e; } nxt[e] = Math.min(COUNT_CAP + 1, nxt[e] + v); } }
        if (c !== 2) { const f = nF[st]; if (f >= 0) { if (!mark[f]) { mark[f] = 1; nxt[f] = 0; act[anb + n++] = f; } nxt[f] = Math.min(COUNT_CAP + 1, nxt[f] + v); } }
      }
      for (let a = 0; a < n; a++) mark[act[anb + a]] = 0;
      actN[i + 1] = n;
      if (n === 0) return 0;
      const t = cur; cur = nxt; nxt = t;
    }
    let total = 0;
    for (let a = 0; a < actN[L]; a++) { const st = act[L * 160 + a]; if (acc[st]) total = Math.min(COUNT_CAP + 1, total + cur[st]); }
    return total;
  }
  function countLines(g) {
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) { const c = g[y * W + x]; lc[x] = c; if (c === 0) unk++; }
      rowArr[y] = unk === 0 ? 1 : countArr(rowLines[y], lc, W);
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) { const c = g[y * W + x]; lc[y] = c; if (c === 0) unk++; }
      colArr[x] = unk === 0 ? 1 : countArr(colLines[x], lc, H);
    }
  }

  // Probing: candidates in lines with fewest arrangements. Fixes proven cells in g. Returns 1/0/-1.
  function probe(g, maxProbes, compRoot, find, maxArr) {
    let probes = 0;
    for (let moved = true; moved;) {
      moved = false;
      countLines(g);
      const cand = [];
      for (let i = 0; i < N; i++) if (g[i] === 0 && (compRoot === undefined || find(i) === compRoot)) cand.push(i);
      cand.sort((a, b) => {
        const sa = Math.min(rowArr[(a / W) | 0], colArr[a % W]);
        const sb = Math.min(rowArr[(b / W) | 0], colArr[b % W]);
        return sa - sb || a - b;
      });
      for (const cell of cand) {
        if (probes >= maxProbes || over()) return 0;
        if (g[cell] !== 0) continue;
        if (maxArr !== undefined && Math.min(rowArr[(cell / W) | 0], colArr[cell % W]) > maxArr) continue;
        probes++;
        const trial = (v) => {
          const t = g.slice();
          t[cell] = v;
          const dR = new Uint8Array(H), dC = new Uint8Array(W);
          dR[(cell / W) | 0] = 1; dC[cell % W] = 1;
          return { t, st: propagate(t, dR, dC) };
        };
        const a = trial(1), b = trial(2);
        if (a.st === 1) { g.set(a.t); return 1; }
        if (b.st === 1) { g.set(b.t); return 1; }
        if (a.st === -1 && b.st === -1) return -1;
        if (a.st === -1) { g.set(b.t); moved = true; }
        else if (b.st === -1) { g.set(a.t); moved = true; }
        else {
          let changed = false;
          for (let i = 0; i < N; i++) {
            if (g[i] === 0 && a.t[i] !== 0 && a.t[i] === b.t[i]) { g[i] = a.t[i]; changed = true; }
          }
          if (changed) {
            const st = propagate(g);
            if (st !== 0) return st;
            moved = true;
          }
        }
        if (moved) break;
      }
    }
    return 0;
  }


  const countUnk = (g) => { let u = 0; for (let i = 0; i < N; i++) if (g[i] === 0) u++; return u; };

  // Line-arrangement probing closure: trial every arrangement of each low-arrangement
  // line with propagation, prune contradictions, fix cells all survivors agree on.
  // Repeats to a fixpoint. Returns 1 solved / 0 stuck / -1 contradiction.
  function lineProbeClosure(g, maxArr, maxRounds, compRoot, find) {
    for (let round = 0; round < maxRounds; round++) {
      if (over()) return 0;
      countLines(g);
      const lines = [];
      for (let y = 0; y < H; y++) if (rowArr[y] >= 2 && rowArr[y] <= maxArr) lines.push({ isRow: true, idx: y, arr: rowArr[y] });
      for (let x = 0; x < W; x++) if (colArr[x] >= 2 && colArr[x] <= maxArr) lines.push({ isRow: false, idx: x, arr: colArr[x] });
      lines.sort((a, b) => a.arr - b.arr || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
      let changed = false;
      for (const ln of lines) {
        if (over()) return 0;
        const L = ln.isRow ? W : H;
        const cellsIdx = [];
        let inComp = compRoot === undefined, hasUnk = false;
        for (let i = 0; i < L; i++) {
          const id = ln.isRow ? ln.idx * W + i : i * W + ln.idx;
          cellsIdx.push(id);
          if (g[id] === 0) { hasUnk = true; if (compRoot !== undefined && find(id) === compRoot) inComp = true; }
        }
        if (!hasUnk || !inComp) continue;
        for (let i = 0; i < L; i++) lc[i] = g[cellsIdx[i]];
        const arrs = enumerateLine(ln.isRow ? rowLines[ln.idx] : colLines[ln.idx], lc, L, maxArr);
        if (!arrs || arrs.length === 0) continue;
        const survivors = [];
        for (const a of arrs) {
          const t = g.slice();
          const dR = new Uint8Array(H), dC = new Uint8Array(W);
          for (let i = 0; i < L; i++) { const id = cellsIdx[i]; if (t[id] === 0) { t[id] = a[i]; dR[(id / W) | 0] = 1; dC[id % W] = 1; } }
          const st = propagate(t, dR, dC);
          if (st === 1) { g.set(t); return 1; }
          if (st === 0) survivors.push(t);
        }
        if (survivors.length === 0) return -1;
        let fixed = false;
        for (let i = 0; i < N; i++) {
          if (g[i] !== 0) continue;
          const v = survivors[0][i];
          if (v === 0) continue;
          let agree = true;
          for (let k = 1; k < survivors.length; k++) if (survivors[k][i] !== v) { agree = false; break; }
          if (agree) { g[i] = v; fixed = true; }
        }
        if (fixed) {
          const st = propagate(g);
          if (st !== 0) return st;
          changed = true;
          break;
        }
      }
      if (!changed) return 0;
    }
    return 0;
  }

  // Full cell probing closure (fully probing): trial both values of unknown cells
  // (fewest-arrangement lines first), fix proven and agreement cells, sweep to fixpoint.
  // twoLevel deepens each trial with a line-probing closure. Returns 1/0/-1.
  function cellProbeClosure(g, maxSweeps, compRoot, find, twoLevel, maxProbes) {
    let probes = 0;
    for (let sweep = 0; sweep < maxSweeps; sweep++) {
      if (over()) return 0;
      countLines(g);
      const cand = [];
      for (let i = 0; i < N; i++) if (g[i] === 0 && (compRoot === undefined || find(i) === compRoot)) cand.push(i);
      cand.sort((a, b) => {
        const sa = Math.min(rowArr[(a / W) | 0], colArr[a % W]);
        const sb = Math.min(rowArr[(b / W) | 0], colArr[b % W]);
        return sa - sb || a - b;
      });
      let moved = false;
      for (const cell of cand) {
        if (over() || probes >= maxProbes) return 0;
        if (g[cell] !== 0) continue;
        probes++;
        const trial = (v) => {
          const t = g.slice();
          t[cell] = v;
          const dR = new Uint8Array(H), dC = new Uint8Array(W);
          dR[(cell / W) | 0] = 1; dC[cell % W] = 1;
          let st = propagate(t, dR, dC);
          if (st === 0 && twoLevel) st = lineProbeClosure(t, 4, 2, compRoot, find);
          let settled = 0;
          if (st === 0) for (let i = 0; i < N; i++) if (g[i] === 0 && t[i] !== 0) settled++;
          return { t, st, settled };
        };
        const a = trial(1), b = trial(2);
        if (a.st === 1) { g.set(a.t); return 1; }
        if (b.st === 1) { g.set(b.t); return 1; }
        if (a.st === -1 && b.st === -1) return -1;
        if (a.st === -1) { g.set(b.t); moved = true; break; }
        if (b.st === -1) { g.set(a.t); moved = true; break; }
        let changed = false;
        for (let i = 0; i < N; i++) {
          if (g[i] === 0 && a.t[i] !== 0 && a.t[i] === b.t[i]) { g[i] = a.t[i]; changed = true; }
        }
        if (changed) {
          const st = propagate(g);
          if (st !== 0) return st;
          moved = true;
          break;
        }
      }
      if (!moved) return 0;
    }
    return 0;
  }

  // Smallest connected component of unknown cells (union via rows/cols). Returns root id per cell + smallest root.
  const parent = new Int32Array(N);
  function components(g) {
    for (let i = 0; i < N; i++) parent[i] = i;
    const find = (a) => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
    const union = (a, b) => { a = find(a); b = find(b); if (a !== b) parent[a] = b; };
    for (let y = 0; y < H; y++) {
      let first = -1;
      for (let x = 0; x < W; x++) { const i = y * W + x; if (g[i] === 0) { if (first < 0) first = i; else union(first, i); } }
    }
    for (let x = 0; x < W; x++) {
      let first = -1;
      for (let y = 0; y < H; y++) { const i = y * W + x; if (g[i] === 0) { if (first < 0) first = i; else union(first, i); } }
    }
    const size = new Int32Array(N);
    for (let i = 0; i < N; i++) if (g[i] === 0) size[find(i)]++;
    let bestRoot = -1, bestSize = Infinity;
    for (let i = 0; i < N; i++) if (size[i] > 0 && size[i] < bestSize) { bestSize = size[i]; bestRoot = i; }
    return { find, bestRoot, bestSize };
  }

  function makeBatch(g, belief, att) {
    const conf = [];
    for (let i = 0; i < N; i++) {
      if (g[i] !== 0) continue;
      const b = belief[i];
      if (b >= att.confHi || b <= 1 - att.confHi) conf.push(i);
    }
    conf.sort((a, b) => Math.abs(belief[b] - 0.5) - Math.abs(belief[a] - 0.5) || a - b);
    return conf.slice(0, att.batchCap);
  }

  // Adaptive decimation batch: the K most confident unknown cells, any confidence.
  function makeBatchTopK(g, belief, K) {
    const conf = [];
    for (let i = 0; i < N; i++) if (g[i] === 0) conf.push(i);
    conf.sort((a, b) => Math.abs(belief[b] - 0.5) - Math.abs(belief[a] - 0.5) || a - b);
    return conf.slice(0, K);
  }

  // VSIDS-lite state shared across DFS restarts within this puzzle:
  // activity bumped on conflicts, phase = last value tried per cell.
  const vsidsAct = new Float64Array(N);
  const vsidsPhase = new Int8Array(N);
  let vsidsInc = 1;
  function bumpConflict(g) {
    if (!failLine) return;
    if (failLine.isRow) {
      for (let x = 0; x < W; x++) { const i = failLine.idx * W + x; if (g[i] !== 0) vsidsAct[i] += vsidsInc; }
    } else {
      for (let y = 0; y < H; y++) { const i = y * W + failLine.idx; if (g[i] !== 0) vsidsAct[i] += vsidsInc; }
    }
    vsidsInc *= 1.0526;
    if (vsidsInc > 1e90) { for (let i = 0; i < N; i++) vsidsAct[i] *= 1e-90; vsidsInc *= 1e-90; }
  }

  // Exact DFS finisher: BP batches + probing + line branching. Returns {grid, solved, exhausted}.
  function exactDFS(g0, msgR0, msgC0, att) {
    let conflicts = 0;
    let bestNode = g0.slice();
    let bestNodeUnk = countUnk(g0);
    let rngState = (att.seed >>> 0) || 1;
    const rng = () => { rngState |= 0; rngState = (rngState + 0x6D2B79F5) | 0; let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const beliefL = new Float64Array(N);
    function prep(g, msgR, msgC, batch, bi, beliefIn, depth) {
      {
        const u = countUnk(g);
        if (u < bestNodeUnk) { bestNodeUnk = u; bestNode = g.slice(); }
      }
      let bt = batch, bidx = bi;
      while (bt && bidx < bt.length && g[bt[bidx]] !== 0) bidx++;
      if (bt && bidx < bt.length) {
        const cell = bt[bidx];
        const pref = beliefIn[cell] >= 0.5 ? 1 : 2;
        return { g, msgR, msgC, belief: beliefIn, batch: bt, bi: bidx, kind: 0, cell, vals: [pref, 3 - pref], next: 0, depth };
      }
      // Shallow probing closures: decisive near the core entry, too costly deep.
      if (depth <= 2) {
        const comp0 = components(g);
        if (comp0.bestRoot < 0) return { solvedGrid: g };
        const unk0 = countUnk(g);
        let st = lineProbeClosure(g, 8, 3, comp0.bestRoot, comp0.find);
        if (st === 1) return { solvedGrid: g };
        if (st === -1) { collectConflict(); bumpConflict(g); conflicts++; return null; }
        if (comp0.bestSize <= 700) {
          st = cellProbeClosure(g, 2, comp0.bestRoot, comp0.find, false, 120);
          if (st === 1) return { solvedGrid: g };
          if (st === -1) { collectConflict(); bumpConflict(g); conflicts++; return null; }
        }
        if (countUnk(g) < unk0) return prep(g, msgR, msgC, null, 0, beliefIn, depth);
      }
      const comp = components(g);
      if (comp.bestRoot < 0) return { solvedGrid: g };
      // Near the leaves probing is decisive and cheap: run it on small grids.
      if (depth > 2 && countUnk(g) <= 300) {
        const unk0 = countUnk(g);
        let st = lineProbeClosure(g, 8, 2, comp.bestRoot, comp.find);
        if (st === 1) return { solvedGrid: g };
        if (st === -1) { collectConflict(); bumpConflict(g); conflicts++; return null; }
        st = cellProbeClosure(g, 2, comp.bestRoot, comp.find, false, 60);
        if (st === 1) return { solvedGrid: g };
        if (st === -1) { collectConflict(); bumpConflict(g); conflicts++; return null; }
        if (countUnk(g) < unk0) return prep(g, msgR, msgC, null, 0, beliefIn, depth);
      }
      // Belief: BP is costly per node; refresh rarely, order arrangements by a
      // cheap line-local posterior computed from the inherited belief.
      let b = beliefIn;
      if (!b || depth % 12 === 0) {
        if (!bp(g, msgR, msgC, beliefL, 2)) { collectConflict(); bumpConflict(g); conflicts++; return null; }
        b = beliefL.slice();
      }
      // Branching line: fewest arrangements (capped count) in the component.
      let bestLine = -1, bestIsRow = true, bestArr = Infinity;
      for (let y = 0; y < H; y++) {
        let u = 0, inComp = false;
        for (let x = 0; x < W; x++) { const i = y * W + x; lc[x] = g[i]; if (g[i] === 0) { u++; if (comp.find(i) === comp.bestRoot) inComp = true; } }
        if (!inComp || u < 2) continue;
        const a = countArr(rowLines[y], lc, W);
        if (a >= 2 && a < bestArr) { bestArr = a; bestLine = y; bestIsRow = true; }
      }
      for (let x = 0; x < W; x++) {
        let u = 0, inComp = false;
        for (let y = 0; y < H; y++) { const i = y * W + x; lc[y] = g[i]; if (g[i] === 0) { u++; if (comp.find(i) === comp.bestRoot) inComp = true; } }
        if (!inComp || u < 2) continue;
        const a = countArr(colLines[x], lc, H);
        if (a >= 2 && a < bestArr) { bestArr = a; bestLine = x; bestIsRow = false; }
      }
      if (bestLine < 0) return { solvedGrid: g };
      const L = bestIsRow ? W : H;
      const cellsIdx = [];
      for (let i = 0; i < L; i++) cellsIdx.push(bestIsRow ? bestLine * W + i : i * W + bestLine);
      for (let i = 0; i < L; i++) lc[i] = g[cellsIdx[i]];
      const lineObj = bestIsRow ? rowLines[bestLine] : colLines[bestLine];
      const arrs0 = enumerateLine(lineObj, lc, L, 24);
      if (arrs0 && arrs0.length > 0) {
        if (arrs0.length === 1) {
          for (let i = 0; i < L; i++) if (g[cellsIdx[i]] === 0) g[cellsIdx[i]] = arrs0[0][i];
          const st = propagate(g);
          if (st === 1) return { solvedGrid: g };
          if (st === -1) { collectConflict(); bumpConflict(g); conflicts++; return null; }
          return prep(g, msgR, msgC, null, 0, b, depth);
        }
        for (let i = 0; i < L; i++) {
          const c = lc[i];
          if (c === 1) { wf[i] = 1; we[i] = 0; }
          else if (c === 2) { wf[i] = 0; we[i] = 1; }
          else { const bl = b[cellsIdx[i]]; wf[i] = bl; we[i] = 1 - bl; }
        }
        const totL = lineFloat(lineObj, lc, L, wf, we);
        const post = new Float64Array(L);
        for (let i = 0; i < L; i++) post[i] = totL > 0 ? marg[i] / totL : b[cellsIdx[i]];
        const scored = arrs0.map((a) => {
          let sc = 0;
          for (let i = 0; i < L; i++) {
            if (lc[i] !== 0) continue;
            const bl = Math.min(1 - 1e-9, Math.max(1e-9, post[i]));
            sc += a[i] === 1 ? Math.log(bl) : Math.log(1 - bl);
            const ph = vsidsPhase[cellsIdx[i]];
            if (ph !== 0) sc += ph === a[i] ? 0.6 : -0.6;
          }
          return { a, s: sc + att.noise * (rng() - 0.5) };
        });
        scored.sort((p, q) => q.s - p.s);
        let arrs = scored.map((x) => x.a);
        // Arrangement probing: prune contradictions, fix agreements, order
        // survivors by how much each settles (stronger than BP ordering).
        {
          const survivors = [];
          for (const a of arrs) {
            const child = g.slice();
            const dR = new Uint8Array(H), dC = new Uint8Array(W);
            for (let i = 0; i < L; i++) {
              const idx = cellsIdx[i];
              if (child[idx] === 0) { child[idx] = a[i]; dR[(idx / W) | 0] = 1; dC[idx % W] = 1; }
            }
            const st2 = propagate(child, dR, dC);
            if (st2 === 1) return { solvedGrid: child };
            if (st2 === 0) {
              let settled = 0;
              for (let i = 0; i < N; i++) if (g[i] === 0 && child[i] !== 0) settled++;
              survivors.push({ a, child, settled });
            }
          }
          survivors.sort((p, q) => q.settled - p.settled);
          if (survivors.length === 0) { collectConflict(); bumpConflict(g); conflicts++; return null; }
          if (survivors.length === 1) {
            g.set(survivors[0].child);
            return prep(g, msgR, msgC, null, 0, b, depth);
          }
          let changed = false;
          for (let i = 0; i < N; i++) {
            if (g[i] !== 0) continue;
            const v = survivors[0].child[i];
            if (v === 0) continue;
            let agree = true;
            for (let k = 1; k < survivors.length; k++) if (survivors[k].child[i] !== v) { agree = false; break; }
            if (agree) { g[i] = v; changed = true; }
          }
          if (changed) {
            const st3 = propagate(g);
            if (st3 === 1) return { solvedGrid: g };
            if (st3 === -1) { collectConflict(); bumpConflict(g); conflicts++; return null; }
            return prep(g, msgR, msgC, null, 0, b, depth);
          }
          arrs = survivors.map((x) => x.a);
        }
        return { g, msgR, msgC, belief: b, batch: null, bi: 0, kind: 1, cellsIdx, arrs, next: 0, depth };
      }
      // Wide line: branch on the highest-activity cell (VSIDS) when conflicts
      // have marked one; otherwise strong-branch on the line's cells.
      {
        let vCell = -1, vAct = 0;
        for (let i = 0; i < N; i++) {
          if (g[i] === 0 && comp.find(i) === comp.bestRoot && vsidsAct[i] > vAct) { vAct = vsidsAct[i]; vCell = i; }
        }
        if (vCell >= 0) {
          const pref = vsidsPhase[vCell] !== 0 ? vsidsPhase[vCell] : (b[vCell] >= 0.5 ? 1 : 2);
          return { g, msgR, msgC, belief: b, batch: null, bi: 0, kind: 0, cell: vCell, vals: [pref, 3 - pref], next: 0, depth };
        }
      }
      // Wide line: strong-branch on its cells (single-level trials).
      const cand = [];
      for (let i = 0; i < L; i++) { const idx = cellsIdx[i]; if (g[idx] === 0 && comp.find(idx) === comp.bestRoot) cand.push(idx); }
      if (att.noise > 0) {
        const m = Math.min(16, cand.length);
        for (let i = 0; i < m; i++) { const j = (rng() * m) | 0; const t = cand[i]; cand[i] = cand[j]; cand[j] = t; }
      }
      const trial = (cell, v) => {
        const t = g.slice();
        t[cell] = v;
        const dR = new Uint8Array(H), dC = new Uint8Array(W);
        dR[(cell / W) | 0] = 1; dC[cell % W] = 1;
        const st = propagate(t, dR, dC);
        let settled = 0;
        if (st === 0) for (let i = 0; i < N; i++) if (g[i] === 0 && t[i] !== 0) settled++;
        return { t, st, settled };
      };
      let bestCell = -1, bestGain = -1;
      for (const cell of cand.slice(0, 5)) {
        if (over()) break;
        const a = trial(cell, 1), bb = trial(cell, 2);
        if (a.st === 1) return { solvedGrid: a.t };
        if (bb.st === 1) return { solvedGrid: bb.t };
        if (a.st === -1 && bb.st === -1) { collectConflict(); bumpConflict(g); conflicts++; return null; }
        if (a.st === -1) { g.set(bb.t); return prep(g, msgR, msgC, null, 0, b, depth); }
        if (bb.st === -1) { g.set(a.t); return prep(g, msgR, msgC, null, 0, b, depth); }
        let agreeChanged = false;
        for (let i = 0; i < N; i++) {
          if (g[i] === 0 && a.t[i] !== 0 && a.t[i] === bb.t[i]) { g[i] = a.t[i]; agreeChanged = true; }
        }
        if (agreeChanged) {
          const st2 = propagate(g);
          if (st2 === 1) return { solvedGrid: g };
          if (st2 === -1) { collectConflict(); bumpConflict(g); conflicts++; return null; }
          return prep(g, msgR, msgC, null, 0, b, depth);
        }
        const gain = Math.min(a.settled, bb.settled) * 1000 + a.settled + bb.settled;
        if (gain > bestGain) { bestGain = gain; bestCell = cell; }
      }
      if (bestCell >= 0) {
        const pref = vsidsPhase[bestCell] !== 0 ? vsidsPhase[bestCell] : (b[bestCell] >= 0.5 ? 1 : 2);
        return { g, msgR, msgC, belief: b, batch: null, bi: 0, kind: 0, cell: bestCell, vals: [pref, 3 - pref], next: 0, depth };
      }
      // Fallback: branch on a BP batch inside the component.
      const bt2 = makeBatchTopK(g, b, 24).filter((i) => comp.find(i) === comp.bestRoot);
      if (bt2.length > 0) {
        const cell = bt2[0];
        const pref = b[cell] >= 0.5 ? 1 : 2;
        return { g, msgR, msgC, belief: b, batch: bt2, bi: 0, kind: 0, cell, vals: [pref, 3 - pref], next: 0, depth };
      }
      return { solvedGrid: g };
    }
    {
      let st = lineProbeClosure(g0, 12, 5, undefined, undefined);
      if (st === 1) return { grid: g0, solved: true, exhausted: true, bestGrid: g0, bestUnk: 0 };
      if (st === -1) { collectConflict(); return { solved: false, exhausted: true, bestGrid: bestNode, bestUnk: bestNodeUnk }; }
      if (countUnk(g0) <= 650) {
        st = cellProbeClosure(g0, 3, undefined, undefined, false, 100000);
        if (st === 1) return { grid: g0, solved: true, exhausted: true, bestGrid: g0, bestUnk: 0 };
        if (st === -1) { collectConflict(); return { solved: false, exhausted: true, bestGrid: bestNode, bestUnk: bestNodeUnk }; }
      }
    }
    const rf = prep(g0, msgR0, msgC0, null, 0, null, 0);
    if (!rf) return { solved: false, exhausted: true, bestGrid: bestNode, bestUnk: bestNodeUnk };
    if (rf.solvedGrid) return { grid: rf.solvedGrid, solved: true, exhausted: true, bestGrid: rf.solvedGrid, bestUnk: 0 };
    rf.disc = 0;
    const stack = [rf];
    while (stack.length > 0) {
      if (over() || conflicts > (att.conflictCap ?? Infinity)) return { solved: false, exhausted: false, bestGrid: bestNode, bestUnk: bestNodeUnk };
      const fr = stack[stack.length - 1];
      const maxNext = fr.kind === 0 ? 2 : fr.arrs.length;
      if (fr.next >= maxNext) { stack.pop(); continue; }
      const child = fr.g.slice();
      const dR = new Uint8Array(H), dC = new Uint8Array(W);
      const choiceIdx = fr.next;
      const childDisc = (fr.disc ?? 0) + (choiceIdx === 0 ? 0 : 1);
      if (childDisc > (att.maxDisc ?? Infinity)) { fr.next++; continue; }
      if (fr.kind === 0) {
        child[fr.cell] = fr.vals[fr.next++];
        dR[(fr.cell / W) | 0] = 1; dC[fr.cell % W] = 1;
      } else {
        const a = fr.arrs[fr.next++];
        for (let i = 0; i < fr.cellsIdx.length; i++) {
          const idx = fr.cellsIdx[i];
          if (child[idx] === 0) {
            child[idx] = a[i];
            dR[(idx / W) | 0] = 1; dC[idx % W] = 1;
          }
        }
      }
      if (fr.kind === 0) vsidsPhase[fr.cell] = child[fr.cell];
      else for (let i = 0; i < fr.cellsIdx.length; i++) { const idx = fr.cellsIdx[i]; if (fr.g[idx] === 0) vsidsPhase[idx] = child[idx]; }
      const st = propagate(child, dR, dC);
      if (st === -1) { collectConflict(); bumpConflict(child); conflicts++; continue; }
      if (st === 1) return { grid: child, solved: true, exhausted: true, bestGrid: child, bestUnk: 0 };
      const nf = prep(child, fr.msgR.slice(), fr.msgC.slice(), fr.batch, fr.bi + 1, fr.belief, fr.depth + 1);
      if (!nf) continue;
      if (nf.solvedGrid) return { grid: nf.solvedGrid, solved: true, exhausted: true, bestGrid: nf.solvedGrid, bestUnk: 0 };
      nf.disc = childDisc;
      stack.push(nf);
    }
    return { solved: false, exhausted: true, bestGrid: bestNode, bestUnk: bestNodeUnk };
  }

  // Min-plus line repair: arrangement minimizing flips vs cur, tie-broken by belief agreement.
  const dpPrev = new Float64Array(160);
  const dpCur = new Float64Array(160);
  const prevSt = new Int16Array(72 * 160);
  const arrOut = new Int8Array(72);
  function lineRepair(line, cur, L, beliefLine) {
    ops += L * line.S;
    const { S, nE, nF, acc } = line;
    for (let s = 0; s < S; s++) dpPrev[s] = Infinity;
    dpPrev[0] = 0;
    for (let i = 0; i < L; i++) {
      for (let s = 0; s < S; s++) dpCur[s] = Infinity;
      const cF = (cur[i] === 2 ? 1 : 0) - 0.001 * beliefLine[i];
      const cE = (cur[i] === 1 ? 1 : 0) - 0.001 * (1 - beliefLine[i]);
      for (let s = 0; s < S; s++) {
        const v = dpPrev[s];
        if (v === Infinity) continue;
        const e = nE[s];
        if (e >= 0 && v + cE < dpCur[e]) { dpCur[e] = v + cE; prevSt[(i + 1) * 160 + e] = s; }
        const f = nF[s];
        if (f >= 0 && v + cF < dpCur[f]) { dpCur[f] = v + cF; prevSt[(i + 1) * 160 + f] = s; }
      }
      dpPrev.set(dpCur.subarray(0, S));
    }
    let best = -1, bestV = Infinity;
    for (let s = 0; s < S; s++) if (acc[s] && dpPrev[s] < bestV) { bestV = dpPrev[s]; best = s; }
    let flips = 0;
    let s = best;
    for (let i = L - 1; i >= 0; i--) {
      const p = prevSt[(i + 1) * 160 + s];
      const v = nF[p] === s ? 1 : 2;
      arrOut[i] = v;
      if (v !== cur[i]) flips++;
      s = p;
    }
    return flips;
  }

  // Local search: alternating min-flip line repairs with seeded perturbations and restarts.
  // Iterated local search: min-flip line repairs with best-of-sampled moves,
  // focused perturbations from the best grid found, occasional fresh restarts.
  // Returns {grid, total} (total 0 = solved) or null.
  function localSearch(att, seedGrid) {
    let rngState = att.seed >>> 0 || 1;
    const rng = () => { rngState |= 0; rngState = (rngState + 0x6D2B79F5) | 0; let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const beliefL = new Float64Array(N);
    const mR = new Float64Array(N).fill(0.5), mC = new Float64Array(N).fill(0.5);
    const seed = seedGrid ?? root;
    if (!bp(seed, mR, mC, beliefL, 40)) return null;
    const g = new Int8Array(N);
    const rowCost = new Int32Array(H), colCost = new Int32Array(W);
    const beliefLine = new Float64Array(Math.max(W, H));
    const lineCur = new Int8Array(Math.max(W, H));
    let total = 0;
    const costRow = (y) => {
      for (let x = 0; x < W; x++) { lineCur[x] = g[y * W + x]; beliefLine[x] = beliefL[y * W + x]; }
      return lineRepair(rowLines[y], lineCur, W, beliefLine);
    };
    const costCol = (x) => {
      for (let y = 0; y < H; y++) { lineCur[y] = g[y * W + x]; beliefLine[y] = beliefL[y * W + x]; }
      return lineRepair(colLines[x], lineCur, H, beliefLine);
    };
    const computeCosts = () => {
      total = 0;
      for (let y = 0; y < H; y++) { rowCost[y] = costRow(y); total += rowCost[y]; }
      for (let x = 0; x < W; x++) { colCost[x] = costCol(x); total += colCost[x]; }
    };
    // Flip one cell, updating total; returns nothing (flip again to undo).
    const flipCell = (i) => {
      const y = (i / W) | 0, x = i % W;
      total -= rowCost[y] + colCost[x];
      g[i] = 3 - g[i];
      rowCost[y] = costRow(y);
      colCost[x] = costCol(x);
      total += rowCost[y] + colCost[x];
    };
    // Apply a line's min-flip repair; returns flipped cell indices (flip them back to undo).
    const applyRepair = (isRow, idx) => {
      const flipped = [];
      if (isRow) {
        for (let x = 0; x < W; x++) { lineCur[x] = g[idx * W + x]; beliefLine[x] = beliefL[idx * W + x]; }
        lineRepair(rowLines[idx], lineCur, W, beliefLine);
        const arr = arrOut.slice(0, W);
        total -= rowCost[idx];
        for (let x = 0; x < W; x++) {
          const i = idx * W + x;
          if (arr[x] !== g[i] && root[i] === 0) { g[i] = arr[x]; flipped.push(i); }
        }
        rowCost[idx] = costRow(idx);
        total += rowCost[idx];
        for (const i of flipped) { const x = i % W; total -= colCost[x]; colCost[x] = costCol(x); total += colCost[x]; }
      } else {
        for (let y = 0; y < H; y++) { lineCur[y] = g[y * W + idx]; beliefLine[y] = beliefL[y * W + idx]; }
        lineRepair(colLines[idx], lineCur, H, beliefLine);
        const arr = arrOut.slice(0, H);
        total -= colCost[idx];
        for (let y = 0; y < H; y++) {
          const i = y * W + idx;
          if (arr[y] !== g[i] && root[i] === 0) { g[i] = arr[y]; flipped.push(i); }
        }
        colCost[idx] = costCol(idx);
        total += colCost[idx];
        for (const i of flipped) { const y = (i / W) | 0; total -= rowCost[y]; rowCost[y] = costRow(y); total += rowCost[y]; }
      }
      return flipped;
    };
    const undoFlips = (flipped) => { for (const i of flipped) flipCell(i); };
    const violatedLines = () => {
      const v = [];
      for (let y = 0; y < H; y++) if (rowCost[y] > 0) v.push({ isRow: true, idx: y, c: rowCost[y] });
      for (let x = 0; x < W; x++) if (colCost[x] > 0) v.push({ isRow: false, idx: x, c: colCost[x] });
      return v;
    };
    const descent = () => {
      for (let step = 0; step < 4000; step++) {
        if (total === 0) return true;
        if ((step & 31) === 0 && over()) return false;
        const v = violatedLines();
        if (v.length === 0) return verify(g);
        v.sort((a, b) => b.c - a.c);
        const cand = v.slice(0, 4);
        for (let k = 0; k < 2 && v.length > 4; k++) cand.push(v[4 + ((rng() * (v.length - 4)) | 0)]);
        let bestMove = null, bestTotalAfter = Infinity;
        for (const mv of cand) {
          const flipped = applyRepair(mv.isRow, mv.idx);
          if (total < bestTotalAfter) { bestTotalAfter = total; bestMove = { mv, flipped }; }
          undoFlips(flipped);
          if (total === 0) return verify(g);
        }
        if (bestMove && bestTotalAfter < total) {
          applyRepair(bestMove.mv.isRow, bestMove.mv.idx);
        } else if (total <= 12) {
          // Endgame: exhaustive single flips in violated lines, then pair
          // moves (one flip + one line repair) to escape shallow minima.
          const cells = [];
          const seen = new Set();
          for (const mv of v) {
            if (mv.isRow) { for (let x = 0; x < W; x++) { const i = mv.idx * W + x; if (root[i] === 0 && !seen.has(i)) { seen.add(i); cells.push(i); } } }
            else { for (let y = 0; y < H; y++) { const i = y * W + mv.idx; if (root[i] === 0 && !seen.has(i)) { seen.add(i); cells.push(i); } } }
          }
          let moved = false;
          for (const i of cells) {
            flipCell(i);
            if (total === 0) return verify(g);
            if (total < bestTotalAfter) { bestTotalAfter = total; moved = true; break; }
            flipCell(i);
          }
          if (moved) continue;
          let pairDone = false;
          const baseTotal = total;
          for (let ci = 0; ci < cells.length && !pairDone; ci++) {
            const i = cells[ci];
            flipCell(i);
            if (total === 0) return verify(g);
            const v2 = violatedLines();
            v2.sort((a, b) => b.c - a.c);
            for (const mv of v2.slice(0, 4)) {
              const flipped = applyRepair(mv.isRow, mv.idx);
              if (total === 0) return verify(g);
              if (total < baseTotal) { pairDone = true; break; }
              undoFlips(flipped);
            }
            if (!pairDone) flipCell(i);
          }
          if (pairDone) continue;
          return false;
        } else {
          return false;
        }
      }
      return total === 0 && verify(g);
    };
    const perturb = (k) => {
      for (let n = 0; n < k; n++) {
        const v = violatedLines();
        if (v.length === 0) return;
        const mv = v[(rng() * v.length) | 0];
        const cells = [];
        if (mv.isRow) { for (let x = 0; x < W; x++) { const i = mv.idx * W + x; if (root[i] === 0) cells.push(i); } }
        else { for (let y = 0; y < H; y++) { const i = y * W + mv.idx; if (root[i] === 0) cells.push(i); } }
        if (cells.length === 0) continue;
        let bestCell = -1, bestAfter = Infinity;
        for (let t = 0; t < 8; t++) {
          const i = cells[(rng() * cells.length) | 0];
          flipCell(i);
          if (total < bestAfter) { bestAfter = total; bestCell = i; }
          flipCell(i);
        }
        if (bestCell >= 0) flipCell(bestCell);
      }
    };
    const initGrid = (sample) => {
      for (let i = 0; i < N; i++) {
        if (root[i] !== 0) g[i] = root[i];
        else if (!sample && seed[i] !== 0) g[i] = seed[i];
        else g[i] = sample ? (rng() < beliefL[i] ? 1 : 2) : (beliefL[i] >= 0.5 ? 1 : 2);
      }
      computeCosts();
    };
    let bestTotal = Infinity;
    let bestGrid = null;
    const ks = [2, 4, 7, 11, 16, 24, 3, 6, 10, 15, 22, 32];
    for (let round = 0; round < 200; round++) {
      if (round === 0) initGrid(false);
      else if (round % 9 === 8) initGrid(true);
      else { g.set(bestGrid); computeCosts(); perturb(ks[round % ks.length]); }
      const solved = descent();
      if (solved && verify(g)) return { grid: g.slice(), total: 0 };
      if (total < bestTotal) { bestTotal = total; bestGrid = g.slice(); }
      if (over()) break;
    }
    return bestGrid ? { grid: bestGrid, total: bestTotal } : null;
  }

  // Backbone search from a near-solution grid: keep its cells fixed except the
  // suspicious ones (violated lines first, then cells BP opposes), propagate,
  // and search the opened region exactly. Widen the opened set while the
  // search proves the backbone untenable. Returns a solved grid or null.
  function backboneSearch(lrGrid, att, capOps) {
    const clueOf = (get, len) => { const o = []; let r = 0; for (let i = 0; i < len; i++) { if (get(i) === 1) r++; else if (r > 0) { o.push(r); r = 0; } } if (r > 0) o.push(r); return o; };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    const badRow = new Uint8Array(H), badCol = new Uint8Array(W);
    for (let y = 0; y < H; y++) if (!same(clueOf((i) => lrGrid[y * W + i], W), rows[y])) badRow[y] = 1;
    for (let x = 0; x < W; x++) if (!same(clueOf((i) => lrGrid[i * W + x], H), cols[x])) badCol[x] = 1;
    const mR = new Float64Array(N).fill(0.5), mC = new Float64Array(N).fill(0.5);
    const bl = new Float64Array(N);
    bp(root, mR, mC, bl, 40);
    const opp = new Float64Array(N);
    for (let i = 0; i < N; i++) opp[i] = lrGrid[i] === 1 ? 1 - bl[i] : bl[i];
    const opened = new Uint8Array(N);
    for (let i = 0; i < N; i++) {
      if (root[i] !== 0) continue;
      const y = (i / W) | 0, x = i % W;
      if (badRow[y] || badCol[x]) opened[i] = 1;
    }
    backboneFixed = new Uint8Array(N);
    const savedCap = attemptCap;
    const openCells = (cells, capAdd) => {
      const fresh = cells.filter((i) => root[i] === 0 && !opened[i]);
      fresh.sort((a, b) => opp[b] - opp[a] || a - b);
      let added = 0;
      for (const i of fresh) {
        if (added >= capAdd) break;
        opened[i] = 1;
        added++;
      }
      return added;
    };
    for (let iter = 0; iter < 16; iter++) {
      if (ops - startWork >= savedCap) break;
      const g = root.slice();
      backboneFixed.fill(0);
      for (let i = 0; i < N; i++) {
        if (g[i] === 0 && !opened[i]) { g[i] = lrGrid[i]; backboneFixed[i] = 1; }
      }
      conflictCells.clear();
      const st = propagate(g);
      if (st === 1) { backboneFixed = null; attemptCap = savedCap; return g; }
      if (st === -1) {
        collectConflict();
        const added = openCells([...conflictCells], 80);
        if (added === 0) {
          // No backbone cell in the failing line: open the most opposed cells overall.
          const all = [];
          for (let i = 0; i < N; i++) if (root[i] === 0 && !opened[i]) all.push(i);
          if (openCells(all, 80) === 0) break;
        }
        continue;
      }
      attemptCap = Math.min(savedCap, ops - startWork + capOps);
      const res = exactDFS(g, mR.slice(), mC.slice(), { ...att, seed: att.seed + 31337 * (iter + 1), noise: 1.5 });
      attemptCap = savedCap;
      if (res.solved) { backboneFixed = null; return res.grid; }
      if (res.bestGrid && res.bestUnk < bestUnknown) { bestUnknown = res.bestUnk; bestPartial = res.bestGrid.slice(); }
      if (!res.exhausted) break;
      const added = openCells([...conflictCells], 140);
      if (added === 0) {
        const all = [];
        for (let i = 0; i < N; i++) if (root[i] === 0 && !opened[i]) all.push(i);
        if (openCells(all, 80) === 0) break;
      }
    }
    backboneFixed = null;
    attemptCap = savedCap;
    return null;
  }

  const belief = new Float64Array(N);
  const root = new Int8Array(N);
  let st = propagate(root);
  if (st === 1) return { grid: root, solved: true };
  if (st === -1) return { grid: root, solved: false };

  // Root probing only pays once line solving has already cut the grid down;
  // on untouched 60-70 grids it fixes nothing, so gate it on the unknown count.
  if (countUnk(root) <= 1500) {
    attemptCap = Math.floor(budget * 0.05);
    let st = lineProbeClosure(root, 8, 6, undefined, undefined);
    if (st === 1) return { grid: root, solved: true };
    if (st === 0) st = cellProbeClosure(root, 3, undefined, undefined, false, 100000);
    if (st === 1) return { grid: root, solved: true };
    attemptCap = budget;
  }
  const ATTEMPTS = [
    { confHi: 0.999, bpRounds: 60, probes: 96, batchCap: 150, lineCap: 32, cum: 0.85, noise: 0, seed: 12345 },
    { local: true, cum: 0.92, seed: 424242 },
    { confHi: 0.9995, bpRounds: 60, probes: 192, batchCap: 250, lineCap: 40, cum: 1.0, noise: 2.5, seed: 987654, damp: 0.35, decNoise: 0.15 },
  ];
  let bestPartial = root.slice();
  let bestUnknown = N;
  let localBest = null;
  for (let ai = attemptStart; ai < ATTEMPTS.length; ai++) {
    const att = ATTEMPTS[ai];
    bpDamp = att.damp ?? 0.5;
    attemptCap = Math.floor(budget * att.cum);
    if (ops - startWork >= attemptCap) continue;
    if (att.local) {
      const lr = localSearch(att, bestPartial);
      if (lr && lr.total === 0 && verify(lr.grid)) return { grid: lr.grid, solved: true };
      if (lr) localBest = lr.grid.slice();
      continue;
    }
    let g = root.slice();
    let msgR = new Float64Array(N).fill(0.5);
    let msgC = new Float64Array(N).fill(0.5);
    const frames = [];
    let solvedGrid = null;
    let attemptDead = false;
    let bpWarm = false;
    let prevBestUnk = Infinity;
    let stallCount = 0;
    let decRngState = (att.seed ^ 0x9e3779b9) >>> 0 || 1;
    const decRng = () => { decRngState |= 0; decRngState = (decRngState + 0x6D2B79F5) | 0; let t = Math.imul(decRngState ^ (decRngState >>> 15), 1 | decRngState); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const dirtyOf = (cell) => {
      const dR = new Uint8Array(H), dC = new Uint8Array(W);
      dR[(cell / W) | 0] = 1; dC[cell % W] = 1;
      return [dR, dC];
    };
    // Flip the least-confident untried decimation decision (most likely wrong),
    // discarding every later decision. Returns false when none is left.
    const backtrack = () => {
      while (frames.length > 0) {
        let pick = -1, pickConf = Infinity;
        for (let i = 0; i < frames.length; i++) {
          if (!frames[i].altTried && frames[i].conf < pickConf) { pickConf = frames[i].conf; pick = i; }
        }
        if (pick < 0) return false;
        const fr = frames[pick];
        fr.altTried = true;
        frames.length = pick + 1;
        g = fr.gBefore.slice();
        g[fr.cell] = 3 - fr.v;
        msgR = new Float64Array(N).fill(0.5);
        msgC = new Float64Array(N).fill(0.5);
        bpWarm = false;
        closureUnk = -1;
        const [dR, dC] = dirtyOf(fr.cell);
        const st2 = propagate(g, dR, dC);
        if (st2 === 1) { solvedGrid = g; return true; }
        if (st2 === 0) return true;
        frames.pop();
      }
      return false;
    };
    let closureUnk = -1;
    while (!solvedGrid && !attemptDead) {
      if (over()) break;
      st = propagate(g);
      if (st === 1) { solvedGrid = g; break; }
      if (st === -1) { if (!backtrack()) break; continue; }
      let unk = 0;
      for (let i = 0; i < N; i++) if (g[i] === 0) unk++;
      if (unk < bestUnknown) { bestUnknown = unk; bestPartial = g.slice(); }
      if (unk >= prevBestUnk - 2) stallCount++; else { stallCount = 0; prevBestUnk = unk; }
      // Probing closures bite once decimation has cut the grid down; run them
      // whenever the unknown count has moved since the last closure pass.
      if (unk <= 800 && unk !== closureUnk) {
        closureUnk = unk;
        const cst = lineProbeClosure(g, 10, 3, undefined, undefined) || cellProbeClosure(g, 2, undefined, undefined, false, 70);
        if (cst === 1) { solvedGrid = g; break; }
        if (cst === -1) { if (!backtrack()) break; continue; }
        const unk2 = countUnk(g);
        if (unk2 < bestUnknown) { bestUnknown = unk2; bestPartial = g.slice(); }
        if (unk2 < unk) { closureUnk = -1; continue; }
      }
      if (!bp(g, msgR, msgC, belief, bpWarm ? (unk <= 300 ? 8 : 4) : att.bpRounds)) { if (!backtrack()) break; continue; }
      bpWarm = true;
      const batchK = unk > 800 ? 30 : unk > 300 ? 10 : 4;
      let batch = makeBatchTopK(g, belief, batchK);
      if (batch.length > 0 && Math.abs(belief[batch[0]] - 0.5) < 0.25) {
        // Beliefs went flat: re-polarize with a longer BP run before fixing more.
        if (!bp(g, msgR, msgC, belief, 15)) { if (!backtrack()) break; continue; }
        batch = makeBatchTopK(g, belief, batchK);
      }
      if (unk <= 200 || stallCount >= 6) {
        stallCount = 0;
        // Restart exactDFS on the same core with escalating caps and diverse
        // orderings; flip a decimation decision only when the core is proven
        // unsatisfiable or the caps run out.
        let dead = false;
        let coreBest = Infinity;
        const luby = [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 16];
        const noises = [0, 2, 4, 1.5, 6, 3, 8, 2.5, 5, 1, 7, 3.5];
        for (let k = 0; !solvedGrid; k++) {
          const subCap = 60000000 * luby[Math.min(k, luby.length - 1)];
          const seed = att.seed + 7919 * k;
          const noise = k === 0 ? att.noise : noises[k % noises.length];
          const discs = [0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 28, 40, 60, 1000000];
          const savedCap = attemptCap;
          attemptCap = Math.min(savedCap, ops - startWork + subCap);
          const res = exactDFS(g.slice(), msgR.slice(), msgC.slice(), { ...att, seed, noise: k < discs.length - 1 ? 0 : noise, conflictCap: 4000 * luby[Math.min(k, luby.length - 1)], maxDisc: discs[Math.min(k, discs.length - 1)] });
          attemptCap = savedCap;
          if (res.solved) { solvedGrid = res.grid; break; }
          if (res.bestUnk < coreBest) coreBest = res.bestUnk;
          if (res.bestGrid && res.bestUnk < bestUnknown) { bestUnknown = res.bestUnk; bestPartial = res.bestGrid.slice(); }
          // Local-search burst from the deepest DFS node: near-solutions repair fast.
          if (res.bestGrid && res.bestUnk <= 300 && ops - startWork < savedCap) {
            attemptCap = Math.min(savedCap, ops - startWork + 50000000);
            const lr = localSearch({ seed: att.seed + 104729 * (k + 1) }, res.bestGrid);
            attemptCap = savedCap;
            if (lr && lr.total === 0 && verify(lr.grid)) { solvedGrid = lr.grid; break; }
            if (lr) localBest = lr.grid.slice();
            // Backbone DFS from the local optimum: exact search over its
            // violated region, widening while the backbone proves untenable.
            if (lr && lr.total <= 24 && ops - startWork < savedCap) {
              const bg = backboneSearch(lr.grid, att, 60000000);
              if (bg) { solvedGrid = bg; break; }
            }
          }
          // Flip a decimation decision when the core is proven untenable, or
          // when restarts stall far from a solution (the core may be unsat
          // under a wrong decimation fix that DFS cannot prove quickly).
          if ((res.exhausted && k >= discs.length - 1) || (k >= 8 && coreBest > 80) || k >= 16 || ops - startWork >= savedCap) {
            if (!backtrack()) dead = true;
            break;
          }
        }
        if (solvedGrid) break;
        if (dead) break;
        continue;
      }
      // Apply batch cells one by one, each its own DFS frame; flip immediately on contradiction.
      let restartBatch = false;
      for (const cell of batch) {
        if (solvedGrid || attemptDead) break;
        if (g[cell] !== 0) continue;
        if (over()) { restartBatch = true; break; }
        const bv = belief[cell] + (stallCount > 4 ? (att.decNoise ?? 0.06) * (decRng() - 0.5) : 0);
        const v = bv >= 0.5 ? 1 : 2;
        frames.push({ gBefore: g.slice(), cell, v, altTried: false, conf: Math.abs(belief[cell] - 0.5) });
        g[cell] = v;
        const [dR, dC] = dirtyOf(cell);
        st = propagate(g, dR, dC);
        if (st === 1) { solvedGrid = g; break; }
        if (st === -1) {
          const fr = frames[frames.length - 1];
          fr.altTried = true;
          g = fr.gBefore.slice();
          g[cell] = 3 - v;
          const [dR2, dC2] = dirtyOf(cell);
          st = propagate(g, dR2, dC2);
          if (st === 1) { solvedGrid = g; break; }
          if (st === -1) {
            frames.pop();
            if (!backtrack()) { attemptDead = true; break; }
            restartBatch = true;
            break;
          }
        }
      }
      if (restartBatch && over()) break;
    }
    if (solvedGrid) return { grid: solvedGrid, solved: true };
  }
  attemptCap = budget;
  const badCount = (g) => {
    let bad = 0;
    const clueOf = (get, len) => { const o = []; let r = 0; for (let i = 0; i < len; i++) { if (get(i) === 1) r++; else if (r > 0) { o.push(r); r = 0; } } if (r > 0) o.push(r); return o; };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) if (!same(clueOf((i) => g[y * W + i], W), rows[y])) bad++;
    for (let x = 0; x < W; x++) if (!same(clueOf((i) => g[i * W + x], H), cols[x])) bad++;
    return bad;
  };
  const fb = bestPartial.slice();
  const mR = new Float64Array(N).fill(0.5), mC = new Float64Array(N).fill(0.5);
  if (bp(fb, mR, mC, belief, 60)) {
    for (let i = 0; i < N; i++) if (fb[i] === 0) fb[i] = belief[i] >= 0.5 ? 1 : 2;
  } else {
    for (let i = 0; i < N; i++) if (fb[i] === 0) fb[i] = 2;
  }
  if (verify(fb)) return { grid: fb, solved: true };
  if (localBest) {
    const bg = backboneSearch(localBest, ATTEMPTS[0], 80000000);
    if (bg && verify(bg)) return { grid: bg, solved: true };
  }
  if (localBest && badCount(localBest) < badCount(fb)) {
    if (verify(localBest)) return { grid: localBest, solved: true };
    return { grid: localBest, solved: false };
  }
  return { grid: fb, solved: false };
}

// ---------- main ----------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, ...parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));

const GLOBAL_BUDGET = 2600000000;
const results = new Map();
let pool = GLOBAL_BUDGET;
for (const p of [...puzzles].sort((a, b) => b.W * b.H - a.W * a.H)) {
  const cap = Math.min(pool, Math.round(90000000 + 180000 * p.W * p.H));
  const before = ops;
  const r = solvePuzzle(p.W, p.H, p.rows, p.cols, cap, 0);
  pool -= ops - before;
  results.set(p.id, r);
}
const unsolved = puzzles.filter((p) => !results.get(p.id).solved).sort((a, b) => b.W * b.H - a.W * a.H);
for (const p of unsolved) {
  if (pool <= 0) break;
  const rest = unsolved.filter((q) => !results.get(q.id).solved);
  const totalArea = rest.reduce((s, q) => s + q.W * q.H, 0);
  const share = Math.floor(pool * (p.W * p.H) / Math.max(1, totalArea));
  const before = ops;
  const r = solvePuzzle(p.W, p.H, p.rows, p.cols, share, 2);
  pool -= ops - before;
  if (r.solved) results.set(p.id, r);
}
for (const p of puzzles) {
  const r = results.get(p.id);
  const lines = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += r.grid[y * p.W + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), lines.join('\n') + '\n');
}
