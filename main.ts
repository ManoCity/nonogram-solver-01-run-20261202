// Nonogram solver: belief propagation with exact repair.
//
// Iterated probabilistic line solving: every cell carries a probability
// of being filled. Each row is solved exactly (forward-backward DP over
// its placements, weighted by the column messages as priors) to give a
// posterior marginal per cell; each column likewise with the row messages
// as priors. Messages, not posteriors, pass between the row and column
// factors, so no information is counted twice. The cell belief is the
// normalised product of its row and column messages. After a fixed
// number of passes the grid is thresholded at 0.5 and checked exactly.
// Any residue is repaired in two stages: a flip hill-climb on the
// wrong-line count, then an exact DFS seeded with the confident cells.
//
// Deterministic: fixed iteration counts, fixed choice orders, count
// budgets only. No clock, no randomness, no environment reads beyond
// the input and output directories the harness provides.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

const LOG0 = -1e100;
function logAdd(a: number, b: number): number {
  if (a <= LOG0 / 2) return b;
  if (b <= LOG0 / 2) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

/**
 * Posterior marginals for one line: `prior[c]` is the probability cell c
 * is filled (from the other direction). Returns, per cell, the exact
 * posterior probability of being filled under the clue, via a
 * forward-backward DP over placements in log space.
 *
 * fwd[j][i]: log total weight of arrangements of the first j blocks
 * inside cells [0, i). bwd[j][i]: log total weight of arrangements of
 * blocks j..k-1 inside cells [i, L). A placement's weight is the product
 * of prior[c] over its filled cells and (1 - prior[c]) over its empty
 * cells.
 */
function linePosterior(prior: Float64Array, clue: number[], out: Float64Array): void {
  const L = prior.length;
  const k = clue.length;
  const W = L + 1;
  const fwd = new Float64Array((k + 1) * W).fill(LOG0);
  const bwd = new Float64Array((k + 1) * W).fill(LOG0);
  const logP = new Float64Array(L);
  const logQ = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    const p = Math.min(1 - 1e-9, Math.max(1e-9, prior[c]!));
    logP[c] = Math.log(p);
    logQ[c] = Math.log(1 - p);
  }
  const preQ = new Float64Array(L + 1);
  const preP = new Float64Array(L + 1);
  for (let c = 0; c < L; c++) {
    preQ[c + 1] = preQ[c]! + logQ[c]!;
    preP[c + 1] = preP[c]! + logP[c]!;
  }
  fwd[0] = 0;
  for (let i = 1; i <= L; i++) fwd[i] = preQ[i]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let v = LOG0;
      v = logAdd(v, fwd[j * W + i - 1]! + logQ[i - 1]!);
      const st = i - len;
      if (st >= 0) {
        const blockW = preP[i]! - preP[st]!;
        if (j === 1) {
          v = logAdd(v, fwd[st]! + blockW);
        } else if (st >= 1) {
          v = logAdd(v, fwd[(j - 1) * W + st - 1]! + logQ[st - 1]! + blockW);
        }
      }
      fwd[j * W + i] = v;
    }
  }
  const Z = fwd[k * W + L]!;
  for (let i = 0; i <= L; i++) bwd[k * W + i] = preQ[L]! - preQ[i]!;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let v = LOG0;
      v = logAdd(v, bwd[j * W + i + 1]! + logQ[i]!);
      const e = i + len;
      if (e <= L) {
        const blockW = preP[e]! - preP[i]!;
        if (j === k - 1) {
          v = logAdd(v, bwd[k * W + e]! + blockW);
        } else if (e < L) {
          v = logAdd(v, bwd[(j + 1) * W + e + 1]! + logQ[e]! + blockW);
        }
      }
      bwd[j * W + i] = v;
    }
  }
  // Marginals: filled = sum over placements covering c; empty = sum over
  // splits with c empty between blocks j and j+1 (including c's own
  // weight logQ[c]).
  for (let c = 0; c < L; c++) {
    let lf = LOG0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let st = Math.max(0, c - len + 1); st <= c && st + len <= L; st++) {
        const e = st + len;
        const blockW = preP[e]! - preP[st]!;
        let left: number;
        if (j === 0) left = fwd[st]!;
        else if (st >= 1) left = fwd[j * W + st - 1]! + logQ[st - 1]!;
        else continue;
        let right: number;
        if (j === k - 1) right = bwd[k * W + e]!;
        else if (e < L) right = bwd[(j + 1) * W + e + 1]! + logQ[e]!;
        else continue;
        lf = logAdd(lf, left + blockW + right);
      }
    }
    let le = LOG0;
    for (let j = 0; j <= k; j++) {
      le = logAdd(le, fwd[j * W + c]! + logQ[c]! + bwd[j * W + c + 1]!);
    }
    const pf = Math.exp(lf - Z);
    const pe = Math.exp(le - Z);
    const s = pf + pe;
    out[c] = s > 0 ? pf / s : 0.5;
  }
}

/** Whether a filled/empty grid (no unknowns) satisfies every clue. */
function verifyGrid(puzzle: Puzzle, filled: Uint8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  const lineClue = (get: (i: number) => number, n: number): number[] => {
    const out: number[] = [];
    let runLen = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FILLED) runLen++;
      else if (runLen > 0) {
        out.push(runLen);
        runLen = 0;
      }
    }
    if (runLen > 0) out.push(runLen);
    return out;
  };
  for (let y = 0; y < H; y++) {
    if (!same(lineClue((x) => filled[y * W + x]!, W), rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!same(lineClue((y) => filled[y * W + x]!, H), cols[x]!)) return false;
  }
  return true;
}

function divOut(post: number, prior: number): number {
  const p = Math.min(1 - 1e-9, Math.max(1e-9, post));
  const q = Math.min(1 - 1e-9, Math.max(1e-9, prior));
  const num = p * (1 - q);
  const den = num + (1 - p) * q;
  return den > 0 ? num / den : 0.5;
}

interface BPResult {
  grid: Uint8Array | null;
  belief: Float64Array;
}

/**
 * Belief propagation on one puzzle. Factor-to-cell messages pass
 * between the row and column factors: a row factor's message to a cell
 * is its line posterior divided back out by the column message it was
 * computed from (and the other way round), so no information is counted
 * twice. The cell belief is the normalised product of its row and
 * column messages. Returns the filled-cell grid when the thresholded
 * result verifies, else null, plus the final belief for the repair
 * stages.
 */
function solveBP(puzzle: Puzzle, iters: number, damp: number): BPResult {
  const { width: W, height: H, rows, cols } = puzzle;
  const n = W * H;
  const Rmsg = new Float64Array(n);
  const Cmsg = new Float64Array(n);
  const rowFill = new Float64Array(H);
  const colFill = new Float64Array(W);
  for (let y = 0; y < H; y++) {
    let s = 0;
    for (const b of rows[y]!) s += b;
    rowFill[y] = s / W;
  }
  for (let x = 0; x < W; x++) {
    let s = 0;
    for (const b of cols[x]!) s += b;
    colFill[x] = s / H;
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const v = Math.min(0.9, Math.max(0.1, (rowFill[y]! + colFill[x]!) / 2));
      Rmsg[y * W + x] = v;
      Cmsg[y * W + x] = v;
    }
  }
  const prior = new Float64Array(Math.max(W, H));
  const out = new Float64Array(Math.max(W, H));
  const belief = new Float64Array(n);
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) prior[x] = Cmsg[y * W + x]!;
      linePosterior(prior.subarray(0, W), rows[y]!, out.subarray(0, W));
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const m = divOut(out[x]!, Cmsg[i]!);
        Rmsg[i] = damp * Rmsg[i]! + (1 - damp) * m;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) prior[y] = Rmsg[y * W + x]!;
      linePosterior(prior.subarray(0, H), cols[x]!, out.subarray(0, H));
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        const m = divOut(out[y]!, Rmsg[i]!);
        Cmsg[i] = damp * Cmsg[i]! + (1 - damp) * m;
      }
    }
    let maxChange = 0;
    for (let i = 0; i < n; i++) {
      const r = Rmsg[i]!;
      const c = Cmsg[i]!;
      const num = r * c;
      const den = num + (1 - r) * (1 - c);
      const b = den > 0 ? num / den : 0.5;
      const ch = Math.abs(b - belief[i]!);
      if (ch > maxChange) maxChange = ch;
      belief[i] = b;
    }
    if (maxChange < 1e-9) break;
  }
  const grid = new Uint8Array(n);
  for (let i = 0; i < n; i++) grid[i] = belief[i]! > 0.5 ? FILLED : EMPTY;
  return { grid: verifyGrid(puzzle, grid) ? grid : null, belief };
}

/** Wrong lines of a fully assigned grid: the rows and columns whose clues are not met. */
function wrongLines(puzzle: Puzzle, grid: Uint8Array): { rows: number[]; cols: number[] } {
  const { width: W, height: H, rows, cols } = puzzle;
  const bad = (isRow: boolean, idx: number): boolean => {
    const clue = isRow ? rows[idx]! : cols[idx]!;
    const len = isRow ? W : H;
    const got: number[] = [];
    let runLen = 0;
    for (let i = 0; i < len; i++) {
      const v = isRow ? grid[idx * W + i]! : grid[i * W + idx]!;
      if (v === FILLED) runLen++;
      else if (runLen > 0) {
        got.push(runLen);
        runLen = 0;
      }
    }
    if (runLen > 0) got.push(runLen);
    return got.length !== clue.length || got.some((v, i) => v !== clue[i]);
  };
  const r: number[] = [];
  const c: number[] = [];
  for (let y = 0; y < H; y++) if (bad(true, y)) r.push(y);
  for (let x = 0; x < W; x++) if (bad(false, x)) c.push(x);
  return { rows: r, cols: c };
}

/**
 * Repair a thresholded BP grid by hill climbing on the wrong-line count:
 * flip the single cell that most reduces the count (least confident
 * first on ties), and when no single flip helps, try pairs among the
 * least confident candidates. Deterministic: fixed orders everywhere.
 * Returns a verified grid or null.
 */
function repairFlip(
  puzzle: Puzzle,
  gridIn: Uint8Array,
  belief: Float64Array,
  maxRounds = 60,
): Uint8Array | null {
  const { width: W, height: H } = puzzle;
  const grid = gridIn.slice();
  const conf = (i: number): number => Math.abs(belief[i]! - 0.5);
  for (let round = 0; round < maxRounds; round++) {
    const w = wrongLines(puzzle, grid);
    const total = w.rows.length + w.cols.length;
    if (total === 0) return verifyGrid(puzzle, grid) ? grid : null;
    const rowSet = new Set(w.rows);
    const colSet = new Set(w.cols);
    const cand: number[] = [];
    for (let i = 0; i < grid.length; i++) {
      const y = (i / W) | 0;
      const x = i % W;
      if (rowSet.has(y) || colSet.has(x)) cand.push(i);
    }
    cand.sort((a, b) => conf(a) - conf(b) || a - b);
    const wrongAfter = (flips: number[]): number => {
      for (const f of flips) grid[f] = grid[f] === FILLED ? EMPTY : FILLED;
      const ww = wrongLines(puzzle, grid);
      for (const f of flips) grid[f] = grid[f] === FILLED ? EMPTY : FILLED;
      return ww.rows.length + ww.cols.length;
    };
    let best: number[] | null = null;
    let bestTotal = total;
    for (const c of cand) {
      const t = wrongAfter([c]);
      if (t < bestTotal) {
        bestTotal = t;
        best = [c];
        if (t === 0) break;
      }
    }
    if (best !== null) {
      grid[best[0]!] = grid[best[0]!] === FILLED ? EMPTY : FILLED;
      continue;
    }
    const top = cand.slice(0, 24);
    for (let a = 0; a < top.length && best === null; a++) {
      for (let b = a + 1; b < top.length; b++) {
        const t = wrongAfter([top[a]!, top[b]!]);
        if (t < bestTotal) {
          bestTotal = t;
          best = [top[a]!, top[b]!];
          if (t === 0) break;
        }
      }
    }
    if (best !== null) {
      for (const f of best) grid[f] = grid[f] === FILLED ? EMPTY : FILLED;
      continue;
    }
    return null;
  }
  return null;
}

/**
 * Exact line solving (unweighted DP) for the repair phase: `line`
 * against `clue`. Writes the cells every arrangement agrees on into
 * `out` and answers true, or false on contradiction. The same fwd/bwd
 * tables as the weighted version, with 0/1 feasibility instead of
 * weights. `line` uses 0 for unknown, FILLED, EMPTY.
 */
function solveLineExact(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const fwd = new Uint8Array((k + 1) * W);
  const bwd = new Uint8Array((k + 1) * (L + 2));
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W + i - 1] === 1 && line[i - 1] !== FILLED;
      const st = i - len;
      if (!ok && st >= 0 && noEmpty(st, i)) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st >= 1 && line[st - 1] !== FILLED && fwd[(j - 1) * W + st - 1] === 1;
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? 0 : f ? FILLED : EMPTY;
  }
  return true;
}

type ExactStatus = 'solved' | 'stuck' | 'contradiction';

/** Propagate exact line solving on `grid` (changed in place) to a fixed point. */
function propagateExact(puzzle: Puzzle, grid: Int8Array): ExactStatus {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === 0) unknown++;
      }
      if (unknown === 0) continue;
      if (!solveLineExact(rowBuf.subarray(0, W), rows[y]!, rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === 0) unknown++;
      }
      if (unknown === 0) continue;
      if (!solveLineExact(colBuf.subarray(0, H), cols[x]!, colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return 'stuck';
  return verifyGrid(puzzle, grid as unknown as Uint8Array) ? 'solved' : 'contradiction';
}

/**
 * Depth-first search over the unknown cells of `grid` (changed in place),
 * with exact propagation at every node. Branches on the first unknown
 * cell of the row or column with the fewest unknowns. `budget` counts
 * nodes; false when the budget runs out or the tree is exhausted.
 */
function dfsExact(puzzle: Puzzle, grid: Int8Array, budget: { nodes: number }): boolean {
  if (budget.nodes-- <= 0) return false;
  const r = propagateExact(puzzle, grid);
  if (r === 'contradiction') return false;
  if (r === 'solved') return true;
  const { width: W, height: H } = puzzle;
  let bestCell = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === 0) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      bestCell = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === 0) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      bestCell = first;
    }
  }
  if (bestCell < 0) return false;
  for (const value of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[bestCell] = value;
    if (dfsExact(puzzle, g, budget)) {
      grid.set(g);
      return true;
    }
    if (budget.nodes <= 0) return false;
  }
  return false;
}

/**
 * Seeded exact repair: fix the BP-confident cells, leave the uncertain
 * ones unknown, and run exact DFS. Thresholds go from most cells fixed
 * (smallest search) to fewest fixed (largest search), so a wrongly
 * fixed confident cell is freed on a later attempt. Deterministic.
 */
function repairSeeded(puzzle: Puzzle, belief: Float64Array, nodeBudget: number): Uint8Array | null {
  const { width: W, height: H } = puzzle;
  for (const t of [0.1, 0.2, 0.3, 0.45]) {
    const grid = new Int8Array(W * H);
    for (let i = 0; i < grid.length; i++) {
      grid[i] = Math.abs(belief[i]! - 0.5) > t ? (belief[i]! > 0.5 ? FILLED : EMPTY) : 0;
    }
    const budget = { nodes: nodeBudget };
    if (dfsExact(puzzle, grid, budget)) return grid as unknown as Uint8Array;
  }
  return null;
}

/** Solve one puzzle: BP, then flip repair, then seeded exact repair. */
function solvePuzzle(puzzle: Puzzle): Uint8Array {
  const { width: W, height: H } = puzzle;
  const r = solveBP(puzzle, 40, 0.3);
  if (r.grid) return r.grid;
  const thresholded = new Uint8Array(W * H);
  for (let i = 0; i < thresholded.length; i++) {
    thresholded[i] = r.belief[i]! > 0.5 ? FILLED : EMPTY;
  }
  const flipped = repairFlip(puzzle, thresholded, r.belief);
  if (flipped) return flipped;
  const seeded = repairSeeded(puzzle, r.belief, 3000);
  if (seeded) return seeded;
  return thresholded;
}

function gridText(puzzle: Puzzle, grid: Uint8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const solved = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, solved));
}
