// Nonogram solver for make.fun's nonogram-solver-01-run-20261202.
//
// One program answers all ten puzzles of a set in a single run:
//   node /bot/main.ts
// reads /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR) and writes
// /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), one line a row,
// '#' filled and '.' empty.
//
// Method: exact line solving by dynamic programming, propagated to a
// fixed point, then depth-first search that branches on the line with
// the fewest consistent placements and tries each placement in turn.
// Every puzzle is guaranteed a solution, and any grid that satisfies
// every clue counts, so the search stops at the first one.
//
// Determinism: the work is budgeted by counting line solves, never by
// the clock, and every choice follows a fixed order (rows top to bottom,
// columns left to right, placements left to right). Two runs on the same
// set write the same bytes. No clock, no randomness, no network, no
// files outside /input, /output and /bot.
//
// Memory: the grader gives 512 MB, so the hot path allocates nothing
// per line solve. One scratch block per puzzle holds every working
// array (DP tables, line buffers, dirty flags, trial grids) and is
// reused by every call.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget, counted in line solves: 120,000 a puzzle. A puzzle that
// runs out, or that the root probe leaves with more than 1,000 unknown
// cells (too hard for exact search: the kit's own search spends over
// 2,000,000 line solves on such a puzzle without solving it), is
// answered with its partial grid, so the run still finishes in format.
const PER_PUZZLE_BUDGET = 120000;
const TOTAL_BUDGET = 1200000;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

interface Work {
  used: number;
  limit: number;
}

/** Every working array the solver needs, allocated once per puzzle. */
interface Scratch {
  maxL: number;
  maxK: number;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  trialA: Int8Array;
  trialB: Int8Array;
  lineBuf: Int8Array;
  dp: Int32Array;
}

export function makeScratch(puzzle: Puzzle): Scratch {
  const maxL = Math.max(puzzle.width, puzzle.height);
  let maxK = 0;
  for (const c of [...puzzle.rows, ...puzzle.cols]) maxK = Math.max(maxK, c.length);
  const n = puzzle.width * puzzle.height;
  return {
    maxL,
    maxK,
    emptyBefore: new Int32Array(maxL + 1),
    filledBefore: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
    rowBuf: new Int8Array(puzzle.width),
    rowOut: new Int8Array(puzzle.width),
    colBuf: new Int8Array(puzzle.height),
    colOut: new Int8Array(puzzle.height),
    rowDirty: new Uint8Array(puzzle.height),
    colDirty: new Uint8Array(puzzle.width),
    trialA: new Int8Array(n),
    trialB: new Int8Array(n),
    lineBuf: new Int8Array(maxL),
    dp: new Int32Array((maxK + 1) * (maxL + 1)),
  };
}

export function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

/**
 * One line solved exactly: `line` against `clue`. Writes the cells every
 * arrangement of the blocks agrees on into `out` and answers true, or
 * answers false when no arrangement fits (a contradiction).
 *
 * Forward table fwd[j][i]: the first j blocks fit in line[0..i).
 * Backward table bwd[j][i]: blocks j..k-1 fit in line[i..L).
 * A cell may be empty when some split of the blocks leaves it out, and
 * may be filled when some block of some arrangement covers it.
 * All tables live in `s` and are reused across calls.
 */
export function solveLine(line: Int8Array, clue: number[], out: Int8Array, s: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = s;
  // The tables are reused across calls, and their boundary entries (the
  // last column of bwd, read but never written in a call) would otherwise
  // keep a previous line's values: zero them every call.
  fwd.fill(0);
  bwd.fill(0);
  // Prefix counts, so "no EMPTY in [a, b)" and "no FILLED in [a, b)" are O(1).
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;

  const W1 = s.maxL + 1;
  const fwdBase = 0;
  for (let i = 0; i <= L; i++) fwd[fwdBase + i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const st = i - len;
      if (!ok && st >= 0 && noEmpty(st, i)) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st >= 1 && line[st - 1] !== FILLED && fwd[(j - 1) * W1 + st - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  const W2 = s.maxL + 2;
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

  for (let c = 0; c < L; c++) canEmpty[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // fillMark[st]++ / fillMark[e]-- marks every cell some arrangement fills.
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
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
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/** Whether a full grid (no unknown cell) satisfies every clue. */
function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  const lineClue = (cells: Int8Array | number[]): number[] => {
    const out: number[] = [];
    let runLen = 0;
    for (const c of cells) {
      if (c === FILLED) runLen++;
      else if (runLen > 0) {
        out.push(runLen);
        runLen = 0;
      }
    }
    if (runLen > 0) out.push(runLen);
    return out;
  };
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const col: number[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]!);
    if (!same(lineClue(col), cols[x]!)) return false;
  }
  return true;
}

type Status = 'solved' | 'stuck' | 'contradiction';

/**
 * Line solving to a fixed point on `grid` (changed in place). Only the
 * dirty lines are solved at first, and a line that changes marks the
 * crossing lines dirty. Counts each line solve against `work`.
 */
function lineSolve(
  puzzle: Puzzle,
  grid: Int8Array,
  work: Work,
  s: Scratch,
  dirtyRows?: Uint8Array,
  dirtyCols?: Uint8Array,
): { status: Status } {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? s.rowDirty.fill(1);
  const colDirty = dirtyCols ?? s.colDirty.fill(1);
  const { rowBuf, rowOut, colBuf, colOut } = s;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.used > work.limit) return { status: 'stuck' };
      if (!solveLine(rowBuf.subarray(0, W), rows[y]!, rowOut, s)) return { status: 'contradiction' };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.used > work.limit) return { status: 'stuck' };
      if (!solveLine(colBuf.subarray(0, H), cols[x]!, colOut, s)) return { status: 'contradiction' };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  // A grid with no unknown cell left is solved only if every line fits;
  // a full line was skipped above, so check it here.
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck' };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction' };
}

/** Line solving with one cell set, on a scratch copy: the copy and its status. */
function trial(
  puzzle: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  work: Work,
  s: Scratch,
  into: Int8Array,
): { status: Status } {
  into.set(grid);
  into[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = lineSolve(puzzle, into, work, s, dr, dc);
  return { status: r.status };
}

/**
 * Probing on `grid` (changed in place): line solving, then each unknown
 * cell tried filled and empty. A value that contradicts is ruled out, the
 * cells both trials agree on are set, and it goes on until a full pass
 * moves nothing. Runs under its own `limit` of line solves, so it can
 * never eat the search's budget.
 */
export function probe(puzzle: Puzzle, grid: Int8Array, work: Work, s: Scratch, limit: number): { status: Status } {
  const savedLimit = work.limit;
  work.limit = Math.min(work.limit, work.used + limit);
  const r = lineSolve(puzzle, grid, work, s);
  if (r.status !== 'stuck' || work.used >= work.limit) {
    work.limit = savedLimit;
    return r;
  }
  const countUnknown = (): number => {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  };
  for (let moved = true; moved; ) {
    moved = false;
    const before = countUnknown();
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.used >= work.limit) {
        work.limit = savedLimit;
        return { status: 'stuck' };
      }
      const a = trial(puzzle, grid, cell, FILLED, work, s, s.trialA);
      if (a.status === 'solved') {
        grid.set(s.trialA);
        work.limit = savedLimit;
        return { status: 'solved' };
      }
      const b = trial(puzzle, grid, cell, EMPTY, work, s, s.trialB);
      if (work.used >= work.limit) {
        work.limit = savedLimit;
        return { status: 'stuck' };
      }
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(s.trialB);
        work.limit = savedLimit;
        return { status: 'solved' };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        work.limit = savedLimit;
        return { status: 'contradiction' };
      }
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(s.trialB);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(s.trialA);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && s.trialA[i] !== UNKNOWN && s.trialA[i] === s.trialB[i]) {
            grid[i] = s.trialA[i]!;
            changed = true;
          }
        }
        if (changed) {
          const rr = lineSolve(puzzle, grid, work, s);
          if (rr.status !== 'stuck') {
            work.limit = savedLimit;
            return rr;
          }
        }
      }
      if (changed) moved = true;
    }
    // A pass that settles almost nothing while thousands of cells are
    // still unknown is not collapsing the puzzle: stop probing here
    // rather than burning the budget a few cells at a time.
    if (moved) {
      const after = countUnknown();
      if (before > 2000 && before - after < 50) {
        work.limit = savedLimit;
        return { status: 'stuck' };
      }
    }
  }
  work.limit = savedLimit;
  return { status: 'stuck' };
}

/** How many arrangements of `clue` fit `line`, counted up to `cap`. */
export function countPlacements(line: Int8Array, clue: number[], cap: number, s?: Scratch): number {
  const L = line.length;
  const k = clue.length;
  // dp[j][i]: arrangements of the first j blocks inside line[0..i).
  // A flat scratch table when one is given, so the hot path allocates nothing.
  const W = L + 1;
  const dp = s !== undefined ? s.dp : new Int32Array((k + 1) * W);
  const at = (j: number, i: number): number => dp[j * W + i]!;
  const set = (j: number, i: number, v: number): void => { dp[j * W + i] = v; };
  let noFilled = true;
  for (let i = 0; i <= L; i++) {
    if (i > 0 && line[i - 1] === FILLED) noFilled = false;
    set(0, i, noFilled ? 1 : 0);
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (line[i - 1] !== FILLED) n += at(j, i - 1);
      const st = i - len;
      if (st >= 0) {
        let fits = true;
        for (let c = st; c < i; c++) if (line[c] === EMPTY) { fits = false; break; }
        if (fits) {
          if (j === 1) n += at(0, st);
          else if (st >= 1 && line[st - 1] !== FILLED) n += at(j - 1, st - 1);
        }
      }
      set(j, i, Math.min(cap, n));
    }
  }
  return at(k, L);
}

/** Every arrangement of `clue` that fits `line`, as filled-cell masks. Null past `cap`. */
export function enumeratePlacements(line: Int8Array, clue: number[], cap = 1024): Int8Array[] | null {
  const L = line.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j: number, pos: number): boolean => {
    if (j === k) {
      for (let c = pos; c < L; c++) if (line[c] === FILLED) return true;
      out.push(cur.slice());
      return out.length <= cap;
    }
    const len = clue[j]!;
    // The blocks after this one need len + 1 cells each, bar the last.
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += clue[t]! + 1;
    for (let st = pos; st + len + rest <= L; st++) {
      let fits = true;
      for (let c = st; c < st + len; c++) if (line[c] === EMPTY) { fits = false; break; }
      if (!fits) continue;
      if (st > 0 && line[st - 1] === FILLED) continue;
      if (st + len < L && line[st + len] === FILLED) continue;
      let blocked = false;
      for (let c = pos; c < st; c++) if (line[c] === FILLED) { blocked = true; break; }
      if (blocked) continue;
      const saved = cur.slice();
      for (let c = st; c < st + len; c++) cur[c] = FILLED;
      if (!rec(j + 1, st + len + 1)) return false;
      cur.set(saved);
    }
    return true;
  };
  if (!rec(0, 0)) return null;
  return out;
}

/**
 * The line to branch on: the row or column with the fewest consistent
 * placements above one. Rows are scanned before columns, top to bottom
 * then left to right, so the choice is fixed. Only a line whose true
 * count is known (at most 64) qualifies: a count capped at the cap is
 * not trusted, since enumerating it could be unbounded.
 */
function branchLine(
  puzzle: Puzzle,
  grid: Int8Array,
  s: Scratch,
): { isRow: boolean; index: number; placements: Int8Array[] } | null {
  const { width: W, height: H, rows, cols } = puzzle;
  let best: { isRow: boolean; index: number; count: number } | null = null;
  const lineBuf = s.lineBuf;
  const consider = (isRow: boolean, index: number, len: number, clue: number[]): void => {
    let unknown = 0;
    for (let i = 0; i < len; i++) {
      const v = isRow ? grid[index * W + i]! : grid[i * W + index]!;
      lineBuf[i] = v;
      if (v === UNKNOWN) unknown++;
    }
    if (unknown === 0) return;
    const count = countPlacements(lineBuf.subarray(0, len), clue, 65, s);
    if (count <= 1 || count >= 65) return;
    if (best === null || count < best.count) best = { isRow, index, count };
  };
  for (let y = 0; y < H; y++) consider(true, y, W, rows[y]!);
  for (let x = 0; x < W; x++) consider(false, x, H, cols[x]!);
  if (best === null) return null;
  const len = best.isRow ? W : H;
  for (let i = 0; i < len; i++) {
    lineBuf[i] = best.isRow ? grid[best.index * W + i]! : grid[i * W + best.index]!;
  }
  const clue = best.isRow ? rows[best.index]! : cols[best.index]!;
  const placements = enumeratePlacements(lineBuf.subarray(0, len), clue, 64);
  if (placements === null) return null;
  return { isRow: best.isRow, index: best.index, placements };
}

/** The unknown cell to branch on when no line has few placements: the first unknown cell of the line with the fewest unknown cells. */
function branchCell(puzzle: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
      n++;
      if (first < 0) first = y * W + x;
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) {
      n++;
      if (first < 0) first = y * W + x;
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

/**
 * Depth-first search: propagate, probe, then branch on the line with the
 * fewest placements (or on one cell when no line has few). Probing runs
 * at every node under a small per-node limit, so it can never eat the
 * budget in one call. Answers true with `grid` holding a solution,
 * false when the tree is exhausted or the work budget runs out.
 */
function search(puzzle: Puzzle, grid: Int8Array, work: Work, s: Scratch, depth: number): boolean {
  const r = lineSolve(puzzle, grid, work, s);
  if (work.used > work.limit) return false;
  if (r.status === 'contradiction') return false;
  if (r.status === 'solved') return true;
  // Probing at every node settles far more than propagation alone: a
  // value that contradicts in a trial is ruled out outright. It runs
  // under a small per-node limit at depth, so one call can never eat
  // the budget; the root gets a larger one. If the root probe still
  // leaves more than 1,000 cells unknown, exact search cannot finish
  // this puzzle in budget: stop here and answer the partial grid.
  const p = probe(puzzle, grid, work, s, depth === 0 ? 1000000000 : 5000);
  if (work.used > work.limit) return false;
  if (p.status === 'contradiction') return false;
  if (p.status === 'solved') return true;
  if (depth === 0) {
    let unknowns = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;
    if (unknowns > 1000) return false;
  }
  const branch = branchLine(puzzle, grid, s);
  if (branch === null) {
    // No line has few placements: branch on one cell instead.
    const cell = branchCell(puzzle, grid);
    if (cell < 0) return false;
    for (const value of [FILLED, EMPTY]) {
      if (work.used > work.limit) return false;
      const g = grid.slice();
      g[cell] = value;
      if (search(puzzle, g, work, s, depth + 1)) {
        grid.set(g);
        return true;
      }
    }
    return false;
  }
  const { width: W } = puzzle;
  for (const placement of branch.placements) {
    if (work.used > work.limit) return false;
    const g = grid.slice();
    if (branch.isRow) {
      for (let x = 0; x < W; x++) g[branch.index * W + x] = placement[x]!;
    } else {
      for (let y = 0; y < puzzle.height; y++) g[y * W + branch.index] = placement[y]!;
    }
    if (search(puzzle, g, work, s, depth + 1)) {
      grid.set(g);
      return true;
    }
  }
  return false;
}

/** Solve one puzzle; a partial grid when the budget runs out. */
export function solvePuzzle(puzzle: Puzzle, work: Work): Int8Array {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const s = makeScratch(puzzle);
  const ok = search(puzzle, grid, work, s, 0);
  if (ok) return grid;
  // The search leaves `grid` as the propagated root; unknown cells stay
  // empty in the answer, which keeps the format valid.
  return grid;
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const totalWork: Work = { used: 0, limit: TOTAL_BUDGET };
for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const work: Work = {
    used: 0,
    limit: Math.min(PER_PUZZLE_BUDGET, TOTAL_BUDGET - totalWork.used),
  };
  const grid = solvePuzzle(puzzle, work);
  totalWork.used += work.used;
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
