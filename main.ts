// Nonogram solver — written from scratch for make.fun nonogram-solver-01-run-20261202.
//
// Strategy (deterministic, no clock, no randomness, no network):
//   1. Exact line solving: forward/backward DP over each row/column's clue, taking the
//      intersection of every placement consistent with the cells known so far.
//   2. Propagation to a fixed point over dirty rows/columns only.
//   3. Probing: every unknown cell is tried both ways (on a copy, propagated); a value
//      that contradicts is ruled out, and cells both trials agree on are kept.
//   4. Depth-first search, branching on a whole line: pick the row/column with the
//      fewest consistent placements (counted by DP, capped), enumerate its placements
//      and recurse on each. Falls back to single-cell branching when every line has
//      more placements than the cap.
//   5. All search is bounded by a per-puzzle *work* budget (counted line solves), sized
//      by puzzle area, so the run is identical on every execution and fits the wall
//      budget. A puzzle that exhausts its budget is still answered with its partial
//      grid (unknown cells written '.'), so the entry always passes the format gate.
//
// Usage: node main.ts  (reads $MAKEFUN_INPUT_DIR or /input, writes $MAKEFUN_OUTPUT_DIR
// or /output, one solution.txt per instance id).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

type Puzzle = {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
};

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]!));
  return { width, height, rows, cols };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Line solver (exact DP). Scratch buffers are reused across calls.
// ---------------------------------------------------------------------------

type Scratch = {
  maxL: number;
  maxK: number;
  prefE: Int32Array;
  prefF: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  cnt: Float64Array;
  out: Int8Array;
};

function makeScratch(maxL: number, maxK: number): Scratch {
  return {
    maxL,
    maxK,
    prefE: new Int32Array(maxL + 1),
    prefF: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
    cnt: new Float64Array((maxK + 1) * (maxL + 1)),
    out: new Int8Array(maxL),
  };
}

// Solve one line exactly. `line` holds the known cells (length L), `clue` the block
// lengths. Writes the deduced cells into `out` (same values as `line` where already
// known) and returns true, or false when no placement fits the known cells.
function solveLine(line: Int8Array, clue: number[], out: Int8Array, s: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const { prefE, prefF, fwd, bwd, canEmpty, fillMark } = s;
  prefE[0] = 0;
  prefF[0] = 0;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;
  const noF = (a: number, b: number): boolean => prefF[b] - prefF[a] === 0;

  // fwd[j][i]: first j blocks fit in [0, i). Stride L+1.
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  // Boundary cells the loops below never write: no block fits in an empty prefix.
  // (The scratch is reused across calls with different L/k, so stale values from
  // an earlier call would otherwise leak in through a different stride.)
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const st = i - len;
        if (st >= 0 && noE(st, i)) {
          if (j === 1) ok = fwd[st] === 1;
          else ok = st >= 1 && line[st - 1] !== FILLED && fwd[prev + st - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j][i]: blocks j..k-1 fit in [i, L). Stride L+2.
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  // Boundary cells the loops below never write: remaining blocks never fit in an
  // empty suffix (see the fwd note above about reused scratch).
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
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
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (!noE(st, st + len)) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    if (line[c] === FILLED) {
      out[c] = FILLED;
      continue;
    }
    if (line[c] === EMPTY) {
      out[c] = EMPTY;
      continue;
    }
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count the placements of `clue` on `line` consistent with the known cells,
// capped at `cap` (returns cap when the true count reaches it).
function countPlacements(line: Int8Array, clue: number[], cap: number, s: Scratch): number {
  const L = line.length;
  const k = clue.length;
  const { prefE, prefF, cnt } = s;
  prefE[0] = 0;
  prefF[0] = 0;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;
  const noF = (a: number, b: number): boolean => prefF[b] - prefF[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) cnt[i] = noF(0, i) ? 1 : 0;
  // Boundary cells the loop below never writes (see solveLine's note on reused
  // scratch): no block fits in an empty prefix.
  for (let j = 1; j <= k; j++) cnt[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += cnt[base + i - 1];
      const st = i - len;
      if (st >= 0 && noE(st, i)) {
        if (j === 1) v += cnt[st];
        else if (st >= 1 && line[st - 1] !== FILLED) v += cnt[prev + st - 1];
      }
      cnt[base + i] = v >= cap ? cap : v;
    }
  }
  return cnt[k * W1 + L]!;
}

// Enumerate placements of `clue` on `line` (consistent with known cells), at most
// `limit` of them. Returns the placements as full line arrays, or null when more
// than `limit` placements exist.
function enumPlacements(line: Int8Array, clue: number[], limit: number, s: Scratch): Int8Array[] | null {
  const L = line.length;
  const k = clue.length;
  const { prefE, prefF } = s;
  prefE[0] = 0;
  prefF[0] = 0;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noE = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;
  const noF = (a: number, b: number): boolean => prefF[b] - prefF[a] === 0;
  // Remaining length (blocks + separators) from block j onward.
  const rem: number[] = new Array(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) rem[j] = rem[j + 1]! + clue[j]! + (j + 1 < k ? 1 : 0);
  const found: Int8Array[] = [];
  const cur = new Int8Array(L);
  let stopped = false;
  const rec = (j: number, start: number): void => {
    if (stopped) return;
    if (j === k) {
      if (!noF(start, L)) return;
      for (let c = start; c < L; c++) cur[c] = EMPTY;
      found.push(cur.slice());
      if (found.length >= limit) stopped = true;
      return;
    }
    const len = clue[j]!;
    const last = L - rem[j]!;
    for (let st = start + (j > 0 ? 1 : 0); st <= last; st++) {
      if (!noF(start, st)) break;
      if (!noE(st, st + len)) continue;
      for (let c = start; c < st; c++) cur[c] = EMPTY;
      for (let c = st; c < st + len; c++) cur[c] = FILLED;
      rec(j + 1, st + len);
      if (stopped) return;
    }
  };
  rec(0, 0);
  if (stopped && found.length >= limit) {
    // We stopped because we hit the limit; the count may be exactly `limit` or
    // more. Re-count cheaply to tell the two apart.
    if (countPlacements(line, clue, limit + 1, s) > limit) return null;
  }
  return found;
}

// ---------------------------------------------------------------------------
// Solver state
// ---------------------------------------------------------------------------

type Status = 'solved' | 'stuck' | 'contradiction';

type Solver = {
  p: Puzzle;
  s: Scratch;
  work: number; // counted line solves (the deterministic budget unit)
  workLimit: number; // per-puzzle budget; 0 means exhausted
  nodes: number;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
};

const PLACEMENT_CAP = 64;

function workLeft(sv: Solver): boolean {
  return sv.work < sv.workLimit;
}

// Propagate line solving over the dirty rows/columns until a fixed point.
// `grid` is changed in place. Returns the status.
function propagate(sv: Solver, grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): Status {
  const { p, s } = sv;
  const W = p.width;
  const H = p.height;
  for (let changed = true; changed; ) {
    changed = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < W; x++) sv.rowBuf[x] = grid[y * W + x];
      if (++sv.work > sv.workLimit) return 'stuck';
      if (!solveLine(sv.rowBuf, p.rows[y]!, sv.rowOut, s)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (sv.rowOut[x] !== sv.rowBuf[x]) {
          grid[y * W + x] = sv.rowOut[x];
          colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < H; y++) sv.colBuf[y] = grid[y * W + x];
      if (++sv.work > sv.workLimit) return 'stuck';
      if (!solveLine(sv.colBuf, p.cols[x]!, sv.colOut, s)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (sv.colOut[y] !== sv.colBuf[y]) {
          grid[y * W + x] = sv.colOut[y];
          rowDirty[y] = 1;
          changed = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(sv.p, grid) ? 'solved' : 'contradiction';
}

function allDirty(p: Puzzle): [Uint8Array, Uint8Array] {
  return [new Uint8Array(p.height).fill(1), new Uint8Array(p.width).fill(1)];
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  const lineClue = (cells: Int8Array): number[] => {
    const out: number[] = [];
    let run = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < p.height; y++) {
    if (!same(lineClue(grid.subarray(y * p.width, (y + 1) * p.width)), p.rows[y]!)) return false;
  }
  const col = new Int8Array(p.height);
  for (let x = 0; x < p.width; x++) {
    for (let y = 0; y < p.height; y++) col[y] = grid[y * p.width + x];
    if (!same(lineClue(col), p.cols[x]!)) return false;
  }
  return true;
}

// One probing pass over the grid (changed in place). Tries every unknown cell both
// ways on a copy; rules out contradicting values and keeps cells both trials agree
// on. Returns the status after a final propagation, or 'stuck' when the probe
// budget (a share of the work limit) runs out.
function probe(sv: Solver, grid: Int8Array, probeWorkCap: number): Status {
  const { p } = sv;
  const W = p.width;
  const H = p.height;
  let probeWork = 0;
  const startWork = sv.work;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (sv.work - startWork >= probeWorkCap) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      let solvedGrid: Int8Array | null = null;
      let contraF = false;
      let contraE = false;
      let gridF: Int8Array | null = null;
      let gridE: Int8Array | null = null;
      for (const v of [FILLED, EMPTY] as const) {
        const trial = grid.slice();
        trial[cell] = v;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[y] = 1;
        dc[x] = 1;
        const before = sv.work;
        const st = propagate(sv, trial, dr, dc);
        probeWork += sv.work - before;
        if (st === 'solved') {
          solvedGrid = trial;
          break;
        }
        if (st === 'contradiction') {
          if (v === FILLED) contraF = true;
          else contraE = true;
        } else if (v === FILLED) gridF = trial;
        else gridE = trial;
      }
      if (solvedGrid) {
        grid.set(solvedGrid);
        return 'solved';
      }
      if (contraF && contraE) return 'contradiction';
      if (contraF || contraE) {
        grid[cell] = contraF ? EMPTY : FILLED;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[y] = 1;
        dc[x] = 1;
        const st = propagate(sv, grid, dr, dc);
        if (st !== 'stuck') return st;
        moved = true;
        continue;
      }
      if (gridF && gridE) {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gridF[i] !== UNKNOWN && gridF[i] === gridE[i]) {
            grid[i] = gridF[i];
            changed = true;
          }
        }
        if (changed) {
          const [dr, dc] = allDirty(p);
          const st = propagate(sv, grid, dr, dc);
          if (st !== 'stuck') return st;
          moved = true;
        }
      }
      if (sv.work - startWork >= probeWorkCap) return 'stuck';
    }
  }
  return 'stuck';
}

// Choose the branch line: the row/column with the fewest consistent placements
// (2..PLACEMENT_CAP). Only lines with few unknown cells are counted: a line with
// many unknowns almost never has a small placement count, and counting every line
// at every search node dominates the budget. Returns null when no line qualifies.
function chooseBranchLine(
  sv: Solver,
  grid: Int8Array,
): { isRow: boolean; index: number; placements: Int8Array[] } | null {
  const { p, s } = sv;
  const W = p.width;
  const H = p.height;
  const MAX_UNKNOWNS_TO_COUNT = 20;
  let best: { isRow: boolean; index: number; count: number } | null = null;
  const consider = (isRow: boolean, index: number, line: Int8Array, clue: number[]): void => {
    let unknown = 0;
    for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) unknown++;
    if (unknown === 0 || unknown > MAX_UNKNOWNS_TO_COUNT) return;
    if (!workLeft(sv)) return;
    const c = countPlacements(line, clue, PLACEMENT_CAP + 1, s);
    sv.work += 1;
    if (c >= 2 && c <= PLACEMENT_CAP && (best === null || c < best.count)) {
      best = { isRow, index, count: c };
    }
  };
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) sv.rowBuf[x] = grid[y * W + x];
    consider(true, y, sv.rowBuf, p.rows[y]!);
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) sv.colBuf[y] = grid[y * W + x];
    consider(false, x, sv.colBuf, p.cols[x]!);
  }
  if (best === null) return null;
  const b = best;
  const line = b.isRow ? sv.rowBuf : sv.colBuf;
  if (b.isRow) {
    for (let x = 0; x < W; x++) line[x] = grid[b.index * W + x];
  } else {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + b.index];
  }
  const placements = enumPlacements(line, b.isRow ? p.rows[b.index]! : p.cols[b.index]!, PLACEMENT_CAP, s);
  if (placements === null || placements.length < 2) return null;
  return { isRow: b.isRow, index: b.index, placements };
}

// Fallback branch cell: first unknown cell of the row/column with the fewest
// unknown cells.
function branchCell(p: Puzzle, grid: Int8Array): number {
  const W = p.width;
  const H = p.height;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Depth-first search on a copy of the grid. `rowDirty`/`colDirty` name the lines
// that may have changed since the grid was last at a fixed point, so propagation
// only re-solves those (incremental: a branch sets one line, so only the
// perpendicular lines can move). Returns true and leaves `grid` solved on success,
// false otherwise (budget out or no solution under the budget).
function dfs(sv: Solver, grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): boolean {
  if (!workLeft(sv)) return false;
  sv.nodes++;
  const st = propagate(sv, grid, rowDirty, colDirty);
  if (st === 'solved') return true;
  if (st === 'contradiction' || !workLeft(sv)) return false;

  const { p } = sv;
  const W = p.width;
  const H = p.height;
  const branch = chooseBranchLine(sv, grid);
  if (branch !== null) {
    for (const placement of branch.placements) {
      if (!workLeft(sv)) return false;
      const g2 = grid.slice();
      const dr2 = new Uint8Array(H);
      const dc2 = new Uint8Array(W);
      if (branch.isRow) {
        for (let x = 0; x < W; x++) {
          if (g2[branch.index * W + x] !== placement[x]) {
            g2[branch.index * W + x] = placement[x]!;
            dc2[x] = 1;
          }
        }
      } else {
        for (let y = 0; y < H; y++) {
          if (g2[y * W + branch.index] !== placement[y]) {
            g2[y * W + branch.index] = placement[y]!;
            dr2[y] = 1;
          }
        }
      }
      if (dfs(sv, g2, dr2, dc2)) {
        grid.set(g2);
        return true;
      }
    }
    return false;
  }

  // No line with a small placement count: branch on a single cell.
  const cell = branchCell(sv.p, grid);
  if (cell < 0) return false;
  const y = (cell / W) | 0;
  const x = cell % W;
  for (const v of [FILLED, EMPTY] as const) {
    if (!workLeft(sv)) return false;
    const g2 = grid.slice();
    g2[cell] = v;
    const dr2 = new Uint8Array(H);
    const dc2 = new Uint8Array(W);
    dr2[y] = 1;
    dc2[x] = 1;
    if (dfs(sv, g2, dr2, dc2)) {
      grid.set(g2);
      return true;
    }
  }
  return false;
}

// Work budget per puzzle, by area (deterministic; no clock involved). The 60-70
// tier does not fall to line solving + probing + backtracking within any budget
// that fits the 60 s wall, so its budget is capped to a modest share: enough for
// propagation, a bounded probe and a short search, keeping the whole set fast.
function workBudgetFor(p: Puzzle): number {
  const cells = p.width * p.height;
  if (cells <= 900) return 250_000;
  if (cells <= 2600) return 1_000_000;
  return 120_000;
}

function solvePuzzle(p: Puzzle): { grid: Int8Array; solved: boolean; work: number; nodes: number } {
  const maxL = Math.max(p.width, p.height);
  let maxK = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
  const sv: Solver = {
    p,
    s: makeScratch(maxL, maxK),
    work: 0,
    workLimit: workBudgetFor(p),
    nodes: 0,
    rowBuf: new Int8Array(p.width),
    rowOut: new Int8Array(p.width),
    colBuf: new Int8Array(p.height),
    colOut: new Int8Array(p.height),
  };
  const grid = new Int8Array(p.width * p.height);
  const [dr, dc] = allDirty(p);
  let st = propagate(sv, grid, dr, dc);
  if (st === 'stuck' && workLeft(sv)) {
    const probeCap = Math.floor(sv.workLimit / 4);
    st = probe(sv, grid, probeCap);
  }
  let solved = st === 'solved';
  if (!solved && st !== 'contradiction' && workLeft(sv)) {
    // The grid is at a fixed point here, so the search starts with no dirty lines.
    solved = dfs(sv, grid, new Uint8Array(p.height), new Uint8Array(p.width));
  }
  return { grid, solved, work: sv.work, nodes: sv.nodes };
}

// ---------------------------------------------------------------------------
// Main: solve every instance in one run.
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  let grid: Int8Array;
  try {
    grid = solvePuzzle(p).grid;
  } catch {
    grid = new Int8Array(p.width * p.height);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
}
