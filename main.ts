// Nonogram solver: exact line solving by dynamic programming, worklist
// propagation to a fixed point, and deterministic depth-first search over
// single cells when propagation stalls. Written from scratch for the
// make.fun nonogram-solver-01 bounty.
//
// Input:  /input/i001..i010/puzzle.txt — "<width> <height>", then one line
//         of block lengths per row, then one per column ("0" = empty clue).
// Output: /output/<id>/solution.txt — one line per row, '#' filled, '.'
//         empty.
//
// Determinism: the search is budgeted by WORK (a fixed number of search
// nodes), never by the wall clock. No clock, no randomness, no environment
// value influences the output bytes. The input/output directories may be
// overridden by MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR (the kit's own
// convention, used by its local grader); the paths do not change results.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget, counted in search nodes (one node = one propagation run).
// Shared by the whole set so the total work stays bounded and identical
// on every execution, whatever the machine's speed.
const NODES_PER_PUZZLE = 2000;
const NODES_TOTAL = 16000;

/** Deterministic PRNG (mulberry32) over a 32-bit seed. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (line: string | undefined): number[] => {
    const t = (line ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]));
  return { width: width!, height: height!, rows, cols };
}

/**
 * Exact line solve. `known` holds one line's cells (UNKNOWN/FILLED/EMPTY)
 * and `clue` its block lengths. Writes into `out` every cell's forced value
 * (a cell forced in every placement consistent with `known`, else its
 * current value) and returns true; returns false when no placement fits
 * `known` at all. `fwd`/`bwd` are scratch tables the caller owns, sized at
 * least (n+1)*(m+1) each.
 *
 * Two feasibility tables are built. fwd[i][j] says the first j blocks fit
 * inside cells [0..i) with cell i-1 left as a gap; bwd[i][j] says blocks
 * j..m-1 fit inside cells [i..n) with cell i left as a gap. A cell can be
 * filled exactly when some block covers it with a fitting prefix before it
 * and suffix after it; it can be empty exactly when some split of the
 * blocks fits on either side of it.
 */
function lineSolve(known: Int8Array, clue: number[], out: Int8Array, fwd: Uint8Array, bwd: Uint8Array): boolean {
  const n = known.length;
  const m = clue.length;
  const w = m + 1;
  fwd.fill(0, 0, (n + 1) * w);
  bwd.fill(0, 0, (n + 1) * w);
  fwd[0] = 1;
  for (let i = 1; i <= n; i++) {
    fwd[i * w] = fwd[(i - 1) * w] === 1 && known[i - 1] !== FILLED ? 1 : 0;
  }
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      let ok = 0;
      if (fwd[(i - 1) * w + j] === 1 && known[i - 1] !== FILLED) {
        ok = 1; // cell i-1 is a gap
      } else {
        const b = clue[j - 1]!;
        if (i >= b) {
          let clear = 1;
          for (let p = i - b; p < i; p++) {
            if (known[p] === EMPTY) { clear = 0; break; }
          }
          if (clear === 1) {
            const prev = i - b - 1;
            if (prev < 0) {
              if (j === 1) ok = 1;
            } else if (fwd[prev * w + (j - 1)] === 1 && known[prev] !== FILLED) {
              ok = 1;
            }
          }
        }
      }
      fwd[i * w + j] = ok;
    }
  }
  if (fwd[n * w + m] !== 1) return false;
  bwd[n * w + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    bwd[i * w + m] = bwd[(i + 1) * w + m] === 1 && known[i] !== FILLED ? 1 : 0;
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      let ok = 0;
      if (bwd[(i + 1) * w + j] === 1 && known[i] !== FILLED) {
        ok = 1; // cell i is a gap
      } else {
        const b = clue[j]!;
        if (i + b <= n) {
          let clear = 1;
          for (let p = i; p < i + b; p++) {
            if (known[p] === EMPTY) { clear = 0; break; }
          }
          if (clear === 1) {
            const nxt = i + b;
            if (nxt === n) {
              if (j + 1 === m) ok = 1;
            } else if (bwd[(nxt + 1) * w + (j + 1)] === 1 && known[nxt] !== FILLED) {
              ok = 1;
            }
          }
        }
      }
      bwd[i * w + j] = ok;
    }
  }
  for (let p = 0; p < n; p++) {
    let canEmpty = 0;
    for (let j = 0; j <= m; j++) {
      if (fwd[p * w + j] === 1 && bwd[(p + 1) * w + j] === 1) { canEmpty = 1; break; }
    }
    let canFill = 0;
    for (let j = 0; j < m && canFill === 0; j++) {
      const b = clue[j]!;
      const sMin = Math.max(0, p - b + 1);
      const sMax = Math.min(p, n - b);
      for (let s = sMin; s <= sMax; s++) {
        let clear = 1;
        for (let q = s; q < s + b; q++) {
          if (known[q] === EMPTY) { clear = 0; break; }
        }
        if (clear === 0) continue;
        const pre =
          s === 0
            ? j === 0 ? 1 : 0
            : fwd[(s - 1) * w + j] === 1 && known[s - 1] !== FILLED ? 1 : 0;
        if (pre === 0) continue;
        const e = s + b;
        const suf =
          e === n
            ? j + 1 === m ? 1 : 0
            : bwd[(e + 1) * w + (j + 1)] === 1 && known[e] !== FILLED ? 1 : 0;
        if (suf === 1) { canFill = 1; break; }
      }
    }
    if (canFill === 0 && canEmpty === 0) return false;
    out[p] = canFill === 1 && canEmpty === 0 ? FILLED : canFill === 0 && canEmpty === 1 ? EMPTY : known[p];
  }
  return true;
}

class Solver {
  readonly width: number;
  readonly height: number;
  private readonly rows: number[][];
  private readonly cols: number[][];
  private readonly lineBuf = new Int8Array(128);
  private readonly lineOut = new Int8Array(128);
  private readonly fwd: Uint8Array;
  private readonly bwd: Uint8Array;
  private readonly cnt: Float64Array;
  private readonly cntB: Float64Array;
  private readonly initialBudget: number;
  private readonly seedBase: number;
  private nodesLeft: number;
  /** Diagnostics: line-solve calls and branch picks since construction. */
  lineSolves = 0;
  picks = 0;

  constructor(puzzle: Puzzle, nodeBudget: number) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.initialBudget = nodeBudget;
    this.nodesLeft = nodeBudget;
    // A deterministic seed from the clues alone (FNV-1a over the numbers).
    let h = 2166136261;
    const mix = (v: number): void => {
      h ^= v & 0xff;
      h = Math.imul(h, 16777619);
      h ^= (v >> 8) & 0xff;
      h = Math.imul(h, 16777619);
    };
    mix(puzzle.width);
    mix(puzzle.height);
    for (const clue of [...puzzle.rows, ...puzzle.cols]) {
      mix(clue.length);
      for (const b of clue) mix(b);
    }
    this.seedBase = h >>> 0;
    const maxN = Math.max(puzzle.width, puzzle.height);
    const maxM = Math.max(0, ...puzzle.rows.map((c) => c.length), ...puzzle.cols.map((c) => c.length));
    const cells = (maxN + 1) * (maxM + 1);
    this.fwd = new Uint8Array(cells);
    this.bwd = new Uint8Array(cells);
    this.cnt = new Float64Array(cells);
    this.cntB = new Float64Array(cells);
  }

  /** Nodes this solver has spent. */
  used(): number {
    return this.initialBudget - this.nodesLeft;
  }

  /** A grid propagated to a fixed point, unknowns left unknown. */
  propagateOnly(): Int8Array {
    const { width, height } = this;
    const grid = new Int8Array(width * height);
    const rows: number[] = [];
    const cols: number[] = [];
    for (let y = 0; y < height; y++) rows.push(y);
    for (let x = 0; x < width; x++) cols.push(x);
    this.propagate(grid, rows, cols);
    return grid;
  }

  /** Propagate lines from the queue until fixed point. Returns false on contradiction. */
  private propagate(grid: Int8Array, seedRows: number[], seedCols: number[]): boolean {
    const { width, height } = this;
    const totalLines = height + width;
    const inQueue = new Uint8Array(totalLines);
    const queue: number[] = [];
    const enqueue = (line: number): void => {
      if (inQueue[line] === 0) { inQueue[line] = 1; queue.push(line); }
    };
    for (const r of seedRows) enqueue(r);
    for (const c of seedCols) enqueue(height + c);
    while (queue.length > 0) {
      const line = queue.pop()!;
      inQueue[line] = 0;
      const isRow = line < height;
      const len = isRow ? width : height;
      const known = this.lineBuf.subarray(0, len);
      const out = this.lineOut.subarray(0, len);
      if (isRow) {
        const y = line;
        for (let x = 0; x < width; x++) known[x] = grid[y * width + x]!;
      } else {
        const x = line - height;
        for (let y = 0; y < height; y++) known[y] = grid[y * width + x]!;
      }
      const clue = isRow ? this.rows[line]! : this.cols[line - height]!;
      this.lineSolves++;
      if (!lineSolve(known, clue, out, this.fwd, this.bwd)) return false;
      for (let i = 0; i < len; i++) {
        if (out[i] !== known[i] && out[i] !== UNKNOWN) {
          if (isRow) {
            grid[line * width + i] = out[i]!;
            enqueue(height + i);
          } else {
            grid[i * width + (line - height)] = out[i]!;
            enqueue(i);
          }
        }
      }
    }
    return true;
  }

  private countUnknown(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  /** Extract one line's current cells into a scratch array. */
  private readLine(grid: Int8Array, line: number, buf: Int8Array): void {
    const { width, height } = this;
    if (line < height) {
      const y = line;
      for (let x = 0; x < width; x++) buf[x] = grid[y * width + x]!;
    } else {
      const x = line - height;
      for (let y = 0; y < height; y++) buf[y] = grid[y * width + x]!;
    }
  }

  /**
   * Sample one placement of `clue` consistent with `known`, uniformly at
   * random over the placements (counts capped at 1e12, so uniformity is
   * approximate where counts are astronomical). Returns the full line, or
   * null when no placement fits. `rand` supplies the draws; with a fixed
   * seed the samples are a fixed sequence.
   */
  private samplePlacement(known: Int8Array, clue: number[], rand: () => number): Int8Array | null {
    const n = known.length;
    const m = clue.length;
    const w = m + 1;
    const CAP = 1e12;
    const cntF = this.cnt;
    const cntB = this.cntB;
    cntF.fill(0, 0, (n + 1) * w);
    cntB.fill(0, 0, (n + 1) * w);
    cntF[0] = 1;
    for (let i = 1; i <= n; i++) {
      cntF[i * w] = cntF[(i - 1) * w] !== 0 && known[i - 1] !== FILLED ? 1 : 0;
    }
    for (let i = 1; i <= n; i++) {
      for (let j = 1; j <= m; j++) {
        let total = 0;
        if (cntF[(i - 1) * w + j] !== 0 && known[i - 1] !== FILLED) total += cntF[(i - 1) * w + j];
        const b = clue[j - 1]!;
        if (i >= b) {
          let clear = 1;
          for (let p = i - b; p < i; p++) {
            if (known[p] === EMPTY) { clear = 0; break; }
          }
          if (clear === 1) {
            const prev = i - b - 1;
            if (prev < 0) {
              if (j === 1) total += 1;
            } else if (cntF[prev * w + (j - 1)] !== 0 && known[prev] !== FILLED) {
              total += cntF[prev * w + (j - 1)];
            }
          }
        }
        cntF[i * w + j] = total > CAP ? CAP : total;
      }
    }
    if (cntF[n * w + m] === 0) return null;
    cntB[n * w + m] = 1;
    for (let i = n - 1; i >= 0; i--) {
      cntB[i * w + m] = cntB[(i + 1) * w + m] !== 0 && known[i] !== FILLED ? 1 : 0;
    }
    for (let i = n - 1; i >= 0; i--) {
      for (let j = m - 1; j >= 0; j--) {
        let total = 0;
        if (cntB[(i + 1) * w + j] !== 0 && known[i] !== FILLED) total += cntB[(i + 1) * w + j];
        const b = clue[j]!;
        if (i + b <= n) {
          let clear = 1;
          for (let p = i; p < i + b; p++) {
            if (known[p] === EMPTY) { clear = 0; break; }
          }
          if (clear === 1) {
            const nxt = i + b;
            if (nxt === n) {
              if (j + 1 === m) total += 1;
            } else if (cntB[(nxt + 1) * w + (j + 1)] !== 0 && known[nxt] !== FILLED) {
              total += cntB[(nxt + 1) * w + (j + 1)];
            }
          }
        }
        cntB[i * w + j] = total > CAP ? CAP : total;
      }
    }
    const out = new Int8Array(n).fill(EMPTY);
    let pos = 0;
    for (let j = 0; j < m; j++) {
      const b = clue[j]!;
      // Candidate starts: s >= pos, gap cells [pos..s) not FILLED-known,
      // block cells [s..s+b) not EMPTY-known, completions > 0.
      let total = 0;
      let s = pos;
      while (s + b <= n) {
        let gapOk = 1;
        for (let p = pos; p < s; p++) {
          if (known[p] === FILLED) { gapOk = 0; break; }
        }
        if (gapOk === 0) break;
        let blockOk = 1;
        for (let p = s; p < s + b; p++) {
          if (known[p] === EMPTY) { blockOk = 0; break; }
        }
        if (blockOk === 1) {
          const e = s + b;
          const comp =
            e === n ? (j + 1 === m ? 1 : 0) : known[e] !== FILLED ? cntB[(e + 1) * w + (j + 1)] : 0;
          total += comp;
        }
        s++;
      }
      if (total === 0) return null;
      let r = rand() * total;
      s = pos;
      let chosen = -1;
      while (s + b <= n) {
        let gapOk = 1;
        for (let p = pos; p < s; p++) {
          if (known[p] === FILLED) { gapOk = 0; break; }
        }
        if (gapOk === 0) break;
        let blockOk = 1;
        for (let p = s; p < s + b; p++) {
          if (known[p] === EMPTY) { blockOk = 0; break; }
        }
        if (blockOk === 1) {
          const e = s + b;
          const comp =
            e === n ? (j + 1 === m ? 1 : 0) : known[e] !== FILLED ? cntB[(e + 1) * w + (j + 1)] : 0;
          r -= comp;
          if (r < 0) { chosen = s; break; }
        }
        s++;
      }
      if (chosen < 0) return null;
      for (let p = chosen; p < chosen + b; p++) out[p] = FILLED;
      pos = chosen + b + 1;
    }
    // Verify against the known cells (the counting guarantees it, but a
    // failed sample must never corrupt the search).
    for (let p = 0; p < n; p++) {
      if (known[p] !== UNKNOWN && known[p] !== out[p]) return null;
    }
    return out;
  }

  /** Pick the branching cell: the unknown cell on the line (row or column)
   * with the fewest unknown cells, breaking ties toward the crossing line
   * with the fewest unknowns, then the lowest index. */
  private pickCell(grid: Int8Array): number {
    this.picks++;
    const { width, height } = this;
    const rowUnk = new Int32Array(height);
    const colUnk = new Int32Array(width);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        if (grid[y * width + x] === UNKNOWN) { rowUnk[y]++; colUnk[x]++; }
      }
    }
    let bestLine = -1;
    let bestUnk = Infinity;
    for (let y = 0; y < height; y++) {
      if (rowUnk[y]! > 0 && rowUnk[y]! < bestUnk) { bestUnk = rowUnk[y]!; bestLine = y; }
    }
    for (let x = 0; x < width; x++) {
      if (colUnk[x]! > 0 && colUnk[x]! < bestUnk) { bestUnk = colUnk[x]!; bestLine = height + x; }
    }
    if (bestLine < 0) return -1;
    let bestCell = -1;
    let bestCross = Infinity;
    if (bestLine < height) {
      const y = bestLine;
      for (let x = 0; x < width; x++) {
        if (grid[y * width + x] === UNKNOWN && colUnk[x]! < bestCross) {
          bestCross = colUnk[x]!; bestCell = y * width + x;
        }
      }
    } else {
      const x = bestLine - height;
      for (let y = 0; y < height; y++) {
        if (grid[y * width + x] === UNKNOWN && rowUnk[y]! < bestCross) {
          bestCross = rowUnk[y]!; bestCell = y * width + x;
        }
      }
    }
    return bestCell;
  }

  /**
   * Solve the puzzle by iterative depth-first search over single cells
   * (see solveCells), inside the node budget.
   */
  solve(): Int8Array | null {
    return this.solveCells();
  }

  /**
   * Iterative depth-first search. Returns a solved grid, or null when the
   * node budget ran out (the caller then writes a best-effort grid).
   */
  private solveCells(): Int8Array | null {
    const { width, height } = this;
    const root = new Int8Array(width * height);
    const allRows: number[] = [];
    const allCols: number[] = [];
    for (let y = 0; y < height; y++) allRows.push(y);
    for (let x = 0; x < width; x++) allCols.push(x);
    this.nodesLeft--;
    if (!this.propagate(root, allRows, allCols)) return null;
    if (this.countUnknown(root) === 0) return root;

    interface Frame { grid: Int8Array; cell: number; tried: number }
    const stack: Frame[] = [{ grid: root, cell: -1, tried: 0 }];
    while (stack.length > 0) {
      const frame = stack[stack.length - 1]!;
      if (frame.cell === -1) {
        frame.cell = this.pickCell(frame.grid);
        if (frame.cell === -1) return frame.grid; // solved
        frame.tried = 0;
      }
      if (this.nodesLeft <= 0) return null;
      const cell = frame.cell;
      const y = Math.floor(cell / width);
      const x = cell % width;
      if (frame.tried === 0) {
        frame.tried = 1;
        const child = frame.grid.slice();
        child[cell] = FILLED;
        this.nodesLeft--;
        if (this.propagate(child, [y], [x])) {
          if (this.countUnknown(child) === 0) return child;
          stack.push({ grid: child, cell: -1, tried: 0 });
        }
      } else if (frame.tried === 1) {
        frame.tried = 2;
        const child = frame.grid.slice();
        child[cell] = EMPTY;
        this.nodesLeft--;
        if (this.propagate(child, [y], [x])) {
          if (this.countUnknown(child) === 0) return child;
          stack.push({ grid: child, cell: -1, tried: 0 });
        }
      } else {
        stack.pop();
      }
    }
    return null;
  }
}

function solvePuzzle(puzzle: Puzzle, nodeBudget: number): { grid: Int8Array; used: number } {
  const solver = new Solver(puzzle, nodeBudget);
  const solved = solver.solve();
  if (solved !== null) return { grid: solved, used: solver.used() };
  // Budget exhausted: fall back to a grid propagated to a fixed point, the
  // remaining unknowns written empty, so the answer is still well-formed.
  return { grid: solver.propagateOnly(), used: solver.used() };
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  let nodesLeft = NODES_TOTAL;
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8'));
    const budget = Math.min(NODES_PER_PUZZLE, nodesLeft);
    const { grid, used } = solvePuzzle(puzzle, budget);
    nodesLeft -= used;
    const lines: string[] = [];
    for (let y = 0; y < puzzle.height; y++) {
      let row = '';
      for (let x = 0; x < puzzle.width; x++) {
        row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      }
      lines.push(row);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
