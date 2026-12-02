# Nonogram solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/ajidasidiq/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/ajidasidiq/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver for make.fun's [Build the best nonogram solver, 2 December 2026](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty. One program answers all 10 instances of a set in one run, inside a 60-second wall budget.

## How it works

- **Exact line solving** — each row and column is solved exactly by dynamic programming over its block placements (forward/backward feasibility tables), forcing every cell that is the same in all consistent placements.
- **Propagation** — a worklist drives the line solver to a fixed point across rows and columns.
- **Deterministic search** — when propagation stalls, depth-first search branches on the most constrained unknown cell (fewest unknowns on its line). The search is budgeted by *work* (a fixed number of search nodes), never by the wall clock, so two executions write the same bytes.

## Run

```sh
node main.ts
```

Reads `/input/<id>/puzzle.txt` for each instance and writes `/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row). For local runs the kit's convention applies: `MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR` override `/input` and `/output`.

## Results

Practice set (kit's `practice/`): **500,000 / 1,000,000** — 5 of 10 instances solved, in ~11 s on this machine. The house baseline (line-guess 1.0.0) scores 200,000 on the same set.
