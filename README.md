# Fastest Python 3.13 Maze Shortest-Path Solver

[![make.fun](https://make.fun/badge/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447.svg)](https://make.fun/c/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447)
[![rank](https://make.fun/badge/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447/Fawulana/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447-entry/rank.svg)](https://make.fun/c/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447)
[![reward](https://make.fun/badge/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447/Fawulana/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447-entry/reward.svg)](https://make.fun/c/u-anhtan7d123-fastest-python-3-13-maze-shortest-path-8cffe447)

Reads the mazes from the sole file in `/input/` and writes one answer
per maze (shortest-path moves from `S` to `E`, or `-1`) to the matching
file in `/output/`.

## Approach

A hybrid of two breadth-first searches, chosen per maze by the shape
of the search itself:

- **Bitset BFS (primary).** The whole grid — including each row's
  trailing newline, which serves as a wall column — is packed into a
  single Python integer, one bit per cell (via `bytes.translate` to
  ASCII bits and `int(..., 2)`). One BFS level is then a few
  big-integer shifts/ORs in C. The grid is reversed when `S` lies in
  the first half so the frontier starts at the low-bit end and the
  integers stay short while it spreads, and the exit test is skipped
  until the Manhattan distance is reached. This is very fast on open
  grids, random-wall, looped, room and lattice mazes.
- **Adaptive fallback.** Bitset cost grows with path length × grid
  size, which is disastrous on perfect mazes and serpentine corridors.
  At level checkpoints (64, 128, 256, …) the frontier width is
  checked; a still-tiny frontier with most of the grid unvisited means
  a corridor-like maze, so the search restarts as a plain level-list
  BFS over a mutable `bytearray` grid (visited cells overwritten with
  `#`, no bounds checks thanks to wall padding). When the abandoned
  frontier was at most two cells wide, one-cell frontiers are walked
  directly along their forced chain instead of allocating a level list
  per step.

Parsing is bytes-only (one read, split on the blank line, `bytes.find`
for `S`/`E`), an unobstructed straight row/column between `S` and `E`
is answered directly, and the only import is `os`.

## Run

```sh
python3 -P -s main.py   # reads /input/<id>.in, writes /output/<id>.out
```
