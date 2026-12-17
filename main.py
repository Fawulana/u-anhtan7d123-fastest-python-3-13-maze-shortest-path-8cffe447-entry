"""Fastest maze shortest-path solver.

Strategy
--------
Each maze is solved by a level-by-level breadth-first search over a
whole-grid bitset: the grid (including the newline at the end of every
row, which acts as a wall column) is packed into one Python integer,
one bit per cell, and one BFS level is a handful of big-integer shifts
and ORs done in C.  That is very fast when the shortest path is short
relative to the grid (open grids, random walls, looped mazes, rooms,
lattices), but its cost grows with path length times grid size, so it
is a poor fit for perfect mazes and long serpentine corridors, where
the frontier stays a few cells wide for tens of thousands of levels.

So the bitset search watches its own frontier width at a few level
checkpoints.  A frontier that is still tiny after 64-128 levels, with
most of the grid unvisited, means a corridor-like maze: the search is
abandoned and a plain level-list BFS over a mutable bytearray grid
(which visits each open cell once) finishes the job instead.  The
wasted bitset work before the switch is bounded by the checkpoint.

Parsing is bytes-only: read the file once, split mazes on the blank
line, locate S and E with bytes.find.  A straight unobstructed row or
column between S and E is answered directly.
"""

import os

# Translate grid bytes to ASCII bits for int(..., 2): open cells
# ('.', 'S', 'E') become '1'; walls and newlines become '0'.
_BIT_TABLE = bytes.maketrans(b"#\n.SE", b"00111")

# Frontier-width checkpoints for abandoning the bitset search:
# level -> frontier width below which the maze is corridor-like.
_CHECKPOINTS = {64: 4, 128: 24, 256: 32, 512: 32, 1024: 32, 2048: 32}


def solve_bfs(maze, stride, start, exit_, walk=False):
    """Level-list BFS on a mutable bytearray grid.

    The grid is padded with a wall row above and below; the newline at
    the end of each row is the wall column on the right and the
    previous row's newline guards the left edge, so neighbour indices
    need no bounds checks.  Visited cells are overwritten with '#',
    the same value as a wall, so one comparison rejects both.

    With walk=True (the bitset search saw a frontier of at most two
    cells, as in a one-cell-wide corridor or a perfect maze) a
    one-cell frontier is followed directly along its forced chain
    instead of allocating a fresh level list per step.
    """
    grid = bytearray(b"#" * stride + maze + b"\n" + b"#" * stride)
    start += stride
    exit_ += stride
    grid[start] = 35  # '#'
    grid[exit_] = 46  # '.' so the search can step onto it
    frontier = [start]
    dist = 0
    while frontier:
        if walk and len(frontier) == 1:
            cell = frontier[0]
            while True:
                count = 0
                only = -1
                extra = None
                nb = cell - 1
                if grid[nb] == 46:
                    if nb == exit_:
                        return dist + 1
                    count = 1
                    only = nb
                nb = cell + 1
                if grid[nb] == 46:
                    if nb == exit_:
                        return dist + 1
                    count += 1
                    if count == 1:
                        only = nb
                    else:
                        extra = [only, nb]
                nb = cell - stride
                if grid[nb] == 46:
                    if nb == exit_:
                        return dist + 1
                    count += 1
                    if count == 1:
                        only = nb
                    elif count == 2:
                        extra = [only, nb]
                    else:
                        extra.append(nb)
                nb = cell + stride
                if grid[nb] == 46:
                    if nb == exit_:
                        return dist + 1
                    count += 1
                    if count == 1:
                        only = nb
                    elif count == 2:
                        extra = [only, nb]
                    else:
                        extra.append(nb)
                if count == 0:
                    return -1
                if count > 1:
                    for nb in extra:
                        grid[nb] = 35
                    frontier = extra
                    dist += 1
                    break
                grid[only] = 35
                cell = only
                dist += 1
            continue
        nxt = []
        append = nxt.append
        for cell in frontier:
            nb = cell - 1
            if grid[nb] == 46:
                grid[nb] = 35
                append(nb)
            nb = cell + 1
            if grid[nb] == 46:
                grid[nb] = 35
                append(nb)
            nb = cell - stride
            if grid[nb] == 46:
                grid[nb] = 35
                append(nb)
            nb = cell + stride
            if grid[nb] == 46:
                grid[nb] = 35
                append(nb)
        if exit_ in nxt:
            return dist + 1
        frontier = nxt
        dist += 1
    return -1


def solve_bitset(maze, stride, start, exit_, manhattan):
    """Bitset BFS.

    Returns (answer, 0), or (None, frontier_width) when the maze
    looks corridor-like and the caller should fall back to solve_bfs.
    """
    data = maze + b"\n"  # every row ends with its wall-column newline
    n = len(data)
    # int(bits, 2) puts the first byte at the most significant bit.
    # Reverse the grid when S sits in the first half so the frontier
    # starts at the low-bit end and the big integers stay as short as
    # possible while it spreads.  Reversal mirrors the grid (the wall
    # column moves to the left); distances are unchanged.
    if start < n // 2:
        data = data[::-1]
        start = n - 1 - start
        exit_ = n - 1 - exit_
    unvisited = int(data.translate(_BIT_TABLE), 2)
    frontier = 1 << (n - 1 - start)
    target = 1 << (n - 1 - exit_)
    unvisited ^= frontier
    dist = 0
    while True:
        dist += 1
        frontier = (
            (frontier << 1)
            | (frontier >> 1)
            | (frontier << stride)
            | (frontier >> stride)
        ) & unvisited
        if not frontier:
            return -1, 0
        # The exit cannot be reached in fewer than manhattan moves.
        if dist >= manhattan and frontier & target:
            return dist, 0
        unvisited ^= frontier
        limit = _CHECKPOINTS.get(dist)
        if limit is not None:
            width = frontier.bit_count()
            if width < limit and unvisited.bit_count() > 1000:
                # Corridor-like maze: path length will dwarf the grid.
                return None, width


def solve_maze(maze):
    nl = maze.find(b"\n")
    stride = nl + 1 if nl >= 0 else len(maze) + 1
    start = maze.find(b"S")
    exit_ = maze.find(b"E")
    sr, sc = divmod(start, stride)
    er, ec = divmod(exit_, stride)
    manhattan = abs(sr - er) + abs(sc - ec)
    if manhattan == 1:
        return 1
    if sr == er:
        lo, hi = (start, exit_) if start < exit_ else (exit_, start)
        if b"#" not in maze[lo:hi]:
            return manhattan
    elif sc == ec:
        lo, hi = (start, exit_) if start < exit_ else (exit_, start)
        if b"#" not in maze[lo:hi:stride]:
            return manhattan
    answer, width = solve_bitset(maze, stride, start, exit_, manhattan)
    if answer is None:
        answer = solve_bfs(maze, stride, start, exit_, walk=width <= 2)
    return answer


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    answers = []
    for maze in data.split(b"\n\n"):
        if maze.endswith(b"\n"):
            maze = maze[:-1]
        if maze:
            answers.append(str(solve_maze(maze)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open("/output/" + out_name, "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
