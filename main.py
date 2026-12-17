"""Fastest maze shortest-path solver.

Strategy
--------
Cheap exact shortcuts first, each a C-speed scan or a few integer ops:

* S next to E, a clear straight row/column between them, or no walls
  at all: the answer is the Manhattan distance.
* S or E walled in on all four sides: -1.
* A monotone path (only moves that shrink the Manhattan distance):
  the answer is the Manhattan distance.  Checked by a row-by-row (or
  column-by-column, whichever iterates fewer lines) bitmask DP: the
  reachable columns of a row are one Python int, flooded sideways
  through open cells with doubling jumps.  This settles open grids,
  sparse random walls, lattices, rooms and many looped mazes in about
  a millisecond where a level-by-level search needs tens.
* A full row of walls between S and E: -1 (one bytes.find).

Everything else gets a level-by-level breadth-first search over a
whole-grid bitset: the grid (including the newline at the end of every
row, which acts as a wall column) is packed into one Python integer,
one bit per cell, and one BFS level is a handful of big-integer shifts
and ORs done in C.  The search starts from whichever of S and E lies
nearer an end of the packed data, oriented so the frontier grows from
the low-bit end and the integers stay as short as possible.  A very
wide grid is transposed first, so the frontier's integer grows by the
short side per level instead of the long one.

The bitset search is very fast when the shortest path is short
relative to the grid, but its cost grows with path length times grid
size, so it is a poor fit for perfect mazes and long serpentine
corridors, where the frontier stays a few cells wide for tens of
thousands of levels.  So it watches its own frontier width at a few
level checkpoints: a frontier still tiny after 64-128 levels, with
most of the grid unvisited, means a corridor-like maze, and a plain
level-list BFS over a mutable bytearray grid (which visits each open
cell once) finishes the job instead.  The wasted bitset work before
the switch is bounded by the checkpoint.

Parsing is bytes-only: read the file once, split mazes on the blank
line, locate S and E with bytes.find.
"""

import os

# Translate grid bytes to ASCII bits for int(..., 2): open cells
# ('.', 'S', 'E') become '1'; walls and newlines become '0'.
_BIT_TABLE = bytes.maketrans(b"#\n.SE", b"00111")

# Frontier-width checkpoints for abandoning the bitset search:
# level -> frontier width below which the maze is corridor-like.
_CHECKPOINTS = {64: 4, 128: 24, 256: 32, 512: 32, 1024: 32, 2048: 32}


def _flood(x, open_mask, limit, forward):
    """Propagate reachable bits x sideways through open_mask.

    Moves at most `limit` cells toward decreasing bit position when
    forward, else toward increasing bit position, never crossing a
    wall.  Doubling jumps: a jump of k cells is allowed only where
    the k cells stepped onto are all open, which the mask tracks.
    """
    if x == open_mask:
        return x
    mask = open_mask
    k = 1
    if forward:
        while k <= limit:
            y = x | ((x >> k) & mask)
            if y == x:
                break
            x = y
            if x == open_mask:
                break
            mask &= mask >> k
            k <<= 1
    else:
        while k <= limit:
            y = x | ((x << k) & mask)
            if y == x:
                break
            x = y
            if x == open_mask:
                break
            mask &= mask << k
            k <<= 1
    return x


def _monotone(maze, stride, sr, sc, er, ec):
    """True if a Manhattan-length path from S to E exists.

    Only moves that shrink the Manhattan distance are allowed, so the
    reachable set advances one row (or column) at a time; within a
    line it floods sideways toward E's column (or row).  Iterating
    the shorter span keeps the Python loop short.  Bit for column c
    of a row is 1 << (C - 1 - c), matching int(row_bits, 2); bit for
    row r of a column is 1 << (R - 1 - r) likewise.
    """
    cols = stride - 1
    if abs(er - sr) <= abs(ec - sc):
        reach = 1 << (cols - 1 - sc)
        target = 1 << (cols - 1 - ec)
        step = 1 if er > sr else -1
        forward = ec > sc
        limit = abs(ec - sc)
        r = sr
        while True:
            open_mask = int(maze[r * stride:r * stride + cols].translate(_BIT_TABLE), 2)
            x = reach & open_mask
            if not x:
                return False
            x = _flood(x, open_mask, limit, forward)
            if r == er:
                return bool(x & target)
            reach = x
            r += step
    else:
        rows = (len(maze) + 1) // stride
        reach = 1 << (rows - 1 - sr)
        target = 1 << (rows - 1 - er)
        step = 1 if ec > sc else -1
        forward = er > sr
        limit = abs(er - sr)
        c = sc
        while True:
            open_mask = int(maze[c::stride].translate(_BIT_TABLE), 2)
            x = reach & open_mask
            if not x:
                return False
            x = _flood(x, open_mask, limit, forward)
            if c == ec:
                return bool(x & target)
            reach = x
            c += step


def _isolated(maze, pos, r, c, stride):
    """True if every neighbour of the cell at pos is a wall or off-grid."""
    return ((r == 0 or maze[pos - stride] == 35) and
            (pos + stride >= len(maze) or maze[pos + stride] == 35) and
            (c == 0 or maze[pos - 1] == 35) and
            (c >= stride - 2 or maze[pos + 1] == 35))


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
    if _isolated(maze, start, sr, sc, stride) or _isolated(maze, exit_, er, ec, stride):
        return -1
    if b"#" not in maze:
        return manhattan
    if sr != er and len(maze) >= 16384:
        # A full row of walls strictly between S and E blocks every path.
        wall_row = b"#" * (stride - 1)
        lo_r, hi_r = (sr, er) if sr < er else (er, sr)
        pos = maze.find(wall_row)
        while pos >= 0:
            if pos % stride == 0 and lo_r < pos // stride < hi_r:
                return -1
            pos = maze.find(wall_row, pos + 1)
    if manhattan >= 48 and len(maze) >= 4096 and sr != er and sc != ec:
        if _monotone(maze, stride, sr, sc, er, ec):
            return manhattan
    rows = (len(maze) + 1) // stride
    cols = stride - 1
    if cols >= 4 * rows and manhattan >= 256 and len(maze) >= 32768:
        # Transpose a very wide grid: the bitset frontier's integer
        # then grows by the short side per level, not the long one.
        maze = b"\n".join(bytes(t) for t in zip(*maze.split(b"\n")))
        stride = rows + 1
        start = sc * stride + sr
        exit_ = ec * stride + er
        sr, sc, er, ec = sc, sr, ec, er
        rows, cols = cols, rows
    return _solve_bitset(maze, stride, start, exit_, manhattan)


def _solve_bitset(maze, stride, start, exit_, manhattan):
    """Bitset BFS from whichever endpoint lies nearer an end of the data.

    Falls back to solve_bfs when a checkpoint shows a corridor-like
    frontier.  Distances are the same from either endpoint.
    """
    data = maze + b"\n"  # every row ends with its wall-column newline
    n = len(data)
    ds = start if start < n - 1 - start else n - 1 - start
    de = exit_ if exit_ < n - 1 - exit_ else n - 1 - exit_
    if de < ds:
        start, exit_ = exit_, start
    # int(bits, 2) puts the first byte at the most significant bit.
    # Reverse the grid when the source sits in the first half so the
    # frontier starts at the low-bit end and the big integers stay as
    # short as possible while it spreads.  Reversal mirrors the grid
    # (the wall column moves to the left); distances are unchanged.
    if start < n // 2:
        data = data[::-1]
        src = n - 1 - start
        dst = n - 1 - exit_
    else:
        src, dst = start, exit_
    unvisited = int(data.translate(_BIT_TABLE), 2)
    frontier = 1 << (n - 1 - src)
    target = 1 << (n - 1 - dst)
    unvisited ^= frontier
    checkpoints = _CHECKPOINTS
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
            return -1
        # The exit cannot be reached in fewer than manhattan moves,
        # and the grid is bipartite, so its parity is fixed too.
        if dist >= manhattan and (dist ^ manhattan) & 1 == 0 and frontier & target:
            return dist
        unvisited ^= frontier
        limit = checkpoints.get(dist)
        if limit is not None:
            width = frontier.bit_count()
            if width < limit and unvisited.bit_count() > 1000:
                # Corridor-like maze: path length will dwarf the grid.
                return solve_bfs(maze, stride, start, exit_, walk=width <= 2)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    answers = []
    for maze in data.split(b"\n\n"):
        if maze.endswith(b"\n"):
            maze = maze[:-1]
        if maze:
            answers.append(str(solve_maze(maze)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
