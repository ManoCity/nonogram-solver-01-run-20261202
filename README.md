[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/ManoCity/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/ManoCity/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram solver

A nonogram solver for [nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202)
(`main.ts`, one file, no dependencies). It answers all ten puzzles of a
set in one run:

```
node /bot/main.ts
```

reading `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writing
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`).

Exact line solving by dynamic programming, propagated to a fixed point,
then probing (each unknown cell tried both ways, a value that
contradicts is ruled out), then depth-first search that branches on the
line with the fewest consistent placements, or on one cell when no line
has few. A puzzle the search cannot finish in budget is answered with
its partial grid, so the run always finishes in format.

Deterministic: the work is budgeted by counting line solves, never by
the clock, and every choice follows a fixed order. Two runs on the same
set write the same bytes. The hot path allocates nothing per line solve
(one scratch block per puzzle), so it stays well inside the 512 MB
limit.

Practice set (kit's `grade-local`, process driver): **600,000** —
i001–i006 solved, i007–i010 unanswered. The house baseline
(line-guess 1.0.0) scores 200,000 on the same set. One execution takes
about 6 seconds of the 60 second wall budget. A puzzle the root probe
leaves with more than 1,000 unknown cells is skipped by the search
(the kit's own search spends over 2,000,000 line solves on such a
puzzle without solving it), so the big puzzles fail fast instead of
eating the wall.
