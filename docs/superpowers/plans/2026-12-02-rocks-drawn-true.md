# Rocks drawn where they block: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** each rock is drawn with its foot exactly on its blocking circle and no part past it.

**Architecture:** `src/static/planet.js` only: `rockGeometry(seed)` makes a unit rock whose ground ring (local y ≤ 0)
has horizontal radius exactly 1 and whose upper part never goes past 1; `makeTerrain` stands it on the ground with no
sinking (lift 0) and is exported for the test.

**Tech Stack:** JavaScript (three.js), Node for the test, Python `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-02-rocks-drawn-true-design.md` (approved by the owner, 2026-12-02: "yes").

## Global Constraints

- The picture only: no file under `src/` but `src/static/planet.js` changes; the world's rules do not change.
- Rocks stay bumpy (two seeds give different shapes).
- One commit per task.

## Review Focus

- A rock made of several overlapping circles: each circle drawn on its own circle (the test's rock has two).
- A big rock on a small planet: the foot still meets the curved ground (the skirt); seen in the 3D check.

### Task 1: Rocks drawn on their circles

**Files:** modify `src/static/planet.js` (`rockGeometry`, `makeTerrain`, its `export`); test `tests/test_rocks_drawn.py`
(new).

**Interfaces:** `export function makeTerrain(terrain, R) -> THREE.Group` (as today, now exported). Its rocks' mesh is
the group's first child when the terrain has rocks.

- [x] Step 1: the test, `tests/test_rocks_drawn.py`. It imports `/static/planet.js` in Node with the import hooks of
  `tests/test_look.py` (`HOOKS`), calls `makeTerrain` on a terrain with one rock of two caps on a ball of `R = 100`:
  caps `[0, 1, 0, 1.0]` and the point 1.2 away along the ground from it, radius 0.8; no trees, ponds or beds. For each
  vertex of the rock mesh it takes the arc to the nearest cap's centre (`R × angle`) and the height `|v| − R`.
  - `test_no_part_is_past_its_circle`: for every vertex, its arc to some cap is ≤ that cap's radius × 1.01.
  - `test_the_foot_is_on_the_circle`: the vertices with height ≤ 0 number at least 12, and each lies on some cap's
    circle: for some cap, `|arc − radius| ≤ radius × 0.01`.
  - `test_rocks_stay_bumpy`: `makeTerrain` of the same terrain with the caps swapped (another seed per cap) gives a
    rock mesh whose vertex positions differ.
  - Done 2026-12-02.
- [x] Step 2: run `python -m unittest tests.test_rocks_drawn` → FAIL: `makeTerrain` is not exported. Then, with only
  the `export` added (kept for Step 3), run again → FAIL in the first two tests (points past the circle; the foot
  inside it), recording the worst ratios.
  - Done 2026-12-02: first `TypeError: makeTerrain is not a function`; with the export, `FAILED (failures=2)`: a point
    at 1.126 of its circle's radius (`not less than or equal to 1.01`), a foot point 0.708 off its circle.
- [x] Step 3: the change in `src/static/planet.js`:
  - `rockGeometry(seed)`: from the same icosahedron, every vertex with local y ≤ 0 goes to horizontal radius exactly 1
    at y = −0.15 (the skirt); every vertex above keeps its sphere height pushed by `1 + 0.25 × noise` and its
    horizontal radius `sqrt(1 − y²)` times `1 − 0.25 × |noise|`, so never past 1.
  - `makeTerrain`: a rock stands with `standOn(at, p, R, 0)` (was `-0.15 * r`); its scale stays `(r, h, r)`.
  - Run `python -m unittest tests.test_rocks_drawn tests.test_look tests.test_tilt` → `OK`.
  - Done 2026-12-02: `Ran 11 tests`, `OK`.
- [x] Step 4: seen in 3D. On the running page server (port 8765), a half-size world is opened in Live, zoomed on rocks
  side by side; a screenshot shows the rocks' feet round and the creatures' rings never inside a rock. The browser pane
  is closed after.
  - Done 2026-12-02, on a server of this worktree (port 8771; 8765 serves the main checkout), a half-size world
    (`planet_radius` 18.5, `first_creatures` 100): rocks drawn with round feet, no error from the rocks (the console's
    404s were the empty charts of a world with no data yet). Pane closed, server stopped.
- [x] Step 5: all tests: `python scripts/run_tests.py`; the files over its 300 s limit are run alone and said plainly.
  Every file `ok`.
  - Done 2026-12-02: `run_tests.py` stopped at its 300 s limit with 34 files `ok`; the other 30 run alone, 4 at a time:
    all `exit 0`. Over the limit: `test_evolve_runs` 244 s alone (`test_evolve` 280 s in the suite).
- [x] Step 6: commit "Rocks drawn where they block". Check: `git show --stat HEAD` shows only `src/static/planet.js`,
  `tests/test_rocks_drawn.py` and this plan.

### Task 2: Pushed

- [ ] Step 1: ask the owner. On their yes, push `HEAD:evolve-from-scratch` and `HEAD:master`, after
  `git merge-base --is-ancestor origin/<branch> HEAD` for each.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Rocks on their circles | `python -m unittest tests.test_rocks_drawn` | `OK` (and FAIL before the change, Step 2) |
| 2 | Seen in 3D | Step 4 screenshot | round feet, no ring inside a rock |
| 3 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file OK |
| 4 | Only the picture changed | `git show --stat HEAD` | only `src/static/planet.js`, the test, this plan |
| 5 | Pushed (after the owner's yes) | `git log origin/master -1` | this plan's commit |
