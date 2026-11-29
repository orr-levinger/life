# Small Animals Smooth and Slower, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Critters go 0.25 a step and plankton 0.15; both glide between pictures like creatures.

**Architecture:** `src/rules.py`: `critter_speed` start 0.25, `plankton_speed` start 0.15. `src/food.py`: `Food.key`
(None but for a small animal); `src/critters.py` `critter` gives each a key from a counter; a caught one keeps its key
(it no longer moves, so it never glides). `src/saves.py` keeps the key. `src/evolve.py` `world_view`: each food's
`key`. `src/static/small_animals.js`: `earlierPoints(before, now)` (each food's point in the picture before, by key, or
null); `src/static/planet.js` `drawFood` slerps a small animal from that point by `t`.

**Tech Stack:** Python 3.12 (unittest), JavaScript (node for the page test).

**Spec:** `docs/superpowers/specs/2026-11-29-small-animals-smooth-and-slower-design.md`. Approved by the owner,
2026-11-29: "fix it" (to: smooth motion, critters 0.25, plankton 0.15).

## Global Constraints

- Only the two speeds change in the world; the gliding is drawing only.
- One commit.

## Review Focus

- A small animal that is new or caught never glides from a wrong place.

### Task 1: Smooth and slower

**Files:** Modify `src/rules.py`, `src/food.py`, `src/critters.py`, `src/saves.py`, `src/evolve.py`,
`src/static/small_animals.js`, `src/static/planet.js`. Tests: `tests/test_critters.py`, `tests/test_evolve_runs.py`,
`tests/test_viewer.py`; `tests/data/same_world/recording.npz` made again.

- [x] Step 1: tests first: the speeds' start values (0.25, 0.15); a flee test at the new speed (5 steps: more than 1
  further); a save keeps the keys; the view's foods carry `key`; node: `earlierPoints` matches by key, null for a new
  one. Run `python -m unittest tests.test_critters tests.test_evolve_runs tests.test_viewer` → FAIL.
  Done: FAIL (`(0.5, 0.3) != (0.25, 0.15)`; no `Food.key`; no `earlierPoints`).
- [x] Step 2: the changes; `python scripts/record_same_world.py`. Run `python -m unittest tests.test_critters
  tests.test_evolve_runs tests.test_viewer tests.test_same_world tests.test_saves` → OK.
  Done: `recorded 122 arrays`; `Ran 175 tests … OK`.
- [x] Step 3: a half-size check world (port 8777): a critter's drawn place sampled each frame for 2 s: steps between
  frames small and even (the largest under 3 × the mean); the world, its viewer and the pane stopped.
  Done: 127 frames, each critter's drawn place read as the page set it: moving ones 0.012-0.019 a frame on average,
  at most 0.039 (2.1-2.8 × their mean; a jump would be 0.25); the world, its viewer and the pane stopped.
- [x] Step 4: `python scripts/run_tests.py` → OK under 300 s (or each file still running OK alone, said plainly);
  commit "Small animals smooth and slower"; push to `evolve-from-scratch`.
  Done: no failure; over 300 s with `test_evolve`, `test_evolve_runs`, `test_viewer`, `test_water` still running;
  alone: `test_evolve_runs`, `test_viewer` in Step 2 (OK), `test_evolve`, `test_water` `Ran 42 tests … OK`.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Slower | Step 1's rule test | `OK` |
| 2 | Smooth | Step 3's frame samples | no jump: largest step under 3 × the mean |
| 3 | Everything else works | `python scripts/run_tests.py` | `OK in … s (limit 300 s)`, or each file OK alone |
| 4 | Pushed | `git ls-remote origin evolve-from-scratch` | the commit's hash |

Anything not done or not proven is reported as such, first.
