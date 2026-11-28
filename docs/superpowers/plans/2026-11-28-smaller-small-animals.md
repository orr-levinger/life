# Small Animals Drawn Smaller, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Critters and plankton are drawn half as long as the smallest creature can be.

**Architecture:** `src/evolve.py` `world_view` adds `"smallest": gene.size.low × body_radius` to the picture.
`src/static/planet.js` measures each small animal's model once (`computeBoundingBox`, its length along +x) and, in
`drawFood`, scales a critter or plankton to `picture.smallest ÷ that length`; one function `smallAnimalScale(kind,
smallest)` does it (exported for the node test).

**Tech Stack:** Python 3.12 (unittest), JavaScript (three.js), node for the page test.

**Spec:** `docs/superpowers/specs/2026-11-28-smaller-small-animals-design.md`.

## Global Constraints

- Only the drawing changes: nothing in the world (the recording `tests/test_same_world.py` stays OK).
- One place for the smallest size: the world's rules, sent in the picture.
- One commit.

## Review Focus

- The drawn length comes from the rules, not a number copied into the page.

### Task 1: Drawn smaller

**Files:** Modify `src/evolve.py` (`world_view`), `src/static/planet.js` (`smallAnimalScale`, `drawFood`). Tests:
`tests/test_evolve_runs.py` (the view's `smallest`), `tests/test_viewer.py` (node: the drawn length).

- [ ] Step 1: tests first: the view of a world on today's rules has `smallest` 0.2; node runs `smallAnimalScale` for
  "critter" and "plankton" with smallest 0.2 and the drawn length (model length × scale) is 0.2. Run `python -m
  unittest tests.test_evolve_runs tests.test_viewer` → FAIL (no `smallest`, no `smallAnimalScale`).
- [ ] Step 2: the changes. Run `python -m unittest tests.test_evolve_runs tests.test_viewer tests.test_same_world
  tests.test_critters` → OK.
- [ ] Step 3: a half-size check world (its own viewer, port 8777): a screenshot with a critter beside a size-1
  creature; sent to the owner; the world, its viewer and the pane stopped.
- [ ] Step 4: `python scripts/run_tests.py` → OK under 300 s (or each file still running OK alone, said plainly);
  commit "Small animals drawn smaller"; push to `evolve-from-scratch`.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The picture says the smallest size | Step 1's view test | `OK` |
| 2 | Drawn at half the smallest creature | Step 1's node test | `OK` |
| 3 | The world unchanged | `python -m unittest tests.test_same_world` | `OK` |
| 4 | The owner sees it | Step 3's screenshot | a critter about half a size-1 creature's length |
| 5 | Pushed | `git ls-remote origin evolve-from-scratch` | the commit's hash |

Anything not done or not proven is reported as such, first.
