# The Species Dashboard, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The Species page becomes one dashboard: totals, a zoomable tree, a species list, the picked species with its
body and growth chart, its living creatures in a table, and each creature's drawer.

**Architecture:** `src/evolve.py`: `world_alive(world)` (every living creature, as `world_view` sends a creature, plus
its species, parent, generation, lifespan, eaten/earned/spent) written to `alive.json` every `alive_seconds` (a new
rule in `src/rules.py`, group "runner", 3 s). `src/viewer.py`: `/alive?run=`. `src/viewer.html`: the Species section
rebuilt from today's parts: the tree's SVG inside a zoom/pan box (viewBox changed by wheel, drag, −/+/Fit); the species
table with sparklines from `counts`; the species card with `Planet.makeBodyView` for its typical body and an SVG line of
`counts`; a creatures table from `/alive`; a drawer with its own `makeBodyView`, Follow (`follow(id)` after `jumpIn`) and
Copy to Make (`setMade` from the creature's genes).

**Tech Stack:** Python 3.12 (unittest), JavaScript (three.js).

**Spec:** `docs/superpowers/specs/2026-11-29-species-dashboard-design.md`. Approved by the owner, 2026-11-29, after the
mockup and the pictures: "build it locally start it i want to see it".

## Global Constraints

- Nothing in the world changes. Built and checked locally; pushed only when the owner says so.
- One commit per task.

### Task 1: The world writes every living creature

**Files:** Modify `src/evolve.py`, `src/rules.py`, `src/viewer.py`. Tests: `tests/test_evolve_runs.py`, `tests/test_viewer.py`.

- [x] Step 1: tests first: a watched-or-not run writes `alive.json` with every living creature, each with its id,
  species, generation and genes; the viewer serves it at `/alive`. Run → FAIL.
  Done: FAIL (`No such file … alive.json`; `/alive` not JSON).
- [x] Step 2: the changes. Run `python -m unittest tests.test_evolve_runs tests.test_viewer tests.test_same_world tests.test_rules` → OK.
  Done: `Ran 164 tests … OK`; the view's creature and the list's share one `_creature_view` (one place).
- [x] Step 3: the cost on a full-size world (600 creatures): writing `alive.json` every 3 s, under 2 % of the step
  time; the numbers here.
  Done: 600 learners, a step 226 ms; `alive.json` 33.8 ms (524 KB) each 3 s: 1.13 % of the time.
- [x] Step 4: commit "The world writes every living creature".

### Task 2: The dashboard

**Files:** Modify `src/viewer.html`. Test: `tests/test_viewer.py`.

- [x] Step 1: tests first: the Species section has the totals, the tree's zoom (−, +, Fit, wheel, drag), the species
  list, the species chart and live body, the creatures table, the drawer with Follow in Live and Copy to Make. Run → FAIL.
  Done: FAIL (`'id="sp-totals"' not found`).
- [x] Step 2: the changes. Run `python -m unittest tests.test_viewer` → OK.
  Done: `Ran 123 tests … OK` (two older tests look for the list's code in `drawSpeciesList`).
- [x] Step 3: a half-size check world on port 8777, left running for the owner: screenshots of the totals and tree,
  a zoomed tree, a picked species, its creatures table and a creature's drawer; Follow lands in Live following it.
  Done: totals, tree (5 species by step 1,250), list with pictures and lines, card with its orbitable body and growth
  chart, 126 creatures in the table, drawer of creature 64 with its own body; Follow in Live opened Live following
  64; four wheel turns narrowed the tree's view (440 × 290 to 252 × 166). Found and fixed on screen: blank zoom
  buttons (the page's button style), the list's lines stretched by the page's chart style (sized), names blown up
  on a small tree (more room), the live bodies tiny against a size-8 ring (the ring: the biggest alive now).
- [x] Step 4: `python scripts/run_tests.py` → OK under 300 s (or each file still running OK alone, said plainly);
  commit "The Species dashboard". Pushed only when the owner says so.
  Done: no failure; over 300 s with the check world running on the box (`test_evolve`, `test_evolve_runs`,
  `test_viewer`, `test_water` still running); alone: `Ran 140 tests … OK`, `Ran 47 tests … OK`. Not pushed.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Every creature written | Task 1's tests | `OK` |
| 2 | It costs little | Task 1 Step 3 | under 2 % |
| 3 | The dashboard's parts | Task 2's test | `OK` |
| 4 | The owner sees it | Task 2 Step 3 | screenshots; the world left running |

Anything not done or not proven is reported as such, first.
