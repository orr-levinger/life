# Prey a beginner can catch: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** eyes cost a quarter, critters run from a creature within 3 (a world rule) at 0.2 a step and plankton at 0.1,
in new worlds and in a world reloaded from a save made before.

**Architecture:**
- `src/rules.py`: `COSTS`' `vision_cost` is `SEEING / 8.0`. A new `Rule("critter_flee", "world", "A small animal runs
  from the nearest creature within this distance", 3.0, 0.0, 20.0)` beside `critter_speed`, with its words in the
  rules' words. `critter_speed` starts at 0.2, `plankton_speed` at 0.1.
- `src/critters.py`: the constant `FLEE` is removed; the flee query reads `world.rules["critter_flee"]`.
- `src/saves.py`: `_easier_prey(about)`, called with the other such steps before the rules are made: when
  `"critter_flee"` is not in `about["rules"]`, `vision_cost` and `cost.vision_cost.top` (where saved) × 0.25,
  `critter_speed` 0.25 → 0.2 and `plankton_speed` 0.15 → 0.1 (other values kept). `critter_flee` then comes from the
  starting rules.

**Tech Stack:** Python, `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-05-easier-prey-design.md`. The owner, 2026-12-05: "make eyes cheaper. And
make critters start running later"; "Reduce from 0.25 to 0.2 and from 0.15 to 0.1"; "3"; the world being played too.

## Global Constraints

- Only these three rules change; hearing, corpses, the exam's world (`TODAY_COSTS`) and hits stay.
- A save made after this change reloads exactly as saved.
- One commit per task.

## Review Focus

- The flee distance is read from the world's rules, never a constant.
- The save step runs once per old save (the `critter_flee` marker) and keeps a value the owner set.

### Task 1: the three rules, in new worlds and old saves

**Files:** `src/rules.py`, `src/critters.py`, `src/saves.py`; tests `tests/test_costs.py`, `tests/test_critters.py`,
`tests/test_saves.py`.

- [x] **Step 1: tests first.**
  - `tests/test_costs.py`: `NATURE["vision_cost"]` is `0.025 / (math.pi * 9.0) / 4` (`SEEING / 8`).
  - `tests/test_critters.py`: `test_their_speeds` expects (0.2, 0.1) and `critter_flee` 3.0;
    `test_it_runs_from_a_creature_within_the_rule`: a critter 3.5 from a creature keeps its heading, one 2.5 away turns
    away; with `world.rules["critter_flee"] = 6.0` one 5 away turns away. The existing flee test's "0.25 a step"
    comment becomes the world's speed.
  - `tests/test_saves.py` `test_a_save_from_before_gets_easier_prey`: a world saved, its saved `about["rules"]` given
    `vision_cost` 0.00088, `cost.vision_cost.top` 0.00088, `critter_speed` 0.25, `plankton_speed` 0.15 and no
    `critter_flee`; reloaded: 0.00022, 0.00022, 0.2, 0.1, `critter_flee` 3. Critters saved at 0.5: kept 0.5. A save with
    `critter_flee` 5 and `vision_cost` 0.0004: reloaded unchanged.
  Done 2026-12-05 (the owner: "Yes"). The flee test measures along the ground (a point's move is ÷ the planet's radius).
- [x] **Step 2: run them before the change.** `python -m unittest tests.test_costs tests.test_critters
  tests.test_saves`: the new and changed tests FAIL (natural price 4× too high, speeds 0.25/0.15, no `critter_flee`);
  the others pass.
  Done: 4 FAIL: natural `vision_cost` 0.00088 != 0.00022; speeds (0.25, 0.15) != (0.2, 0.1); a critter 3.5 away moved 0.497 from where it went alone (it ran, FLEE 4); the old save kept 0.00088.
- [x] **Step 3: the change**, as in Architecture. The same command gives `OK`; `python -m unittest tests.test_rules
  tests.test_world_rules` gives `OK`.
  Done: `Ran 49 tests ... OK`; `tests.test_rules tests.test_world_rules`: `Ran 95 tests ... OK`.
- [x] **Step 4: the owner's save.** `aws s3 cp s3://life-reports-e78c2aad/mac/20261204-174321-1-learning/saves/step-0374000.npz`
  into the scratchpad (profile `orr-personal`); a script loads it with `src/saves.py` on this worktree's code and prints
  `vision_cost`, `cost.vision_cost.top`, `critter_speed`, `plankton_speed`, `critter_flee`: 0.00022 (× 0.25 of the
  saved), its top × 0.25, 0.2, 0.1, 3.0.
  Done: `vision_cost` and its top saved 0.000884 -> 0.000221; critters 0.25 -> 0.2; plankton 0.15 -> 0.1; `critter_flee` none -> 3.0.
- [x] **Step 5: on a running world.** A page server on this worktree's code with an empty runs folder in the scratchpad
  (port 8773); a small world (half the size, half the creatures) started from its Start. The Rules page lists
  `critter_flee` at 3; within 5,000 steps the Species page's diet shows critter or plankton bites above 0 (read by
  script). A screenshot to the owner; the world stopped, the pane closed, the server stopped.
  Done: world 20261205-084450-7-learning (radius 18.5, 100 creatures): Rules lists `critter_flee` 3, critters 0.2,
  plankton 0.1, `vision_cost` 0.0000221 (a tenth of the new top); by step 1,000 the diet had 60 critter and 15 plankton
  bites (and 225 corpse bites). Screenshot sent; world stopped, pane closed, server stopped.
- [x] **Step 6: commit "Prey a beginner can catch: cheaper eyes, critters run later and slower".** The commit judge
  passes; `git show --stat HEAD` shows only the three source files, the three test files and this plan.
  Done: this commit.

### Task 2: all tests, pushed

- [x] **Step 1: all tests.** `python scripts/run_tests.py`. Files over its 300 s limit run alone, 4 at a time, said
  plainly. Every file `ok`.
  Done 2026-12-05: the run went over 300 s (27 files ok); the other 40 ran alone, 4 at a time: 39 ok
  (`test_evolve_runs` 362 s alone), `test_same_world` FAIL (its fixed world has critters, now slower and running later).
- [x] **Step 1a (added with the owner's "Ok", 2026-12-05): the fixed world recorded again.**
  `python -m scripts.record_same_world`, then `python -m unittest tests.test_same_world` gives `OK`; commit "The fixed
  world recorded with easier prey" (`tests/data/same_world/recording.npz` and this plan).
  Done: "recorded 122 arrays"; `Ran 1 test ... OK`.
- [x] **Step 2: push, after the owner's yes.** `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`.
  Done 2026-12-05: pushed on the owner's "Ok" (re-record, then push).

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The three rules, new worlds and old saves | `python -m unittest tests.test_costs tests.test_critters tests.test_saves` | `OK`, after the FAILs of Step 2 |
| 2 | The owner's world gets them | Task 1 Step 4 | 0.00022-scale eyes, 0.2, 0.1, 3.0 |
| 3 | A running world uses them | Task 1 Step 5 | `critter_flee` 3 listed; small-animal bites above 0 |
| 4 | Nothing else broken | `python scripts/run_tests.py`, slow files alone; `tests.test_same_world` after Step 1a | every file `ok` |
| 5 | Pushed (after the owner's yes) | `git log origin/master -1` | Task 1's commit |
| 6 | Carnivores appear on the Mac | the owner watches ~50,000 steps | not checkable from here; said plainly |
