# A Faster Step: No Whole-World Tables, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The same world, faster: the senses keep only nearby pairs, who-sees-whom after moving is worked out once,
trees and rocks are found by k-d trees built once, new food gathers positions once.

**Architecture:** `src/senses.py`: `_Eyes.distance` (a whole-world sheet) becomes `_Eyes.pairs(points, reach)` →
`(i, j, d)` arrays of the nearby pairs only (from `sphere.neighbours`); `cone`, `_in_sight`, `sense_all`,
`perceived`, `_eye_pixels`, `_ears`, `_calls_heard` work on those arrays (nearest per creature with `np.lexsort`, as
`_nearest_per_slice` already does). `perceived` returns the pairs; `src/world.py` `_teach` calls it once and gives it
to `_kin_shares` and `_show`. `src/terrain.py`: a k-d tree of the tree crowns made in `__init__` for `under_tree`;
`nearest_edges` uses the terrain's own rock tree (`self._tree`) and returns pairs. `src/world.py` `spawn_food` gathers
positions once and passes them to `_fits`.

**Tech Stack:** Python 3.12 (numpy, scipy `cKDTree`, unittest).

**Spec:** `docs/superpowers/specs/2026-11-28-no-whole-world-tables-design.md`. The spec and this plan approved by the
owner, 2026-11-28: "Yes".

## Global Constraints

- Nothing a creature senses, decides or does changes: the recording of today's world must match exactly (1e-9).
- No whole-world sheet is left in the step: no `np.full((len(...), len(...)), np.inf)` of lookers × things.
- Tests: the recording world is small (40 creatures, 30 steps); the whole suite under 300 s.
- One commit per task.
- It starts on top of the critters and plankton work (bodies-by-nature plan, Task 3), which is in the folder but not
  committed: Task 1 Step 1 commits it as it is, its cost noted as over 5 % on the half-size world and measured again
  in Task 4 here.

## Review Focus

- The recording matches before and after every task.
- The critters' cost after this work.

### Task 1: The recording of today's world

**Files:** Create `tests/same_world.py` (the fixed world and a stand-in learner that writes down `record` and `watch`),
`scripts/record_same_world.py` (writes `tests/data/same_world/recording.npz`), `tests/test_same_world.py`.

- [x] Step 1: commit the critters work as it is: `python -m unittest tests.test_critters tests.test_world_rules
  tests.test_saves tests.test_senses tests.test_viewer` → OK; commit "Critters and plankton" (bodies plan Task 3 Step
  4 marked: cost over 5 % on the half-size world, measured again in this plan's Task 4).
  Done: `Ran 243 tests … OK`; the whole suite: no failure, over 300 s (four files each OK alone).
- [x] Step 2: write `tests/same_world.py`: a radius-12 planet with 6 rocks, water, 8 trees, grass, fruit, algae,
  20 critters and 20 plankton, 40 instinct creatures (seed 3); `run(steps)` returns per step every creature's senses
  vector, the `perceived` table of who sees whom after moving, `_kin_shares` and the `watch` calls of `_show` (each
  creature taken as a learner for that call only, with the stand-in learner), and at the end every creature's and
  food's position and energy.
- [x] Step 3: `python scripts/record_same_world.py` writes the recording from today's code; `python -m unittest
  tests.test_same_world` → OK (today's code matches itself), under 20 s.
  Done: `recorded 122 arrays`; `Ran 1 test in 1.287s OK`. The world: 6 rocks, 7 trees, water, 4 algae beds, attacks
  on; by step 30: 70 creatures (births), 93 grass, 2 fruit, 1 corpse, 20 critters, 20 plankton, 1,753 lessons
  (no algae had grown yet in 30 steps: algae is grass's food code with its own spot).
- [x] Step 4: commit "Recording of today's world" (`git show --stat`: the three files and the recording).

### Task 2: The eyes keep only nearby pairs

**Files:** Modify `src/senses.py` (`_Eyes.pairs`, `cone`, `_in_sight`, `sense_all`, `perceived`, `_eye_pixels`,
`_ears`, `_calls_heard`, `_caps_seen`), `src/terrain.py` (`nearest_edges` returns pairs, by `self._tree`;
`sight_blocked` takes pairs). Tests: `tests/test_same_world.py`, `tests/test_senses.py`, `tests/test_eyes.py`.

- [x] Step 1: test first: `tests/test_senses.py` gets a test that `_Eyes` has no `distance` (the sheet maker) and
  `perceived` returns pairs. Run → FAIL.
  Done: FAIL (`True is not false`; `too many values to unpack`).
- [x] Step 2: the changes. Run `python -m unittest tests.test_same_world tests.test_senses tests.test_eyes
  tests.test_stealth tests.test_call tests.test_kin tests.test_terrain tests.test_water` → OK.
  Done: `Ran 106 tests … OK` (with `test_size_curves`, `test_critters`); also `test_world_rules`, `test_learner`,
  `test_place`, `test_species`: `Ran 113 tests … OK`. The same world matches exactly. `perceived` returning pairs
  moved its callers with it: `src/world.py` (`_kin_shares`, `_show`, the same order as before), `tests/same_world.py`,
  a `perceives` helper in `tests/helpers.py` for the tests that asked one pair (`test_senses`, `test_size_curves`,
  `test_stealth`), the kin test's stand-in answer; `Terrain.sight_blocked` (a sheet) became `ways_blocked` (pairs),
  its tests with it (`test_terrain`); the unused `_Eyes.toward` (a sheet) removed; `nearest_edges` shares
  `_caps_near` with `blocked_all` (one place).
- [x] Step 3: `grep -n "np.full((len" src/senses.py src/terrain.py` → nothing.
  Done: nothing.
- [x] Step 4: commit "The eyes keep only nearby pairs".

### Task 3: Once, not again

**Files:** Modify `src/world.py` (`_teach` calls `perceived` once for `_kin_shares` and `_show`; `spawn_food` gathers
positions once for `_fits`), `src/terrain.py` (a crown k-d tree for `under_tree`). Tests: `tests/test_same_world.py`,
`tests/test_kin.py`, `tests/test_terrain.py`.

- [x] Step 1: test first: `tests/test_kin.py` gets a test that one step of `_teach` calls `perceived` once (counted by
  a wrapper). Run → FAIL (2 today).
  Done: FAIL `2 != 1`.
- [x] Step 2: the changes. Run `python -m unittest tests.test_same_world tests.test_kin tests.test_terrain
  tests.test_world_rules tests.test_seasons tests.test_water tests.test_critters` → OK.
  Done: `Ran 145 tests … OK` (with `test_on_sphere`); the same world matches exactly. `_kin_shares` and `_show` take
  the once-worked-out pairs (`World._perceiving`); the kin test and a terrain test's stand-in for `_fits` take the
  new arguments.
- [x] Step 3: commit "Once, not again".

### Task 4: Measured

- [x] Step 1: measured with the scratchpad scripts `step_parts_1128.py` and `critters_cost_ab_1128.py`: the full-size
  world (600 learners) and the half-size one (100), a step's time and each part's share, before (the commit of Task
  1) and after; the critters' cost again on both. The numbers written here.
  Done 2026-11-28 (before: `a47dadf` in a scratch worktree; after: `f579202`; 100 steps after 60; the owner's
  world was running on the box too):
  - full size, 600 learners: **407 → 308 ms a step (24 % faster)**. Senses 26.1 % → 19.1 % (106 → 59 ms);
    brains learning (which holds who-sees-whom) 189 → 149 ms; food growing 16 → 6.5 ms.
  - half size, 100 learners: **108 → 96 ms a step (11 % faster)**. Senses 19.1 % → 17.8 %; food growing 6.3 % →
    4.2 %.
  - the critters' cost after: full size +4.0 % (205 → 213 ms; their own code 2.1 ms); half size +7.9 to +8.5 %
    (3 rounds; their own code 3.1-3.6 ms). Still over 5 % on the half-size world: said to the owner.
- [x] Step 2: `python scripts/run_tests.py` → OK under 300 s; commit the plan's marks "A faster step: measured".
  Done: no test failed; the suite over 300 s with `test_evolve`, `test_evolve_runs`, `test_learner`, `test_viewer`
  still running; alone: `Ran 46 tests … OK` and `Ran 140 tests … OK`.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The same world | `python -m unittest tests.test_same_world` after Tasks 2 and 3 | `OK` |
| 2 | No whole-world sheet | `grep -n "np.full((len" src/senses.py src/terrain.py` | nothing |
| 3 | Who sees whom once | Task 3 Step 1's test | `OK` |
| 4 | Faster | Task 4 Step 1's numbers | the step faster on both worlds, before and after written here |
| 5 | Critters measured again | Task 4 Step 1's numbers | their cost written here (under 5 %, or said plainly) |
| 6 | Everything else works | `python scripts/run_tests.py` | `OK in … s (limit 300 s)` |

Anything not done or not proven is reported as such, first.
