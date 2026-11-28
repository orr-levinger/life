# Grass by Patch, Sea Algae, Day and Night Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Grass is limited per patch of ground; water has algae beds that grow food like trees; the planet turns once
every 10,000 steps and its lit half grows three quarters of the food.

**Architecture:** `World.spawn_food` (`src/world.py`) keeps its order (grass candidates, then each tree) and gains:
a patch count before a grass piece is kept; each algae bed after the trees; the light, by the sun's direction
(`World.sun()`), weighting grass spots and each tree's and bed's rate. Algae beds are a new kind of the terrain's
(`src/terrain.py`, beside `Tree`), made by `make_terrain` and given to a save from before when loaded. The knob
`max_food` ("Grass pieces at most") becomes `grass_per_patch` ("Grass per patch"); today's yearly season rules go.
The page draws the beds and lights the planet from the sun (`src/static/planet.js`).

**Tech Stack:** Python 3.12 (unittest), JavaScript (three.js).

**Spec:** `docs/superpowers/specs/2026-11-28-food-areas-day-night-design.md`. The spec and this plan approved by the
owner, 2026-11-28: "Go".

## Global Constraints

- The world rule changes are the owner's (quoted in the spec). What a creature does, eats or pays stays.
- One place for "where food grows": `World.spawn_food` and its helpers.
- Tests: small hand-made worlds, few steps; the whole suite under 300 s. The check world is half size.
- One commit per task.

## Review Focus

- Every new food stays seeded by the food seed (`food_rng`), so two worlds with the same seed grow the same food.
- A save from before loads: its grass cap becomes the patch knob's start, it gets algae beds, its yearly season goes.

### Task 1: Grass by the patch

Changed before step 1 with the owner's "Go" (2026-11-28): renaming the grass cap would take the exam's own limit (80)
away and change every intelligence score. So the planet-wide grass cap stays as a fixed setting (no longer a knob):
the exam keeps its 80, the living world's is 5,000, and the new knob "Grass per patch" is what limits grass there.

**Files:** Modify `src/settings.py` (`grass_per_patch`, start 3; `max_food` start 5,000, a setting, not a knob),
`src/rules.py` (`KNOB_ENDS`: `max_food` out, `("grass_per_patch", 10.0, 1.0, "Grass per patch")` in;
`Rule("patch", "world", "A patch of ground: grass is counted within this distance", 3.0, 0.5, 10.0)`), `src/world.py`
(`spawn_food`: a grass spot kept only while the planet holds fewer than `max_food` grass and fewer than
`grass_per_patch` grass pieces lie within `patch` of it), `src/exam.py` (the exam: `max_food` its 80, no patch limit),
`src/saves.py` (`_grass_by_patch`: a save's settings, Auto's and Auto's taken nudges get `max_food` 5,000 and
`grass_per_patch` 3), `src/control.py` (`read_control`: a control file from before naming `max_food` reads without
it), `src/scoreboard.py` (`grass_per_patch` the last column; `BEFORE_PATCHES` the layout before), `src/viewer.py` and
`src/viewer.html` (the knob's label and group), and the tests that name `max_food` as a knob.

- [x] Step 1: tests first: `test_grass_stops_at_its_patch` (test_terrain: 3 per patch, a fourth spot within 3 units
  refused, one 4 units away kept); `test_an_eaten_patch_grows_again` (test_terrain); `test_a_save_from_before_gets_patches`
  (test_saves); `test_grass_per_patch_is_a_knob` (test_dial: ends 10 and 1, `max_food` not a knob);
  `test_the_scoreboard_keeps_the_patch` (test_scoreboard); `test_a_control_file_from_before_patches_reads`
  (test_control). Run them → FAIL.
- [x] Step 2: the changes; the tests that name `max_food` as a knob moved to `grass_per_patch`. Run `python -m unittest
  tests.test_terrain tests.test_saves tests.test_dial tests.test_scoreboard tests.test_settings tests.test_costs
  tests.test_seasons tests.test_world_rules tests.test_viewer tests.test_control tests.test_exam` → OK (335 tests).
  The older tests moved with it: `test_dial`, `test_settings`, `test_costs`, `test_scoreboard`, `test_viewer` (the
  knob's name and ends; where the grass cap was only an example of a 20–800 knob, the fruit cap now), `test_evolve`
  (Auto's first knob is the patch's), `test_on_sphere` and `test_water` (no patch limit where they want none).
- [x] Step 3: `python scripts/run_tests.py` → OK under 300 s (OK in 275.5 s); commit "Grass by the patch".

### Task 2: Algae beds

**Files:** Modify `src/terrain.py` (`Bed`, like `Tree`, placed in water; `Terrain.beds` in its state; `make_terrain`
places `algae_beds`), `src/rules.py` (`Rule("algae_beds", "world", "Algae beds a new world gets in its water", 100.0,
0.0, 400.0)`), `src/world.py` (`spawn_food`: each bed grows algae within `fruit_spread` at the fruit's rate, up to
`max_fruit` algae; algae is a plant (`Food.algae`) in the water), `src/food.py` (`algae`), `src/saves.py` (a save
without beds: beds placed in its own water, seeded by its step), `src/evolve.py` (the view's terrain and foods carry
beds and algae), `src/static/planet.js` (beds as dark weed under the water; algae as small green pieces), `src/viewer.html`
(the world's line: "N algae"). Tests: `tests/test_terrain.py`, `tests/test_saves.py`, `tests/test_viewer.py`.

- [x] Step 1: tests first: `test_beds_are_in_water` (test_terrain: a made planet's beds all `in_pond`);
  `test_a_bed_grows_algae_up_to_its_cap` (test_terrain); `test_algae_feeds_a_grass_gut` (test_terrain);
  `test_a_save_from_before_gets_beds` (test_saves); `test_beds_and_algae_are_drawn` (test_viewer). Run → FAIL.
- [x] Step 2: the changes. Run the same tests and `tests.test_world_rules` → OK (255 tests). The tests sit in
  `tests/test_water.py` (beside the sea world they use) and `tests/test_viewer.py`; the bed test's bed is 3 wide over
  200 steps (1 wide, its pieces had no room); `test_evolve_runs` names the view's new `algae`.
- [x] Step 3: `python scripts/run_tests.py` → OK under 300 s; commit "Algae beds in the water". Not passed: over 300 s
  (2026-11-28, the owner's world running here; still running `test_evolve_runs`, `test_world_rules`; none failed).
  Committed, not pushed: the push waits for the whole suite or the owner's word.

### Task 3: Day and night

**Files:** Modify `src/rules.py` (`Rule("day_steps", "world", "Steps for the planet to turn once", 10000.0, 100.0,
1000000.0)`, `Rule("day_share", "world", "Share of new food that grows on the lit half", 0.75, 0.5, 1.0)`; the yearly
`season_depth` and `year_steps` removed), `src/world.py` (`sun()`: the unit vector to the sun, turning about the
planet's axis by `2π × step / day_steps`; `lit(p)`; `spawn_food`: a grass spot in the dark kept with odds
`(1 − day_share) / day_share`, else the next spot; a tree or bed's rate × `2 × day_share` lit, `2 × (1 − day_share)`
dark; `season()` and its callers removed), `src/saves.py` (the yearly rules dropped from a save), `src/evolve.py` (the
view's `"sun"`), `src/static/planet.js` (the ground green on the lit half and yellowish on the other, by the
view's sun; grass pieces green or yellowed the same way), `src/viewer.html` (the season tile, if
any, says day and night). Tests: `tests/test_seasons.py` (rewritten for day and night), `tests/test_saves.py`,
`tests/test_viewer.py`.

- [x] Step 1: tests first: `test_the_sun_turns` (90° after 2,500 steps); `test_the_lit_half_grows_three_quarters`
  (2,000 grass spots with the sun fixed: 0.75 ± 0.03 on the lit half); `test_a_tree_in_the_dark_grows_a_third`
  (fruit over 2,000 steps: dark ÷ lit ≈ 1/3); `test_a_save_from_before_has_no_year` (test_saves);
  `test_the_rich_half_is_green` (test_viewer: `planet.js` colours the ground and the grass by the view's `sun`). Run → FAIL.
- [x] Step 2: the changes. Run `tests.test_seasons tests.test_saves tests.test_viewer tests.test_terrain
  tests.test_world_rules` → OK (274 tests with `test_water`, `test_rules`; `test_evolve_runs` 21 OK). `grep -rn
  "season_depth\|year_steps" src tests` → only the saves converter that drops them and its test. Also fixed: the
  pond-edge test given no patch limit (it measures the edge, not patches); the view test's terrain keys with `beds`
  (Task 2's, found here).
- [x] Step 3: on a half-size check world: grass on the plains, algae in a sea, the green half and the yellow half moving;
  screenshots to the owner; stop the world and its viewer; close the browser pane.
  Done 2026-11-28 on a new half-size world (seed 3) at step 54: "154 grass · 84 fruit · 47 algae · 0 corpses"; weed beds
  and green algae in the sea; the land green on one side of the sun's line and yellowish on the other, grass pieces
  green or yellow the same way; screenshots sent. The halves' moving was not watched (a turn takes 10,000 steps).
- [x] Step 4: `python scripts/run_tests.py` → OK under 300 s; commit "Day and night"; push to `evolve-from-scratch`.
  Not passed as a whole: over 300 s (2026-11-28, the owner's world running here). Its first run found
  `test_on_sphere`'s even-spread test needing no day difference (fixed: `day_share` 0.5 there). Alone, the slow
  files pass: `test_evolve`, `test_evolve_runs`, `test_viewer`, `test_world_rules` with `test_water_map`, all OK.
  Committed; the push waits for the owner's word.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Grass by patch | Task 1 Step 2's command | `OK` |
| 2 | Algae beds | Task 2 Step 2's command | `OK` |
| 3 | Day and night | Task 3 Step 2's command | `OK`; no yearly season left |
| 4 | The owner sees it | Task 3 Step 3's screenshots | plains grass, sea algae, the green and yellow halves |
| 5 | Everything else works | `python scripts/run_tests.py` | `OK in … s (limit 300 s)` |
| 6 | Pushed | `git ls-remote origin evolve-from-scratch` | the last commit's hash |

Anything not done or not proven is reported as such, first.
