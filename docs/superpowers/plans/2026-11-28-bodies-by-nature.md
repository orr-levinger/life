# Bodies by Nature, Four Body Genes, Small Animals Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A body's tank, living, moving, top speed and bite follow nature's size formulas; four new genes (Speed,
Stamina, Reserve, Strike) each give and cost as the spec says; small brainless animals (critters on land, plankton in
water) move in packs, flee, and are caught as meat.

**Architecture:** One place for the size formulas: `src/body.py` (new: `weight`, `tank`, `living_scale`,
`moving_scale`, `top_speed`, `cruise_speed`, `bite`), used by `src/creature.py`. The four genes join the creature's
genes (`src/rules.py` `_gene`, `src/world.py` newcomers and babies, `src/saves.py`), not the seen genes. Small animals
live in `src/critters.py` (new): their positions and headings in numpy arrays, one boids step with a `cKDTree`, kept
by `World` and stepped in `World.step`; a caught one becomes a `Food(meat=True)`. The page draws them and the new
genes (`src/static/planet.js`, `src/static/beasts.js`).

**Tech Stack:** Python 3.12 (numpy, scipy, unittest), JavaScript (three.js).

**Spec:** `docs/superpowers/specs/2026-11-28-bodies-by-nature-design.md`. The spec (with the critters' count and
spawning like food, no size limit, their look) and this plan approved by the owner, 2026-11-28: "Yeah, let's build all of it".

## Global Constraints

- The world rule changes are the owner's (quoted in the spec). Nothing else a creature does changes; brains keep their
  inputs (the four genes are not seen by others).
- One place for each formula: `src/body.py`; one place for the small animals: `src/critters.py`.
- Tests: small hand-made worlds, few steps; the whole suite under 300 s. The check world is half size.
- One commit per task.

## Review Focus

- A save from before loads: its creatures keep their sizes, the four genes 0, its world gets small animals.
- The small animals cost under 5 % of a step (measured).

### Task 1: The body by nature's formulas

Decided before step 1, the owner, 2026-11-28 (asked whether the exam's test world keeps today's straight-line bodies
so its scores stay comparable): "I'm fine with the line changes ... I'll start a new world. Don't mind the history."
So the exam takes the new bodies too: `EXAM_BODIES` loses `tank_power`, `living_power` and `speed_power`, and
`src/exam.py` uses `src/body.py`.

**Files:** Create `src/body.py`. Modify `src/rules.py` (`gene.size` 1 to 8, newcomers 1 to 2; `Rule("size_kg", "body",
"A size-1 creature weighs this many kg", 10.0, 1.0, 100.0)`; the old `tank_power`, `living_power`, `speed_power`
rules removed), `src/creature.py` (tank, living, moving, top speed, cruise and bite from `src/body.py`), `src/saves.py`
(the removed rules dropped from a save), the tests that hold today's size numbers. Test `tests/test_body.py` (new).

- [x] Step 1: tests first (`tests/test_body.py`): tank 100, 800, 2,700; living × 1, 4.76, 11.8; moving × 1, 4.11,
  9.41; top speed 0.80, 1.10, 1.01 and the peak at size 2; bite 1, 4.29, 10.0 (sizes 1, 2, 3); a creature's
  `max_energy`, `velocity`, `top_speed` from them. Run `python -m unittest tests.test_body` → FAIL.
- [x] Step 2: the changes; the older tests holding today's numbers moved to the new formulas. Run `python -m unittest
  tests.test_body tests.test_world_rules tests.test_saves tests.test_guts tests.test_diet` → OK.
- [x] Step 3: `python scripts/run_tests.py` → OK under 300 s; commit "The body by nature's formulas".
  Done 2026-11-28: every file passes alone (`test_body` 9 OK; the moved ones in `test_world_rules`, `test_size_curves`,
  `test_guts`, `test_exam`, `test_rules`, `test_viewer`, `test_senses`, `helpers`); the whole suite over 300 s with
  `test_world_rules` still running (alone OK). Also: the Rules page's size examples use `BODY` (a node test checks
  it against `src/body.py`); the old save keeps its actions but not its exact energies (the owner: "Don't mind the
  history"); the saves converter touches only saves from before (a first version dropped today's size rules: found
  by `test_rules_are_kept_in_a_save`).

### Task 2: Speed, Stamina, Reserve, Strike

**Files:** Modify `src/rules.py` (four `_gene`s, 0 to 1, newcomers 0 to 1; `Rule("strike_rest", "body", "Steps after a
strike before the next", 20.0, 1.0, 200.0)`), `src/creature.py` (the gifts and costs; `sprinted` and `rest` counters;
the strike in `_attack`: a lunge of up to 3 × Strike body lengths and the bite × (1 + 2 × Strike)), `src/world.py`
(newcomers and babies carry them; armour held to 1 − Speed), `src/saves.py` (a save from before: each 0), `src/evolve.py`
(the view carries them), `src/static/beasts.js` (Speed: longer, slimmer legs; Stamina: a deeper chest; Reserve: a
rounder body; Strike: bigger jaws), `src/static/gallery.html` (a row each). Test `tests/test_body_genes.py` (new),
`tests/test_saves.py`, `tests/test_viewer.py`.

- [x] Step 1: tests first: each gene at 0, 0.5 and 1 (top speed × 1, 1.5, 2; sprint steps 3, 16.5, 30 and the rest
  after; tank × 1, 1.5, 2 and moving × 1, 1.25, 1.5; lunge 0, 1.5, 3 body lengths, bite × 1, 2, 3, the 20-step rest;
  living × the product of Stamina's and Strike's); armour held to 1 − Speed in a baby; a save from before with the four
  at 0; the drawn signs (test_viewer). Run → FAIL.
- [x] Step 2: the changes. Run `python -m unittest tests.test_body_genes tests.test_body tests.test_world_rules
  tests.test_saves tests.test_viewer` → OK. Done: OK (233, then 198 with `test_place`). Also: a lunge ends just inside reach
  (at the edge, rounding left the next bite out); `GENE_MEANS` says each gene in plain words; the older fixtures name the
  four genes (`test_place`, `test_viewer`), the lifespan test fills each tank to 90 % (a reserve makes it bigger).
- [x] Step 3: `python scripts/run_tests.py` → OK under 300 s; commit "Speed, stamina, reserve and strike".
  The whole suite: over 300 s with `test_world_rules` still running (alone OK); no test failed.

### Task 3: Critters and plankton

**Files:** Create `src/critters.py` (`Critters`: positions, headings, kind (land or water); `step(world)`: boids with a
`cKDTree`, flee from creatures within 4, constant speed, kept to their ground; `replenish`; `catch(i)` → `Food`).
Modify `src/settings.py` and `src/rules.py` (knobs `max_critters` and `max_plankton`, 300 to 10, a new world 100;
`critters_per_step` 2; rules `critter_energy` 50, `critter_speed` 0.5, `plankton_speed` 0.3),
`src/world.py` (`self.critters`, stepped each step; eating one within reach catches it), `src/senses.py` (they are seen
as meat food), `src/saves.py` (kept in a save; a save from before gets them), `src/evolve.py` (the view carries them),
`src/static/planet.js` (a critter a small brown sphere on four tiny legs; plankton a tiny pale sphere with a short
tail; one instanced mesh each),
`src/viewer.html` (the world's line: "N critters · N plankton"). Test `tests/test_critters.py` (new).

- [x] Step 1: tests first: critters stay on land and plankton in water over 200 steps; a pack keeps together (mean
  distance to the pack's middle stays under 3); one flees a creature 2 units away (its distance grows); a caught one
  becomes a still `Food` of 50 meat; new ones appear at random up to the cap, three quarters on the lit half; not
  counted among the alive; a save round-trips them; the knobs' ends.
  Run → FAIL.
- [x] Step 2: the changes. Run `python -m unittest tests.test_critters tests.test_world_rules tests.test_saves
  tests.test_senses tests.test_viewer` → OK.
  Done 2026-11-28: `Ran 242 tests … OK` after the hand-made test worlds (`tests/helpers.py` NO_FOOD) got no small
  animals (two corpse tests counted them). Built as: each small animal is a meat `Food` with `critter` = "land" or
  "water" (so senses see them as meat with no change to `src/senses.py`), stepped by `src/critters.py`; a caught
  one gets `critter` None and lies as a corpse. For speed, `Terrain.blocked_all` and `in_pond_all` check all of them
  at once (a test checks they agree with `blocked` and `in_pond` on 400 random points).
- [x] Step 3: the cost, measured: a half-size world with 100 creatures and the small animals, 200 steps, a step's time
  with and without them; the numbers written here; under 5 %, or the work stops and goes to the owner.
  Measured 2026-11-28 (scratchpad `critters_cost_ab_1128.py`: the two worlds take turns step by step, median step;
  the owner's world was running on the box too):
  - half-size, 100 learning creatures, 100 critters + 100 plankton, 3 rounds of 200 steps: +3.9 %, +11.3 %, +10.4 %
    (72 → 75-85 ms); inside the small animals' own code 3.2-3.6 ms a step.
  - half-size, instinct creatures: +14.4 %, +14.3 %, +15.2 % (33 → 38 ms); their own code 2.8-3.2 ms.
  - full size (radius 37), 600 learning creatures, 100 steps: +4.2 % (265 → 276 ms); their own code 1.7 ms (0.6 %).
  Over 5 % on the half-size world: the work stopped and went to the owner. The owner then asked to remove the
  step's wasteful calculations instead (plan `2026-11-28-no-whole-world-tables.md`, approved: "Yes"); that plan
  commits this work as it is and measures the small animals' cost again.
- [x] Step 4: `python scripts/run_tests.py` → OK under 300 s; commit "Critters and plankton".
  Done: no test failed; the suite over 300 s with `test_evolve`, `test_evolve_runs`, `test_viewer`, `test_water_map`
  still running, each OK alone (after the knob lists in `test_settings`, `test_costs` and the view's food keys in
  `test_evolve_runs` named the small animals).

### Task 4: Check and push

- [x] Step 1: on a half-size check world: packs of critters and shoals of plankton moving; a hunter catching one;
  bodies showing the four genes in the gallery; screenshots to the owner; stop the world and its viewer; close the
  browser pane.
  Done 2026-11-28: after the speed plan the small animals cost +4.0 % on the full-size world and +8 % on the
  half-size one; the owner kept them at 100 each ("100"). The check world (radius 18.5, 100 learners, its own
  viewer on port 8777): by step 400, 100 critters and 100 plankton; a pack of 31 critters, a shoal of plankton, caught
  critters lying as small corpses by their hunters; the gallery's Speed, Stamina, Reserve and Strike rows. Five
  screenshots to the owner; the world, its viewer and the pane stopped.
- [x] Step 2: push to `evolve-from-scratch`.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The formulas | Task 1 Step 2's command | `OK` |
| 2 | The four genes | Task 2 Step 2's command | `OK` |
| 3 | The small animals | Task 3 Step 2's command | `OK` |
| 4 | They cost little | Task 3 Step 3's numbers | under 5 % of a step |
| 5 | The owner sees it | Task 4 Step 1's screenshots | packs, shoals, a catch, the genes drawn |
| 6 | Everything else works | `python scripts/run_tests.py` | `OK in … s (limit 300 s)` |
| 7 | Pushed | `git ls-remote origin evolve-from-scratch` | the last commit's hash |

Anything not done or not proven is reported as such, first.
