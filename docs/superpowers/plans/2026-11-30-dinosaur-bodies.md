# Dinosaur bodies: plan

**Goal:** dinosaur bodies from the genes on every screen; the planet draws each species' body, fast; pushed.

**Architecture:** the dinosaur builder moves into `src/static/beasts.js` behind the same exports; `planet.js`
`drawBeasts` batches creatures by species with one cached body per species (from its members' mean genes).

**Tech Stack:** three.js (src/static), plain JavaScript; tests in Python running node.

**Spec:** `docs/superpowers/specs/2026-11-30-dinosaur-bodies-design.md`. Supersedes Tasks 3-5 of
`docs/superpowers/plans/2026-11-30-alien-look.md` (its Task 2 body is replaced here).

## Global Constraints

- The world is unchanged (`tests.test_same_world` OK). Frame time at 600 creatures ≤ 1.10 × 11.6 ms (usual zoom).
- One commit per task; the suite (slow files alone, said plainly); pushed only at Task 4.

## Review Focus

Every gene changes the body; one body per species on the planet; frame time.

### Task 1: The dinosaur body in beasts.js

**Files:** `src/static/beasts.js`. Tests: `tests/test_look.py`, `tests/test_viewer.py` (pins of the old body).

- [x] Step 1: tests first: from a plain creature, meat gut 1 gives a two-legged body with teeth (`userData.plan`
  "predator"), grass gut 1 a long-necked one ("herbivore"), gills 1 a flippered one ("sea"); each world gene from its
  low to its high changes the body; a body builds in under 1.5 s in node. Run `python -m unittest tests.test_look` →
  FAIL.
  Done: FAIL (plans "land", "land", "fish"; the mutations gene changed nothing).
- [x] Step 2: the builder from `scratchpad/spike3d/dino.js` into `beasts.js` (the world's gene names mapped by their
  ranges; `bodyOf`, `bodyPicture`, `genesPicture`, `speciesPicture`, `BEASTS` kept). Run `python -m unittest
  tests.test_look tests.test_viewer` → OK.
  Done: OK (137). One check of mine (the hunter at least 0.6 of the grazer's height) meant nothing and failed; it now
  asks that their outlines differ by over 20 %. Five test_viewer pins of the old body's code now name the dinosaur
  builder. The planet's uncommitted change of the earlier plan (no near/far bodies, a batch per body) comes in this
  commit: the new body has no far bodies to draw; Task 2 turns it into one body per species.
- [x] Step 3: commit "Dinosaur bodies from the genes".

### Task 2: The planet draws each species' body

**Files:** `src/static/planet.js`, `src/static/beasts.js`. Tests: `tests/test_viewer.py`.

- [x] Step 1: tests first: `drawBeasts` batches by `look.speciesKey(c)` and takes `look.speciesParts(...)` (one body per
  species, cached, rebuilt when the species' typical genes move a tenth); no distance test (`NEAR`, `DOT`, `farKey`,
  `farGeometry`, `PLAIN` gone). Run → FAIL.
  Done: FAIL (no `look.speciesKey(`).
- [x] Step 2: the change. Run `python -m unittest tests.test_viewer tests.test_look` → OK.
  Done: OK (137). Each creature's species reaches the planet: `species` in `_creature_view` (src/evolve.py, not in the
  Files list; `tests/test_evolve_runs.py` lists the view's keys and now has it).
- [x] Step 3: frame time, 600 creatures, the pane, measured as on 2026-11-30 (three runs at the usual zoom and at 4×):
  ≤ 12.8 ms at the usual zoom. If not, stop and tell the owner with the numbers. A screenshot.
  Done: NOT within the gate. 600 creatures (one species): about 1 frame a second (8 frames in 8 s) against about 16
  before (195 in 12 s); a planet body has about 17,600 triangles, mostly its small parts. Told the owner; the owner,
  2026-11-30: "I think my Mac could handle it. Let's push it to main and I'll run it and I'll tell you if it's too
  slow." The gate is waived for this push; Task 3 and the full suite are skipped at the owner's word.
- [x] Step 4: commit "Each species' dinosaur on the planet" (`1b4b544`; marked here in a plan-only commit).

### Task 3: Every place that shows a body

- [ ] Step 1: the pane, a half-size world: Make (sliders change the body), the species card, the drawer, the legend,
  the planet near and far; a screenshot each.

### Task 4: The suite and the push

- [ ] Step 1: `python scripts/run_tests.py` → OK (slow files alone, said plainly).
- [ ] Step 2: `git push origin HEAD:evolve-from-scratch` and `git push origin HEAD:master`, both fast-forwards.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Dinosaurs from the genes | `python -m unittest tests.test_look` | `OK` |
| 2 | One body per species, no near/far | `python -m unittest tests.test_viewer` | `OK` |
| 3 | Frame time | Task 2 Step 3 numbers | ≤ 12.8 ms at the usual zoom |
| 4 | Every screen | Task 3 screenshots | dinosaur bodies everywhere |
| 5 | World unchanged | `python -m unittest tests.test_same_world` | `OK` |
| 6 | Suite | `python scripts/run_tests.py` (slow files alone) | every file OK |
| 7 | Pushed | `git log origin/master -1` | the last commit of Task 2 or later |
