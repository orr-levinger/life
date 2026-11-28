# The Charts Back and the New Genes Everywhere, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The Live page draws its charts again, and Speed, Stamina, Reserve and Strike show wherever genes show.

**Architecture:** `src/scoreboard.py` adds `max_critters` and `max_plankton` to `ROW_KEYS` (`BEFORE_SMALL_ANIMALS =
ROW_KEYS[:-2]` joins `OLDER_LAYOUTS`) and writes them; `src/viewer.html` `updateCard` shows "–" for a knob the row
lacks. `src/evolve.py` `GENE_TILES` and `src/viewer.html` `TILES`/`geneTile` get the four; `src/species.py`
`typical` takes the four as well as the seen genes (`BODY_ONLY = ("speed", "stamina", "reserve", "strike")`, one
place, in `src/creature.py`), and the split compares the seen genes and those four, each 0-1 by its range;
`src/viewer.html` adds them to the Species facts, `GENE_NOW`, `NAME_GENES` and the Legend.

**Tech Stack:** Python 3.12 (unittest), JavaScript.

**Spec:** `docs/superpowers/specs/2026-11-28-new-genes-everywhere-design.md`. Approved by the owner, 2026-11-28:
"Approve" (with the species split by the four genes).

## Global Constraints

- Every place an existing gene shows, the four show (a test holds it for the future).
- What others see and the brain's inputs do not change (`tests/test_same_world.py` stays OK).
- One commit per task.

## Review Focus

- The charts on the owner's own run (from S3).

### Task 1: The charts back

**Files:** Modify `src/scoreboard.py`, `src/viewer.html` (`updateCard`). Tests: `tests/test_scoreboard.py`.

- [x] Step 1: tests first: every Auto knob (`src.dial.KNOBS`) is a scoreboard column; a row records `max_critters`
  and `max_plankton`; a scoreboard of before (`BEFORE_SMALL_ANIMALS`) is read with them empty. Run `python -m unittest
  tests.test_scoreboard` → FAIL.
  Done: FAIL; the every-knob test also found three cost knobs with no column (`pixel_cost`, `gut_cost`,
  `breath_cost`): the same miss, so they join the scoreboard too (`BEFORE_SMALL_ANIMALS = ROW_KEYS[:-5]`).
- [x] Step 2: the changes. Run `python -m unittest tests.test_scoreboard tests.test_viewer tests.test_evolve_runs` → OK.
  Done: `Ran 164 tests … OK`.
- [x] Step 3: the owner's Mac run (copied from S3) served here: the charts draw, the console has no error, the two
  sliders show "–"; screenshot.
  Done: 17 charts drawn; `max_critters=–, max_plankton=–`; no page error (only the restart gap's refused
  connections); screenshot.
- [x] Step 4: commit "The charts back: the small animals' knobs on the scoreboard".

### Task 2: The four genes everywhere

**Files:** Modify `src/creature.py` (`BODY_ONLY`), `src/species.py` (`typical`, the split), `src/evolve.py`
(`GENE_TILES`), `src/viewer.html` (`TILES`, `geneTile`, Species facts, `GENE_NOW`, `NAME_GENES`, Legend). Tests:
`tests/test_species.py`, `tests/test_viewer.py`.

- [x] Step 1: tests first: every gene of the rules has a Live tile (`GENE_TILES` and the page's `geneTile`), a value
  in `typical`, a Species fact and a `GENE_NOW` entry; a species whose members differ only in Speed splits. Run
  `python -m unittest tests.test_species tests.test_viewer` → FAIL.
  Done: FAIL (`['speed', 'stamina', 'reserve', 'strike']` missing from `typical`; no split; no `GENE_ATTRS`). Speed
  alone moves a species 1/24 apart, under the 10 % that splits it, so the split test moves all four. The every-gene
  test also needs tiles for three older genes that had none (brain layers, eye sharpness, learning speed): added.
- [x] Step 2: the changes. Run `python -m unittest tests.test_species tests.test_viewer tests.test_evolve_runs
  tests.test_same_world tests.test_senses` → OK.
  Done: `Ran 174 tests … OK` (the Latin names test now counts 20 genes).
- [x] Step 3: a half-size check world (its own viewer, port 8777): screenshots of the four tiles, Make "Start from"
  with real values, a species' page and the Legend; sent to the owner; the world, its viewer and the pane stopped.
  Done: Live tiles Speed 0.53, Stamina 0.51, Reserve 0.48, Strike 0.47 (and layers, eye sharpness, learning speed);
  Make from a species 0.52 / 0.51 / 0.48 / 0.47; the species card's body line; the Legend's row; screenshots sent.
- [x] Step 4: `python scripts/run_tests.py` → OK under 300 s (or each file still running OK alone, said plainly);
  commit "The four new genes everywhere"; push to `evolve-from-scratch`.
  Done: no failure; over 300 s with `test_evolve_runs`, `test_viewer`, `test_water_map`, `test_world_rules` still
  running; alone: the first two in Step 2 (OK), the other two `Ran 83 tests … OK`.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Every knob on the scoreboard | Task 1 Step 1's test | `OK` |
| 2 | The charts on the owner's run | Task 1 Step 3 | charts drawn, no console error |
| 3 | Every gene on every screen | Task 2 Step 1's test | `OK` |
| 4 | The owner sees them | Task 2 Step 3's screenshots | the four on Live, Make, Species, Legend |
| 5 | Nothing else changed | `python -m unittest tests.test_same_world` | `OK` |
| 6 | Pushed | `git ls-remote origin evolve-from-scratch` | the last commit's hash |

Anything not done or not proven is reported as such, first.
