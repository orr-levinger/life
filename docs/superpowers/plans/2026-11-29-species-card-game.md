# The Species Card as a Game Card, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The species card as the mockup: badges, record, Performance gauge, diet ring, habitat, stats by category,
abilities.

**Architecture:** `src/creature.py` `_eat` counts a bite by kind into the world (`world.bites_by[(species, kind)]`);
`src/scoreboard.py` writes each species' diet since the last row into `species_now`. `src/viewer.html` `speciesCard`
draws the card from the species book, its facts and its latest `species_history` point. Tests:
`tests/test_species_card.py` (new); `tests/test_viewer.py` (the card's words).

**Tech Stack:** Python 3.12 (unittest), JavaScript (SVG).

**Spec:** `docs/superpowers/specs/2026-11-29-species-card-game-design.md`. Approved by the owner, 2026-11-29: "NICE!! do
this" (to the mockup).

## Global Constraints

- One commit per task. Tests small; suite < 300 s or each file alone, said plainly.

## Review Focus

A bite is counted once, under the eater's species and the food's kind.

### Task 1: The diet counted

**Files:** `src/creature.py`, `src/world.py`, `src/scoreboard.py`. Tests: `tests/test_species_card.py` (new).

- [x] Step 1: tests first: bites of grass, fruit, algae, a cricket, plankton and a corpse by creatures of two species are
  counted by species and kind; a species row's "diet" holds the counts since the last row. Run → FAIL.
  Done: FAIL (no `bites_by`; no "diet").
- [x] Step 2: the change. Run `python -m unittest tests.test_species_card tests.test_performance tests.test_guts
  tests.test_diet` → OK; commit "Each species' diet, counted".
  Done: all OK (and `test_saves` 22: a save keeps the counts, a save of before counts from its load). A caught cricket's
  first bite is a cricket, its next ones meat (`Food.kind`).

### Task 2: The card

**Files:** `src/viewer.html`. Tests: `tests/test_species_card.py`, `tests/test_viewer.py`.

- [x] Step 1: tests first: `speciesCard` draws the badges, the record, the Performance gauge, the diet ring with the six
  kinds, the habitat bars, a stat bar per gene under the four categories, abilities from genes at 0.6 or more; in node,
  `abilities(genes)` gives the chips for a made-up species. Run → FAIL.
  Done: FAIL (no `sp-badges`; no `abilities`).
- [x] Step 2: the changes. Run `python -m unittest tests.test_species_card tests.test_viewer` → OK; the page parses.
  Done: `Ran 137 tests … OK`; parses. The mockup's icons dropped: the page loads nothing from the internet (no icon
  font); the abilities and badges are words. Today's text facts stay, folded under "All its details".
- [x] Step 3: a half-size check world: a species card (screenshot; the pane closed); `python scripts/run_tests.py` → OK (or
  each file alone); commit "The species card as a game card". Pushed when the owner says so.
  Done: `20261129-221356-1-learning` at step 2,500, species 1: badges (grazer; land and water, 47 % in water;
  Swimmer), record (294 alive, 245 born, 25 died, 3.07×), Performance 0.15 (hardness 0.22, spread 2.00, survival 0.35),
  diet over 1,000 steps (grass 52 %, fruit 23 %, algae 20 %, meat 5 %), habitat, 31 gene bars in the four, abilities;
  `scratchpad/shots/species-card-game.jpg`; stopped, the pane closed. run_tests over 300 s, no failure among the files
  that ended; the rest alone OK (`test_evolve_runs` 22, `test_saves` 22, `test_viewer` 132, ...).

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Diet counted | `python -m unittest tests.test_species_card` | `OK` |
| 2 | The card | Task 2 Step 3 | screenshot |
| 3 | Everything else works | `python scripts/run_tests.py` | `OK`, or each file OK alone |

Anything not done or not proven is reported as such, first.
