# Species by Their Largest Gene Difference, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Two creatures are close kin only when every gene is within `species_apart` of its range.

**Architecture:** `src/species.py` `SpeciesBook.look`: the closeness of a pair is the largest of its genes' differences
(`np.max`), not the mean. `src/rules.py`: `species_apart`'s words. Tests: `tests/test_species_gap.py` (new).

**Tech Stack:** Python 3.12 (unittest).

**Spec:** `docs/superpowers/specs/2026-11-29-species-by-largest-gap-design.md`. Approved by the owner, 2026-11-29: "Yes,
do the fix make it as similar to how it's in nature as possible." Amended the same day with the species charts' fix
(the owner, on a species' learning speed chart "dropped to 0": "too hard to read a spieces graph its too small"; to
"numbers saved to 4 significant digits, readable small numbers, History-size charts" riding along: "yes").

## Global Constraints

- One commit. Tests small (hand-made creatures, one look); suite < 300 s or each file alone, said plainly.

## Review Focus

A gradual chain stays one species.

### Task 1: The largest gap

**Files:** `src/species.py`, `src/rules.py`. Tests: `tests/test_species_gap.py` (new); older species tests that held the
mean.

- [x] Step 1: tests first: two groups of 6 alike but gills 0 and 1 → two species; alike but size 1 and 8 → two species;
  every gene 5 % apart → one; gills from 0 to 1 in steps of 8 %, 6 at each step → one; the Rules page words name the
  largest difference. Run `python -m unittest tests.test_species_gap` → FAIL.
  Done: FAIL (gills and size: `1 != 2`; the words said "the mean difference"); the 5 % and the chain held already.
- [x] Step 2: the change. Run `python -m unittest tests.test_species_gap tests.test_species tests.test_rules` → OK.
  Done: `Ran 35 tests … OK`.
- [x] Step 2b (amendment): the species charts. Tests first (`tests/test_species_gap.py`): a species row keeps 4
  significant digits (a learning speed 0.000153 stays 0.000153, today 0.0002); the page's `fmt` shows 0.00015 as
  "0.00015" (today "0.00"); the species charts as big as History's (`.sp-history` columns at least 420 wide, no smaller
  chart height); the charts' left margin fits "0.00020". Run → FAIL; then `src/scoreboard.py` (`r`), `src/viewer.html`
  (`fmt`, `M.l`, `.sp-history`). Run `python -m unittest tests.test_species_gap tests.test_performance
  tests.test_history_groups tests.test_viewer` → OK. Points already saved stay rounded.
  Done: FAIL first (`0.0002 != 0.000153`; `fmt(0.00015)` "0.00"); then `Ran 165 tests` OK but my one-line `fmt`
  test read a two-line `fmt`: one line again, `test_species_gap` `Ran 7 tests … OK`.
- [x] Step 3: `python scripts/run_tests.py` → OK under 300 s (or each file OK alone, said plainly); commit "Species by
  their largest gene difference". Pushed when the owner says so.
  Done: run_tests over 300 s, no failure among the files that ended; the rest alone OK (`test_evolve_runs` 22,
  `test_saves` 22, `test_viewer` 132, `test_water` 17, `test_water_map` 8, `test_world_rules` 75). Committed as
  "Species by their largest gene difference; species charts readable".

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The largest gap | `python -m unittest tests.test_species_gap` | `OK` |
| 2 | Everything else works | `python scripts/run_tests.py` | `OK`, or each file OK alone |

Anything not done or not proven is reported as such, first.
