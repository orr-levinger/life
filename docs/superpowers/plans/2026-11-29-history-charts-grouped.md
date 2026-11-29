# History Charts in Groups, with a Heatmap for Each Gene, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** History's charts in World, Intelligence and creatures, and Genes; the new world counts charted over time; one
heatmap for each gene with its average and a hover distribution.

**Architecture:** `src/counts.py` (new): `food_counts(world)`, `creature_counts(world)` (species alive, health and
wounded, ages of the living and at death since a step), used by `world_now` and by the scoreboard. `src/scoreboard.py`:
twelve new columns at the end; `BEFORE_HISTORY_GROUPS` in `OLDER_LAYOUTS`. `src/evolve.py`: `gene_counts(world)` (each
gene's lowest, highest and 20 counts, by `_gene_values`); `genes.jsonl` written at each chart point and copied up to the
save on a resume. `src/viewer.py`: `/genes?run=&from=&points=`. `src/upload.py`: `genes.jsonl` among the whole files.
`src/viewer.html`: `PANELS` gain a `group`; `drawCharts` draws the three headings; `drawPanel` draws a panel of several
series of one world (`series`), a stacked one (`stacked`) and a band (`band`); `drawHeat` draws a gene's heatmap with
its average and hover; the Genes group follows Live's gene headings (`LIVE_GROUPS`, one list).

**Tech Stack:** Python 3.12 (unittest), JavaScript (SVG; the heatmap on a canvas).

**Spec:** `docs/superpowers/specs/2026-11-29-history-charts-grouped-design.md`. Approved by the owner, 2026-11-29:
"Approved, build it" (after the spec, the plan and the mockup). Amended the same day (Tasks 2, 3, 4 and 6: the white
screen, Live's line and the tree, Performance and each species' history; the old Task 2 is now Task 5); approved by the owner:
"Go".

## Global Constraints

- One commit per task; tests small (hand-made worlds, short runs as the existing run tests do); suite < 300 s or each file
  alone, said plainly. Nothing measured at a chart point changes the world.

## Review Focus

A scoreboard of before still reads and resumes; `/genes` never sends more than `points` lines.

### Task 1: The world writes the counts and the gene lines

**Files:** `src/counts.py` (new), `src/evolve.py`, `src/scoreboard.py`, `src/viewer.py`, `src/upload.py`. Tests:
`tests/test_history_groups.py` (new); `tests/test_live_groups.py` stays as it is (the same counts, now from
`src/counts.py`).

- [x] Step 1: tests first: a row on a small hand-made world carries the twelve columns with the world's counts (ages at
  death of the window only); a scoreboard of the layout before reads with them empty and is brought up to date on a
  resume; `gene_counts` gives each gene 20 counts summing to the creatures that have it, a value at its highest in the
  last step, learners only for a learning gene; a 500-step small run writes one `genes.jsonl` line per chart point; a
  run resumed from a save starts with the old lines up to the save; `/genes` gives at most `points` lines from `from`,
  404 for an unknown world; the uploader names `genes.jsonl`. Run `python -m unittest tests.test_history_groups` → FAIL.
  Done: FAIL (`cannot import name 'gene_counts' from 'src.evolve'`).
- [x] Step 2: the changes. Run `python -m unittest tests.test_history_groups tests.test_live_groups tests.test_evolve_runs
  tests.test_scoreboard tests.test_saves tests.test_upload tests.test_viewer` → OK.
  Done: `Ran 215 tests` with 4 failures, all `test_scoreboard` holding the old last columns (the exact keys, the fruit
  cap, the patch and the small animals' layouts counted from the end); moved to the 12 new columns: `test_scoreboard`
  `Ran 25 tests … OK`, the other six files OK in that run. The new test's first row counted 4 meat: the creatures it
  killed left corpses; they now die with no energy. The learning speed is counted in equal steps of its logarithm.
- [x] Step 3: measure a `genes.jsonl` line's size in the 500-step run (`wc -c`) and write it in the spec's place of the
  arithmetic.
  Done: 3,519-3,520 bytes a line (10 lines, a 500-step learning world); the spec says 3.5 KB, about 140 KB per 10,000 steps.
- [x] Step 4: commit "The world writes its counts and gene distributions".

### Task 2: The white screen (amendment, 2026-11-29)

**Files:** `src/static/make_view.js`, `src/static/planet.js`, `src/viewer.html`. Tests: `tests/test_viewer.py`.

- [x] Step 1: tests first: a body view gives its drawing surface back when it closes (`forceContextLoss` in
  `make_view.js`'s close); the Species card, the creature drawer and Make each close the view they replace; the planet
  listens for `webglcontextlost` and is made anew. Run → FAIL. Then, in the browser pane on a check world, before the
  fix: 25 creature drawers then Follow in Live → white (the failing case, screenshot).
  Done: FAIL (no `forceContextLoss()` in `make_view.js`, no `?.close()`, no `webglcontextlost`); the browser case was
  reproduced on this code before the fix: 25 drawers made 26 surfaces, 10 taken, then the planet's (white, a broken
  image: `scratchpad/shots/white-before.jpg`).
- [x] Step 2: the changes. Run `python -m unittest tests.test_viewer` → OK; in the browser pane: 30 creature drawers
  then Follow in Live → the planet draws (screenshot); the live WebGL surfaces counted stay at most 5.
  Done: `Ran 129 tests … OK`. Browser pane, a check world: 30 creature drawers made 32 surfaces and gave 29 back, 2 live
  (the species card's and the drawer's) besides the planet; the planet not lost; Follow in Live draws
  (`scratchpad/shots/white-after.jpg`). The planet's surface taken by hand (`WEBGL_lose_context`): a new planet canvas,
  drawing, within 2 seconds.
- [x] Step 3: commit "Body views give their 3D surface back".

### Task 3: Live without the energy line; the tree hides the extinct (amendment, 2026-11-29)

**Files:** `src/viewer.html`. Tests: `tests/test_live_groups.py`, `tests/test_viewer.py`.

- [x] Step 1: tests first: Live's tiles have no energy line (`line-note`, its SVG); the tree has a "Hide extinct" switch
  checked at first; with it on, an extinct species with no living descendant is not drawn and an extinct ancestor of a
  living one is (node, a made-up book). Run → FAIL.
  Done: FAIL (an `<svg` in `makeTiles`; no `hide-extinct` switch; no `treeSpecies`).
- [x] Step 2: the changes. Run `python -m unittest tests.test_live_groups tests.test_viewer` → OK.
  Done: `Ran 139 tests … OK`; the page's script parses (`node --check`). The tree's layout draws `treeSpecies(...)`; the
  list, the totals and the card keep every species.
- [x] Step 3: commit "Live without the energy line; the tree hides the extinct".

### Task 4: Performance and each species' history, written (amendment, 2026-11-29)

**Files:** `src/world.py` (the food energy grown), `src/counts.py`, `src/scoreboard.py`, `src/species.py`,
`src/evolve.py`, `src/viewer.py`, `src/upload.py`. Tests: `tests/test_performance.py` (new).

- [x] Step 1: tests first: the world counts the energy of each grass, fruit, algae and small animal it grows (not a
  corpse); `hardness` = the living's living cost ÷ food grown per step since the last row; `spread` = births ÷ deaths of
  the last 1,000 steps, at most 2; `survival` = the mean of age ÷ lifespan of those deaths; `performance` their product;
  the spec's three examples give 0.18, 0.30, 0.03; a scoreboard of before reads with the four empty; a 500-step run
  writes one `species_history.jsonl` line per chart point with each living species' numbers and gene averages, kept up
  to the save on a resume; `/species_history` gives one species' points, at most `points`; the uploader sends the file.
  Run → FAIL.
  Done: FAIL (no `food_grown`, no `counts.performance`, no `species_now`, no `species_history.jsonl`, 404, the
  uploader without it).
- [x] Step 2: the changes. Run `python -m unittest tests.test_performance tests.test_history_groups tests.test_scoreboard
  tests.test_saves tests.test_species tests.test_upload tests.test_evolve_runs` → OK.
  Done: `Ran 103 tests … OK` (and `test_live_groups`, `test_same_world` OK). On the way: `/species` caught
  `/species_history` (now matched exactly); a creature made by hand has no lifespan (left out of Survival); a resumed
  world's hardness differed in its last digits, so a save now keeps the food grown (a save of before counts from its
  load); older tests counting columns from the end moved by four. The last 1,000 steps' deaths are not in a save: after
  a resume, Spread and Survival count from the resume for 1,000 steps.
- [x] Step 3: commit "Performance, and each species' history".

### Task 5: History's charts in three groups and the gene heatmaps

**Files:** `src/viewer.html`. Tests: `tests/test_history_groups.py` (the page part), `tests/test_viewer.py`.

- [x] Step 1: tests first: `PANELS` name the three groups in order, each panel in one; the new panels (species alive,
  born, deaths stacked by cause, food, small animals, health, age at death, Performance first in Intelligence and
  creatures with its parts in the hover) exist with their keys; no gene average panel is left; a heatmap for every gene
  of `GENE_TILES`, under Live's gene headings; the heatmap reads `/genes` and shows a hover distribution; Difficulty's
  note says 2 %; in node, the heatmap's bins for a made-up line put each count in its cell (the darkest where most
  are). Run → FAIL.
  Done: FAIL (no `group:` in `PANELS`, gene average panels, no `LIVE_GROUPS`/`TILE_GENES` heatmaps, no `geneAverage`).
- [x] Step 2: the changes. Run `python -m unittest tests.test_history_groups tests.test_viewer` → OK.
  Done: `Ran 146 tests` with one failure: the test looked for ".tip" where the hover writes `tip.innerHTML`; it now
  checks the hover itself (mousemove, `tip.innerHTML`, `geneAverage(`): `tests.test_history_groups` `Ran 15 tests … OK`.
  Two test helpers were wrong at first (a `beside` counted as a panel; a one-line constant not read) and `heatAlpha`
  became a function. The page's script parses (`node --check`).
- [x] Step 3: commit "History charts in three groups, a heatmap for each gene".

### Task 6: Each species' charts on its card (amendment, 2026-11-29)

**Files:** `src/viewer.html`. Tests: `tests/test_viewer.py`.

- [x] Step 1: tests first: the species card reads `/species_history` for the picked species and draws Alive, Born and
  Died by cause, Performance, Average energy, Health, Age at death, Steering to food and a line per gene under Live's
  gene headings, with the same chart drawing as History. Run → FAIL.
  Done: FAIL (no `drawSpeciesHistory(` in `speciesCard`).
- [x] Step 2: the changes. Run `python -m unittest tests.test_viewer` → OK.
  Done: `Ran 132 tests … OK`; the page's script parses.
- [x] Step 3: a half-size check world (radius 18.5, 100 creatures) to 3,000 steps: History's three groups, every heatmap
  filled and a hover; Performance drawn; a species card with its charts; the tree hiding the extinct; Live without the
  line; 30 drawers then Follow in Live still draws; screenshots; the pane closed. `python scripts/run_tests.py` → OK under
  300 s (or each file OK alone, said plainly).
  Done: `20261129-163954-1-learning` to step 3,000: the running world's charts (on Live, below its card) in World,
  Intelligence and creatures, Genes; all 16 charts drawn, none empty; all 31 heatmaps filled; a hover on Size at step
  2,500: 533 creatures, average 1.41, its 20 bars; Performance 0.06 → 0.16 by step 3,000; no energy line on Live; the
  tree's switch on at first (no species had died out yet: the hiding is proven by the node test); a species card's 38
  charts, none empty; 30 creature drawers then Follow in Live: the planet draws. It showed the stacked deaths labelled by
  their running totals ("attacks 7" for 0): now each cause's own number (a test holds it). Screenshots
  `scratchpad/shots/history-world.jpg`, `history-intelligence.jpg`, `history-genes-hover.jpg`, `species-history.jpg`;
  the pane closed. `python scripts/run_tests.py`: over 300 s as before, no failure in the 44 files that ended; the other
  four alone (`test_evolve_runs`, `test_saves`, `test_terrain`, `test_viewer`) `Ran 196 tests … OK`.
- [x] Step 4: commit "Each species' charts". Pushed when the owner says so.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Counts and gene lines written, kept on resume | `python -m unittest tests.test_history_groups` | `OK` |
| 2 | Old scoreboards still work | `python -m unittest tests.test_scoreboard tests.test_saves` | `OK` |
| 3 | The white screen is gone | Task 2 Step 2 | the planet draws after 30 drawers |
| 4 | Live line dropped; extinct hidden | `python -m unittest tests.test_live_groups tests.test_viewer` | `OK` |
| 5 | Performance and species history written | `python -m unittest tests.test_performance` | `OK` |
| 6 | The page in three groups, every gene a heatmap, species charts | `python -m unittest tests.test_viewer tests.test_history_groups` | `OK` |
| 7 | It runs | Task 6 Step 3 | screenshots of each part |
| 8 | Everything else works | `python scripts/run_tests.py` | `OK`, or each file OK alone |

Anything not done or not proven is reported as such, first.
