# A fair intelligence test, a clean chart hover, and Follow in Live: plan

**Goal:** the test charges the world's own costs; every chart's hover shows only its own numbers, whole; Follow in Live
from the Species page follows the creature.

**Architecture:** `exam_costs(rules)` (src/exam.py) returns the living world's costs (`COST_NAMES` from its rules); the
two exam cost rules go, with a save converter (src/saves.py); `drawPanel`'s hover (src/viewer.html) drops the knob
changes and clamps its place; Follow in Live fixed where the reproduction shows the cause.

**Tech Stack:** Python 3.12 (unittest), the page's plain JavaScript (tests run its functions in node, as
tests/test_gene_categories.py does).

**Spec:** `docs/superpowers/specs/2026-11-30-fair-test-hover-follow-design.md`.

## Global Constraints

- The living world is unchanged (`tests.test_same_world` OK): only the test world's costs change.
- Small tests (hand-made worlds, few steps); one commit per task; check worlds half size; the pane closed after.

## Review Focus

Brains and wanderers pay identical costs; old saves load; the hover is never wider than its chart.

### Task 1: The test at the world's costs

**Files:** `src/exam.py`, `src/rules.py`, `src/saves.py`. Tests: `tests/test_exam.py`.

- [x] Step 1: tests first: with the world's `move_cost` 0.064 and `sprint_power` 0.16 (and every other cost changed),
  both test worlds' costs equal them; the test of 2 brains' spending (today's line 77) follows the world's costs; a
  save whose rules hold `exam_move_cost` and `exam_step_cost` loads without them. Run
  `python -m unittest tests.test_exam tests.test_saves` → FAIL.
  Done: FAIL (4: the test's step cost 0.1 not the world's; its spending; its two rules still there; a save keeps them).
- [x] Step 2: the change; the two rules and their words removed. Run `python -m unittest tests.test_exam
  tests.test_saves tests.test_same_world tests.test_rules` → OK; `grep -rn "exam_move_cost\|exam_step_cost" src tests`
  shows only the converter.
  Done: OK (53); the grep shows only `_exam_at_world_costs` and the tests.
- [x] Step 3: the 20,000-step save of the plain comparison world: the test with the world's costs; its brains' score
  and the wanderers' (scratch script, read-only). Must show the brains above the wanderers.
  Done: plain world: brains 3.10 (1,074 bites), wanderers 1.39 (385); memory world: brains 2.39 (957), wanderers 0.84
  (322). Before, at the test's own costs: brains 0.077, wanderers 0.124.
- [x] Step 4: commit "The test at the world's costs".

### Task 2: The chart hover

**Files:** `src/viewer.html`. Tests: `tests/test_history_groups.py`.

- [x] Step 1: tests first: `drawPanel`'s hover text has no `m.text` / knob change; a function `tipLeft(x, tipWidth,
  chartWidth)` (run in node) puts it right of the mouse, else left of it, never below 0 nor past the chart's width
  (cases: near the left, near the right, wider than the room on both sides). Run → FAIL.
  Done: FAIL (`m.text` in the hover; no `tipLeft`).
- [x] Step 2: the change. Run `python -m unittest tests.test_history_groups tests.test_viewer tests.test_live_groups`
  → OK.
  Done: OK (158). The heatmaps' hover (`drawHeat`) uses `tipLeft` too; `changes()` keeps only where a knob changed
  and who (its text was read by the hover alone).
- [x] Step 3: in the pane (a half-size world): hover a chart at its left and right edges: whole, the names shown; a
  screenshot.
  Done: the page's own mousemove at 3 %, 50 % and 97 % of 8 charts: the hover always inside its chart, only the step
  and the chart's numbers ("step 1,000 | Grass | 382 | Algae | 183 | Fruit | 141 | Meat | 4.13"). No screenshot: the
  pane's hover does not fire the chart's mousemove.
- [x] Step 4: commit "A chart's hover: its own numbers, whole".

### Task 3: Follow in Live from the Species page

**Files:** `src/viewer.html`. Tests: `tests/test_viewer.py` (or the file that holds the Species page's tests).

- [x] Step 1: reproduce in the pane: a half-size running world; Species → a creature → Follow in Live; record what
  happens and what the page holds (`camera.follow`, the first picture's creatures) — the proven cause, said to the
  owner in one line. If the cause asks for a change other than in `src/viewer.html`, stop and ask.
  Done: `camera.follow` was 140 and the bar said "following", but the 3D planet showed the whole globe: the follow was
  set before the planet was made, so `Planet.followCreature` never reached it (calling it again once the planet existed
  zoomed to the creature); the name was blank (`follow(id, null)`); the page stayed scrolled at the charts (2,897 px).
- [x] Step 2: a test that fails for that cause. Run → FAIL.
  Done: `TestFollowInLiveFromSpecies` (2): FAIL (no follow when the planet is made; `follow(id, null)`).
- [x] Step 3: the fix. Run that test and `tests.test_viewer` → OK; the pane: Follow in Live follows the creature, its
  name shown; a screenshot.
  Done: OK (134). The pane: the camera close on the creature, "following creature 87 (generation 0)", the world in
  view.
- [x] Step 4: commit "Follow in Live from the Species page" (`c22b3f7`; its plan marking failed in that commit's
  script, so the steps are marked here, in a plan-only commit).

### Task 4: The suite

- [x] Step 1: `python scripts/run_tests.py` → OK, or each file past the limit run alone and said plainly.
  Done: 23 files OK within the 300 s (the box also ran an old resumed world and a check world); the other 38 run alone
  in two halves: OK (313 and 269 tests).

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The test's costs are the world's | `python -m unittest tests.test_exam tests.test_saves` | `OK` |
| 2 | The living world unchanged | `python -m unittest tests.test_same_world` | `OK` |
| 3 | Brains score above wanderers | Task 1 Step 3's script on the 20,000-step save | brains' score > wanderers' |
| 4 | The hover | `python -m unittest tests.test_history_groups` and the pane screenshot | `OK`; whole, names, no knob changes |
| 5 | Follow in Live | the test of Task 3 and the pane screenshot | `OK`; the creature followed |
| 6 | Everything else | `python scripts/run_tests.py` (slow files alone) | every file OK |
| 7 | One commit a task | `git log --oneline -3` | the three commits named above |
