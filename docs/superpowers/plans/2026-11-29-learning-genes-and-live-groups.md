# Learning Genes and the Live Numbers in Three Groups, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Patience, credit, caution, curiosity and passes become genes each creature learns by, at no cost in speed;
the Live numbers split into World, Intelligence and creatures, and Genes, with the missing counts added.

**Architecture:** `src/rules.py`: five `_gene`s, their HAND_MADE values, words, EDITABLE_GENES; `LEARNER_GENES` (the
genes the learner holds: learning speed and the five); the five `learn_*` rules removed. `src/learner.py`: per-slot
arrays for the five, set at `allocate` (newcomer, baby, the owner's creature) and by `set_gene`; `gene(slot, name)`
reads any learner gene; `update` uses each slot's discount and credit, `_lesson_batch` each slot's discount, `_ppo_step`
each slot's clip and explore, and runs each slot its own passes (a pass takes only the slots that still have one);
`state`/`load_state` keep them. `src/world.py`: draws them for a newcomer, inherits them for a baby (passes ±1), the
owner's edits; `GENES` gains them; `kill` keeps the ages at death of the last 1,000 steps. `src/saves.py`: a save of
before gets each slot's genes from its rules, which are removed. `src/evolve.py`: `_creature_view` and `_gene_values`
read learner genes by `LEARNER_GENES`; `GENE_TILES` gains the five; `world_now` sends species, deaths by cause, food by
kind, health, ages. `src/species.py`: `typical` reads learner genes the same way. `src/viewer.html`: the five on every
screen; the Live tiles in three groups with the new tiles.

**Tech Stack:** Python 3.12 (unittest), TensorFlow, JavaScript.

**Spec:** `docs/superpowers/specs/2026-11-29-learning-genes-and-live-groups-design.md`. Approved by the owner,
2026-11-29: "build it together with the new brain genes, in the brain add the new configs" (after the ranges and the
three groups were shown).

## Global Constraints

- Studying never slower than before (owner: "only if it's not making learning steps slower"); passes at most 4.
- One commit per task. Tests small (hand-made worlds, few steps); suite < 300 s or each file alone, said plainly.
- A gene is done only when every screen carries it (the every-gene test).

## Review Focus

The per-slot passes (a slot's Adam step count and weights change only on its own passes); old saves load.

### Task 1: The learning genes

**Files:** `src/rules.py`, `src/learner.py`, `src/world.py`, `src/saves.py`, `src/species.py`, `src/evolve.py`,
`src/viewer.html`. Tests: `tests/test_learning_genes.py` (new); the older tests that name the removed rules or list the
genes (`tests/test_rules.py`, `tests/test_viewer.py`, `tests/test_evolve_runs.py`, `tests/test_place.py`,
`tests/test_world_rules.py`); `tests/same_world.py` re-recorded (newcomers draw the new genes: the world changes on
purpose).

- [x] Step 1: tests first (`tests/test_learning_genes.py`): the five genes' ranges, newcomer ranges and hand-made values;
  the five rules gone; a newcomer draws each in its newcomer range (passes whole); a baby copies them, a picked one stays
  in its limits, passes moves by one; two slots alike but for curiosity end with different weights after one update,
  alike in all end the same; a slot with 1 pass takes 1 Adam step, one with 4 takes 4, in the same update; a save keeps
  them; a save of before gets its rules' values and loses those rules; the owner's edit sets them and passes 5 is
  refused; the creature view, `world_now` genes and a species' typical member carry them. Run `python -m unittest
  tests.test_learning_genes` → FAIL.
  Done: FAIL (`cannot import name 'STUDY_GENES' from 'src.rules'`: the genes do not exist).
- [x] Step 2: the changes, and the five on every screen (Live tile, Make, the followed creature's boxes, Species card,
  drawer, Rules "Now", Latin names); `python scripts/record_same_world.py`. Run `python -m unittest
  tests.test_learning_genes tests.test_rules tests.test_world_rules tests.test_place tests.test_saves tests.test_species
  tests.test_viewer tests.test_evolve_runs tests.test_same_world` → OK.
  Done: `Ran 316 tests … OK` (with `tests.test_learner`). Older tests moved: the owner's creature and Make's genes
  carry the five; the Latin table has 26 rows; the view's keys gain the five; `learner.baby` takes the genes; the
  rules list no longer names the five; a baby test runs 240 seeds (32 genes to pick from). The recording is unchanged
  (its world has no learners). Make rounds a whole-number gene's starting value (passes).
- [x] Step 3: the speed check: `scratchpad/gene_learn_bench_1129.py`'s "today" arm on a worktree of the commit before
  and on this code, interleaved twice each, same box → studying ms a step on this code no more than 10 % above the
  commit before's mean.
  Done: `scratchpad/gene_learn_bench2_1129.py`, full-size world, 130 + 320 steps, twice each: the commit before 13.83,
  13.59 ms (mean 13.71); this code at today's values 13.30, 13.75 (mean 13.53, 0.99×); newcomers drawing their genes
  12.53, 12.45 (0.91×, fewer passes on average).
- [x] Step 4: commit "Learning genes: patience, credit, caution, curiosity, passes".

### Task 2: The Live numbers in three groups

**Files:** `src/world.py`, `src/evolve.py`, `src/viewer.html`. Tests: `tests/test_live_groups.py` (new),
`tests/test_viewer.py`.

- [ ] Step 1: tests first: `world_now` on a small hand-made world sends species alive, deaths by cause, grass (no small
  animals in it), algae, fruit, meat, crickets, plankton, health (average share, wounded), ages of the living and ages at
  death of the last 1,000 steps (a death 1,001 steps ago left out); the page has the three group headings in order, every
  gene's tile under Genes in its heading, and a tile for each new count. Run → FAIL.
- [ ] Step 2: the changes. Run `python -m unittest tests.test_live_groups tests.test_viewer tests.test_evolve_runs` → OK.
- [ ] Step 3: a half-size check world (radius 18.5, 100 creatures) for 3,000 steps with the Live page open: every tile
  shows a number, the counts match `/now`; screenshots; close the pane. `python scripts/run_tests.py` → OK under 300 s (or
  each file OK alone, said plainly).
- [ ] Step 4: commit "Live numbers in three groups". Pushed when the owner says so.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Learning genes act per creature | `python -m unittest tests.test_learning_genes` | `OK` |
| 2 | Not slower | Task 1 Step 3 | this code's studying ≤ 1.1 × the commit before's |
| 3 | Every screen | `python -m unittest tests.test_viewer` (every-gene test) | `OK` |
| 4 | Three groups and new counts | `python -m unittest tests.test_live_groups` | `OK` |
| 5 | It runs | Task 2 Step 3 | every tile a number; screenshots |
| 6 | Everything else works | `python scripts/run_tests.py` | `OK`, or each file OK alone |

Anything not done or not proven is reported as such, first.
