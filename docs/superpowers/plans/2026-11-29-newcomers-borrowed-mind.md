# Newcomers With a Borrowed Mind, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Random newcomers arrive by a chance of species and creatures, each a new body with a random living creature's
mind.

**Architecture:** `src/world.py`: `newcomer_chance(species, alive, rules)`; the species soup draws it each step with
`self.rng`; `add_newcomer` copies a random living creature's brain (learner: `learner.baby(model.slot, …, "learned", [],
…)` with the model's learning speed and genes; instinct: its `Brain`) and draws the body as today. `src/rules.py`: the
words of `soup_species` and `soup_species_every`. Tests: `tests/test_newcomers.py` (new).

**Tech Stack:** Python 3.12 (unittest).

**Spec:** `docs/superpowers/specs/2026-11-29-newcomers-borrowed-mind-design.md`. Approved by the owner, 2026-11-29:
"Yes".

## Global Constraints

- One commit. Tests small (hand-made worlds); suite < 300 s or each file alone, said plainly. No ranking: the model is
  any living creature, drawn at random.

## Review Focus

The first creatures of a new world still get random brains.

### Task 1: The chance and the borrowed mind

**Files:** `src/world.py`, `src/rules.py`. Tests: `tests/test_newcomers.py` (new); older tests of the species soup.

- [x] Step 1: measure before: `scratchpad/newcomers_fate_1129.py` on this code (the half-size world, seed 1, 6,000
  steps): random newcomers, the share alive 1,000 steps after arriving and the share with a baby.
  Done: 86 newcomers, 87.2 % alive 1,000 steps later, 19.8 % had a baby.
- [x] Step 2: tests first: `newcomer_chance` gives the spec's table (×1,000) and 0 at 10 species and at a full room; a
  newcomer in a world with learners alive gets a living one's network exactly (weights, layers, neurons, learning
  speed and genes), body genes in the newcomer ranges; an instinct newcomer gets a living one's `Brain`; the first
  creatures (nobody alive) get random brains; the species soup arrives by the chance (a seeded world, many steps of the
  rule alone). Run → FAIL.
  Done: FAIL (`cannot import name 'newcomer_chance'`). "Nobody alive" is a new world's first creatures, step 0 (else
  the 2nd of 200 would copy the 1st).
- [x] Step 3: the changes. Run `python -m unittest tests.test_newcomers tests.test_world_rules tests.test_species
  tests.test_saves tests.test_evolve_runs` → OK.
  Done: all OK alone; on the way the old "one every 50 steps" test moved to the chance (1 in 1, room 80: about 44 in
  100 steps, got 42) and the recording was re-recorded (newcomers change the world on purpose); a typo
  (`r = self.rng and self.rules`) fixed before any run.
- [x] Step 4: measure after (Step 1's script) and write both numbers in the spec; `python scripts/run_tests.py` → OK (or
  each file alone, said plainly); commit "Newcomers: a chance by species and creatures, a borrowed mind". Pushed when
  the owner says so.
  Done: 47 newcomers, 93.6 % alive, 25.5 % had a baby (in the spec); run_tests over 300 s, no failure among the files
  that ended; the rest alone OK (`test_evolve_runs` 22, `test_saves` 22, `test_viewer` 132, `test_world_rules` 75, ...).

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The chance and the mind | `python -m unittest tests.test_newcomers` | `OK` |
| 2 | Measured | Steps 1 and 4 | both shares, before and after |
| 3 | Everything else works | `python scripts/run_tests.py` | `OK`, or each file OK alone |

Anything not done or not proven is reported as such, first.
