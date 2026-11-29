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

- [ ] Step 1: measure before: `scratchpad/newcomers_fate_1129.py` on this code (the half-size world, seed 1, 6,000
  steps): random newcomers, the share alive 1,000 steps after arriving and the share with a baby.
- [ ] Step 2: tests first: `newcomer_chance` gives the spec's table (×1,000) and 0 at 10 species and at a full room; a
  newcomer in a world with learners alive gets a living one's network exactly (weights, layers, neurons, learning
  speed and genes), body genes in the newcomer ranges; an instinct newcomer gets a living one's `Brain`; the first
  creatures (nobody alive) get random brains; the species soup arrives by the chance (a seeded world, many steps of the
  rule alone). Run → FAIL.
- [ ] Step 3: the changes. Run `python -m unittest tests.test_newcomers tests.test_world_rules tests.test_species
  tests.test_saves tests.test_evolve_runs` → OK.
- [ ] Step 4: measure after (Step 1's script) and write both numbers in the spec; `python scripts/run_tests.py` → OK (or
  each file alone, said plainly); commit "Newcomers: a chance by species and creatures, a borrowed mind". Pushed when
  the owner says so.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The chance and the mind | `python -m unittest tests.test_newcomers` | `OK` |
| 2 | Measured | Steps 1 and 4 | both shares, before and after |
| 3 | Everything else works | `python scripts/run_tests.py` | `OK`, or each file OK alone |

Anything not done or not proven is reported as such, first.
