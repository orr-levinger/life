# Bigger Mutations While Species Are Few, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A baby's gene changes × (1 + 4 × (10 − species) / 10) while fewer than 10 species live.

**Architecture:** `src/rules.py`: `mutation_boost` (4, 0-20) and its words. `src/world.py` `_birth`: the change is the
parent's mutation size × `mutation_boost_now()`. Tests: `tests/test_mutation_boost.py` (new).

**Tech Stack:** Python 3.12 (unittest).

**Spec:** `docs/superpowers/specs/2026-11-29-mutations-when-few-species-design.md`. Approved by the owner, 2026-11-29: "Yes
the table u shows".

## Global Constraints

- One commit. Tests small; suite < 300 s or each file alone, said plainly.

## Review Focus

At 10 species or more, babies mutate exactly as today.

### Task 1: The boost

**Files:** `src/rules.py`, `src/world.py`. Tests: `tests/test_mutation_boost.py` (new); the recording re-recorded if the
world changes.

- [x] Step 1: tests first: the rule (4); the multiplier 4.6, 4.2, 3, 1, 1 at 1, 2, 5, 10, 12 species; babies of a parent
  with mutation size 0.05 changing every gene: at 1 species some stealth change above 0.05 and none above 0.23; at 10
  species none above 0.05. Run `python -m unittest tests.test_mutation_boost` → FAIL.
  Done: FAIL (no `mutation_boost` rule, no `mutation_boost_now`; at 1 species the most a stealth moved was 0.0497).
- [x] Step 2: the change. Run `python -m unittest tests.test_mutation_boost tests.test_world_rules tests.test_rules
  tests.test_same_world` → OK (re-record if the world changes on purpose).
  Done: all OK; the recording unchanged (its world has the species soup off: no boost).
- [x] Step 3: `python scripts/run_tests.py` → OK (or each file alone, said plainly); commit "Bigger mutations while species
  are few". Pushed when the owner says so.
  Done: run_tests over 300 s, no failure among the files that ended; the rest alone OK (`test_evolve` 25,
  `test_evolve_runs` 22, `test_viewer` 132, `test_world_rules` 75, ...).

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The boost | `python -m unittest tests.test_mutation_boost` | `OK` |
| 2 | Everything else works | `python scripts/run_tests.py` | `OK`, or each file OK alone |

Anything not done or not proven is reported as such, first.
