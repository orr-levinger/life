# Honest Hits, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A hit gives the hunter its meat gut × what the hit took, never more.

**Architecture:** `src/creature.py` `_attack`: `gained = taken × meat_gut`. `src/rules.py`: the `hunter_share` rule
and its words removed; `meat_value`'s words say it is for eating meat. `src/saves.py`: a save's `hunter_share` is
dropped (as other removed rules).

**Tech Stack:** Python 3.12 (unittest).

**Spec:** `docs/superpowers/specs/2026-11-29-honest-hits-design.md`. Approved by the owner, 2026-11-29: "do the blue".

## Global Constraints

- Only the hit's gain changes. One commit.

### Task 1: Honest hits

**Files:** Modify `src/creature.py`, `src/rules.py`, `src/saves.py`. Tests: `tests/test_diet.py`, `tests/test_guts.py`,
`tests/test_saves.py`; `tests/data/same_world/recording.npz` made again.

- [x] Step 1: tests first: a hit with meat gut 0.5 gives half of what it took, with meat gut 1 exactly what it took;
  `hunter_share` is no rule; a save holding `hunter_share` loads without it. Run `python -m unittest tests.test_diet
  tests.test_guts tests.test_saves` → FAIL.
  Done: FAIL (`26.0 != 23.75`; `16.0 != 10.0`; `'hunter_share' unexpectedly found`).
- [x] Step 2: the changes; `python scripts/record_same_world.py`. Run `python -m unittest tests.test_diet
  tests.test_guts tests.test_saves tests.test_world_rules tests.test_same_world tests.test_rules` → OK.
  Done: `Ran 132 tests … OK`; two older tests that held the old rule (0.8, × 2 on a hit) now hold the new one.
- [x] Step 3: `python scripts/run_tests.py` → OK under 300 s (or each file still running OK alone, said plainly);
  commit "Honest hits"; push to `evolve-from-scratch`.
  Done: `OK in 282.3 s (limit 300 s)`.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | A hit never makes energy | Step 1's tests | `OK` |
| 2 | Everything else works | `python scripts/run_tests.py` | `OK in … s (limit 300 s)`, or each file OK alone |
| 3 | Pushed | `git ls-remote origin evolve-from-scratch` | the commit's hash |

Anything not done or not proven is reported as such, first.
