# A Gentler Auto, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Auto's smaller alpha: one nudge per 50 creatures away, at most 2 a look, the trend over 3,000 steps.

**Architecture:** `src/rules.py`: three starting values and their words. `src/saves.py`: `_gentler_auto(about)` moves a
save's rules from exactly the old starting values to the new ones. Tests: `tests/test_gentler_auto.py` (new).

**Tech Stack:** Python 3.12 (unittest).

**Spec:** `docs/superpowers/specs/2026-11-29-gentler-auto-design.md`. Approved by the owner, 2026-11-29: "Fix it yes".

## Global Constraints

- One commit. Tests small; suite < 300 s or each file alone, said plainly.

## Review Focus

A save the owner tuned keeps its values.

### Task 1: The smaller alpha

**Files:** `src/rules.py`, `src/saves.py`. Tests: `tests/test_gentler_auto.py` (new); older tests that hold 8, 4 or 1,000.

- [x] Step 1: tests first: the three starting values; `step_for` gives 2 at 590 alive, 0 at 500, 1 at 530, -2 at 370 (no
  trend); a save with 8, 4, 1,000 loads with 50, 2, 3,000; a save with 12, 4, 1,000 keeps 12. Run `python -m unittest
  tests.test_gentler_auto` → FAIL.
  Done: FAIL (`[8.0, 4.0, 1000.0] != [50.0, 2.0, 3000.0]`; `[4, 4, 2, -4] != [2, 1, 0, -2]`).
- [x] Step 2: the changes. Run `python -m unittest tests.test_gentler_auto tests.test_dial tests.test_rules
  tests.test_saves tests.test_costs tests.test_evolve` → OK.
  Done: all OK, each alone (`test_gentler_auto` 4, `test_dial` 40, `test_rules` 19, `test_saves` 22, `test_costs` 10,
  `test_evolve` 25). On the way: the run together hung, in `test_dial`'s loop "harder until hunters come", built on
  "8 above the target is one nudge" (now 0); the small test world (target 64, room 80) gets its own alpha, one nudge
  per 8, at most 4 (`tests/helpers.py`, as its `auto_measure` 200), and so does `test_rules`' Auto test; the save
  converter caught that world's 8 and 4: it now moves a save only when all three are the old starts (8, 4, 1,000), as the
  spec says, and my own test of a kept value said otherwise (fixed to: all three kept).
- [x] Step 3: `python scripts/run_tests.py` → OK under 300 s (or each file OK alone, said plainly); commit "A gentler
  Auto: a smaller alpha". Pushed when the owner says so.
  Done: run_tests over 300 s with 32 files ended, none failed; the other 20 alone, all OK (`test_evolve_runs` 22,
  `test_viewer` 132, `test_world_rules` 75, ...).

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The smaller alpha | `python -m unittest tests.test_gentler_auto` | `OK` |
| 2 | Everything else works | `python scripts/run_tests.py` | `OK`, or each file OK alone |

Anything not done or not proven is reported as such, first.
