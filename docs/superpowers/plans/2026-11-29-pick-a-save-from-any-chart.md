# Pick a Save From Any Chart, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A click on any chart picks the nearest save and offers to go on from it, running or ended.

**Architecture:** `src/viewer.html`: `nearestSave(saves, step)`; `drawPanel` takes clicks for every world; `chartBar` always
shows `goBackBox`; `goBackBox` offers "Go back" (running: `/control` `back_to`) or "Start a new world from step N"
(ended: `/start` `from`). Tests: `tests/test_pick_a_save.py` (new).

**Tech Stack:** JavaScript, Python 3.12 (unittest; node for `nearestSave`).

**Spec:** `docs/superpowers/specs/2026-11-29-pick-a-save-from-any-chart-design.md`. Approved by the owner, 2026-11-29:
"clicking at a chart should find the enwarest saved moment and allow me to jum to it".

## Global Constraints

- One commit. Suite < 300 s or each file alone, said plainly.

## Review Focus

A running world still goes back as before.

### Task 1: The nearest save from any chart

**Files:** `src/viewer.html`. Tests: `tests/test_pick_a_save.py` (new).

- [ ] Step 1: tests first: `nearestSave([2000, 4000, 6000], 4900)` 4000, `5100` 6000, `5000` 4000 (a tie: the earlier),
  `9000` 6000, `[]` null; `drawPanel`'s click is not only for a running world; `chartBar` always shows `goBackBox`;
  `goBackBox` sends `back_to` for a running world and `/start` with `from` for an ended one. Run → FAIL.
- [ ] Step 2: the changes. Run `python -m unittest tests.test_pick_a_save tests.test_viewer tests.test_history_groups` →
  OK; the page parses.
- [ ] Step 3: in the browser pane, an ended world in History: a click on a chart, then "Start a new world from step N"
  starts it (screenshot; stopped; the pane closed). `python scripts/run_tests.py` → OK (or each file alone); commit "Pick a
  save from any chart". Pushed when the owner says so.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The nearest save | `python -m unittest tests.test_pick_a_save` | `OK` |
| 2 | It works | Task 1 Step 3 | a new world from the picked save |
| 3 | Everything else works | `python scripts/run_tests.py` | `OK`, or each file OK alone |

Anything not done or not proven is reported as such, first.
