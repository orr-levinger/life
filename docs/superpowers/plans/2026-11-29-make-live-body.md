# Make: a Live Body, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make's body grows with its size and can be orbited.

**Architecture:** `src/static/make_view.js` (new): `makeBodyView(container)` → `{ show(genes, biggest) }`: a
renderer, a scene with the same lights as `bodyPicture`, a ground ring of radius `biggest × body length`, a camera
set once to show it, `OrbitControls` around the body; `show` replaces the body (`beastModel` from
`src/static/beasts.js`, exported) scaled × `genes.size`. `src/viewer.html` Make: the still picture is replaced by
this view; `biggest` = the world's `gene.size.high`.

**Tech Stack:** JavaScript (three.js), Python unittest for the page test.

**Spec:** `docs/superpowers/specs/2026-11-29-make-live-body-design.md`. Approved by the owner, 2026-11-29: "Approve".

## Global Constraints

- Drawing only. The species and legend pictures stay as they are.
- One commit.

### Task 1: The live body

**Files:** Create `src/static/make_view.js`. Modify `src/static/beasts.js` (export `beastModel`), `src/viewer.html`
(Make). Test: `tests/test_viewer.py`.

- [x] Step 1: test first: Make's code calls `makeBodyView` and passes `gene.size.high`; it no longer calls
  `genesPicture`. Run `python -m unittest tests.test_viewer` → FAIL.
  Done: FAIL (`'Planet.makeBodyView(' not found`).
- [x] Step 2: the changes. Run `python -m unittest tests.test_viewer` → OK.
  Done: `Ran 121 tests … OK` (two older Make tests now look for the live view; `beasts.js` exports `bodyOf`, the
  body from genes, rather than `beastModel`, so Make needs none of its inner genes).
- [x] Step 3: a half-size check world (port 8777): Make at size 1, 4 and 8 (the body's box height on screen grows
  with the size); an orbit drag moves the camera; screenshots to the owner; the world, its viewer and the pane stopped.
  Done: at size 8 the body first overflowed the view: the camera moved back (`most × 5.6`, the ring 1.2-1.28 ×
  most); then size 1 small, 4 middling, 8 filling the ring; a drag turned the view to the body's side; four
  screenshots sent; the world, its viewer and the pane stopped.
- [x] Step 4: `python scripts/run_tests.py` → OK under 300 s (or each file still running OK alone, said plainly);
  commit "Make: a live body"; push to `evolve-from-scratch`.
  Done: no failure; over 300 s with `test_evolve_runs`, `test_viewer`, `test_world_rules` still running; alone:
  `test_viewer` in Step 2 (OK), the other two `Ran 96 tests … OK`.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Make uses the live view | Step 1's test | `OK` |
| 2 | Size shows | Step 3 | the body's height grows from size 1 to 4 to 8 |
| 3 | Orbit | Step 3 | the camera moves on a drag |
| 4 | Pushed | `git ls-remote origin evolve-from-scratch` | the commit's hash |

Anything not done or not proven is reported as such, first.
