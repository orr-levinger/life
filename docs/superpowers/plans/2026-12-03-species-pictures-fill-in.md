# The species page: each species' real picture, filled in without freezing: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** every species in the tree, and every list row in view, shows its real body picture. The tree appears at once,
and the pictures fill in one at a time without freezing the page.

**Architecture:**
- `src/static/beasts.js`, `src/static/planet.js`: `speciesPicture`, `genesPicture` and `bodyPicture`'s `close` come
  back as they were before a055018.
- `src/static/beasts.js` (amendment; the owner, 2026-12-03: "NO 25 bseconds limit!!! 3 seconds!", then "Coarser what ever it's just for tree view it should be images! Not even 3d"): `PICTURE_CELLS = 20000`; `bodyPicture(genes, size, close,
  cells = CELLS)` builds with `cells`, and `speciesPicture` passes `PICTURE_CELLS`. The test
  `test_species_pictures_fill_their_frame` also checks `PICTURE_CELLS` in `speciesPicture`.
- `src/viewer.html`:
  - `queuePicture(run, species, place)`: a queue that, one species at a time:
    - shows the picture from memory or `localStorage` (key `life.picture.<world>.<id>`, value `{genes, url}`) when its
      genes match;
    - otherwise builds it with `Planet.speciesPicture(s.now, 96)`, saves it, shows it, and waits a `setTimeout` turn;
    - writes a failed save to the console.
  - `clearPictures()` empties the queue.
  - `drawSpecies` calls `clearPictures()`, draws each circle with an empty `<image>` clipped to it, and queues each
    circle's species.
  - `drawSpeciesList` brings back the picture cell. An `IntersectionObserver` queues a row's species when the row comes
    into view.

**Tech Stack:** the page's JavaScript; Python `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-03-species-pictures-fill-in-design.md` (the owner, 2026-12-03: "I SAID I
STILL WANT A FUCKING SMALL ILUSTRAYTION OF THE REAL CRITURE!!!", then "YES" to the design).

## Global Constraints

- No picture is built inside `drawSpecies` or `drawSpeciesList`; only the queue builds.
- The species card's 3D body is unchanged.
- One commit per task.

## Review Focus

- **A redraw while pictures are filling in.** The old queue is dropped, and no picture lands in a circle that is gone.
- **Storage full.** The failure is logged, and the picture still shows.

### Task 1: Pictures fill in

**Files:** `src/viewer.html`, `src/static/beasts.js`, `src/static/planet.js`; test `tests/test_viewer.py`.

**Interfaces:**
- `queuePicture(run: string, s: Species, place: Element)`;
- `clearPictures()`;
- `speciesPicture(t, size)`;
- `genesPicture(c, size, close)`;
- `bodyPicture(genes, size, close)`.

- [x] **Step 1: tests first**, in `tests/test_viewer.py`, as the spec's "Tests that change" says.
- [x] **Step 2: run them before the change.** Run `python -m unittest tests.test_viewer -k picture -k circles`. It must
  FAIL: there is no `queuePicture(` and no `speciesPicture`.
- [x] **Step 3: the change**, as in Architecture. Run `python -m unittest tests.test_viewer`. It must give `OK`.
- [x] **Step 4: measured on the owner's world.** Serve `runs/species_check` on this worktree's code (port 8772), and
  load the Species page fresh in an iframe in the browser pane. Clear `localStorage` first.
  - The tree's `svg` is there within 2 s.
  - Every `.node image` has an `href` within 3 s (amendment).
  - A 50 ms `setInterval` during the fill never sees a gap over 600 ms.
  - Load it again: every `.node image` has an `href` within 2 s.
  - The number of list rows with a picture is at most the number of rows in view, plus 10 for the observer's margin.
  - A click on a circle gives a canvas in `.sp-body-view`.
  - A screenshot of the tree shows the bodies.
  - Close the browser pane and stop the server afterwards.
  - Measured 2026-12-03 (this box's browser pane hidden: the owner on Remote Control):
    - the 57 tree pictures built one after another in 2,574 ms, the longest one 143 ms;
    - reloaded, all 57 pictures on the page 2,742 ms after it began loading, from storage;
    - a screenshot of 24 pictures shows the bodies, sent to the owner.
  - Not measured here: the times on a shown page. A hidden page pauses its drawing, and headless Chromium draws
    in software. The owner checks it on their Mac (the owner, 2026-12-03: "Ok" to "commit and push so you
    check it on your Mac").
- [x] **Step 5: commit "Each species' real picture fills in without freezing".** Check: `git show --stat HEAD` shows
  only the four files above and this plan.

### Task 2: All tests, pushed

- [ ] **Step 1: all tests.** Run `python scripts/run_tests.py`. Files over its 300 s limit are run alone, 4 at a time,
  and that is said plainly. Every file must be `ok`.
- [ ] **Step 2: push, after the owner's yes.** Push `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Pictures queued, not built in the drawing | `python -m unittest tests.test_viewer` | `OK`, after a FAIL in Step 2 |
| 2 | Fast, with pictures, on the owner's world | Task 1 Step 4 | the tree in under 2 s; all pictures in 3 s; no gap over 0.6 s; under 2 s from storage |
| 3 | Real bodies seen | Task 1 Step 4 screenshot | bodies inside the circles |
| 4 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file `ok` |
| 5 | Pushed (after the owner's yes) | `git log origin/master -1` | Task 1's commit |
