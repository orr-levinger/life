# The species page: a simple, fast tree; a body only on click: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** the species tree and list draw without building any body; the body shows only on the card, on click.

**Architecture:**
- `src/viewer.html`:
  - `drawSpecies` draws each circle without an `<image>` or `clipPath`.
  - `drawSpeciesList` loses its body cell.
  - `speciesBody` and the `.species-body` styles are deleted.
- `src/static/beasts.js`: `speciesPicture` and `genesPicture` are deleted, and `bodyPicture` loses `close`.
- `src/static/planet.js`: its export line keeps only `bodyPicture`.

**Tech Stack:** the page's JavaScript; Python `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-03-species-page-simple-tree-design.md`. The owner, 2026-12-03: "in the tree
view of spieaces should be simplifed and fast! only when clicking the speicic noide should show all the vertexes",
then "ok" to the list's bodies going too.

## Global Constraints

- The species card's 3D body (`Planet.makeBodyView` in `speciesCard`) is unchanged.
- The legend's `bodyPicture` is unchanged apart from losing `close`.
- One commit per task.

## Review Focus

- **Nothing left calling a deleted function.** Searching `src/` for `speciesPicture`, `genesPicture` and
  `speciesBody` finds nothing.
- **Clicking still opens the card.** The circles keep `class="node"` and `data-species`, and the rows keep
  `data-species`.

### Task 1: The tree and list without bodies

**Files:** `src/viewer.html`, `src/static/beasts.js`, `src/static/planet.js`; test `tests/test_viewer.py`.

**Interfaces:** `bodyPicture(genes, size = 120)`.

- [x] **Step 1: tests first**, in `tests/test_viewer.py`.
  - `test_the_species_page_draws_each_species_body` becomes `test_a_species_body_shows_on_its_card`:
    - `speciesCard` holds `Planet.makeBodyView(`.
    - Neither `drawSpecies` nor `drawSpeciesList` holds `Picture(`.
    - `beasts.js` has no `function speciesPicture(` or `function genesPicture(`.
  - `test_the_tree_of_life_is_circles_with_bodies` becomes `test_the_tree_of_life_is_simple_circles`. It keeps
    `<circle` and `lives(`, and checks that `<image` is not in `drawSpecies`.
  - `test_species_pictures_fill_their_frame` is deleted.
  - The Make page's test loses its two `genesPicture` lines.
  - `test_a_body_picture_is_kept_by_its_size` checks the key `JSON.stringify([genes, size])` (amendment, the owner
    2026-12-03: "Yes, amend").
- [x] **Step 2: run them before the change.** Run `python -m unittest tests.test_viewer -k card -k simple_circles`.
  It must FAIL: the tree and list still call `Planet.speciesPicture(`.
- [x] **Step 3: the change**, as in Architecture.
  - Run `python -m unittest tests.test_viewer`. It must give `OK`.
  - Run `git grep -n "speciesPicture\|genesPicture\|speciesBody\|species-body" -- src`. It must find nothing (the tests name them only to check they are gone; amendment, the owner
    2026-12-03: "Yes, amend").
- [x] **Step 4: measured on the owner's world.**
  - Serve `runs/species_check` on this worktree's code, port 8772, and open the Species tab in the browser pane.
  - Time from the page's load to `#species-tree svg` being present. It must be under 2 s.
  - The list must have 432 rows.
  - Clicking a circle must open the card, with a canvas in `.sp-body-view`.
  - Close the browser pane and stop the server afterwards.
  - Measured 2026-12-03: the tree 387 ms after a fresh load; 432 rows, 57 circles; species 1 clicked, its card's canvas
    there.
- [x] **Step 5: commit "The species tree and list draw no bodies; the card shows it".** Check: `git show --stat HEAD`
  shows only the four files above and this plan.

### Task 2: All tests, pushed

- [ ] **Step 1: all tests.** Run `python scripts/run_tests.py`. Files over its 300 s limit are run alone, 4 at a time,
  and that is said plainly. Every file must be `ok`.
- [ ] **Step 2: push, after the owner's yes.** Push `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | No body in the tree or list; the card shows it | `python -m unittest tests.test_viewer` | `OK`, after a FAIL in Step 2 |
| 2 | Nothing unused left | `git grep -n "speciesPicture\|genesPicture\|speciesBody\|species-body" -- src` | nothing |
| 3 | Fast on the owner's world | Task 1 Step 4 | the tree in under 2 s; 432 rows; the card's body on click |
| 4 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file `ok` |
| 5 | Pushed (after the owner's yes) | `git log origin/master -1` | Task 1's commit |
