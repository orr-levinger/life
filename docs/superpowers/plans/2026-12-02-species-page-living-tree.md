# The species page loads only the living tree: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** while "Hide extinct" is ticked, the species page fetches and draws only the living tree.

**Architecture:**
- `src/viewer.py`: `Controls.species(name, living=False)`. When `living` is set, it reads the file and keeps the
  species that are alive and their ancestors. The route passes `living=1` from the query.
- `src/viewer.html`: `drawSpecies` asks with `&living=1` while `#hide-extinct` is ticked. The tree and
  `drawSpeciesList` draw `speciesBook.species` as it came. `treeSpecies` is deleted.

**Tech Stack:** Python, the page's JavaScript; `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-02-species-page-living-tree-design.md` (the owner, 2026-12-02: "Yes", then
"I want to see all the tree where the leaves are existing living species").

## Global Constraints

- Without `living=1`, the answer is the file as today.
- The Make page's fetch of `/species` is unchanged.
- One commit per task.

## Review Focus

- **A world with no living species.** `living=1` returns no species, and the page says the tree is empty rather than
  breaking.
- **A species whose parent is missing from the file.** It is kept as its own root.

### Task 1: The living tree, served and drawn

**Files:** `src/viewer.py`, `src/viewer.html`; test `tests/test_viewer.py`.

**Interfaces:**
- `Controls.species(name: Optional[str], living: bool = False) -> bytes`.
- `GET /species?run=<world>&living=1`.

- [ ] **Step 1: tests first**, in `tests/test_viewer.py`.
  - `test_the_living_tree_is_served`: the world's book has 1 living (parent 2), 2 extinct (parent none), 3 extinct
    (parent 2), 4 extinct (parent 99, missing). `?living=1` returns ids `[1, 2]`, with `next_id` and `alive`. Without
    it, the whole book.
  - `test_a_world_with_none_alive_has_an_empty_living_tree`: every species extinct. `?living=1` returns `species: []`.
  - `test_the_page_asks_for_the_living_tree`:
    - `drawSpecies` holds `living=1` and reads `hide-extinct`.
    - `drawSpeciesList(` is called with the species that came.
    - `function treeSpecies(` is gone from the page.
- [ ] **Step 2: run them before the change.** Run `python -m unittest tests.test_viewer -k living -k treeSpecies`.
  It must FAIL: the whole book comes back, and the page has no `living=1`.
- [ ] **Step 3: the change.**
  - `species(name, living)` keeps the living species and walks each one's parents.
  - The route reads `living`.
  - `drawSpecies` adds `&living=1` while ticked and draws `all` as it came.
  - `treeSpecies` is deleted.

  Run `python -m unittest tests.test_viewer`. It must give `OK`.
- [ ] **Step 4: measured on the owner's world.** Open the species page of
  `runs/species_check/20261130-120425-1-memory` on this worktree's server (port 8772), freshly loaded. The list must
  have 57 rows, and the page must answer `document.title` within 15 s of loading. Close the browser pane and stop the
  server afterwards.
- [ ] **Step 5: commit "The species page loads only the living tree".** Check: `git show --stat HEAD` shows only
  `src/viewer.py`, `src/viewer.html`, `tests/test_viewer.py` and this plan.

### Task 2: All tests, pushed

- [ ] **Step 1: all tests.** Run `python scripts/run_tests.py`. Files over its 300 s limit are run alone, 4 at a
  time, and that is said plainly. Every file must be `ok`.
- [ ] **Step 2: push, after the owner's yes.** Push `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Living tree served and asked for | `python -m unittest tests.test_viewer` | `OK`, after a FAIL in Step 2 |
| 2 | Fast on the owner's world | Task 1 Step 4 | 57 rows; the page answers within 15 s |
| 3 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file `ok` |
| 4 | Pushed (after the owner's yes) | `git log origin/master -1` | Task 1's commit |
