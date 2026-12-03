# The species page: find species by their traits: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** a "Find species" bar of clickable filters (what it eats, where it lives, alive or extinct, gene ranges). The
list shows only the species that match, and the tree fades the circles that don't.

**Architecture:** everything lives in `src/viewer.html`.
- **The bar.** `<div id="species-find">` sits above `.sp-top` in `#species-page`. It holds the chip groups, a gene
  picker, the gene rows and a Clear button.
- **The state.** `let speciesFilter = { eats: new Set(), lives: new Set(), status: new Set(), genes: [] }`. Each gene row
  is `{ tile, from, to }`, where `from` and `to` are numbers or `null`.
- **`geneValue(g, tile)`.** It reads a gene's value from a species' genes, the same way `speciesStats` does today.
  `speciesStats` then calls it.
- **`speciesMatches(s, filter)`.** It holds the matching rules exactly as the spec says.
- **`drawSpeciesList(all, byId)`.**
  - It lists only `all.filter((s) => speciesMatches(s, speciesFilter))`.
  - Its panel heading shows "N of M species".
- **`fadeSpecies()`.** It sets each `#species-tree .node`'s `opacity`:
  - 0.15 when its species does not match;
  - otherwise what it is today (0.5 extinct, 1 alive).

  `drawSpecies` calls it after drawing.
- **A filter change.** It calls `drawSpeciesList` and `fadeSpecies()`. It does not call `drawSpecies`.

**Tech Stack:** the page's JavaScript; Python `unittest`, with node for the matching test.

**Spec:** `docs/superpowers/specs/2026-12-03-species-search-design.md`. The owner chose, 2026-12-03:
- "Clickable filters";
- "Yes, list and tree".

## Global Constraints

- No world rule changes.
- A filter change never rebuilds the tree and never builds a picture.
- One commit per task.

## Review Focus

- **The tree keeps its shape.** A filter only changes opacity.
- **No double rule.** `speciesStats` and the filter both use `geneValue`, and nothing else decides a match.

### Task 1: Find species

**Files:** `src/viewer.html`; test `tests/test_species_card.py`.

**Interfaces:**
- `geneValue(g, tile) -> number`;
- `speciesMatches(s, filter) -> boolean`;
- `fadeSpecies()`;
- `drawSpeciesList(all, byId)`, which keeps its signature.

- [ ] **Step 1: tests first.** Add `test_species_matches_by_traits` and `test_the_search_reaches_list_and_tree` to
  `tests/test_species_card.py`, as the spec's "Tests that change" says.
- [ ] **Step 2: run them before the change.** Run `python -m unittest tests.test_species_card -k matches -k reaches`. It
  must FAIL, because `speciesMatches` and `geneValue` do not exist.
- [ ] **Step 3: the change**, as in Architecture. Run `python -m unittest tests.test_species_card tests.test_viewer`. It
  must give `OK`.
- [ ] **Step 4: checked on the owner's world.**
  - Serve `runs/species_check` on this worktree's code (port 8772), and open Species in the browser pane.
  - Pick Hunter and Water:
    - every list row's "What it is" says "hunter" and "water animal";
    - the heading shows "N of M species";
    - each circle keeps its `transform`/position, and the non-matching circles have opacity 0.15.
  - Clear: no circle has opacity 0.15.
  - Send a screenshot to the owner.
  - Close the browser pane and stop the server.
- [ ] **Step 5: commit "Find species by their traits".** Check `git show --stat HEAD`: it must show only
  `src/viewer.html`, `tests/test_species_card.py` and this plan.

### Task 2: All tests, pushed

- [ ] **Step 1: all tests.** Run `python scripts/run_tests.py`. Files over its 300 s limit are run alone, 4 at a time,
  and that is said plainly. Every file must be `ok`.
- [ ] **Step 2: push, after the owner's yes.** Push `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Matching rules right | `python -m unittest tests.test_species_card` | `OK`, after a FAIL in Step 2 |
| 2 | List and tree follow the filter | Task 1 Step 4 | only matching rows; non-matches at 0.15; no circle moved |
| 3 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file `ok` |
| 4 | Pushed (after the owner's yes) | `git log origin/master -1` | Task 1's commit |
