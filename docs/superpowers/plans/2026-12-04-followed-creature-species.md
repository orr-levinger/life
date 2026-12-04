# A followed creature shows its species, and one click opens that species: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** the Live follow bar names the followed creature's species, its groups and the species it branched from, and
a **Species** button opens that species' card on the Species page of the watched world.

**Architecture:** `src/viewer.html` only.
- `followedSpecies(book, speciesId, ranges)` returns `{ name, words, family }` or null. `name` comes from
  `speciesNames(book)`. `words` is `biology(s.now || s.start, ranges)`'s diet, home and size joined by " · ".
  `family` is "branched from <parent's name>", or "first of its line" when the species has no parent.
- The follow bar gets `<span id="follow-species"></span>` and `<button id="follow-open-species" class="act">Species</button>`.
- Live keeps `liveBook = { run, book }`. `follow(id, name)` and each new picture call `showFollowedSpecies()`. It
  fetches `/species?run=<watching.name>` when `liveBook` is for another world or lacks the followed creature's species,
  then fills `#follow-species` ("species …" while loading).
- `speciesWanted = { run, id }` is set by the button, followed by `show("species")`. `drawSpecies` takes
  `speciesWanted.run` as its world when set, opens `speciesCard(speciesWanted.id)`, scrolls the card into view, and
  clears `speciesWanted`.

**Tech Stack:** the page's JavaScript; Python `unittest` with node.

**Spec:** `docs/superpowers/specs/2026-12-04-followed-creature-species-design.md`. The owner, 2026-12-04: "I'm clicking
a creature, I have no idea what species is it or what family it is."

## Global Constraints

- No world change. Names only from `speciesNames`, groups only from `biology`.
- One commit per task.

## Review Focus

- The bar's name is the Species page's name for the same species.
- The jump opens the watched world, not another running one.

### Task 1: the follow bar's species and the jump

**Files:** `src/viewer.html`; test `tests/test_viewer.py`.

- [x] **Step 1: tests first.** In `tests/test_viewer.py` add:
  - `test_a_followed_creature_names_its_species` (node runs `biology`, `speciesNames`, `followedSpecies`). The book
    has a root, its child and a grandchild. The grandchild gives the name `speciesNames` gives it, words such as
    "carnivore · sea animal · small", and "branched from <child's name>". The root gives "first of its line". An
    unknown id gives null.
  - `test_the_follow_bar_opens_the_species`:
    - the page has `id="follow-species"` and `id="follow-open-species"`;
    - the button's handler sets `speciesWanted` and calls `show("species")`;
    - `drawSpecies` reads `speciesWanted` and calls `speciesCard(`.
  Done 2026-12-04 (the owner: "Yes").
- [x] **Step 2: run them before the change.** `python -m unittest tests.test_viewer`. The two new tests FAIL (no
  `followedSpecies`, no `follow-species`); the others pass.
  Done: `test_a_followed_creature_names_its_species` IndexError (no `followedSpecies`);
  `test_the_follow_bar_opens_the_species` FAIL (no `follow-species`).
- [x] **Step 3: the change**, as in Architecture. `python -m unittest tests.test_viewer tests.test_species_card`
  gives `OK`.
  Done: `Ran 158 tests ... OK`. The rules-to-ranges reading moved into `worldRanges(name)`, used by `drawSpecies`
  and the follow bar (one place).
- [x] **Step 4: checked on a running world.**
  - Serve an empty runs folder in the scratchpad on this worktree's code at port 8772.
  - Start a small world: half the size, half the creatures.
  - Once it has 2 or more species, follow a creature. The bar's species name equals the Species list's name for that
    creature's species (read by script).
  - Click **Species**: that species' card is open, on the watched world.
  - Send a screenshot to the owner. Stop the world, close the pane and stop the server.
  Done: world 20261204-164902-7-memory (radius 18.5, 100 creatures) had 4 species after ~5 min; creature 80 (species
  4) followed: bar "Phytobatrachus auroprofundus docilomacer · herbivore · amphibious · small · branched from
  Pantobatrachus cerebrotacitus constaudax"; the list's row for species 4 has the same name; a click on Species
  opened card 4 on that world. Screenshots sent; world stopped, pane closed, server stopped.
- [x] **Step 5: commit "A followed creature shows its species, and one click opens it".** The commit judge passes.
  `git show --stat HEAD` shows only `src/viewer.html`, `tests/test_viewer.py` and this plan.
  Done: this commit.

### Task 2: All tests, pushed

- [x] **Step 1: all tests.** Run `python scripts/run_tests.py`. Files over its 300 s limit run alone, 4 at a time, and
  that is said plainly. Every file `ok`.
- [x] **Step 2: push, after the owner's yes.** Push `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`.
  Done 2026-12-04: the run went over 300 s (24 files ok); the other 43 ran alone, 4 at a time, all ok
  (`test_evolve_runs` 462 s alone). Pushed on the owner's "Yes" to the plan.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Name, groups, family and the jump | `python -m unittest tests.test_viewer tests.test_species_card` | `OK`, after a FAIL in Step 2 |
| 2 | Right on a running world | Task 1 Step 4 | bar name = the list's name; the card opens |
| 3 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file `ok` |
| 4 | Pushed (after the owner's yes) | `git log origin/master -1` | Task 1's commit |
