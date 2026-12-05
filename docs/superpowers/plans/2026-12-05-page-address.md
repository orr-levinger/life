# The page's address says where you are: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** every page writes into its address the code's version, the page, the world and what is open in it (the
followed creature, the species, the creature in its card), and opening such an address brings the page back there.

**Architecture:**
- `src/viewer.py`: `code_version()` (cached at first call: `git rev-parse --short HEAD` with `cwd` the code's folder;
  "unknown" when it fails, the failure written to the server's log); GET `/version` answers `{"commit": ...}`.
- `src/viewer.html`:
  - `pageAddress({page, v, world, follow, eyes, species, creature})` → `#page?v=..&world=..&...` (empty parts left
    out, values escaped with `encodeURIComponent`); `readAddress(hash)` → that object (a bare `#history` reads as
    before; `""` or `#` is Live).
  - `addressNow()` reads the page's state (`view`, `codeVersion`, `watching`, `camera.follow`, `camera.view`,
    `picked`, the running world for Rules or "next", `speciesRun`, `speciesPicked`, `creaturePicked`, `made.run`);
    `writeAddress()` = `history.replaceState(null, "", pageAddress(addressNow()))`. `show()` uses it instead of its own
    `replaceState`; `render()`, `jumpIn`, `jumpOut`, `follow`, stop following, the eye buttons, `speciesCard`, the
    creature pick in a card and the History row click call it.
  - At load: `wantedAddress = readAddress(location.hash)`; `view` from it. After the first `/runs`: Live jumps into
    `world` if running, and `follow(follow)` once a picture holds it (then its `eyes` view); History sets `picked`;
    Species sets `speciesWanted = {run, id: species}` and, once the card is open, opens `creature`. Each is used once,
    then `wantedAddress` is cleared; anything gone is skipped.

**Tech Stack:** the page's JavaScript; Python `unittest` with node; the page server.

**Spec:** `docs/superpowers/specs/2026-12-05-page-address-design.md`. The owner, 2026-12-05: "Add to the url on each page
what we are in"; "make the URL much more detailed ... what version I'm in ... what world ID".

## Global Constraints

- No world change. The address never holds anything private (world names, ids and the commit only).
- One function builds the address and one reads it.
- One commit per task.

## Review Focus

- The address follows every change of the page's state, not only page switches.
- An address of before (`#history`) and an empty one still open the right page.

### Task 1: the version, the address, and opening it

**Files:** `src/viewer.py`, `src/viewer.html`; test `tests/test_viewer.py`.

- [x] **Step 1: tests first.** In `tests/test_viewer.py`:
  - `TestPageAddress.test_the_address_says_where_you_are` (node runs `pageAddress`, `readAddress`): Live with world
    `20261204-174321-1-learning`, follow 80, eyes `eyes`, v `f96060b` gives
    `#live?v=f96060b&world=20261204-174321-1-learning&follow=80&eyes=eyes`; Species with species 4 and creature 12;
    Rules with world `next`; History with a world; Live with no world gives `#live?v=f96060b`; a world `a b&c` round
    trips; `readAddress(pageAddress(x))` equals `x` for each; `readAddress("")` and `readAddress("#")` give
    `{page: "live"}`; `readAddress("#history")` gives `{page: "history"}`.
  - `test_every_change_writes_the_address`: the page's text has `writeAddress()` inside `function render(`,
    `function follow(`, `function speciesCard(`, `async function jumpIn(` and the History row's click handler, and
    `show(` has no `history.replaceState` of its own.
  - `test_the_server_says_its_version`: a page server's GET `/version` answers `commit` matching `^[0-9a-f]{7,}$`.
  Done 2026-12-05 (the owner: "Yes").
- [x] **Step 2: run them before the change.** `python -m unittest tests.test_viewer`: the three new tests FAIL (no
  `pageAddress`, no `writeAddress`, `/version` not found); the others pass.
  Done: `test_the_address_says_where_you_are` IndexError (no `pageAddress`); `test_the_server_says_its_version`
  JSONDecodeError (no `/version`); `test_every_change_writes_the_address` FAIL (no `writeAddress()` in `render`).
- [x] **Step 3: the change**, as in Architecture. `python -m unittest tests.test_viewer tests.test_species_card` gives
  `OK`.
  Done: `Ran 161 tests ... OK`.
- [x] **Step 4: on a running world.** A page server on this worktree's code with an empty runs folder in the scratchpad
  (port 8774); a small world (half the size, half the creatures). Jump in and follow a creature: the address (read by
  script) is `#live?v=<this commit>&world=<name>&follow=<id>&eyes=above`. Open its species: `#species?v=..&world=..&
  species=<id>`. Open that address in a new tab: the Species page on that world with that card open. Open the Live
  address in a new tab: inside that world, following that creature. Screenshots to the owner; the world stopped, the
  pane closed, the server stopped.
  Done: world 20261205-100359-7-learning (radius 18.5, 100 creatures). Jumped in and followed creature 1:
  `#live?v=c5d759d&world=20261205-100359-7-learning&follow=1&eyes=above`; the Eyes button: `...&eyes=eyes`; the
  follow bar's Species and a creature in the card: `#species?v=c5d759d&world=...&species=1&creature=80`. That address
  in a new tab first failed (console: "Cannot read properties of null (reading 'id')" in `drawSpecies`: two drawings
  at load, the first cleared the request the second waited on); fixed in this step with a test (`drawSpecies` keeps
  the request it began with, `speciesWanted` read once and cleared only if unchanged), 161 tests OK; then the new
  tab opened card 1 with creature 80's drawer. `#live?...&follow=2&eyes=eyes` in a new tab: inside that world,
  following creature 2, Eyes on. Screenshots sent; world stopped, pane closed, server stopped.
- [x] **Step 5: commit "The page's address says where you are".** The commit judge passes; `git show --stat HEAD` shows
  only `src/viewer.py`, `src/viewer.html`, `tests/test_viewer.py` and this plan.
  Done: this commit.

### Task 2: all tests, pushed

- [x] **Step 1: all tests.** `python scripts/run_tests.py`. Files over its 300 s limit run alone, 4 at a time, said
  plainly. Every file `ok`.
  Done 2026-12-05: the run went over 300 s (27 files ok); the other 40 ran alone, 4 at a time, all ok
  (`test_evolve_runs` 402 s, `test_evolve` 348 s alone).
- [x] **Step 2: push, after the owner's yes.** `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`.
  Done 2026-12-05: pushed on the owner's "Yes" to the plan.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The address built, read and written | `python -m unittest tests.test_viewer tests.test_species_card` | `OK`, after the FAILs of Step 2 |
| 2 | Right on a running world, and it reopens | Task 1 Step 4 | the addresses as written; a new tab opens the same place |
| 3 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file `ok` |
| 4 | Pushed (after the owner's yes) | `git log origin/master -1` | Task 1's commit |
