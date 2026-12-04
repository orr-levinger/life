# The species page: a biology dashboard and finding species by their groups: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** the Species page shows the living world by the biology groups (Diet, Home, Size, Defence, Parenting) as pies,
bars and a Diet × Home table, by animals alive or by species; clickable chips and gene ranges filter the list, and the
tree fades what does not match.

**Architecture:** everything lives in `src/viewer.html`.
- **`ABILITY_AT = 0.6`**, used by `abilities` and by Defence.
- **`biology(g, ranges)`** returns `{ diet, home, size, defences: [...], parenting }`, by the spec's table.
  - `eats` and `lives` are deleted. Their callers (the name's first part in `speciesName`'s word maker, `speciesWords`,
    the tree's rims, the card's badges and facts, the creature drawer) read `biology(g, ranges).diet` / `.home`, with the
    words "carnivore", "herbivore", "omnivore", "sea animal", "land animal", "amphibious".
  - The name map keys follow the words: `{ herbivore: "Phyto", carnivore: "Sarco" }`, `-ichthys`/`-cetus` for sea,
    `-batrachus` for amphibious.
- **`geneValue(g, tile)`** reads a gene's value as `speciesStats` does today; `speciesStats` calls it.
- **`speciesMatches(s, filter, ranges)`** holds the spec's matching rules. `filter` is
  `{ diet, home, size, defence, parenting, status: Set, genes: [{ tile, from, to }] }`.
- **`groupCounts(all, by, ranges)`** returns, for each group, each choice's count over the living species, `by`
  `"alive"` (adds `facts.alive`) or `"species"` (adds 1), plus the nine Diet × Home counts.
- **`drawSpeciesDash(all)`** draws `<div id="species-dash">`: the switch, four SVG rings (Diet, Home, Size, Parenting),
  the Defence bars and the Diet × Home table. Slice colours: the dataviz palette's slots 1–3 (`#2a78d6`, `#eb6834`,
  `#1baf7a`); hover shows a tooltip (name, count, share); a click toggles that chip.
- **`<div id="species-find">`** between the dashboard and `.sp-top`: chip groups, a gene picker, gene rows, Clear.
- **`drawSpeciesList(all, byId)`** lists only matches; its heading shows "N of M species · X animals alive".
- **`fadeSpecies()`** sets each `#species-tree .node`'s opacity: 0.15 when it does not match, else as today.
- **A filter change** calls `drawSpeciesList`, `fadeSpecies()` and `markDash()` (the picked outlines). It does not call
  `drawSpecies`.

**Tech Stack:** the page's JavaScript and inline SVG; Python `unittest`, with node for the page's functions.

**Spec:** `docs/superpowers/specs/2026-12-03-species-search-design.md`. The owner, 2026-12-03: "Clickable filters";
"Yes, list and tree"; "Ok" (the five groups); "either by toggle species or number alive"; the 70/30 diet split; "Yes,
yes, I think 70-30 is a good split" (Home); "Go" (Size, Defence, Parenting cut-offs); "Whatever feels correct" (Parenting at 20, not 0.5: love of babies runs 0.1 to 100).

## Global Constraints

- No world rule changes.
- A filter change never rebuilds the tree and never builds a picture.
- One rule in one place: groups only in `biology`, matches only in `speciesMatches`, the 0.6 only in `ABILITY_AT`.
- One commit per task.

## Review Focus

- **No old words left:** no `eats(`, `lives(`, `"hunter"`, `"grazer"`, "eats both", "water animal" in the page (the Hunters switch stays).
- **The tree keeps its shape:** a filter only changes opacity.
- **The charts count what the list counts:** a slice's count equals the list's total after clicking it.

### Task 1: The biology groups, the dashboard and the filter

**Files:** `src/viewer.html`; tests `tests/test_species_card.py`, `tests/test_viewer.py`.

**Interfaces:** `ABILITY_AT`; `biology(g, ranges)`; `geneValue(g, tile)`; `speciesMatches(s, filter, ranges)`;
`groupCounts(all, by, ranges)`; `drawSpeciesDash(all)`; `markDash()`; `fadeSpecies()`; `drawSpeciesList(all, byId)`
(same signature).

- [x] **Step 1: tests first.** In `tests/test_species_card.py` add `test_biology_groups`, `test_species_matches_by_groups`,
  `test_group_counts` and `test_the_search_reaches_list_tree_and_charts`, as the spec says. In `tests/test_viewer.py`
  change the tests at lines 1137–1184 and 1377–1380 to read `biology(` and the new words.
  Done 2026-12-03 (the plan approved: "approve"). `node()` reads the page's consts with a regex (a comment may follow
  the `;`); `test_abilities_from_genes` reads `ABILITY_AT` from the page.
- [x] **Step 2: run them before the change.** Run `python -m unittest tests.test_species_card tests.test_viewer`. The new
  and changed tests must FAIL (no `biology`, `speciesMatches`, `groupCounts`, `species-dash`; the old words still
  there); every other test passes.
  Done: the 9 new and changed tests FAIL for the reasons above; `test_a_planet_world_of_before_is_updated` errors on a
  Windows file lock in tearDown before and after the change, and passes alone (not this change).
- [x] **Step 3: the colours.** Run the dataviz validator on `#2a78d6,#eb6834,#1baf7a` with `--mode light`, and with the
  dark slots `#3987e5,#d95926,#199e70` with `--mode dark`. No FAIL. A contrast WARN is met by the slice labels and the
  table (counts as text).
  Done: no FAIL in light or dark; light aqua contrast WARN, met by the slice labels and the table.
- [x] **Step 4: the change**, as in Architecture. Run `python -m unittest tests.test_species_card tests.test_viewer`. It
  must give `OK`. Run `rg -n 'eats\(|lives\(|"hunter"|"grazer"|eats both|water animal' src/viewer.html`: no line.
  (Amended 2026-12-04: the first check also caught the world's Hunters switch, which stays; the owner: "Yes".)
  Done: `Ran 156 tests ... OK`; the amended rg check: no line (exit 1).
- [x] **Step 5: checked on the owner's world.**
  - Serve `runs/species_check` on this worktree's code (port 8772) and open Species (headless Chromium if the pane is
    hidden).
  - Click the Diet pie's Carnivore slice: the list's "animals alive" equals the slice's count.
  - Pick Carnivore and Sea: every row says "carnivore" and "sea animal"; non-matching circles have opacity 0.15; each
    circle's position is unchanged (compare its `cx`/`cy` before and after).
  - The switch: the pies' total equals the "Alive" tile by animals, and "Species alive" by species.
  - Clear: no circle at 0.15.
  - Send a screenshot to the owner. Close the pane and stop the server.
  Done 2026-12-04 on `runs/species_check` (pane hidden; driven by script): Carnivore slice 0 = list 0; Carnivore + Sea
  0 rows, 57 of 57 circles at 0.15, none moved; Small slice 426 = list 426 animals alive, none moved; by species 51 =
  "Species alive" 51; Clear: none at 0.15. The "Alive" tile counts a running world's creatures and shows 0 on this
  stopped world (as before the change); the pies were checked against the list's 443 animals alive instead (the
  owner: "Push!"). The check found two layout bugs, fixed in the page: the rings stretched by the page's `svg {
  width: 100% }` (now 120 px) and a white-on-white gene picker (now styled as the page's other pickers). Screenshots
  sent; pane closed, server stopped.
- [x] **Step 6: commit "The species page: a biology dashboard and finding species by their groups".** Check
  `git show --stat HEAD`: only `src/viewer.html`, the two test files and this plan.
  Done: this commit.

### Task 2: All tests, pushed

- [x] **Step 1: all tests.** Run `python scripts/run_tests.py`. Files over its 300 s limit are run alone, 4 at a time,
  and that is said plainly. Every file must be `ok`.
- [x] **Step 2: push, after the owner's yes.** Push `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`.
  Done 2026-12-04: the run went over 300 s (24 files ok); the other 43 ran alone, 4 at a time, all ok
  (`test_evolve_runs` 451 s, `test_evolve` 378 s alone). Pushed on the owner's "Push!" / "Fix it!!!".

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Groups, matches and counts right | `python -m unittest tests.test_species_card tests.test_viewer` | `OK`, after a FAIL in Step 2 |
| 2 | No old words | `rg -n 'eats\(\|lives\(\|"hunter"\|"grazer"\|eats both\|water animal' src/viewer.html` | no line |
| 3 | Colours pass | the dataviz validator, light and dark | no FAIL |
| 4 | Dashboard, list and tree agree on the owner's world | Task 1 Step 5 | slice count = list count; only matching rows; non-matches at 0.15; no circle moved |
| 5 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file `ok` |
| 6 | Pushed (after the owner's yes) | `git log origin/master -1` | Task 1's commit |
