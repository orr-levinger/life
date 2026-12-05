# Auto helps every type of creature that is getting rare: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Auto counts every type (diet, home, size, defences) at each look; a type under 10 % gets its own levers raised
2 % on top of Auto's nudge (back toward none when it recovers); each food kind, two new foods (treetop fruit for large
bodies, seeds for small ones) and the armour, stealth and sprint costs are the levers.

**Architecture:**
- `src/groups.py` (new): `groups(genes, size_range) -> Dict[str, Any]` (diet, home, size, defences, parenting: the
  spec's rule 7, size by thirds, abilities at 0.6, parenting at love 20), `TYPES` (every type Auto counts, with its
  group), `shares(creatures, size_range) -> Dict[str, float]` (each type's share of the creatures). The one place for
  the types. (Amended 2026-12-05 with the owner's "The server can in milliseconds get the creatures and group them by
  the kinds and understand in runtime what it needs to do": nothing is stored.)
- `src/viewer.py`: `/species` adds to each species `groups: {start, now}` (of its typical member then and now, by the
  world's size range from its rules) and `/alive` adds `groups` to each creature, worked out at the request;
  `src/viewer.html` reads them and loses `biology` (its words now come from the server).
- `src/dial.py`: `LEVERS` (grass, fruit, algae, critters, plankton, treetop, seeds, armour, stealth, sprint),
  `TYPE_LEVERS` (the spec's table, a mixed type at half the step), `Dial.helps: Dict[str, float]` (all 1 at the start),
  `Dial.help(shares) -> Dict[str, float]` (each lever × or ÷ (1 + `help_step` × its push), held in 1 to `help_most`; a
  lever rises if any of its types is short); `state()`/`from_state()` keep `helps` (a save without them: all 1).
- `src/evolve.py`: at each Auto look, after `dial.review`, `dial.help(shares(world.creatures, size range))` and
  `world.helps = dict(dial.helps)`; on load `world.helps` from the dial.
- `src/world.py`: `World.helps`; `cost(name)` gives `armour_cost`, `stealth_cost` ÷ their help and `sprint_power` ÷
  sprint's; caps × help: grass per patch × grass, fruit at most × fruit (fruit), × algae (algae), treetop fruit and seeds
  at `treetop_share` / `seed_share` × fruit at most × their help; new plant energy × its kind's help; `src/critters.py`:
  caps × critters' or plankton's help, a new one's energy `critter_energy` × its help.
- New foods: `Food.treetop`, `Food.seed` (bools; `kind` "treetop fruit", "seeds"); trees drop treetop fruit at
  `fruit_rate` (on the crown, `fruit_spread`), rocks grow seeds at `fruit_rate` per rock on land beside it;
  `Creature.reaches(food)` (treetop: size in the top third of the world's size range; seed: the bottom third; else
  True) used by `_eat`, the senses' food sighting and the eye's food pixels; saves keep both marks (an old save's foods:
  False); the picture (`view.json`) and `src/static/planet.js` draw them; counts and the diet list name them.
- New rules (`src/rules.py`, with their words): `help_below` 0.10, `help_step` 0.02, `help_most` 4.0,
  `treetop_share` 0.25, `seed_share` 0.25.
- Screens: Live's Auto panel gets "Help by type" (each lever × its help, the short types); each chart row
  (`src/scoreboard.py`) gets `help_<lever>` and `share_<type>`; History's charts list them; the Rules page lists the new
  rules.

**Tech Stack:** Python, `unittest`, the page's JavaScript, node for page tests.

**Spec:** `docs/superpowers/specs/2026-12-05-help-by-type-design.md`. The owner, 2026-12-05: "I want to create nudges for
every type that we have in the game"; the map and the seven rule changes: "Yes".

## Global Constraints

- Auto's own nudges and its difficulty are unchanged; the helps are counted apart and move only in Auto.
- The types have one rule, in `src/groups.py`; the page reads them from the book.
- No program picks parents: the helps change only food, its energy and three costs.
- Each new gene-free number is on every screen that lists Auto's knobs (memory: a new thing is done only when every
  screen that lists its siblings carries it).
- Tests stay small worlds and few steps; the whole suite's slow files run alone, said plainly.
- One commit per task.

## Review Focus

- A lever shared by two types: rises if either is short, falls only when all its types are fine.
- An old save: helps 1, no new food, the Species page's labels by the new rule.
- A creature that cannot reach a food neither sees it nor eats it.

### Task 1: one place for the types

**Files:** `src/groups.py` (new), `src/viewer.py`, `src/viewer.html`; tests `tests/test_groups.py` (new),
`tests/test_viewer.py`, `tests/test_species_card.py` (where it calls `biology`).

- [x] **Step 1: tests first.** `tests/test_groups.py`: meat gut 0.7 / grass gut 0.3 is a carnivore, 0.69 / 0.3 an
  omnivore, 0.7 / 0.31 an omnivore, grass 0.7 / meat 0.3 a herbivore; the same edges for gills and lungs; sizes 1, 3.4,
  5.7 in a range 1-8: small, medium, large; armour 0.6 armoured, 0.59 none ("no defence"); love 20 cares for young;
  `shares` of 4 creatures (3 herbivores, 1 carnivore) gives herbivore 0.75 and carnivore 0.25. `tests/test_viewer.py`:
  a page server's `/species` gives each species `groups.now` equal to `groups` of its `now` genes and `/alive` each
  creature's `groups`; the page has no `function biology(` and reads `.groups`.
  Done 2026-12-05 (the owner: "Yes"). The page tests that ran `biology` in node now get the types from
  `src.groups`, as the server sends them; its old cases moved to `tests/test_groups.py`.
- [x] **Step 2: run them before the change.** `python -m unittest tests.test_groups tests.test_viewer
  tests.test_species_card`: the new tests FAIL (no `src.groups`, no `groups` in the answers, the page's `biology`); the
  others pass.
  Done: 6 ERROR (no `src.groups`; no `groups` in `/species` and `/alive`), 4 FAIL (the page's `biology`).
- [x] **Step 3: the change**, as in Architecture. The same command gives `OK`.
  Done: `Ran 166 tests ... OK`.
- [x] **Step 4: on a running world.** A small world (half size, half creatures) on this worktree's code, port 8775: the
  Species page's groups and the follow bar's words show and equal the server's `groups` (read by script); a
  screenshot; the world stopped, the pane closed, the server stopped.
  Done: world 20261205-122426-7-learning (radius 18.5, 100 creatures): the dashboard by the server's groups
  (106 omnivore, amphibious, small), the card's badges and the follow bar ("omnivore · amphibious · small") equal
  `/species`' `groups.now`; no script error. Screenshot sent; world stopped, pane closed, server stopped.
- [x] **Step 5: commit "One place for the types of creatures"**. The judge passes; `git show --stat HEAD`: only this
  task's files and this plan.
  Done: this commit.

### Task 2: Auto's helps

**Files:** `src/dial.py`, `src/evolve.py`, `src/rules.py`, `src/scoreboard.py`; tests `tests/test_dial.py`,
`tests/test_saves.py`, `tests/test_scoreboard.py`.

- [x] **Step 1: tests first.** `tests/test_dial.py` `TestHelps`: shares with carnivore 0 and herbivore 1: one
  `help` raises critters and plankton to 1.02 and leaves grass at 1 (never below 1); 80 looks hold them at 4.0
  (`help_most`); omnivore 0 alone raises its levers to 1.01; a lever shared by a short type and a fine type rises;
  once every type is fine, 1.02 falls back to 1.0; `state()`/`from_state()` keep the helps, and a state without them
  gives all 1. `tests/test_saves.py`: an old save (no `helps` in its dial) loads with every help 1.
  `tests/test_scoreboard.py`: a row has `help_critters` … `help_sprint` and `share_carnivore` … `share_fast runner`.
  The rules `help_below`, `help_step`, `help_most`, `treetop_share`, `seed_share` exist with their words.
  Done 2026-12-05. The share columns are named `share_<type>` with `_` for a space (`share_fast_runner`).
- [x] **Step 2: run them before the change.** `python -m unittest tests.test_dial tests.test_saves
  tests.test_scoreboard tests.test_rules`: the new tests FAIL (no helps, no rules, no row keys); the others pass.
  Done: 8 ERROR (no `LEVERS`, no `Dial.help`, no `helps`, no `BEFORE_HELPS`, no `help_below`).
- [x] **Step 3: the change**, as in Architecture (Auto only: in Manual `help` is not called). The same command gives
  `OK`.
  Done: `Ran 121 tests ... OK`. `src/world.py` and `src/saves.py` got the `helps` they carry (a world's
  helps, all 1, and a loaded world's from its dial); three scoreboard tests that count columns from the end now count
  from `BEFORE_HELPS`.
- [x] **Step 4: commit "Auto keeps a help for every type"** (the world does not use them yet: Task 3). The judge
  passes; only this task's files and this plan.
  Done: this commit.

### Task 3: the helps act on the world

**Files:** `src/world.py`, `src/critters.py`, `src/evolve.py`; tests `tests/test_helps_act.py` (new),
`tests/test_critters.py`, `tests/test_costs.py`.

- [x] **Step 1: tests first.** With `world.helps` critters 2: a new critter holds 100 (`critter_energy` 50) and the
  critter cap is twice `max_critters`; plankton the same; grass help 2: twice `grass_per_patch`; fruit help 2: twice
  fruit at most, algae unchanged; a new fruit's energy × 2, a new algae's × its own help; armour help 2: a creature's
  armour part of living halves; sprint help 2: `world.cost("sprint_power")` halves; helps 1: everything as today (the
  existing tests pass unchanged); a resumed world's helps are its dial's.
  Done 2026-12-05 (`tests/test_helps_act.py`; a resumed world's helps are Task 2's save test).
- [x] **Step 2: run them before the change.** The three test modules: the new tests FAIL; the others pass.
  Done: 3 FAIL (a critter 50 not 100, plankton 50 not 150, armour 0.015 not 0.0075), 2 ERROR (no
  `food_energy`, no `grass_cap`).
- [x] **Step 3: the change**, as in Architecture. The same command gives `OK`; `python -m unittest tests.test_same_world`
  passes unchanged (helps 1 change nothing).
  Done: `Ran 28 tests ... OK`, with `tests.test_same_world` unchanged.
- [x] **Step 4: commit "The helps feed the types that are short"**. The judge passes; only this task's files and this
  plan.
  Done: this commit.

### Task 4: treetop fruit and seeds

**Files:** `src/food.py`, `src/world.py`, `src/creature.py`, `src/senses.py`, `src/saves.py`, `src/evolve.py` (the
picture), `src/counts.py`, `src/static/planet.js`, `src/viewer.html` (diet names); tests `tests/test_new_foods.py`
(new), `tests/test_saves.py`, `tests/test_viewer.py`.

- [x] **Step 1: tests first.** `tests/test_new_foods.py` (a small hand-made world, few steps): trees drop treetop
  fruit and rocks grow seeds (on land, beside the rock), each up to its share of fruit at most × its help; a size-7
  creature (range 1-8) sees and eats treetop fruit, a size-1 one neither sees it (its nearest food is the next one) nor
  eats it (an eat miss); seeds the other way round; a bite gives × the grass gut; `kind` names them.
  `tests/test_saves.py`: a save keeps both marks; an old save's foods load with neither. `tests/test_viewer.py`: the
  picture's foods carry `treetop` and `seed`, the planet draws them, the diet list names them.
  Done 2026-12-05. The kinds are named `treetop` and `seeds` (as their levers).
- [x] **Step 2: run them before the change.** The new tests FAIL (no such food); the others pass.
  Done: 6 ERROR (`Food` has no `treetop`), 3 FAIL (nothing grows, the planet does not draw them).
- [x] **Step 3: the change**, as in Architecture. The same commands give `OK`; `tests.test_same_world`: re-recorded
  only if it fails because the new foods grow in its fixed world (said in this step, the recording committed here).
  Done: `Ran 255 tests ... OK` (test_new_foods, test_saves, test_viewer, test_scoreboard,
  test_species_card, test_senses, test_creature, test_seasons, test_same_world). On the way: treetop fruit hangs in
  the crowns, so it crowds only other treetop fruit (the test tree's ground was full of fruit); the chart row keeps
  `ROW_KEYS`' order (the two new counts at the end); the Live tiles and the food chart list the new foods; the fruit
  test of the seasons counts fruit alone. Added with the owner's "Yes" (2026-12-05): a save keeps the Spread's last
  rows (`Scoreboard.ledger_state`, `start_at(world, ledger)`), because a resumed world counted Spread from its save only
  (`test_a_resumed_world_goes_on_as_the_old_one_did`: 1.0 against 0.0 at step 500, a birth at step 200 forgotten;
  hidden before because no baby was born before the save), with its test. `tests.test_same_world` failed because
  its fixed world has 8 trees and 6 rocks, so new foods grow: re-recorded (`recorded 122 arrays`), then `OK`.
- [x] **Step 4: commit "Treetop fruit for large bodies, seeds for small ones"**. The judge passes; only this task's
  files and this plan.
  Done: this commit.

### Task 5: every screen shows the helps

**Files:** `src/viewer.html`, `src/viewer.py` (if the knobs answer needs the helps); test `tests/test_viewer.py`.

- [x] **Step 1: tests first.** The Live Auto panel has "Help by type" listing every lever from `LEVERS` with its
  help from the latest row; the chart list offers every `help_` and `share_` column; the Rules page lists the five new
  rules (they come from `RULES`).
  Done 2026-12-05 (`TestHelpsShow`: the server names the levers and types, Live's box, History's two
  charts, the Rules page's new rules).
- [x] **Step 2: run them before the change.** The new tests FAIL; the others pass.
  Done: 1 FAIL (no `drawHelps`), 2 ERROR (no `helps` in `/knobs`, no `helpPanels`); the Rules test
  passed already (its rules came with Tasks 2 and 4).
- [x] **Step 3: the change.** The same command gives `OK`.
  Done: `Ran 167 tests ... OK`.
- [x] **Step 4: on a running world.** Port 8776, a small world (half size, half creatures) in Auto; after 3 Auto looks
  (1,500 steps) the Live box shows critters' and plankton's help at 1.06 (no carnivores) and the other helps as the
  shares say (read by script); treetop fruit and seeds drawn on the planet; screenshots to the owner; the world
  stopped, the pane closed, the server stopped.
  Done: world 20261205-133305-7-learning (radius 18.5, 100 creatures), Auto. The row at step 1,500 (written
  before that step's look) had the helps of 2 looks (1.0404); after the 3rd the box read critters, plankton, grass,
  fruit, algae, treetop × 1.06, seeds × 1.03 (medium short: half), armour, stealth, sprint × 1.00, "short of 10 %:
  carnivore, land animal, sea animal, large, medium", as the shares say. Treetop fruit was first drawn inside the
  crowns (unseen): `src/static/planet.js` now hangs it on the underside of its nearest tree's crown; then seen at the
  crowns' edges, seeds by the rocks. Screenshots sent; world stopped, pane closed, server stopped.
- [x] **Step 5: commit "Every screen shows Auto's help by type"**. The judge passes; only this task's files and this
  plan.
  Done: this commit.

### Task 6: all tests, pushed

- [x] **Step 1: all tests.** `python scripts/run_tests.py`; files over its 300 s limit run alone, 4 at a time, said
  plainly. Every file `ok`.
  Done 2026-12-05: the run went over 300 s (28 files ok); the rest ran alone, 4 at a time: 39 ok, 4 FAIL
  (`test_history_groups`, `test_performance`: they count the columns from the end; `test_terrain`: it counted
  treetop fruit as a plant on the ground; `test_evolve_runs`: the picture's and now.json's keys lack the new foods).
  Each moved to the new layout and foods in a commit of their own ("Tests: the new columns and foods"); then all
  four `OK` alone (`test_evolve_runs` 231 s). Every file `ok`.
- [x] **Step 2: push, after the owner's yes.** `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`.
  Done 2026-12-05: pushed on the owner's "Yes" to the plan.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | One rule for the types | `python -m unittest tests.test_groups tests.test_viewer tests.test_species_card` | `OK` after the FAILs |
| 2 | Auto's helps | `python -m unittest tests.test_dial tests.test_saves tests.test_scoreboard tests.test_rules` | `OK` after the FAILs |
| 3 | The helps act | `python -m unittest tests.test_helps_act tests.test_critters tests.test_costs` | `OK` after the FAILs |
| 4 | The new foods | `python -m unittest tests.test_new_foods tests.test_saves` | `OK` after the FAILs |
| 5 | Every screen | Task 5 Steps 1-4 | `OK`; helps 1.06 on the small world; new foods drawn |
| 6 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file `ok` |
| 7 | Pushed (after the owner's yes) | `git log origin/master -1` | Task 5's commit |
| 8 | Carnivores on the Mac | the owner presses Update code; S3 watched ~35,000 steps | not checkable at once; said plainly |
