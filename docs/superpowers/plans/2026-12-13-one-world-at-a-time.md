# One world at a time: plan

**Goal:** only one world runs at a time (the others pause), and Live shows only that one world, with a list to pick
another. Spec: `docs/superpowers/specs/2026-12-13-one-world-at-a-time-design.md`. The owner, 2026-12-13: "only 1 life
sumulation is in focos at a time"; "it should be possible only to run 1 at a time the others must pouse"; "Yes, go".

## Design

- `src/viewer.py`, `Controls`:
  - `_live_names()`: the running worlds' names and this server's started processes still alive (one place; also used by
    `_room_for_one`).
  - `_pause_others(name)`: for each other live world with a control, writes it back with `paused=True`
    (`dataclasses.replace`), nothing else changed.
  - `control()`: after writing, when the world is left running (`not paused and not stop`), `_pause_others(name)`.
  - `_launch_new()` and `_hand_over()`: `_pause_others(folder.name)` before launching.
- `src/viewer.html`:
  - `focusedWorld(running, wanted)`: a pure function (tested in node).
  - `let focus = null;` set by the list's buttons, `jumpIn(run)`, a world started from Live, and the address.
  - `drawWorlds(running)`: the list bar (`#world-list`, one button per live world: `title(run)` and running or paused,
    the focus marked) and one card, the focused world's (the other cards removed). A button click: `focus = name`,
    `send("/control", {run, paused: false})`, render.
  - `render()`: `drawCharts([focused])`; `addressNow()`'s Live world is `focus`.
  - `#watch` stays after `#worlds`: with one card it opens right under it.
- No world rule changes; the simulation (`src/evolve.py`) is not touched.

## Tests (written first, seen failing)

- `tests/test_viewer.py`, server: `test_a_new_world_pauses_the_running_one`, `test_continue_pauses_the_others`,
  `test_a_knob_on_a_paused_world_runs_nothing`, `test_update_code_leaves_one_world_running`.
- `tests/test_viewer.py`, node: `test_the_focused_world` (wanted; wanted gone; the unpaused one; the newest; none) and
  `test_live_draws_one_world` (the page's `drawWorlds` draws one card, `render` charts one world).

## Notes while building

- `test_a_change_on_a_paused_world_runs_nothing` passed before the change too: it guards that a change on a paused world
  never pauses the running one (the new code must keep that).
- `Controls.writing` (a lock) holds each control change and each pause of the others, so a Jump-in renewal running at
  the same moment never writes a world back to running.
- An address's `world` on Live is now always the shown world, so opening it jumps in only when it also follows a
  creature (before, `world` was there only while jumped in).
- On the real server the one card is about 2,400 px tall, so the picture under it was still 3 screens down: Jump in
  now scrolls the picture onto the screen (`scrollIntoView`).
- Red run (2026-12-13): `python -m unittest tests.test_viewer`: 4 FAIL (`[False, False] != [True, False]` three times;
  `focusedWorld(running, focus)` not found), 1 ERROR (no `focusedWorld`); `Ran 165 tests`.

- Proofs (2026-12-13): `python -m unittest tests.test_viewer tests.test_species_card`: `Ran 173 tests ... OK`. Port 8774,
  two worlds (radius 18.5, 100 creatures): starting seed 2 paused seed 1 (step 0, `paused: true`); after a click on
  seed 1 in the list, over 31 s seed 1 went 50 to 300 and seed 2 stayed at 375 (`paused: true`); one card, the list of
  two; Jump in scrolled to the picture, whose data came (126 creatures) and `paint()` ran without an error (the hidden
  pane draws no WebGL, so the planet itself was not seen).
- NOT MET: the whole suite under 5 minutes. `python scripts/run_tests.py`: over the limit three times (other sessions
  use about 2.5 of the 4 cores; the 4 files still running, `test_evolve`, `test_evolve_runs`, `test_learner`,
  `test_look`, do not touch the page server; HI hit the same limit before this change). With `--limit 1500` (only to
  see each file): 70 files ok, `OK in 517.6 s`. The owner waived the limit for this push only: "Push now" (2026-12-13).

## Must be completed to mark this as done

| Item | Proof |
|---|---|
| The new tests fail before the change | `python -m unittest tests.test_viewer`: the new tests fail, output noted here |
| They pass after it, and every test file passes in under 5 minutes | `python scripts/run_tests.py`: all OK, the time |
| One world runs on a real server | port 8774, two small worlds: the paused one's step unchanged over 30 s, the other's grows; after a click, the other way round |
| Live shows one world and the list | screenshot to the owner |
| Jump in works with 2 worlds | screenshot of the picture right under the card |
| Pushed | `git log origin/master --oneline -3` shows the commits |
