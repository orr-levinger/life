# One world at a time

## The goal, in the owner's words

2026-12-13, with a screenshot of Live showing two worlds' cards one under the other: "i sayd many times thta if i have
more then 1 world running at a time a dont want it stacks like that! its stupid and ugly! only 1 life sumulation is in
focos at a time! we can choose from a list of running worlds but shoundt see both at the same screen!" Then: "also
jumping in stoped working when 2 worlds are in paralel", and "it should be possible only to run 1 at a time the others
must pouse". The owner approved this design: "Yes, go".

## What there is today (read from `src/viewer.py` and `src/viewer.html`, 2026-12-13)

- Up to `MAX_RUNNING = 2` world processes live at once; each runs at full speed unless its own Pause was pressed
  (`Control.paused`; a paused world takes no steps and only beats its heartbeat, `src/evolve.py`).
- Live's `drawWorlds(running)` makes a full card (knobs and live tiles) for every running world, one under the other,
  and `drawCharts(running)` draws every running world's lines.
- The Jump-in picture (`#watch`) sits after all the cards, so with two worlds it opens far below the screen: Jump in
  looks broken.
- Starting a world, going back in time (a new world from a save, beside the old one: the owner's choice of 2026-11-27)
  and Update code each start a world at full speed, whatever else runs.

## The design

1. **The server keeps one world running.** `Controls` gets one place, `_pause_others(name)`, that writes
   `paused = true` into the control of every other live world (running, or just started by this server). It is called:
   - when a control request leaves a world running (not paused, not stopping): Continue, a knob, Jump in;
   - when a world is launched (`_launch_new`: Start, Start from a save, Go back) and when Update code starts the world
     again (`_hand_over`).
   A paused world keeps everything it has (its knobs, its rules, its creatures); Continue on it pauses the other one.
   Going back in time still keeps the old world (paused now, not running beside it).
2. **Live shows one world.** The page keeps `focus`, the name of the world on screen. A bar at the top of Live lists the
   live worlds, one button each: its title and "running" or "paused"; the focused one is marked. Clicking another world
   focuses it and continues it (the server pauses the rest). Only the focused world's card and charts are drawn.
3. **Which world is in focus.** `focusedWorld(running, wanted)`: `wanted` (the last picked, or the address's `world`)
   if it is still live; else the world that is not paused; else the newest. Jump in (from the card, the Species page or
   an address) focuses that world. A new world started from Live becomes the focus. The address's `world` on Live is the
   focused world.
4. **Jump in** opens right under the one card, so it is on screen again.

## Out of scope

- How many world processes may live at once (`MAX_RUNNING` stays 2).
- The History page (it already shows one world).
- The diversity problem (one type of creature): the next request.

## How it is checked

- `tests/test_viewer.py` (server): a second world started pauses the first; Continue on a paused world pauses the
  running one; a knob changed on a paused world leaves it paused and the other running; Go back and Update code leave
  only the new or updated world running.
- `tests/test_viewer.py` (node): `focusedWorld` picks the wanted world, else the unpaused one, else the newest; a
  world gone falls back. The page draws one card and the focused world's charts only.
- On a running server (port 8774, two small worlds: half the size, half the creatures): the Live page shows one card and
  the list of 2; the paused world's step stays the same over 30 seconds while the running one's grows; clicking the
  other world swaps which one runs; Jump in shows the picture right under the card. Screenshots to the owner; the
  worlds stopped, the server stopped, the pane closed.

## Done means

- The tests fail before the change and pass after it; every test file passes (`python scripts/run_tests.py`); the check
  on a running server; pushed.
