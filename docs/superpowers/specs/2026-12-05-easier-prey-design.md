# Prey a beginner can catch: cheaper eyes, critters that run later and slower

## The goal, in the owner's words

2026-12-04, about the world on the Mac (`20261204-174321-1-learning`, step 374,250): "they're relatively smart actually,
like 4x, but there is 0 carnivores, all herbivores ... Do we make it too costly? Do they not even trying to hunt? Is it
too hard?" After the diagnosis, 2026-12-05: "let's increase the max vision range so that creatures can see further and
see prey that is more distant. Second, let's make the critters max speed lower. They should be relatively easy to
catch." Then: "makes eyes cheaper. And make critters start running later"; "Reduce from 0.25 to 0.2 and from 0.15 to
0.1"; running starts at "3"; and the changes reach the world being played now ("That is what I said yes for!").

## What the world says today (read from S3's `world.db` of that world, 2026-12-04)

- Bites of the last 50,000 steps: fruit ~50 %, algae ~30 %, grass ~16 %, corpses ~5 %, critters and plankton 0-0.2 %.
  Meat gut averages 0.12; 3 % of creatures have one above 0.5. 102 small animals of 50 energy each sit at their caps.
- Creatures see about 3 (`vision_reach`; the gene may reach 30). Eyes cost `vision_cost` × the cone's area each step;
  the world's `vision_cost` is at its natural top, 0.00088 (`src/rules.py` COSTS: `SEEING / 2`). Seeing 8 costs 0.052
  a step, 80 % of living (0.065); seeing 3 costs 0.007.
- A critter runs from the nearest creature within 4 (`FLEE` in `src/critters.py`), before a creature seeing 3 can see
  it, at 0.25 a step, a size-1 creature's cruise; plankton at 0.15 (`critter_speed`, `plankton_speed` rules).
- A size-1 creature bites a critter from (0.2 + 0.15) × 3 = 1.05 away.

## The design: three rule changes, nothing else

1. **Eyes cost a quarter.** The natural price of seeing is `SEEING / 8` instead of `SEEING / 2` (`COSTS` in
   `src/rules.py`): its top 0.00022 per square unit, a new world's start a tenth of that. Hearing is unchanged. Seeing 8
   then costs 0.013 a step at the top, 20 % of living.
2. **Critters run later.** A new world rule `critter_flee` ("A small animal runs from the nearest creature within this
   distance", 3.0, from 0 to 20) replaces the constant `FLEE = 4.0`; `src/critters.py` reads it from the world's
   rules, so the owner can set it on the rules page like any rule.
3. **Critters slower.** `critter_speed` starts at 0.2 (was 0.25), `plankton_speed` at 0.1 (was 0.15).

**The arithmetic.** A size-1 creature at its cruise (0.25) closes 0.05 a step on a critter at 0.2: from 3 to its bite at
1.05 is ~39 steps cruising, ~3 steps sprinting (0.8). A creature seeing 4 sees a critter before it runs. A critter is
50 energy: with a meat gut of 1 it is worth 4 grass pieces (12.5 each), against ~2 energy of chase.

## The world being played (a saved world reloaded)

A reloaded world keeps the rules it was saved with (the owner, 2026-12-03: "Reload should set the world exactly as it
was"). The owner asked that these changes reach the world being played, so a save from before this change is moved
to them once, when it is read (`src/saves.py`, a new `_easier_prey(about)` beside the other such steps):
- a save is "from before" when its rules have no `critter_flee` (every save after this change has it);
- its `vision_cost` and `cost.vision_cost.top` are each × 1/4 (where Auto had it stays where Auto had it, at the new
  price);
- its `critter_speed` 0.25 becomes 0.2 and `plankton_speed` 0.15 becomes 0.1; any other value (the owner set it) is
  kept;
- `critter_flee` comes from the starting rules (3), as any rule born after a save.

The Mac's world gets them when it is next started from a save (`./update`, then `./start`, then the world continued).

## Out of scope

- The corpse rule (the owner, 2026-12-05: a creature with no meat gut "should just get 0"), the gene's range of sight,
  hunting by hits, hearing, the exam's own world (`TODAY_COSTS`), and the heartbeat.

## How it is checked

- Tests (each fails before the change):
  - `tests/test_costs.py`: the natural `vision_cost` is `SEEING / 8`.
  - `tests/test_critters.py`: the starting speeds are (0.2, 0.1) and `critter_flee` is 3; a critter 3.5 from a creature
    does not run, one 2.5 away runs; a world whose `critter_flee` is set to 6 makes one 5 away run (the rule is read).
  - `tests/test_saves.py`: a save without `critter_flee`, with `vision_cost` 0.00088, its top 0.00088, critters 0.25
    and plankton 0.15, reloads with 0.00022, 0.00022, 0.2, 0.1 and `critter_flee` 3; a save without `critter_flee`
    whose critters were set to 0.5 keeps 0.5; a save with `critter_flee` is reloaded unchanged.
- The owner's world: its save `step-0374000.npz` fetched from S3 into the scratchpad and read by `src/saves.py` on this
  worktree's code: its rules show `vision_cost` 0.00022, critters 0.2, plankton 0.1, `critter_flee` 3.
- On a running world: a small world (half the size, half the creatures) on this worktree's code; the Rules page lists
  `critter_flee` at 3, and the live picture shows critters taken (critter bites above 0 on the Species page's diet)
  within a few thousand steps. A screenshot to the owner; the world stopped, the pane closed.
- What could prove the design wrong (the owner's to watch): if corpse and small-animal bites are still under 1 % after
  ~50,000 steps of the Mac's world, these changes were not enough.

## Done means

- The tests fail before the change and pass after it; every test file passes; the owner's save reads with the new
  rules; the small world shows the new rule and critters taken; pushed after the owner's yes.
