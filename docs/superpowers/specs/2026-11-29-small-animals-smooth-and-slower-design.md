# Small animals: smooth and slower

**Date:** 2026-11-29. **The owner's words:** "They seem to move way too fast, and they like jumping frame by frame.
Their motion is not smooth like the creatures." Asked "Do both, with critters at 0.25 and plankton at 0.15?":
"fix it".

## Why (from the code)

- **Fast:** `critter_speed` 0.5 and `plankton_speed` 0.3 a step, every step; a size-1 creature cruises at 0.25 and
  sprints to about 0.8. A critter drawn 0.2 long goes 2.5 body lengths a step.
- **Jumping:** the page glides each creature between two pictures of the world (it knows which is which by its id);
  a small animal is a food with no id, so it is drawn where each new picture puts it.

## The change

1. **A world rule changes, said alone:** a new world's critters go 0.25 a step (a size-1 creature's cruise) and its
   plankton 0.15. A creature catches one only by sprinting. (A running world keeps the speeds it has; the owner can
   set them on its Rules page.)
2. **Drawing only:** each small animal carries a number of its own (`key`) in the world's picture; the page glides it
   from where it was in the picture before, as it glides a creature.

## How it is proven

- Tests: the two rules' start values; the picture's small animals carry their keys, a caught one keeps none; the
  page's matching (run in node) finds each one's earlier point by its key and none for a new one.
- The recording of the small fixed world (`tests/data/same_world/`) is made again: the slower small animals change
  that world on purpose (the senses of those who see them).
- A half-size check world: a critter's drawn place sampled frame by frame moves in small even steps (no jumps).
