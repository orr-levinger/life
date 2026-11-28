# Small animals drawn smaller

**Date:** 2026-11-28. **The owner's words:** "they should look very small like half the size of the smallest animal we
have" (the critters and the plankton).

## Today (measured from the code)

- A creature's model is about 2 long and drawn × its radius (`src/static/planet.js`, `dress`): the smallest creature
  (size 1, the size gene's low end, × `body_radius` 0.2 = radius 0.2) is drawn **0.4** long.
- A critter's model is about 1.5 long and a plankton's 1.5 (body and tail), drawn × 2.6 × their radius 0.15: about
  **0.6** long, bigger than the smallest creature.

## The change

Only the drawing. The page draws each critter and plankton **half as long as the smallest creature can be**: its
length = the smallest creature's radius (`gene.size.low` × `body_radius`, 0.2 today), measured on the model itself.
The world tells the page that radius in its picture (`smallest`), so the page keeps no copy of the rules: if the owner
changes the smallest size or the body radius, the small animals follow.

Nothing in the world changes: their radius in the world (0.15), how near a creature must be to eat one, how they are
seen. Caught ones lie as corpses, drawn as corpses are.

## How it is proven

- The world's picture carries `smallest` (0.2 for a world on today's rules): a test.
- The page draws them from it: a node test runs the page's drawing size for a critter and a plankton and gets 0.2.
- A screenshot from a half-size check world: a critter beside a size-1 creature, about half its length.
