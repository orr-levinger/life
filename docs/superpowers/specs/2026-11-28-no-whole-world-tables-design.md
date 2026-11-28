# A faster step: no whole-world tables

**Date:** 2026-11-28. **The owner's words:** "fix it, test it, and see if there are any other stupid, wasteful
calculations. And make sure we don't lose functionality."

## The problem in one line

The eyes find only the nearby food and creatures, but then write the answers on a sheet with a box for **every** food
and **every** creature on the planet (600 × 1,500 boxes on the owner's world), and read the whole sheet several times
a step. A few other parts redo work that never changes, or do the same work twice.

## What a step costs today (measured)

A full-size world (radius 37, 600 learning creatures, 671 foods), 40 steps under the profiler
(scratchpad `waste_prof_1128.py`; the profiler inflates small calls, so these are shares, not times):

| Part | Share of the step | What is wasteful in it |
|---|---|---|
| Senses (`sense_all`) | 23.7 % | the whole-world sheets for food and for creatures (1) |
| Moving, eating, attacking | 17.7 % | nothing found: one creature at a time, each move depends on the last |
| Who sees whom after moving (`perceived`, called twice) | 9.0 % | done twice, for kin shares and for lessons (2); whole-world sheets (1) |
| Under a tree's crown (`under_tree`, 4 times a step) | 3.8 % | every creature against every tree (3) |
| Building k-d trees (`neighbours`, 10 a step) | 4.3 % | the rocks' tree is built again twice a step, though rocks never move (4) |
| New food fitting in (`_fits`) | 2.9 % | every food and creature gathered again for each new piece (5) |
| Brains (TensorFlow) | the rest | not in this work |

## The fixes

1. **The eyes keep only the nearby pairs.** Each creature gets a short list of what is near it (which one, how far),
   never a whole-world sheet. Every question the eyes ask (in sight? in the cone? behind a rock? the nearest food,
   the one it stands on, the nearest in each slice of the eye, the nearest heard) is answered from that list. The same
   for "who sees whom" after moving, for calls and for the rocks' edges.
2. **Who sees whom after moving is worked out once** a step and used for both the kin shares and the lessons.
3. **Trees are found with a k-d tree** (built once: trees never move): a point is checked only against the crowns near it.
4. **The rocks' k-d tree is built once** (the terrain already has it) and reused for the edges the eyes see.
5. **New food gathers the positions once** a step, adding each new piece as it is placed.

## What does not change

Everything a creature senses, decides and does, the food that grows and where, every number in the world. The step is
the same step, only faster. Out of scope: moving one creature at a time, and the brains (TensorFlow).

## How it is proven

- **The same world, before and after:** before any change, today's code records a small fixed world (rocks, water,
  trees, grass, fruit, algae, critters, plankton, 40 creatures with instinct brains) for 30 steps: every creature's
  senses each step, who sees whom, the kin shares and the lessons given (to a stand-in learner that writes them down),
  where each creature and food is and its energy. The recording is kept in `tests/data/same_world/`. After each fix
  the test runs the same world and must match it exactly (to 1e-9).
- **Nothing else broke:** every test file passes.
- **Faster, measured:** a step's time before and after on the full-size world (600 learners) and the half-size one;
  the senses' share before and after.
- **No whole-world sheet left:** the code that made them is gone (a search for it finds nothing).

## Done means

The recording matches after every fix; every test passes; the step is measured faster on both worlds with the numbers
written in the plan; the critters' cost measured again (it was over the 5 % limit on the half-size world).
