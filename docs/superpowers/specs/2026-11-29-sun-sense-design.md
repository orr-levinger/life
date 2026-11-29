# A sense for the sun

**Date:** 2026-11-29. **The owner's words:** on spatial awareness: "lets start simple the creatures should feel the is
there a sun or no sun"; to "one new sense, sun here: 1 on the lit half, 0 on the dark half": "yes lets add this sensor".

## Why

Half the planet faces the sun and the lit half moves round once every `day_steps` (10,000); three quarters of new food
grows there (`day_share` 0.75). A creature cannot tell today which half it is on.

## The change

One more sense, the brain's input 201 (`SUN_AT` = 200; `N_SENSES` 200 → 201): 1 when the creature stands on the lit half
(the world's own test, `World._lit`), else 0; in the exam's world (no day and night) 1. A brain of before gets the new
input at zero weight (learners and instinct brains, as on 2026-11-27): it acts as it did and learns it from there. Cost:
one dot product per creature a step.

## Done means

The sense is 1 on the lit half and 0 on the dark; a save of before loads and acts as before; the whole test suite passes.
