# A gentler Auto: a smaller alpha

**Date:** 2026-11-29. **The owner's words:** on the Mac world's charts: "looks too volotile"; "the nudges are too
strong"; "I wanted to nudge a little when we're close to the target number and a lot when it's far, similar to the alpha
parameters in gradient descent"; to "a smaller alpha: one nudge per 50 creatures away instead of 8; at most 2 nudges per
look instead of 4; measure the trend over 3,000 steps instead of 1,000": "Fix it yes".

## Why (measured)

The Mac world `20261129-153638-1-learning` (S3 scoreboard, steps 214,000-243,750) repeats one cycle about every 6,000
steps: about 590 alive → Auto adds 4 nudges a look (562 alive is 82 from 480: 82 ÷ 8 ≈ 10, capped at 4) → difficulty 3
→ 27 in 3,000 steps (food per step 5.65 → 3.59) → hunters on at 24 → about 200 killed by attacks in 250 steps → about
140 alive → easier, hunters off → regrows. Auto's step is gradient descent on (alive − target)² with alpha 1/8; a
nudge shows in the population about a lifetime later (about 3,400 steps), so that alpha overshoots.

## The change (rules' starting values; each is on the Rules page)

| Rule | Before | Now | What it means |
|---|---|---|---|
| `auto_per_creatures` | 8 | 50 | one nudge per 50 creatures from the target (within about 25: none) |
| `auto_max_nudges` | 4 | 2 | at most 2 nudges a look |
| `auto_measure` | 1,000 | 3,000 | the trend measured over the last 3,000 steps (a lifetime's delay inside it) |

One-minute arithmetic: 590 alive → 110 ÷ 50 = 2.2 → 2 nudges a look (was 4); 3 → 27 takes 6,000 steps or more (was
3,000); 500 alive → 0 nudges (was 2). A save holding exactly the old starting values (8, 4, 1,000) gets the new ones
when it loads; a value the owner set is kept.

## Out of scope

Each knob its own step (SPSA, a later stage); hunters staying on once on (asked separately).

## Done means

The three new starting values; a save of before with the old values gets the new ones, one set by the owner is kept;
the step examples above hold (`step_for`); the whole test suite passes.
