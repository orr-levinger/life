# Learning genes, and the Live numbers in three groups

**Date:** 2026-11-29. **The owner's words:** "Let's make as many of those param genes, but only if it's not making
learning steps slower. Do the test"; "the range should not inclue values that make no sence"; on the Live tiles: "we
need to make this table easier to follow and add mising boxes ... 1. genes, all the min max avereage 2. worls params
like stps number of creatures number of frouts number of food, number of cricets, sun, born died etc, number of spiecies
3. inteligence, average life span min max, general statistics about the creatures"; to both designs: "build it together
with the new brain genes, in the brain add the new configs".

## Why

Every creature learns with PPO (`src/learner.py`), and five of PPO's settings are world rules, the same for everyone:
evolution cannot tune how a creature learns. The Live tiles are one long list: genes, world counts and intelligence
mixed, and the world's grass, fruit, meat, small animals, species and causes of death are counted but never shown.

## The measurement behind it (run before this spec)

`scratchpad/gene_learn_bench_1129.py`: the owner's full-size world (radius 37, 200 first creatures, about 210 alive),
130 steps to warm, then 320 timed steps, each arm in its own process, interleaved:

| arm | studying, ms a step | whole step, ms |
|---|---|---|
| today (one value for all) | 15.9, 13.8 | 122.6, 92.9 |
| each creature its own clip, explore, guess, discount, credit | 16.0, 13.0 | 110.5, 79.0 |
| today with 8 passes | 18.7 | 86.3 |

Per-creature values cost nothing measurable, and both arms ended in the same world (energy 12,304.035237, weights
423,739.125 in all four runs). More passes cost more: so the passes gene is capped at today's 4.

## World rule change (the owner's, quoted above)

Five learning settings become genes, inherited and mutated like every gene; the rules `learn_discount`, `learn_credit`,
`learn_clip`, `learn_explore`, `learn_passes` are removed. `learn_rollout` (64), `learn_guess` and `learn_spread` stay
rules: guess barely acts (Adam rescales the critic's steps), and spread is only a newcomer's (a baby takes its parent's).

| gene | what it is | lowest–highest | a newcomer | one made by hand (today's value) |
|---|---|---|---|---|
| Patience | how much a reward one step later counts (0.9: about 10 steps ahead; 0.999: about 1,000) | 0.9–0.999 | 0.95–0.995 | 0.99 |
| Credit | how far back a reward is credited to the moves before it | 0.8–1.0 | 0.9–0.98 | 0.95 |
| Caution | the most one learning round may change how it acts | 0.05–0.3 | 0.1–0.3 | 0.2 |
| Curiosity | how much it is pushed to try new things | 0–0.05 | 0.002–0.02 | 0.01 |
| Passes | how many times it goes over each 64 steps when it learns (a whole number) | 1–4 | 2–4 | 4 |

A baby copies them; a changed one moves by up to its parent's mutation size of the range (Passes: one more or one
fewer, like Calls), kept within the limits. None costs energy: a bad value already costs through worse learning. Others
do not see them (like the body's own genes). The learner keeps them per creature, as it keeps the learning speed; a save
keeps them. A save of before: each creature gets the values its world's rules had, and those rules are removed.

## The Live numbers in three groups

All update every second, as today. A gene tile shows the average, with min and max, as today.

1. **World:** Step (steps a second), Difficulty, Sun, Alive (of room), Species (alive now, *new*), Born and Died in the
   last 1,000 steps (Died: hunger · attacks · old age, *new*), Grass, Algae, Fruit, Meat (corpses on the ground), Crickets,
   Plankton (each *new*: pieces in the world now).
2. **Intelligence and creatures:** Intelligence × random, Steers to food, Flees bigger, Chases smaller, Average energy,
   Health (the average share of its most, and how many are wounded, *new*), Age (of the living: min, average, max, *new*),
   Age at death (of those that died in the last 1,000 steps: min, average, max, *new*), Generation; then the energy line.
3. **Genes**, in small headings: **Body** (size, speed, stamina, reserve, armour, strike, healing, stealth, gills, lungs,
   grass gut, meat gut), **Senses** (sees, sees how far, eye sharpness, hears how far, calls), **Brain** (neurons, layers,
   learning speed, learns from others, patience, credit, caution, curiosity, passes), **Feelings** (fear of death, love of
   babies, care for kin), **Babies** (genes a baby changes, how much each changes).

The world sends the new counts with its live numbers (`/now`). Grass no longer counts small animals (they were counted as
grass). The ages at death are the world's own, kept for the last 1,000 steps; a save does not keep them (after a resume
the tile fills again as creatures die).

## Every screen

Each new gene: a Live tile (Brain), Make's sliders and the followed creature's boxes, the Species card's brain line, the
creature drawer's mind line, the Rules page's "Now" example, the Latin names (patiens/impatiens, memor/immemor,
cautus/temerarius, curiosus/securus, studiosus/neglegens). The every-gene test holds the tile, the species line and the
Rules example.

## Out of scope

Learning rollout as a gene; light and sun senses; pain in the reward (each asked separately, no yes yet).

## Done means

The learning genes act per creature (a test: two creatures alike but for one gene learn differently; alike in all, the
same); studying is no slower than before (the benchmark against the commit before, same box); old saves load; the
three groups show every gene and every new count; the whole test suite passes; a half-size check world runs with the
Live page screenshotted.
