# Newcomers: a chance by species and creatures, a new body with a borrowed mind

**Date:** 2026-11-29. **The owner's words:** "new species should, first of all, come only if there are less than 10
unique species ... random new species should randomly form regardless of the count, just more when there are few and
less when there are many"; "It should be based on 2 numbers. How many species and how many creatures"; to the chance
below: "Yes but if they start with random brain 99% they would just die"; to "a new body with a borrowed mind": "Yes".

## The rate (replaces "one every 50 steps while fewer than 10 species")

Each step a random newcomer arrives with chance **1/`soup_species_every` × (`soup_species` − species alive) /
`soup_species` × (room − alive) / room** (today: 1/50 × (10 − species)/10 × (600 − alive)/600); none at 10 species or
more, none with the room full. Per 1,000 steps on average: 2 species and 100 alive: 13; 2 and 300: 8; 2 and 550: 1.3;
5 and 300: 5; 9 and 300: 1. The species count is the last chart point's (as today). Unchanged: below `soup` (80)
alive, one newcomer every step (the world nearly died out); Auto reads only those as "nearly died out", as today.

## A new body with a borrowed mind (every random newcomer, both rules)

- **Body and behavior genes:** drawn at random from the newcomer ranges, as today (size, guts, gills, lungs, speed, the
  senses, fear, love, kin, calls, mutations ...): a new kind of creature, a species of its own once its kin are 5.
- **Mind:** a copy of a **random** living creature's brain as it has learned it (never the smartest: no ranking), with
  its layers, neurons, learning speed and learning genes; for instinct animals, its instinct brain. With nobody alive (a
  new world's first creatures), a random brain as today.
- It starts in the newcomer's species, `FIRST` (first life), as today; the tree places it by its genes at the next
  chart point.

## Measured, not guessed

Before and after, the same half-size world (radius 18.5, 100 first creatures, seed 1) for 6,000 steps: of the random
newcomers that arrive, the share alive 1,000 steps later and the share that had a baby (the owner: "99% they would
just die"). Measured (`scratchpad/newcomers_fate_1129.py`): before, 86 random-brain newcomers, 87.2 % alive 1,000 steps
later, 19.8 % had a baby; after, 47 newcomers (the chance brings fewer), 93.6 % alive, 25.5 % had a baby. A young, easy
world: random brains survive there; a hard world was not measured.

## Done means

The chance per step holds the table above; a newcomer's brain equals a living creature's, its body genes are within the
newcomer ranges; with nobody alive, a random brain; the measurement before and after; the whole test suite passes.
