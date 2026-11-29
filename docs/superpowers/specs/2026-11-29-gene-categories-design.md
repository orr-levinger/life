# Genes in four categories, on every page

**Date:** 2026-11-29. **The owner's words:** "we should start spliting genes into categories brain body mutations
behavior"; "in all the places we show genes"; to the split below (senses inside Body): "yes".

## The categories (one list, `LIVE_GROUPS` in `src/viewer.html`; every other place reads it)

- **Body:** size, speed, stamina, reserve, armour, strike, healing, stealth, gills, lungs, grass gut, meat gut; the sense
  organs: sees (degrees), sees how far, eye sharpness, hears how far.
- **Brain:** neurons, layers, learning speed, patience, credit, caution, curiosity, passes.
- **Behavior:** fear of death, love of babies, care for kin, learns from others, calls it can make.
- **Mutations:** genes a baby changes, how much each changes.

## Where (every place that lists genes)

1. Live's gene tiles (today Body, Senses, Brain, Feelings, Babies) → the four.
2. History's gene heatmaps and each species' gene charts (they follow Live's list).
3. The Rules page's Genes table: a heading row for each category, its genes under it.
4. Make's sliders and the followed creature's gene boxes: a heading for each category.
5. The Species card's facts and the creature drawer: one line each for Body, Brain, Behavior, Mutations (the other
   lines, alive, lived, age, eats and lives, stay).

## Out of scope

The world, the genes themselves, their ranges: nothing changes but how they are grouped on the page.

## Done means

A test: the four categories in order, every gene of the world in exactly one, and each of the five places groups by
them; the page parses; the whole test suite passes; screenshots of Live, Rules and Make.
