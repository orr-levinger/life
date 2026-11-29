# The species card as a game card

**Date:** 2026-11-29. **The owner's words:** on the species card: "this is not fun way to view a spiecies! make it cooler
with gages, meet and fruites are not even here.. create a mockup to gamify this speiceas ID"; to the mockup (portrait,
badges, record, Performance gauge, diet ring, habitat, stat bars by category, abilities): "NICE!! do this".

## The card (the picked species, on the Species page)

- **Head:** its live body (as today), its Latin name, number, parent, the step it began, generations deep.
- **Badges:** what it eats (grazer, hunter, eats both: by its guts, as today's `eats()`), where it lives (land, water,
  both: `lives()`, with its share of steps in water), and up to two ability titles (below).
- **Record:** alive now (and its most), born, died, energy earned ÷ spent.
- **Performance gauge:** a half circle, its latest Performance (`species_history.jsonl`), its hardness, spread and
  survival under it; "-" while it has none.
- **Diet ring:** **new**: what its members ate in the last 1,000 steps: grass, fruit, algae, crickets, plankton, meat
  (bites, as shares); its plant gut and meat gut as bars under it.
- **Habitat:** lungs and gills as bars; land and water as a split bar of its steps.
- **Stats, in the four categories** (Body, Brain, Behavior, Mutations; `geneCategory`): each gene a bar from its lowest to
  its highest (the world's rules), its value at the end.
- **Abilities:** a chip for each strength: a 0-1 body gene at 0.6 or more (armoured, healer, long runner, striker, fast,
  stealthy, swimmer, walker), wide eyes (100° or more), far sight (half its range or more).
- **Below, as today:** its history charts.

## What the world writes (new)

Each species' bites by food kind since the last chart point, in its `species_history.jsonl` line ("diet": counts of
grass, fruit, algae, crickets, plankton, meat). A bite is counted where a creature eats (`src/creature.py` `_eat`); a world
of before has no diet: the ring says so.

## Done means

The card shows every part above for a species with history; the diet counts add up to the species' bites; the whole
test suite passes; screenshots.
