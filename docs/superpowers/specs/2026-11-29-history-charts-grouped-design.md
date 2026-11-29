# History charts in groups, with a heatmap for each gene

**Date:** 2026-11-29. **The owner's words:** "lets also split cahrts per type suggest grouping.. i want for examlple per
gene a grap of distributions animal count vs gene value chart or heatmaps? what would be better visualization?"; "create
the mockup for beeter charts"; to the mockup (World, Intelligence and creatures, Genes; one heatmap per gene, its average
on top, hover for that moment's distribution): "ok".

## Why

History is one long list of line charts: world counts, intelligence and gene averages mixed. A gene's average hides what
evolution does: a species splitting in two (meat gut 0.2 and 0.9 averages to 0.55), a gene narrowing as it is chosen.
And the world's food, species, health and ages at death, now on Live, have no history at all.

## What the owner sees

History's charts in the three groups of Live, each under its heading:

1. **World:** Difficulty (its note says 2 % nudges, as Auto moves today), Creatures alive, Species alive (*new*),
   Born per 1,000 steps (*new chart; the rows have births*), Deaths per 1,000 steps (stacked by cause: hunger, attacks,
   old age; *was one line*), Food on the ground (grass, algae, fruit, meat; *new*), Small animals (crickets, plankton;
   *new*).
2. **Intelligence and creatures:** Intelligence in the test (with wanderers), Energy earned ÷ spent in the living world,
   Steering to food, Fleeing and chasing and Attacks tried (while hunters are on, as today), Bites per creature step,
   Average energy, Health (average share of its most, and the share wounded; *new*), Age at death (youngest to oldest as
   a band, the average a line; *new*), Deepest generation alive.
3. **Genes:** one heatmap for every gene of the world (the 31 on Live), under Body, Senses, Brain, Feelings and Babies:
   across, time; up, the gene's value from its lowest to its highest; colour, how many creatures had that value then
   (one hue, darker = more); a line, the average. Hovering a column shows that moment's distribution (creatures per
   value) and its average. They replace today's gene average charts (vision, reach, hearing, fear, love, neurons,
   layers, learning from others).

The line charts keep what they do today: the Last / One point per / Smoothing bar, several worlds side by side, a click
to go back in time, the hover. A chart of several series in one world (deaths, food, small animals, health) shows the
first world in view, with a legend; so do the heatmaps.

## What the world writes

- **Scoreboard columns (at each chart point, every 250 steps), new:** `species_alive`, `grass`, `algae`, `fruit`,
  `meat`, `crickets`, `plankton`, `health`, `wounded`, `death_age`, `death_age_low`, `death_age_high` (the ages at death
  of the window's deaths). Counted by the same code as Live's `/now` (one place: `src/counts.py`). A scoreboard of before
  gets them empty (the older layout is read as it is, and brought up to date on a resume, as for every column before).
- **`genes.jsonl`, new, one line per chart point:** the step, and for each gene its lowest and highest then and how many
  living creatures fall in each of 20 equal steps between them (a learning gene: learners only, as on Live). 3.5 KB
  a line (measured: 3,519-3,520 bytes each in a 500-step learning world): about 140 KB for 10,000 steps (40 chart
  points). The learning speed's 20 steps are equal on its tenfold (log) scale, as Live and Make draw it.
- A world resumed from a save keeps its lines up to the save, as its scoreboard does. A world of before has none: its
  heatmaps fill in from its next chart point.
- The page server sends a world's gene lines at `/genes?run=…&from=…&points=…`: at most `points` lines (evenly picked)
  from step `from` on, so a long world never sends megabytes. The S3 report copies `genes.jsonl` with the scoreboard.

## Amendment, 2026-11-29: performance, per-species history, and three fixes

**The owner's words:** on a better intelligence measure: "a creature can be intelligent and get less energy over time if
the world gets tougher ... relative to the amount of available food, how well it adapts, how well it survives"; a
second world or random twins "too expensive"; "we need some mathmatical formula that depend on harness and creture
survival and spreadness"; "also some genes just makes a create need less food like size"; to Performance = Hardness ×
Spread × Survival: "Ok let's do it and also per pieces in the pieces page we should see per spicies metrics and charts
similar to all but per spieces". On Live's energy line: "too streached and out of place.. lets just drop it". On the
tree: "add hid ixtinct and should by defult be turned on". The white screen after "Follow in Live".

### Performance = Hardness × Spread × Survival

Measured at each chart point from numbers the world has; nothing is simulated.

- **Hardness** = what the living creatures' bodies cost to keep alive per step (each one's living cost, as it pays it
  standing still: body, organs, brain, eyes; not its moving) ÷ the food energy the world grows per step (grass, fruit,
  algae and small animals made since the last chart point ÷ its steps; corpses are not grown). 0.2: the world grows 5
  times what they need (easy); 0.8: only 1.25 times (hard). A body that needs less food lowers it: no free points for a
  gene.
- **Spread** = births ÷ deaths of the last 1,000 steps, at most 2 (2 with no deaths).
- **Survival** = the average, over the deaths of the last 1,000 steps, of each one's age at death ÷ its lifespan (1:
  all lived out their lives; empty with no deaths).
- **Performance** = Hardness × Spread × Survival. Example: an easy world, growing (0.2 × 1.5 × 0.6) = 0.18; three
  times scarcer, holding its ground (0.6 × 1.0 × 0.5) = 0.30; scarcer, a dumb population (0.6 × 0.5 × 0.1) = 0.03.
- New scoreboard columns `hardness`, `spread`, `survival`, `performance`; the world counts the food energy it grows.
  History draws Performance first in Intelligence and creatures, its three parts beside it in the hover.

### Each species' own history (the Species page)

The picked species' card gains its own charts over its life, like History's: Alive, Born and Died (by cause) per 1,000
steps, Performance with its parts (its Hardness: its members' living cost ÷ the food grown × its share of the
living), Average energy, Health, Age at death, Steering to food, and one line per gene (its members' average: a species
is a group of alike creatures, so its average says what its members are). Written at each chart point to a new
append-only `species_history.jsonl` (one line: the step and each living species' numbers), served for one species at
`/species_history?run=…&id=…&points=…` (at most `points`, evenly picked, the newest always), copied to S3.

### Three fixes

1. **The white screen.** Each body view (Species card, creature drawer, Make) asked the browser for a 3D drawing
   surface and never gave it back (`renderer.dispose()` frees the models, not the surface); past about 16 the browser
   took the oldest, the planet's (reproduced 2026-11-29: 25 creature drawers, then Follow in Live: white, a broken
   image). Each view now gives its surface back when it closes (`forceContextLoss`), one view per place is reused, and
   the planet is made anew if the browser ever takes its surface.
2. **Live's energy line** is dropped (History has Average energy).
3. **The tree of life** gets a "Hide extinct" switch, on at first: an extinct species is hidden unless it is the
   ancestor of a living one (the tree stays whole).

## Out of scope

The Live page's tiles (done); log-scale knob sliders (asked separately); heatmaps of several worlds at once; gene
heatmaps per species (a line of the average each).

## Done means

The rows, gene lines and species lines are written and kept across a resume; History draws the three groups with every
gene's heatmap and Performance; each species' card draws its own history; the white screen is gone (in the browser
pane: 30 creature drawers, then Follow in Live, and the planet still draws); Live has no energy line; the tree hides the extinct at first; a half-size
check world shows it all (screenshots); the whole test suite passes.
