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

## Out of scope

The Live page (done); log-scale knob sliders (asked separately); heatmaps of several worlds at once.

## Done means

The rows and gene lines are written and kept across a resume; the page draws the three groups with every gene's heatmap;
a half-size check world shows them filling as it runs (screenshots); the whole test suite passes.
