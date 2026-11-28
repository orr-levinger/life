# The charts back, and the four new genes everywhere

**Date:** 2026-11-28. **The owner's words:** "where are all the new genes?!", "and the charts!! why no chatrs!?!",
"u say its done when its NOT!"

## What is broken (found, with the proof)

1. **No charts on the Live page.** The scoreboard (`src/scoreboard.py`, `ROW_KEYS`) has a column for every Auto knob
   but not the two new ones (`max_critters`, `max_plankton`). The world card reads each knob's value from the last
   row; for these two it gets nothing, `knobFmt(undefined)` throws, and the page stops before it draws the charts.
   Proof: the owner's Mac run, copied from S3 and served here: `Uncaught TypeError: Cannot read properties of
   undefined (reading 'toFixed') at knobFmt … updateCard … drawWorlds … render`; the two sliders show no number on
   the owner's screenshot.
2. **The four body genes (Speed, Stamina, Reserve, Strike) are missing from the screens.** Every creature has them and
   they evolve, but a search for where an older gene (Armour) appears finds places the four are not:
   - the Live page's gene tiles (`TILES` and `geneTile` in `src/viewer.html`, `GENE_TILES` in `src/evolve.py`);
   - a species' typical member (`typical` in `src/species.py` takes only the genes others see): so Make's "Start
     from" shows 0.50 for all four (a slider's middle, not a value), and the Species pictures cannot show them;
   - the Species page's facts about a species;
   - the Rules page's "Now: …" examples for gene rules (`GENE_NOW`);
   - the Latin names' genes (`NAME_GENES`);
   - the Legend's body pictures;
   - species splitting: a species splits only by the genes others see.

## The fixes

1. The scoreboard records the two knobs (two columns at the end; scoreboards of before are read with them empty, as
   every earlier knob). The world card never stops on a knob with no value: it shows "–" until the world's next row.
2. The four genes are in every place above: a Live tile each; a species' typical member carries them (so Make starts
   from the real values and the Species pictures show them); a line on the Species page; the Rules page examples; the
   Latin names (a new species only: a name is never changed); a Legend picture each.
3. **A world rule changes, said alone:** a species splits by the four genes too, not only by the genes others see (the
   owner, earlier: "If the genes are the same, it's the same species"). What others see does not change.

## How it is proven

- A test that every Auto knob has a scoreboard column (the kind of miss that broke the charts).
- A test that every gene of the world's rules (`gene.<name>.low`) has a Live tile, a value in a species' typical
  member, a line on the Species page and a Rules page example (the kind of miss that hid the genes).
- The owner's Mac run, served here: the charts draw and no error in the console.
- A half-size check world: screenshots of the Live tiles, Make "Start from", the Species page and the Legend with the
  four genes.
