# Memory on the Live page: design

## Goal (the owner's words)

Pointing at the Brain tiles of the Live page (2026-11-30): "add something about memory here?"; then "yes" to two tiles.

## What the owner sees

Two new tiles at the end of the Brain group (Live → Genes → Brain), after Passes:

- **Memory**: how many numbers each brain's notebook holds in this world: 32 in a world of learning animals with memory,
  0 in any other. It is the world's rule `memory_cells` (fixed when the world starts), the same for every creature, so
  the tile shows the number alone, with "cells in each notebook" under it.
- **Notebook in use**: how much the living creatures write in their notebooks: for each creature, the average size of
  its notebook's numbers (each is between -1 and 1, so the average of their sizes is between 0 and 1); the tile shows
  the average over the living with the lowest and highest, as the other Brain tiles do. Near 0: they ignore their
  memory; rising: they are learning to use it. "-" in a world without memory.

Each tile explains itself when pointed at, in the same plain words.

## Design

- `src/learner.py` (and `src/learner_process.py`, which keeps the notebooks where the brains act) already give each
  slot's notebook (`notebook(slot)`).
- `src/evolve.py` `world_now` (the live page's every-second numbers) gains `"memory": {"cells": <memory_cells>,
  "in_use": <lowest, average, highest of each living learner's mean |notebook|>}`; `in_use` is `None` with no memory or
  nobody alive. Cost: one read of at most 600 × 32 numbers about once a second; nothing changes in the world.
- `src/viewer.html`: the Brain group's list gains `["memory", "Memory"]` and `["notebook", "Notebook in use"]`; the
  tiles are filled from `now.memory`.

## Out of scope

History charts and heatmaps of memory; the Species page; any change to how the brains remember or learn.

## How it is checked

- A small hand-made world with memory: after a few steps `world_now` gives `cells` 32 and an `in_use` above 0; a world
  without memory gives `cells` 0 and `in_use` None.
- The page has both tiles in the Brain group and fills them from `now.memory`.
- In the browser pane, a half-size world with memory shows both tiles with numbers (then the pane is closed).

## Done means

Both tiles show on the Live page with live numbers in a world with memory and "0" / "-" in one without; tests pass.
