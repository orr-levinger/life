# Smaller saves, fewer old saves in S3: design

## Goal (the owner, 2026-12-01)

"This is too big. 3 GB ..." "Is there a way to shrink it, maybe by only doing deltas and changes? Or should we save
less frequently?" Then, asked whether to do both ideas below: "Yes".

## What was measured

A recent save on this box (`runs/frame_check/20261130-221629-2-learning/saves/step-0003000.npz`), 150 MB for 463
living creatures. Its parts were read with `zipfile` (each part's packed size):

- Almost all of it is the brains: 600 brain places ("slots"), though only 463 are in use. A slot stays when its creature
  dies, and today every save writes all 600, old brains included.
- The brains each creature was born with ("inborn") are about 40% of the save. They are written at double precision
  (`float64`), though the world works at `float32`. They are stored doubled by accident: a free slot's zeros are made
  as `float64`, and stacking them with the brains turns the whole stack to `float64`.
- Each brain's learning memory (the optimizer's two moments) is about 25%. It stays: without it, a world resumed from a
  save would learn differently from the world that made it.
- Everything else (planet, food, genes, rules) is under 1%.

Diffs between saves would not help: almost every number in a brain changes between two saves while it learns.

## What changes

1. **Each save keeps only the living creatures' brains** (the slots in use), and their numbers, so loading puts each
   brain back in its own slot. The free slots are empty after loading. Nothing a world does reads a free slot (a new
   creature's slot is filled when it is born); the tests prove a loaded world goes on exactly like the one that saved.
2. **Inborn brains are kept at `float32` from birth, and written at `float32`**, like the rest. A creature's working
   brain is already `float32`; until now the copy kept for its babies ("inborn") was double precision for a newcomer
   (drawn at random) and for a baby of a "learning-inborn" world (its parent's inborn copy, changed a little). That copy
   is now rounded to `float32` when the creature is born (and when a save of before is loaded), so a save loses nothing.
   This is a tiny change to the world's numbers (the owner's choice, 2026-12-01: "1").
3. **S3 keeps fewer old saves.** Every save from a world's last 20,000 steps stays. Before that, only the first save
   in each 10,000 steps stays (the saves at steps 10,000, 20,000, 30,000 ...). The uploader removes the rest from S3
   after it lists the world's saves. A world's newest save is never removed. The Mac's cache is as before (its newest
   save only).

A save of before this change still loads: every slot was written then, and it is read as it is.

The world's rules do not change: `save_every` stays 2000.

## The arithmetic

- Today, for the measured world: 150 MB a save. Without free slots (463 of 600): about 116 MB. With inborn halved too:
  about 85 MB. This is an estimate from the measured parts; the real size is measured in the check below.
- A 140,000-step world today keeps 70 saves. With thinning it keeps 10 (its last 20,000 steps) plus 12 (one in each
  10,000 steps before), so 22.
- Together: about 70 × 150 MB ≈ 10 GB becomes about 22 × 85 MB ≈ 1.9 GB.

## Out of scope

- Dropping the brains' learning memory.
- Changing how often a world saves.
- The Mac's own cache (it already keeps only the newest save).

## How it is checked

- `tests/test_saves.py`: a small hand-made world with learning creatures, some of them dead (free slots), is saved and
  loaded. The loaded world's next steps equal the saving world's next steps. The save has only the used slots, and its
  inborn arrays are `float32`. A save of the old shape (every slot) still loads.
- `tests/test_upload.py`, with the fake `aws`: S3 lists the saves 2,000 to 60,000 (every 2,000). After the uploader's
  look, S3 keeps 2,000, 10,000, 20,000, 30,000 and 40,000, then every save from 42,000 to 60,000. A failed list removes
  nothing.
- On this box: a half-size world's save is measured before and after the change; the size must shrink by at least a
  third.
- All tests: `python scripts/run_tests.py`.

## Done means

Saves keep only the living creatures' brains, at `float32`. S3 thins the old saves as above. A loaded world goes on
exactly as before. The tests pass. Pushed, with the S3 work, after the owner's yes.
