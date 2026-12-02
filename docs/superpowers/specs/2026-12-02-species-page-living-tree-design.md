# The species page loads only the living tree: design

## Goal (the owner, 2026-12-02)

"species page empty.." "took too long to load" "we need to not fetch extinct creatures!" Then: "Any instinct creature
that is in the tree in a branch of existing creatures should be returned. I want to see all the tree where the leaves are
existing living species."

## What was measured

The owner's memory world (`20261130-120425-1-memory`, its records copied from S3, no saves) opened on this box:

- `species.json` holds 432 species, 51 alive. The living tree has 57 of them: the 51 living and the 6 extinct ancestors
  that join them to the root. The whole file is 1,065 KB; the living tree's species are 169 KB.
- Fetching the whole file took 63 ms.
- The page froze for 45 to 90 seconds on first view. The species list drew a 3D body for all 432 species, 381 of them
  extinct, though "Hide extinct" was ticked (it hid them only from the tree).

## What changes

1. **The server sends the living tree.** `/species?run=<world>&living=1` answers with the species that are alive and
   every ancestor of one (the tree whose leaves are the living species), with `next_id` and `alive` as today. Without
   `living=1` it answers with the whole file, as today.
2. **The page asks for it while "Hide extinct" is ticked** (the default), and for the whole file only when it is
   unticked. The tree and the list both show what came: the list no longer builds the extinct species' bodies.
3. **One place filters.** The page's own filter (`treeSpecies`) goes; the server does it.

## A consequence, for the owner to check

A species' Latin name gets "II" or "III" when an earlier species had the same name; extinct species outside the living
tree are no longer counted, so a few names may change their number.

## Out of scope

The Make page's "Bring it back" list (it fetches the whole file, as today); `species_history`; the world.

## How it is checked

- `tests/test_viewer.py`: a world with a living species, its extinct parent and an extinct species off the living tree:
  `living=1` returns the living one and its parent only; without it, all three.
- The page asks with `living=1` while the box is ticked, and the list draws the species that came.
- On this box, the owner's world: the species page's list has 57 rows, and the page answers within seconds.

## Done means

The species page fetches and draws only the living tree while "Hide extinct" is ticked; the tests pass; pushed after
the owner's yes.
