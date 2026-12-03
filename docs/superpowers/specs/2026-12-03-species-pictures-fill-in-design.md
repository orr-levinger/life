# The species page: each species' real picture, filled in without freezing

## The goal, in the owner's words

2026-12-03, after the tree lost its pictures: "I SAID I STILL WANT A FUCKING SMALL ILUSTRAYTION OF THE REAL CRITURE!!!".
The design below was put to them in three lines, and they said "YES".

## What went wrong before

The last change (a055018) read "simplified" as "no picture", which was wrong. The owner wants:
- each species to keep a small picture of its real body;
- the tree to stay fast.

## Why the pictures were slow (measured 2026-12-03, owner's world `runs/species_check`, 432 species, 51 alive)

| What | Time |
|------|------|
| Building one species' body | 274.7 ms (30 bodies timed) |
| One picture, built and drawn | 300.8 ms |
| The same picture again (kept in memory) | 0.01 ms |
| The tree, with no pictures | 387 ms from a fresh load |

Before a055018, the page built all 432 pictures before it showed anything, and the tree's and the list's pictures were
different sizes, so they were built twice.

## The design

- **The tree shows at once.** The circles are drawn as now: size, rim and name. Each circle then gets its real body
  picture.
- **Pictures fill in one at a time.** A queue builds one picture, puts it in its circle, then gives the page a turn
  (`setTimeout`) before the next one. The page never freezes for more than one picture (about 0.3 s).
- **Only what is seen.**
  - The tree's species go first, in the tree's order (57 on the owner's world).
  - A list row gets its picture only when it scrolls into view (`IntersectionObserver`). Extinct species far down the
    list are never built unless the owner scrolls to them.
- **One build per species.** The tree and the list use the same 96 px picture; the list shows it smaller.
- **Kept by the browser.**
  - Each species' picture is saved in the browser's `localStorage`, under its world and species id, with the genes it
    was drawn from.
  - On the next visit it shows at once.
  - It is redrawn only when that species' typical genes have changed.
  - A save that fails (the browser's storage full) is written to the console. The picture still shows.
- **A redraw starts over.** When the page redraws the tree (a new chart point, ticking "Hide extinct"), the queue drops
  what was waiting and starts again on the new circles. Pictures already made come from memory or storage at once.
- **A coarser skin for the small pictures** (amendment; the owner, 2026-12-03: "NO 25 bseconds limit!!! 3 seconds!", then "Coarser what ever it's just for tree view it should be images! Not even 3d"). A picture is a flat image, built once from
  a body whose skin is meshed on 20,000 cells instead of 260,000. Measured on the owner's world (15 bodies):
  260,000 cells take 261.5 ms a body, 50,000 (the live world's) 54.5 ms, 20,000 29.5 ms. The species card keeps the
  full skin.
- **Brought back** from before a055018:
  - `speciesPicture` and `genesPicture` in `src/static/beasts.js`, and their export from `src/static/planet.js`;
  - `bodyPicture`'s `close` framing (the body fills its picture), and the list's picture cell.

## Tests that change (for the owner to check)

- `test_a_species_body_shows_on_its_card` (a055018) becomes `test_each_species_picture_fills_in`. It checks:
  - `drawSpecies` and `drawSpeciesList` queue pictures (`queuePicture(`) and build none themselves (no `Picture(`
    call);
  - the queue uses `Planet.speciesPicture(`, `localStorage` and `setTimeout`;
  - the list uses `IntersectionObserver`;
  - the card still shows the 3D body (`Planet.makeBodyView(`).
- `test_the_tree_of_life_is_simple_circles` becomes `test_the_tree_of_life_is_circles_with_bodies` again: `<circle`,
  `lives(` and `queuePicture(` in `drawSpecies`.
- `test_species_pictures_fill_their_frame` comes back, as before a055018.
- `test_a_body_picture_is_kept_by_its_size` checks the key `JSON.stringify([genes, size, close])` again.

## Out of scope

- Building a body faster. If the owner wants the fill-in quicker, that is its own spec.
- The live world, which is unchanged.

## How it is verified

On the owner's world copy, in the browser pane:
1. From a fresh load, the tree is there within 2 s.
2. All of the tree's circles have their picture within 3 s (amendment: 57 × about 35 ms ≈ 2 s).
3. While they fill in, no gap between two page turns is longer than 0.6 s.
4. Reloaded, every circle has its picture within 2 s (from storage).
5. Only the rows in view have a picture.
6. A click on a circle opens the card with its 3D body.

Also: `python -m unittest tests.test_viewer` fails before the change and gives `OK` after, and
`python scripts/run_tests.py` passes, with the slow files run alone.

## Done means

Every check above passes, and the change is pushed after the owner's yes.
