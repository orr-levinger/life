# The species page: a simple, fast tree; a body only on click

## The goal, in the owner's words

2026-12-03: "in the tree view of spieaces should be simplifed and fast! only when clicking the speicic noide should show
all the vertexes". Asked whether the species list's small bodies go too, the owner said "ok".

## Why it is slow today (measured)

On the owner's world (`runs/species_check/20261130-120425-1-memory`, 432 species, 51 alive), in the browser pane:

| What | Time |
|------|------|
| Building one species' body | 274.7 ms (30 bodies timed) |
| One picture, built and drawn | 300.8 ms |
| The same picture a second time (kept) | 0.01 ms |

The page builds a picture for every species in the list (432, at 44 px) and every species in the tree (at 96 px, a
second build). That is 432 × 0.3 s, about 2 minutes, before the page shows anything. The live world is smooth because
it builds one body per living species and draws its 600 animals from those.

## The design

- **The tree:** each species stays a circle. Its size still shows how many are alive. Its rim still shows land or water,
  and its name and home are still under it. It no longer holds a picture of the body.
- **The species list:** each row keeps its name, alive count, last 20 points, when it began and what it is. The small
  body at the start of each row goes.
- **On click:** clicking a circle or a row opens the species card, which shows the full 3D body. This already happens
  today and does not change.
- **Removed, as nothing uses them any more:**
  - `speciesPicture` and `genesPicture` in `src/static/beasts.js`, and their export from `src/static/planet.js`;
  - the `close` choice of `bodyPicture`, which only species pictures used;
  - `speciesBody` and the `.species-body` styles in `src/viewer.html`.
  - The legend's `bodyPicture` stays.

## Tests that change (for the owner to check)

These tests held earlier wishes that a species' body shows in the tree and in the list:
- 2026-11-27, "i should see the shape of that specias";
- 2026-11-28, the poster of circles with bodies;
- 2026-11-28, "the animal image in the species too small".

Today's wish replaces them: the shape shows on the card, on click.
- `test_the_species_page_draws_each_species_body` becomes a test that the card shows the body (`Planet.makeBodyView(`
  in `speciesCard`). It also checks that neither the tree nor the list calls a body picture.
- `test_the_tree_of_life_is_circles_with_bodies` keeps `<circle` and `lives(`, and checks that no body picture is in
  the tree.
- `test_species_pictures_fill_their_frame` goes, with the `close` choice it tested.
- Its `genesPicture` lines leave the Make page's test (the Make page never used it).

## Out of scope

- Building bodies faster for the live world. That would be its own spec if the owner asks.
- Fetching only the living species. The spec and plan `2026-12-02-species-page-living-tree*`, never approved, are
  replaced by this one and deleted.

## How it is verified

- `python -m unittest tests.test_viewer`: the new checks fail before the change and pass after.
- On the owner's world copy, freshly loaded in the browser pane, the tree's picture is on the page within 2 s.
- Clicking a circle opens the card with its 3D body.
- `python scripts/run_tests.py`: every file `ok`.

## Done means

The tree and list show within 2 s on the owner's world, the card still shows the body on click, every test passes,
and the change is pushed after the owner's yes.
