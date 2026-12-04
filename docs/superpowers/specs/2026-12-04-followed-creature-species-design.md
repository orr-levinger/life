# A followed creature shows its species, and one click opens that species

## The goal, in the owner's words

2026-12-04: "If I click creature in the live view and I focus on it and follow it, I would need to be able to jump to
the species page and see like its name, all his info. Like I'm clicking a creature, I have no idea what species is it
or what family it is."

## What there is today (read from `src/viewer.html` and `src/evolve.py`, 2026-12-04)

- Following a creature shows "following creature 12 (generation 3)" (`follow`, `creatureName`) with Above / Eyes /
  Pixels, Genes and Stop following. No species.
- Each creature in the live picture already has its species id (`src/evolve.py` line 109, `"species": c.species`).
- The Species page loads its book from `/species?run=` (`drawSpecies`) for the running world (or the picked one), names
  species with `speciesNames(book)`, groups them with `biology(g, ranges)`, and opens a card with `speciesCard(id)`.
- The Species page's creature drawer already jumps the other way ("Follow in Live").

## The design

- **In the follow bar**, after "following creature 12 (generation 3)":
  - its species' name in italics (from `speciesNames` of the watched world's book), its groups in words from
    `biology` (for example "omnivore · amphibious · small"), and its family: "branched from <parent species' name>"
    (the species it split from, as in the tree; "first of its line" when it has none);
  - a button **Species** that opens the Species page on the watched world with that species' card open and scrolled
    into view, its circle picked in the tree as a click on it would.
- **The book on Live:** fetched once from `/species?run=<watched world>` when a creature is followed, kept for that
  world, and fetched again when the followed creature's species is not in it (a species born since). While it loads
  the bar says "species …".
- **The Species page on the watched world:** `drawSpecies` takes the world to show from the jump (the watched one),
  else as today.
- One place for each rule: names only from `speciesNames`, groups only from `biology`.

## Out of scope

- Any change to the world or to what it sends; the creatures table and the drawer stay as they are.

## How it is checked

- `tests/test_viewer.py`:
  - `followedSpecies(book, speciesId, ranges)` (node): for a book of three species (a root, its child, a grandchild),
    the grandchild gives its name from `speciesNames`, its `biology` words, and "branched from <child's name>"; the
    root gives "first of its line"; an id not in the book gives null.
  - the follow bar has `id="follow-species"` and a button `id="follow-open-species"`; its click handler calls
    `show("species")` and passes the watched world and the species to `drawSpecies`; `drawSpecies` opens
    `speciesCard(` for the species it was given.
- On a running world: a page server on this worktree's code with an empty runs folder (port 8772), a small world started
  from its Start (half the size and half the creatures, the owner's rule for local checks); follow a creature,
  check the bar's name equals the name the Species list shows for that creature's species; click **Species**: that
  card is open. A screenshot to the owner.

## Done means

- The tests fail before the change and pass after it; every test file passes; the check on a running world; pushed
  after the owner's yes.
