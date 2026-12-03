# The species page: find species by their traits

## The goal, in the owner's words

2026-12-03: "I NEED A WAY To search for creatures based on trates.. for example predtors, sea creatures bascially
complex search of speiecieas". Asked how the search should work, the owner chose "Clickable filters". Asked whether the
filters should also fade the tree, the owner chose "Yes, list and tree".

## What a species already has (read from `src/viewer.html`, 2026-12-03)

Each species in the book has:
- `now`: its typical member's genes;
- `ended`: `null` while it lives;
- `facts.alive`: how many of it are alive.

Two words already come from its genes:
- `eats(g)` gives "hunter", "grazer" or "eats both". It compares the meat gut with the grass gut, with a 0.2 margin.
- `lives(g)` gives "water animal", "land animal" or "both". It compares the gills with the lungs, with a 0.2 margin.

The species card already shows every gene, grouped and labelled by `GENE_GROUPS`, in `speciesStats`.

## The design

**A "Find species" bar** sits above the tree and the list, inside the Species page.

| Group | Chips | It matches when |
|-------|-------|-----------------|
| Eats | Hunter, Grazer, Eats both | `eats(s.now)` is a picked chip |
| Lives | Water, Land, Both | `lives(s.now)` is a picked chip |
| Status | Alive, Extinct | `s.ended === null` (alive), or not (extinct) |

- **Picking chips:**
  - A click turns a chip on or off.
  - Inside one group, any picked chip matches.
  - Across groups, every group must match.
  - A group with no chip picked matches every species.
- **Gene ranges:**
  - A "+ gene" picker lists every gene, with the card's labels (`GENE_GROUPS`).
  - Picking a gene adds a row: its label, a "from" box, a "to" box, and × to remove it.
  - An empty box means no limit on that side.
  - Every gene row must match.
  - The species card and the filter read a gene's value the same way, through one function, `geneValue(g, tile)`.
- **A species with no genes yet** (`now` missing) matches only when no Eats, Lives or gene filter is set.
- **"Clear"** turns every chip off and removes every gene row.
- **The list** shows only the species that match. Its heading says how many: "12 of 432 species".
- **The tree** keeps its shape, and no circle moves.
  - A matching species' circle is drawn as now.
  - A circle that does not match fades to opacity 0.15.
  - With no filter set, nothing fades.
  - "Hide extinct" works as now.
- **Fast:** a filter change redraws only the list and each circle's opacity.
  - The tree is not rebuilt, and no picture is built again.
  - A list row's picture still fills in when the row comes into view.
- **One rule in one place:** `speciesMatches(s, filter)` decides a match, for both the list and the tree.
- The filter is kept while the page is open. A reload starts with no filter.

## Out of scope

- Typed queries.
- Saving filters across visits.
- Filtering the creatures table.
- Any change to the world.

## Tests that change (`tests/test_species_card.py`)

- **`test_species_matches_by_traits`:**
  - Runs `eats`, `lives` and `speciesMatches` in node, against four hand-made species:
    - an alive water hunter of size 1.6;
    - an alive land grazer of size 0.8;
    - an extinct water grazer;
    - a species with no genes.
  - Checks these filters:

    | Filter | Matches |
    |--------|---------|
    | Hunter + Water | only the first |
    | Water | the first and the third |
    | Water + Alive | only the first |
    | size from 1 | only the first |
    | none | all four |
- **`test_the_search_reaches_list_and_tree`:**
  - `drawSpeciesList` calls `speciesMatches(`.
  - `fadeSpecies` calls `speciesMatches(` and sets `opacity`.
  - `speciesStats` calls `geneValue(`.
  - The page has `id="species-find"`.

## How it is checked on the owner's world

Serve `runs/species_check` on this worktree's code and open Species in the browser pane:
- Pick Hunter and Water.
  - Every list row says "hunter" and "water animal" in "What it is".
  - The heading shows "N of M species".
- The tree's non-matching circles are faded. Their positions are unchanged.
- A screenshot is sent to the owner.

## Done means

- Both tests fail before the change and pass after it.
- Every test file passes.
- The owner's world is checked as above.
- Pushed, after the owner's yes.
