# The species page: a biology dashboard, and finding species by their groups

## The goal, in the owner's words

2026-12-03:
- "I NEED A WAY To search for creatures based on trates.. for example predtors, sea creatures bascially complex search of
  speiecieas". Asked how, the owner chose "Clickable filters", then "Yes, list and tree".
- Then: "I need ability to go into the species [page] and also see general metrics like how many herbivores, how many
  carnivores, how many sea creatures, how many both sea and herbivores, sea and carnivores … pick from the main biology
  categories and search species based on categories … Real nature, how animals are categorized … I want like to be able
  to see like pie charts, basically a whole dashboard of my world and what lives in it."
- The owner approved the five groups ("Ok"), asked for "either by toggle species or number alive", set the diet split
  ("Carnivore means like at least more than 70% meat gut and less than 30% … like in nature"), said "Yes, yes, I think
  70-30 is a good split" for Home, and "Go" for the Size, Defence and Parenting cut-offs below.

## What a species already has (read from `src/viewer.html`, 2026-12-03)

- `now`: its typical member's genes; `ended`: `null` while it lives; `facts.alive`: how many of it are alive.
- `eats(g)` gives "hunter", "grazer" or "eats both" (the bigger gut by more than 0.2). `lives(g)` gives "water animal",
  "land animal" or "both" (gills against lungs, by more than 0.2). They are used by the tree's rims, the list's "What it
  is", the card's badges and facts, the creature drawer, and the first part of a species' name (Sarco-, Phyto-, Panto-;
  -ichthys, -cetus, -batrachus).
- `abilities(g)` names a body gene at 0.6 or more ("Armoured", "Stealthy", "Fast", …) on the card.
- The world's lowest and highest of each gene are in `speciesBiggest.ranges` (read from the rules `gene.<name>.low/high`).

## The biology groups (one place: `biology(g, ranges)`)

Each species is put in its groups by its typical member's genes (`s.now`). Every screen reads the groups from this one
function.

| Group | Choices | Rule |
|-------|---------|------|
| Diet | Carnivore, Herbivore, Omnivore | meat share = meat gut ÷ (meat gut + grass gut): 0.7 or more Carnivore, 0.3 or less Herbivore, between Omnivore |
| Home | Sea, Land, Amphibious | gill share = gills ÷ (gills + lungs): 0.7 or more Sea, 0.3 or less Land, between Amphibious |
| Size | Small, Medium, Large | thirds of the world's size range (`ranges.size`, today 1 to 8): below low + ⅓ Small, below low + ⅔ Medium, else Large |
| Defence | Armoured, Camouflaged, Fast runner, No defence | armour, stealth, speed at 0.6 or more (`ABILITY_AT`); a species may have several; none of them: No defence |
| Parenting | Cares for young, Leaves young | love of babies (range 0.1 to 100) 20 or more: Cares for young |

- Parenting's line: the owner first approved 0.5, made on the wrong belief that love of babies runs 0 to 1. It runs 0.1 to 100; the 51 living species of `runs/species_check` sit between 3.9 and 35.9 (measured 2026-12-03 from its `species` table). Asked "20 or 50", the owner said "Whatever feels correct"; 20 is taken: today about a third of species leave their young (at 50, none would care).
- Both guts at 0 count as Omnivore; both gills and lungs at 0 count as Amphibious (no share can be taken).
- `ABILITY_AT = 0.6` is one constant, used by `abilities` and by Defence.
- `eats(g)` and `lives(g)` are replaced by the Diet and Home of `biology`, so every screen says the same words:
  "carnivore", "herbivore", "omnivore"; "sea animal", "land animal", "amphibious". The tree's rim stays blue for Sea,
  brown for Land, half and half for Amphibious.
- **What the owner will see change:** a species whose guts sit between the old 0.2 rule and the new 70/30 rule changes
  its word (for example meat 0.5, grass 0.25 was "hunter", now "omnivore"), and so its name's first part (Sarco- →
  Panto-). The same holds for gills and lungs. This is the owner's new rule; no world rule changes.

## The dashboard (top of the Species page, above the tree)

- **A switch:** "Animals alive" or "Species".
  - Animals alive: each living species adds its `facts.alive` to its groups.
  - Species: each living species adds 1.
  - Extinct species are never in the charts (they have no one alive).
- **Four pies** (rings): Diet, Home, Size, Parenting. Each slice shows its name, its count and its share; hovering a slice
  shows the same in a tooltip. Colours: the dataviz reference palette's slots 1 to 3 (blue, orange, aqua), the same slot
  for the same place in every pie, checked with the dataviz validator.
- **Defence as bars**, not a pie: a species can have several defences, so its parts would add up to more than the whole.
  One bar for each of the four, in one colour.
- **Diet × Home table**: nine cells ("Sea carnivores: 12"), each the count of that pair.
- **Clicking** a slice, a bar or a table cell turns that group's chip on (a cell turns on both), and the list and tree
  follow. Picked slices are drawn with a dark outline.
- The charts always show the whole living world; the filter does not change them.

## Finding species: the filter bar

`<div id="species-find">` sits between the dashboard and the tree.

| Group | Chips | It matches when |
|-------|-------|-----------------|
| Diet | Carnivore, Herbivore, Omnivore | its Diet is a picked chip |
| Home | Sea, Land, Amphibious | its Home is a picked chip |
| Size | Small, Medium, Large | its Size is a picked chip |
| Defence | Armoured, Camouflaged, Fast runner, No defence | it has any picked defence |
| Parenting | Cares for young, Leaves young | its Parenting is a picked chip |
| Status | Alive, Extinct | `s.ended === null` (alive), or not (extinct) |

- A click turns a chip on or off. Inside one group, any picked chip matches; across groups, every group must match; a
  group with no chip picked matches every species.
- **Gene ranges:** a "+ gene" picker lists every gene with the card's labels (`GENE_GROUPS`). Picking one adds a row:
  label, "from", "to", ×. An empty box means no limit. Every row must match. The card and the filter read a gene's value
  through one function, `geneValue(g, tile)`.
- A species with no genes yet (`now` missing) matches only when no gene-based chip or gene row is set.
- "Clear" turns every chip off and removes every gene row.
- One rule in one place: `speciesMatches(s, filter, ranges)` decides a match, for the list and the tree.
- The filter is kept while the page is open; a reload starts with none.

## The list and the tree

- The list shows only matching species. Its heading says "12 of 432 species · 340 animals alive" (the matching species'
  `facts.alive` added up), so any mix of groups has its count.
- The tree keeps its shape. A circle that does not match fades to opacity 0.15; with no filter, nothing fades. "Hide
  extinct" works as now.
- A filter change redraws the list, each circle's opacity and the charts' outlines only: no tree rebuild, no picture
  built again.

## Out of scope

- Typed queries; saving filters across visits; filtering the creatures table; any change to the world.
- Grouping each creature by its own genes: an animal is counted in its species' groups (its typical member's).

## Tests that change

- **`tests/test_species_card.py`, `test_biology_groups`** (node runs `biology`): meat 0.8/grass 0.2 Carnivore; 0.2/0.8
  Herbivore; 0.5/0.5 and 0/0 Omnivore; 0.5/0.25 Omnivore (the old rule said hunter); gills 0.9/lungs 0.1 Sea; size 2 in
  range 1–8 Small, 4 Medium, 7 Large; armour 0.7 and stealth 0.6 → Armoured and Camouflaged; none → No defence; love 20
  Cares for young, 19 Leaves young.
- **`test_species_matches_by_groups`** (node runs `biology`, `geneValue`, `speciesMatches`) on four species: an alive sea
  carnivore of size 6, an alive land herbivore of size 2, an extinct sea herbivore, one with no genes.

  | Filter | Matches |
  |--------|---------|
  | Carnivore + Sea | only the first |
  | Sea | the first and the third |
  | Sea + Alive | only the first |
  | Large | only the first |
  | size from 5 (gene row) | only the first |
  | none | all four |
- **`test_group_counts`** (node runs `groupCounts`): the same species, by animals alive and by species; the extinct one is
  left out.
- **`test_the_search_reaches_list_tree_and_charts`**: `drawSpeciesList` and `fadeSpecies` call `speciesMatches(`;
  `speciesStats` calls `geneValue(`; `abilities` uses `ABILITY_AT`; the page has `id="species-find"` and
  `id="species-dash"`; no `function eats(` or `function lives(` is left.
- **`tests/test_viewer.py`**: the tests that read `eats(`/`lives(` and their old words now read `biology(` and the new
  words.

## How it is checked on the owner's world

Serve `runs/species_check` on this worktree's code and open Species in the browser pane:
- The Diet pie's Carnivore count equals the list's "animals alive" after clicking that slice.
- Pick Carnivore and Sea: every row's "What it is" says "carnivore" and "sea animal"; non-matching circles are at 0.15
  and no circle moved.
- The switch flips the pies between animals and species.
- A screenshot is sent to the owner.

## Done means

- The tests fail before the change and pass after it; every test file passes.
- The owner's world is checked as above.
- Pushed, after the owner's yes.
