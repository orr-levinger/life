# The Species page as one dashboard of all creation

**Date:** 2026-11-29. **The owner's words:** "This entire species page needs a lot of work ... I want, when clicking a
species, to also see a table below the tree of all the creatures. Clicking one of them, I can jump into it, follow it.
I can click it and open a drawer and see its specific information. The species should be one dashboard where I can
manage and see all the existing living creatures and their tree and their stats, and each species should show like a
graph of its growth and falls ... Think as if you were God." On the tree: "too small and uselses ... i should be able
to zoom and move around the tree". On the mockup: "Where is the image of a creature of a species? When I click it, I
should see its image." Then: "build it locally start it i want to see it".

## The page (as the mockup, with the pictures)

1. **World totals:** alive, species alive, species ever, extinct, deepest generation.
2. **The tree of life**, in a tall box: the wheel or −/+ zoom, a drag moves it, Fit shows it all; each circle holds its
   species' body (as today). Beside it **the species list**: body, name, alive now, a small line of its numbers over
   its last 20 chart points, what it eats; sortable; a click picks the species.
3. **The picked species:** its typical body, big, orbitable (Make's live view); its name, parent, when it began (and
   ended); a chart of how many of it were alive at each chart point since it began; its facts (as today's card);
   Copy to Make.
4. **Its living creatures:** a table (id, size, energy, age of its lifespan, generation, living babies, what it is doing),
   sortable, with a box to find one by id. A click opens its drawer.
5. **A creature's drawer:** its own body (from its own genes, orbitable); Follow in Live (Live opens inside the world,
   following it); Copy to Make; its energy, age and lifespan, what it is doing, its parent and living babies, energy
   eaten, earned and spent over its life, its body genes, its mind (layers, neurons, fear, love, learning), where it
   lives.

## What the world writes

The page today knows each creature only while it is watched. The world now also writes `alive.json` every
`alive_seconds` (a new rule, 3 s): each living creature's id, species, parent, generation, position, energy share, age,
lifespan, what it is doing, eaten/earned/spent, steps in water, and every gene (as the view sends them). The viewer
serves it at `/alive?run=…`. Nothing in the world changes (the recording `tests/test_same_world.py` stays OK).

## How it is proven

- Tests: `alive.json` holds every living creature with its genes and its species; the viewer serves it; the page has
  the dashboard's parts (tree zoom, species list, species chart, creatures table, drawer with Follow and Copy).
- The cost of writing `alive.json` measured on a full-size world (600 creatures): under 2 % of the step time.
- A half-size check world, left running for the owner: screenshots of each part.
