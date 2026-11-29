# Make: what a creature costs and can do

**Date:** 2026-11-29. **The owner's words:** "In the make page, when I play with genes, add a table that shows me how
much a step in the world will cost for each action. Cost of living, cost of moving, cost of attacking ... I want to see
also how all its metrics changes based on those genes ... the make page should be more informative."

## The table (beside the body, redrawn as a slider moves)

**What a step costs, on land and in water** (the world's own prices now, from the running world's rules):

- living, as its parts: the body (weight^0.75), stamina, strike, stealth, armour, guts, gills and lungs, then eyes
  (seeing), ears (hearing), brain (neurons), eye sharpness (pixels); each in energy a step and as a share of the total;
- moving: one step at cruising speed, one step at top speed (a sprint);
- attacking: one attack (hit or miss), and what its hit takes (a plain hit and a strike);
- eating at nothing.

**What it can do:** its tank, how many steps a full tank lasts standing still (on land, in water), cruising and top
speed, sprint steps before it tires, its bite, its strike's lunge, how far it sees and hears.

## One place for the numbers

`src/creature.py` gets `living_parts(world)`: the parts of a step's living cost, the same multiplication the world charges
(`apply_action` charges their total, so the table can never differ from the world). A new module `src/price.py` builds a
creature from Make's genes and the running world's rules and returns the table's numbers. The viewer answers
`POST /price` with them. Nothing in the world changes (the recording `tests/test_same_world.py` stays OK).

## How it is proven

- A test: for a creature with every gene set, the table's living total equals what the world takes from it in one
  step (on land and in water); its moving and attack numbers equal what one move and one attack take.
- A page test: Make asks `/price` when a gene moves and draws the table.
- A half-size check world: Make with a small grazer and a big hunter side by side (screenshots).
