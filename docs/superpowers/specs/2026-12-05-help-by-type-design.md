# Auto helps every type of creature that is getting rare

## The goal, in the owner's words (2026-12-05)

After the check at step 402,250 of the Mac's world (0 carnivores, the meat gut shrinking): "when the number of
predators goes below maybe 10% of the creatures, we should increase the number of critters and the number of energy per
critter, like we do with fruits." Then: "auto should count specific creature types and tune the hardness based on
types ... I want to create nudges for every type that we have in the game. The auto mode needs to become much more
dynamic and complex and help us maintain diversity of creature types." And: "whenever a type is under 10%, we increase
the nudge that can help it specifically more than the other regular auto upgrades." "In case we need to add more stuff
in the world, like more type of food ... make sure we have all the necessary things." A predator: "Meat gut 70,
herbivore [gut] 30" (the genes). The map of types and their help, approved: "Yes".

## The world's rule changes (each one line)

1. Auto counts each type every look; a type under 10 % of the creatures gets its help raised 2 % on top of Auto's own
   nudge; a type at 10 % or more has its help fall 2 % back toward none.
2. Each food kind has its own help: grass, fruit, algae, critters, plankton, treetop fruit, seeds. A help multiplies
   how many of that kind there can be and how much energy a new one holds.
3. A critter's and a plankton's energy is × its kind's help (today a fixed 50).
4. Armour's, stealth's and sprinting's costs are ÷ their type's help.
5. New food: **treetop fruit**, dropped by trees as fruit is, reachable (and seen) only by a large body.
6. New food: **seeds**, near rocks on land, reachable (and seen) only by a small body.
7. The types are counted by the genes (the owner's predator rule), and the Species page's groups use the same rule:
   carnivore = meat gut ≥ 0.7 and grass gut ≤ 0.3; herbivore = grass gut ≥ 0.7 and meat gut ≤ 0.3; omnivore = the
   rest. Sea animal = gills ≥ 0.7 and lungs ≤ 0.3; land animal = lungs ≥ 0.7 and gills ≤ 0.3; amphibious = the rest.
   (Today the page compares shares: meat ÷ (meat + grass) ≥ 0.7.)

## What there is today (read from the code, 2026-12-05)

- Auto (`src/dial.py` `Dial.review`), every `auto_every` (500) steps: from the number alive and its trend, it moves
  every knob together by `auto_nudge` (2 %), harder or easier: grass per patch, energy per food (all plants), lifespan,
  new food per step, fruit a tree drops, fruit at most (fruit and algae share it), critters at most, plankton at most, and
  every cost. It never looks at types.
- The types exist only on the page: `biology(g, ranges)` in `src/viewer.html` (diet, home, size by thirds of the world's
  size range, defences: armour, stealth, speed ≥ 0.6).
- A critter's or plankton's energy is the fixed rule `critter_energy` (50); plants' energy is the knob `food_energy`.
- Nothing helps one size: every cost scales with the body; speed has no cost of its own (it caps armour).

## The design

### One place for the types
`src/groups.py` `groups(genes, size_range) -> {"diet", "home", "size", "defences"}` with the rules above (size: thirds
of the world's `gene.size.low`-`high`; defences: armour, stealth, speed ≥ 0.6, "no defence" when none). The species
book stores each species' groups (from its typical member) at each look, and the page reads them instead of computing
them (`biology` keeps only the page's words for parenting, or reads that from the book too); one rule, in Python.

### The helps (Auto's, kept with Auto in a save)
- One help per lever, each a number from 1 (no help) to `help_most` (4): `grass`, `fruit`, `algae`, `critters`,
  `plankton`, `treetop`, `seeds`, `armour`, `stealth`, `sprint`.
- Each type's levers:

| Type | Its levers |
|---|---|
| carnivore | critters, plankton |
| herbivore | grass, fruit, algae |
| omnivore | the carnivore's and the herbivore's, at half the step |
| land animal | grass, fruit, critters |
| sea animal | algae, plankton |
| amphibious | the land's and the sea's, at half the step |
| large | treetop |
| small | seeds |
| medium | treetop and seeds, at half the step |
| armoured | armour |
| camouflaged | stealth |
| fast runner | sprint |

- At each Auto look (with `dial.review`, only in Auto): each type's share of the creatures is counted; for a type under
  `help_below` (0.10) each of its levers is × (1 + `help_step`) (0.02; half for a mixed type); for a type at or above
  it, ÷ (1 + `help_step`), never below 1. A lever shared by two types takes the larger push: it rises if any of its types
  is short. Held within 1 to `help_most`.
- What a help does in the world:
  - a food kind's help × how many there can be of it (grass: grass per patch; fruit, algae, treetop fruit, seeds: their
    cap, each from fruit at most; critters, plankton: their caps) and × a new one's energy (plants and the new foods:
    energy per food; critters and plankton: `critter_energy`);
  - armour, stealth: the cost ÷ the help; sprint: `sprint_power` ÷ the help.
- The helps are not knobs of the difficulty: `difficulty` does not count them; Auto's own nudges are unchanged.
- In Manual the helps stay where they are.

### The two new foods
- **Treetop fruit:** each tree drops one now and then, like fruit (`fruit_rate`, more in the light), on its crown; at
  most a quarter of fruit at most (× its help). A creature reaches it only if large (top third of the world's size
  range); a smaller one does not see it (it is out of its reach, like a giraffe's leaves) and cannot eat it.
- **Seeds:** grow near rocks on land, at the fruit rate per rock, at most a quarter of fruit at most (× help). Only a
  small body (bottom third) reaches and sees them.
- Both are plants: a bite × the grass gut; their energy is energy per food × their help.
- Drawn on the page: treetop fruit in the tree's crown, seeds as small dots by the rocks.

### The arithmetic (the Mac's world, step 402,250, measured from S3)
- A life is ~720 steps; Auto looks every 500 steps. A help from 1 to 2 takes 35 looks (17,500 steps, ~24 lifetimes); to
  4 (the most) 70 looks (35,000 steps).
- Carnivores today 0 %, so critters' and plankton's help rises from the first look. A critter at help 2.5 holds 125
  energy: a meat gut of 0.1 gets 12.5 from one, a fruit's worth; at help 4 (200 energy) it gets 20. The meat gut's bill
  at 0.1 is ~1 energy per 1,000 steps.
- Today sizes are 525 of 528 at size 1 (bottom third: small 99 %), so seeds' help stays at 1 and large's (0 %) rises:
  treetop fruit grows richer with nobody able to reach it until a line grows big.
- Plants' help: herbivores are ~100 % today, so it stays at 1.
- The check that could prove it wrong: after ~35,000 steps with critters' help near 4, critter and plankton bites still
  under 1 % and the meat gut still shrinking.

### The running world
- An old save: every help starts at 1; no treetop fruit or seeds yet (they grow); its food gets the new kinds' marks
  (none of them).
- The Species page's diet and home labels change by rule 7: a species called carnivore by shares may become omnivore.

### Where it is seen (every screen that lists Auto's knobs)
- Live, under Auto's knobs: "Help by type", each lever's help (× 1.00 to × 4.00) and which type is short.
- Each chart row (`scoreboard`): each help and each type's share, so History charts them.
- Rules page: `help_below`, `help_step`, `help_most`, and each new food's quarter.

## Out of scope

- Size helps other than the two foods; new senses for food size; the corpse rule.

## How it is checked

- `tests/test_groups.py`: each type's thresholds, including the edges (0.7 and 0.3).
- `tests/test_dial.py` (help): a world of only herbivores raises critters' and plankton's help by 2 % per look, never
  past 4, and lets grass's fall back to 1; a mixed type moves half; Manual leaves them.
- `tests/test_world.py` (or the food tests): a critter's energy and the caps × help; armour's cost ÷ help.
- New foods: a small creature cannot see or eat treetop fruit, a large one can; seeds the other way round; both grow
  where they should.
- `tests/test_saves.py`: an old save loads with helps 1 and no new food.
- The page: the Live box and the chart rows list every help.
- A small world (half size, half creatures): helps move on a world with no carnivores; treetop fruit and seeds drawn.
  A screenshot.

## Done means

- Every test fails before and passes after; every test file passes; the small world shown; pushed after the owner's
  yes; then the Mac's world updated by the owner (Update code) and watched from S3.
