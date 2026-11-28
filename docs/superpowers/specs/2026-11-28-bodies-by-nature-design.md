# Bodies by nature, four body genes, small animals: design

Asked by the owner on 2026-11-28, step by step:
- On the tank: "Shouldn't we change it so that the minimum size is 1 and then energy is cubed ... because it's a
  volume?"; "I want it to be as much close as what literature about nature says. Find the numbers in nature and let's
  try to mimic it"; "I said give me accurate formulas"; on top speed: "Draw me the curve of how it slowly goes up and
  then goes down until the animal is like huge."
- On genes: a gene for "ability to store more energy" ("reptiles vs mammals"); "some gene that can add extra speed in
  a cost to something else ... rabbits are fast, but they are very vulnerable, so they can't have strong armor" ("Yeah,
  let's do this"); stamina ("cheetahs can run really fast for a short time, but dogs can run slower but for really
  long distance"); a strike for the crocodile ("the cost should be cost of living").
- On the whale: bite growing with size ("Okay, yeah").
- "Get all the changes, all the genes we talked about, create a plan for it."
- Small moving animals: "plankton, which should be random tiny creatures. They are not counted as creatures. They
  don't have brains ... they just move based on some known algorithm of squads of fish ... And same we need for the
  ground ... like nature's insects and mouse ... run away from predators at constant speed, just try to be in packs
  like nature. It should add very, very little latency to the game."
- Then: "their number count should be very similar to how fruits and grasses, like max, and they should spawn randomly
  across the map ... Maybe a bit less count"; told that nature's costs already keep big hunters off them (and a hard
  size limit would starve the whale): "Yeah, let's build all of it ... Make sure this [critters] has some look to it.
  Like it could be a very simple sphere with tiny legs like a mouse or plankton in [the sea]. Very basic geometry."

**World rule changes (the owner's, quoted above):** the body follows nature's size formulas; four new genes (Speed,
Stamina, Reserve, Strike); a bite grows with the body; small brainless animals on land and in the water.

## 1. The body by nature's formulas

Size is a creature's length; its weight is `W = size³`. A size-1 creature weighs 10 kg. Sizes go from 1 to 8 (a new
world's newcomers from 1 to 2); a world from before keeps its creatures' sizes, and its babies are held to the new range.

| What | Formula | From nature | size 1 | size 2 | size 3 |
|---|---|---|---|---|---|
| Tank | `100 × W` | fat grows with weight (Lindstedt & Boyce 1985) | 100 | 800 | 2,700 |
| Cost of living a step | `step_cost × W^0.75` | Kleiber's law | 1 × | 4.8 × | 11.8 × |
| Cost of moving per unit | `move_cost × W^0.68` | Taylor et al. 1982 (90+ species) | 1 × | 4.1 × | 9.4 × |
| Top speed | `0.8 × v(10 W) ÷ v(10)` | Hirt et al. 2017 (474 species) | 0.80 | 1.10 | 1.01 |
| Bite (most eaten a step) | `bite × W^0.7` | intake grows about as weight^0.7 | 1 | 4.3 | 10.0 |

Where `v(M) = 25.5 × M^0.26 × (1 − e^(−22 × M^−0.6))` km/h for M kg (Hirt et al. 2017, Supplementary Table 4,
running): top speed rises to a peak at size 2 (80 kg) and falls for bigger bodies (size 5: 0.74).

Moving a step at speed `v` costs `move × v × (v ÷ cruise)^sprint_power` above cruising speed, as today; cruising
speed grows with size as the top speed does (`cruise = 0.25 × top ÷ 0.8`; nature gives no measured formula for it).

## 2. Four new genes (each 0 to 1, a baby's copy changing a little, as every gene)

| Gene | Gives | Costs | Nature |
|---|---|---|---|
| **Speed** | top speed × (1 + Speed): up to 2 × | armour at most 1 − Speed | hare 70 km/h, cheetah 110 km/h: about 2 × the curve |
| **Stamina** | sprint steps in a row before it must cruise: 3 + 27 × Stamina (3 to 30); then it cruises as many steps to rest | cost of living × (1 + Stamina) | dog vs cheetah; mammals pay several times a reptile's living |
| **Reserve** | tank × (1 + Reserve): up to 2 × | moving × (1 + 0.5 × Reserve) | bears, camels, whales' blubber |
| **Strike** | in one step, a lunge of up to 3 × Strike body lengths and a bite × (1 + 2 × Strike); then 20 steps before the next strike | cost of living × (1 + 0.3 × Strike) | crocodile, snake, jaguar: the bite kills at once |

Others do not see these four genes (they are not among the genes a brain is told about another), so every brain stays
as it is; they show in how a body moves and, drawn on the body, in how it looks (Speed: longer, slimmer legs; Stamina:
a deeper chest; Reserve: a rounder body; Strike: bigger jaws).

## 3. Small animals: critters on land, plankton in water

- **What they are:** moving food, not creatures: no brain, no genes, not counted among the alive, not in the room.
  Each holds 50 energy (half a size-1 tank) and is meat.
- **How they move** (boids, the flocking rule of fish shoals and insect swarms): each step each one turns toward its
  neighbours' heading and middle (within 3 units), away from any too close (within 0.5), and straight away from any
  creature within 4 units; it moves at a constant speed: critters 0.5 a step (faster than a size-1 cruise of 0.25,
  slower than its sprint of 0.8), plankton 0.3. Critters stay on land, plankton in the water (they turn back at the
  shore).
- **Caught:** a creature that eats one within reach catches it: it stops and lies as meat, eaten by bites as a corpse
  is (the bite grows with the eater: a whale takes a shoal fast, a size-1 hunter takes 50 bites).
- **How many and where:** like grass and fruit: two knobs, "Critters at most" and "Plankton at most" (from 300 easiest
  to 10 hardest, a new world at 100 each), turned by Auto; "New critters per step" new ones appear at random spots on
  land (critters) or in water (plankton) while below the cap, the lit half getting three quarters of them as all food;
  once out, they gather into packs by the flocking rule.
- **No size limit:** any creature may eat them; nature's cost of chasing keeps big hunters off them (a 6-step sprint
  costs a size-1 hunter about 6, a size-3 about 73, for 50 of food), and a whale cruising through a shoal takes many.
- **How they look** (very basic): a critter a small brown sphere on four tiny legs, like a mouse; plankton a tiny pale
  sphere with a short tail; each kind one instanced mesh.
- **Cost on the step:** one tree of their positions and a few array sums each step, measured on a half-size world:
  under 5 % of a step.

## The arithmetic

- A size-1 creature: tank 100, living 0.1 a step at nature's cost: about 1,000 steps standing still; a size-3 croc
  (Reserve 0.8, Stamina 0.1, Strike 0.8): tank 2,700 × 1.8 = 4,860, living 0.1 × 11.8 × 1.1 × 1.24 = 1.6: about
  3,000 steps.
- A whale (size 8, Reserve 1): tank 102,400, bite 79: about 1,300 steps of eating to fill, 5,000 steps between
  meals; a plankton shoal of 20 is 1,000 energy: 13 steps of its bites.
- A hunter's day: a critter (50) is half a size-1 tank: a size-1 hunter sprinting 6 steps (about 3 energy) to catch
  one gains 50 × its meat gut × 2 (meat).

## Not in this

- Shorter names (their own choice is pending).
- Others seeing the four new genes.

## How it is proven

- Tests (small hand-made worlds, few steps): each formula at sizes 1, 2 and 3; each gene's gift and cost at 0, 0.5 and
  1; armour held to 1 − Speed; a strike's lunge and bite and its 20-step rest; a sprint stopping after its steps; a save
  from before loads (its creatures' sizes kept, the four genes 0); critters stay on land and plankton in water, keep
  together, flee a creature, and a caught one becomes still meat.
- The cost of the small animals measured on a half-size world: under 5 % of a step.
- On a half-size check world: packs of critters and shoals of plankton moving; a hunter catching one.
- The whole suite under 300 s.
