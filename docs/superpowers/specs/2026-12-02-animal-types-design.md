# Animal types from the genes: design

## Goal (the owner, 2026-12-02)

"I'm still not satisfied with the way the dinosaurs look. They all look kind of the same still. Some genes still don't
change anything. Herbivores looks like carnivores. Sometimes the legs are like looking super weird. ... whoever have the
genes of T-Rex should look like a T-Rex. Whoever have the genes of a marine predator dinosaur should look like the types.
... Something that resemble alligator characters should look like alligator. Big dinosaurs usually have like huge necks
and bodies."

Then: "get more types that our genes should be able to mimic. It doesn't have to all be dinosaurs. We can have some
mammals. We can have some fish. ... use existing dinosaurs as reference, look at their images, and match the genes to
match this, and show me images of each type. And after it's all ready, let's push, and I will then play with the genes
and see how it affects them. Every gene should have an effect on the look. Some big, some bit more small, but that's the
rules." Approach 1 (types blended by genes) chosen: "ok try it".

## What is wrong today (read in `src/static/beasts.js`)

- The size gene shapes nothing: `genesOf` sets `size: 1`, and a species' typical member has no size (`TYPICAL` lacks
  it). A big creature is a bigger copy, never a giant with a long neck.
- Many shape parts hang on brain genes: tail length on learning speed, horns on brain layers, a frill on calls, a crest
  on hearing, feathers on eye pixels, wings of skin on learning from others. A grazer with a deep brain grows horns and a
  hunter's tail.
- Two legs come mostly from lungs: a lung-heavy grazer stands like a T. rex.
- Leg joints are fixed offsets the speed gene stretches: long thin legs bend oddly.

## The design

**Types.** A table of animal types, each with:
- its *defining genes*: the gene values that make it (below), as 0..1 shares the way `genesOf` gives them (size as a
  share of its range on a log scale: 0.5 → 0, 20 → 1);
- its *body*: one set of shape numbers that describe the whole animal: posture (four legs, two legs, no legs), leg
  length and thickness and where the knee bends, body length and girth, neck length and lift, head length and depth,
  snout (short, long and narrow like a crocodile's), teeth, beak, ears, nose horn, brow horns, frill, crest, dome,
  plates, sail, shell, studs, tail length, tail club, tail spikes, tail fin (fish: upright; whale-like: flat), back fin,
  flippers, trunk, tusks, skin colours and pattern.

**Blending.** For a creature's genes, each type gets a weight from how near the creature is to its defining genes (only
the genes that type defines count); the nearest types weigh most and the weights add to 1. The creature's shape numbers
are the weighted mix of the types' shape numbers. Moving a gene slides the body smoothly from one type toward the next;
a creature on a type's defining genes looks like that type.

**Every gene has an effect.** After the blend, each gene nudges the body:
- big (the body genes): size, speed, stamina, reserve, armour, strike, stealth, gills, lungs, meat gut, grass gut;
- small (brain and family genes): neurons (a bigger skull), brain layers (brow ridges), hearing (ear size), calls
  (a throat pouch), vision width (eyes on the sides → forward), vision reach (eye size), eye pixels (eye shine), kin (a
  colour band), fear (small back spikes), love (glowing markings), learning from others (face markings), learning speed
  (tail length, a little), mutations (knobs), mutation size (lopsided), healing (glowing veins).

**The types and their defining genes** (the numbers are set by trying, against reference pictures, in the plan):

| Group | Type | Defining genes |
|---|---|---|
| Dinosaurs | T. rex | meat, big, strike, slow |
| | Raptor | meat, small, fast, stealth |
| | Spinosaurus | meat, some gills, big |
| | Sauropod | grass, huge, reserve |
| | Ankylosaurus | grass, high armour, strike (tail club) |
| | Stegosaurus | grass, armour, fear (tail spikes) |
| | Triceratops | grass, strike (horns), some armour |
| | Parasaurolophus | grass, calls (head crest), fast |
| | Pachycephalosaurus | grass, many neurons (dome head) |
| Sea | Mosasaur | gills, meat, big |
| | Plesiosaur | gills, meat, vision reach (long neck) |
| | Shark | gills, meat, fast |
| | Grazing fish | gills, grass, small |
| | Sea turtle | gills, armour, grass |
| Shore | Alligator | meat, some gills, stealth, armour, slow |
| | Hippo | grass, some gills, big, reserve |
| Mammals | Wolf | meat, kin (pack), stamina |
| | Big cat | meat, stealth, speed |
| | Elephant | grass, huge, hearing (big ears), love |
| | Rhino | grass, armour, strike (nose horn) |
| | Deer | grass, fast, fear, hearing |
| | Bear | meat and grass, big, reserve |

**Legs that look right.** Each posture has its own leg: a pillar (sauropod, elephant), a bird-like hind leg (two-legged
hunters), a mammal's leg with its heel up (wolf, cat, deer), a sprawling leg (alligator); the knee and ankle follow the
posture, not a fixed offset.

**Where it shows.** Every screen that draws a body keeps calling `bodyOf`, `bodyPicture`, `speciesPicture` and the
planet's `BEASTS` (Make, the species card, the creature drawer, the legend, the planet): they show the new bodies with no
change to their code. A species' typical member now carries its size.

## Calls made in writing this (for the owner to check)

- **Each type is a full point on the 11 body genes** (size, speed, stamina, reserve, armour, strike, stealth, gills,
  lungs, meat gut, grass gut), its defining genes set and the others at the values that animal has (a raptor on two
  legs and small, a big cat on four and middling): two types never share one point. The brain and family genes count
  only for the types that name them (stegosaurus fear, deer fear and hearing, parasaurolophus calls, pachycephalosaurus
  neurons, elephant hearing and love, wolf kin, plesiosaur vision reach), at half the weight of a body gene.
- **Size shapes and scales.** The body keeps being drawn at the creature's own size (the planet, the pictures), as the
  world sizes it; the size gene now also shapes it (a giant's thick legs, long neck). A species' typical member carries
  its size (`species.json` holds it already; the live typical member adds it).
- **The test creature** for a type: `PLAIN` (today's test creature) with the type's point and named genes on top.
- **Old parts go:** the wings of skin (learning from others now makes face markings), and the hunter/grazer/sea check;
  `userData.plan` becomes `userData.type`, the heaviest type's name.
- **Reference pictures** are looked at in the browser (encyclopedia pages), nothing downloaded; the owner gets
  screenshots of the gallery.

## Approaches

1. **Types blended by genes (chosen).** Each type a whole body; genes pick the mix. A creature on a type's genes looks
   like it, and bodies between types are smooth mixes.
2. Retune one gene to one body part (today's way): simpler, but a T. rex's genes make a T. rex only by luck.
3. Snap to the nearest type, then tweak: a species would jump from one look to another when its genes cross a line.

## Out of scope

The world, its genes and rules; how creatures move or what they sense; the planet's drawing besides the bodies (one
body per species, as today).

## How it is checked

- A Node test (`tests/test_look.py`): each type's defining genes give a body whose heaviest type is that type; every
  gene, low against high, changes the body (size included); a body still builds in under 1.5 s, one coloured geometry.
- A gallery (a page in the scratchpad, from `src/static`): every type's body beside a reference picture, tried and
  corrected until each reads as its animal; the images are sent to the owner.
- All tests: `python scripts/run_tests.py`.

## Done means

Each of the 22 types looks like its animal on its defining genes; every gene changes the look; the images are shown to
the owner; the tests pass; pushed to `evolve-from-scratch` and `master` (the owner: "after it's all ready, let's push").
