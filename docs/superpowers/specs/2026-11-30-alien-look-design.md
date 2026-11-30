# Alien bodies from the genes, the same at every distance: design

## Goal (the owner's words, 2026-11-30)

- "i have many species yet they look almost the same how" → "we need more look diff".
- "first of all change this ugly distance simplified look.. they should always look the same no matter the distance;
  second i want more variety!! i want total different looks".
- "the regular genes still should be controlling the look"; "more craziness more alien like, think the distance between
  octopus, fish and dog they look totally different; use more genes to control more variety of look".
- "all gills look the same". To the local example (Make with sliders, scratch page): "Yes, write the plan".

## What is wrong today (read in `src/static/beasts.js` and `src/static/planet.js`)

- One body plan for all: a four-legged animal stretched toward a hunter or a swimmer, each gene a small sign on it.
- Farther than 15 units from the camera (`NEAR`) a creature is drawn as a plain body of its diet and water alone
  (`PLAIN`, `farGeometry`), farther than 40 (`DOT`) as a simpler one: at the usual zoom almost every creature is that.
- Fear and love are divided by 100 though their usual range is 0.1–30: a typical value shows a tenth of its sign.

## The new look

The body is built from parts, each part from the regular genes (no new gene); a gene's share is its value within its
range (fear and love by their own ranges, 0.1–30 as new ones are drawn, not by 100).

**Water animals** (gills high, lungs low), very different from each other:

| Gene picture | Animal |
|---|---|
| big brain, swims fast | octopus: a mantle over a ring of arms (as many as its limbs, at least 6) |
| big brain, hardly moves | jellyfish: a see-through bell, trailing threads (stamina), glowing spots (calls) |
| fat (reserve > 0.7) | pufferfish: a ball, spikes all round by fear |
| stamina > 0.6 | eel: a long wavy body |
| stealth > 0.5 | ray: flat and wide, a whip tail |
| otherwise | fish: long body by speed, deep by reserve, forked tail, fins; plates by armour, a sword by strike |

**Land animals**: segments 1–5 by stamina; round or slim by reserve and speed; limbs 0–8 by speed and stamina, legs
(long by speed), tentacles when it learns from others a lot; a tail; a shell by armour; spikes by fear; the head by its
brain (neurons × layers), horns and claws by strike, a jaw by the meat gut, antennae by hearing, a frill and glowing
spots by calls.

**Everywhere**: eyes 1–6 by vision width, their size by how far it sees, on stalks by eye sharpness; the coat colour as
today (hue by diet and water, bright by fear, dull by stealth, dark by armour); the markings as today (pink by love of
babies, gold by care for kin, violet by learning from others) on the frill, spots and antenna tips; dark bands on the
body by learning speed (as today); see-through by stealth; the body's size by its size. Mutation genes stay unseen, as
today.

**Kept**: the hunger ring, the followed and hovered marks, Make's orbit view, the species pictures, the low-poly
flat-shaded style. The local example is `scratchpad/spike3d/make.html` with `alien.js`; the game's code is written new in
`beasts.js` from it, to the standards.

## The same body at every distance

The planet draws every creature with its full body, at any distance. To keep that affordable each body is one
geometry with its colours in the vertices (and a second, see-through, for stealth), kept by its rounded genes (as
today's key), and all creatures sharing one are drawn as one batch (`batch()` in planet.js, as the far bodies are
today). `NEAR`, `DOT`, `PLAIN` and the far geometries go.

**Not measured yet**: today's frame time at 600 creatures and the new one. The plan measures today's first; the new
planet may be at most 10 % slower on this box, else the work stops and the owner is told.

## Out of scope

New genes; behaviour; the instinct animals' look beyond the same builder; the critters and plankton.

## How it is checked

1. Tests run the builder in node: the six water animals and the land plans come out as different shapes; moving each
   shown gene from its low to its high changes the body; one body is one opaque geometry (and one see-through part at
   most); its triangles stay under a set cap.
2. Frame time at 600 creatures, today and new, in the pane at the usual zoom and close.
3. Make, the species card, the creature drawer and the legend in the pane: the new bodies, screenshots.
4. The suite.

## Done means

Every creature on the planet has its new full body at every distance; Make's sliders change it live; species with
different genes look different; frame time within 10 % of today's; the suite passes.
