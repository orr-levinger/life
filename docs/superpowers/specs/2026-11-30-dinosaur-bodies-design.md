# Dinosaur bodies: design

## Goal (the owner's words, 2026-11-30)

"mostly actually dinosaurs has the best kind of general shape ... sea dinosaurs, land dinosaurs, predator herbivores, and
dinosaurs with armor"; "make each gene control what would make this specific dinosaur"; then "Enough. ... Get those
shapes in, push it. I want to try it locally."

## What changes

- **The body.** `src/static/beasts.js` builds bodies with the dinosaur builder made in the local example
  (`scratchpad/spike3d/dino.js`): one smooth skin over a skeleton the genes shape, with horn, tooth, plate and shell
  parts. It replaces the alien body of `856e13e` (not pushed). The world's genes map onto it:
  meat gut → predator (two legs, big toothed head, claws); grass gut → herbivore (long neck, beak); gills → sea reptile
  (flippers, fin, long snout); lungs → standing on two legs; armour → bony studs, a shell at the top; care for kin →
  plates → a sail; fear → tail and shoulder spikes; strike → a tail club, claws; brain layers → horns; calls → a frill;
  hearing → a head crest; neurons → a dome; learning from others → wings of skin; speed → leg length; stamina → body
  length; reserve → bulk; learning speed → tail length; stealth → stripes, low; vision width → eyes forward; vision reach
  → eye size; eye pixels → feathers; love → glowing markings; mutations → knobs; mutation size → lopsided; healing →
  glowing veins; size → size. Each from its own range, smoothly.
- **Every screen that shows a body** keeps calling `bodyOf` / `bodyPicture` / `speciesPicture` (Make, the species card,
  the creature drawer, the legend): they show the new body unchanged in their code.
- **The planet.** Each creature is drawn with its species' body (built once per species from the species' typical
  member, the mean of its members' genes, as the species card already draws it), at its own size, at every distance;
  the near/far bodies go. A species whose typical genes move far enough gets its body rebuilt. All creatures of one
  species are one instanced batch.

## Measured / not measured

- A dinosaur body builds in 0.3–0.8 s (the local example, 6 random genomes; `cost.mjs`): too slow for 600 creatures each,
  fine for about 15–30 species.
- Today's planet frame: 11.6 ms at the usual zoom, 12.1 ms at 4× (600 creatures). The new frame is not measured yet;
  the plan measures it and stops if it is more than 10 % slower.

## Out of scope

The world, its genes and numbers; the far-away simplification (gone); a body per individual on the planet.

## Done means

Make, the card, the drawer and the legend show dinosaur bodies; the planet shows each species' dinosaur at every
distance within 10 % of today's frame time; the tests pass; pushed to `evolve-from-scratch` and `master`.
