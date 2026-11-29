# Make: a live body that grows with its size and can be orbited

**Date:** 2026-11-29. **The owner's words:** "chaging size here doesnt do anything !"; "i want to be able to orbit
around the creature".

## Why (from the code)

Make shows a still picture (`genesPicture` → `bodyPicture` in `src/static/beasts.js`): the body is scaled by
`min(size, 1.4)`, so any size above 1.4 looks the same, and the camera backs off to fit whatever it draws. A still
picture cannot be orbited.

## The change (drawing only)

Make's "Its body" becomes a live three.js view (`src/static/make_view.js`, new): the body drawn at its true size
(× its size, as the world draws it) on a fixed ground ring as wide as the biggest body the world allows
(`gene.size.high`, 8 today); the camera set once to show that ring, so a size-1 body is small and a size-8 body fills
it. Drag orbits around the body, the wheel zooms (three.js `OrbitControls`, as the planet uses). Changing a gene
rebuilds the body in place; the camera stays where the owner left it. Nothing else changes: the species' and
legend's pictures stay still pictures.

## How it is proven

- A test that Make uses the live view and passes the world's largest size to it.
- A half-size check world: screenshots of Make at size 1, 4 and 8 (the body's drawn height grows with the size,
  measured from the view), and one after an orbit drag (the camera moved).
