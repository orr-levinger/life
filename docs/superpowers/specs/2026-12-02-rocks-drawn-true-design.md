# Rocks drawn where they block: design

## Goal (the owner, 2026-12-02)

A creature could not pass a narrow corridor between two rocks that looked wide enough: "the creature cant pass this
narrow corodor.. he should be able to". Asked whether to fix the drawing or change a world rule: "Fix the drawing".
Design approved: "yes".

## What was found

- In the world a rock is a few circles on the ground (`src/terrain.py`, `Terrain.blocked`): no creature's body enters
  one.
- The page draws each circle as a bumpy ball, a little sunk (`src/static/planet.js`, `rockGeometry` and `makeTerrain`:
  lift `-0.15 r`, every point pushed by `1 + 0.25 × noise`). Measured over 200 rock shapes (the same noise, around the
  ground ring): at the ground its edge lies between 0.59 and 1.32 of the circle's radius; for half the rocks some side
  is at 0.79 or less.
- So a rock can look up to 40% smaller than what blocks (a corridor looks open that is closed), and elsewhere bigger
  than it (a creature seems to stand inside it).

## What changes (the picture only)

- Each rock's foot is exactly its circle on the ground: the drawn rock meets the ground at the circle's radius, all the
  way round.
- Above the ground it stays bumpy, but its bumps go only inward or up: no part of it reaches past its circle.
- A short straight skirt below the ground line (local depth 0.15 of its height) keeps the foot on the curved ground.

## Approaches

- **Foot on the circle, bumps inward (chosen):** looks like a rock, and what is seen is what blocks.
- Plain round domes: true, but rocks no longer look like rocks.
- Bumps pushed only outward: a rock would look bigger than it blocks; the same mismatch, reversed.

## Out of scope

The world's rules, its rocks' circles, saves and how creatures move: unchanged. Trees, ponds and water are untouched.

## How it is checked

- A Node test (like `tests/test_look.py`) builds the rocks of a hand-made terrain with `makeTerrain` (exported for
  it) and measures every point of the drawn rock along the ball from its circle's centre: none is past the circle's
  radius, and every point at or below the ground is on it.
- On this box: a world in the page's 3D view, rocks seen side by side before and after (screenshots).

## Done means

The rocks are drawn on their circles; the test passes; all tests pass; pushed after the owner's yes.
