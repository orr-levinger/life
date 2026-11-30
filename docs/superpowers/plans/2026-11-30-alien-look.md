# Alien bodies from the genes, the same at every distance: plan

**Goal:** a body built from parts by the regular genes (octopus, jellyfish, pufferfish, eel, ray, fish in water; many
land plans), drawn in full at every distance, shown live in Make.

**Architecture:** `src/static/beasts.js` builds each body as one vertex-coloured geometry (plus a see-through one for
stealth) from `genesOf(c)`, cached by its rounded genes; `src/static/planet.js` draws all creatures by those geometries
in instanced batches (no near/far); Make, the species pictures and the drawer keep calling `bodyOf` / `bodyPicture`.

**Tech Stack:** three.js (the copy in src/static), plain JavaScript modules; tests in Python running node.

**Spec:** `docs/superpowers/specs/2026-11-30-alien-look-design.md`.

## Global Constraints

- Only the look changes: the world, its numbers and saves are untouched (`tests.test_same_world` OK).
- The planet at 600 creatures at most 10 % slower than today on this box; if not, stop and tell the owner.
- Check worlds half size except the 600-creature frame time; the pane closed after each look.

## Review Focus

Every shown gene changes the body; one geometry per body; no near/far left; frame time.

### Task 1: Today's frame time

**Files:** none (a scratch measure).

- [x] Step 1: a world of 600 creatures (radius 37, the starting rules), Live in the pane, following nobody: the mean ms
  of 300 frames at the usual zoom and at 4×, read by `performance.now()` around `paint` (a scratch snippet in the pane,
  no code change). Write both numbers in this plan.
  Done: 11.6 ms at the usual zoom (11.8, 11.5, 11.4) and 12.1 ms at 4× (12.4, 12.0, 12.0), 600 alive, following
  nobody (`learn_apart` 0 for the check world). A first run read 41 ms while the page was still settling.

### Task 2: The new body

**Files:** `src/static/beasts.js`. Tests: `tests/test_look.py` (new; node runs `src/static/beasts.js` with three).

- [x] Step 1: tests first: the six water animals of the spec come out with different part lists (octopus, jellyfish,
  pufferfish, eel, ray, fish); land bodies differ by segments, limbs, shell, head; each shown gene moved from low to high
  changes the geometry (its vertex count or positions); a body is one opaque geometry with vertex colours (and one
  see-through at most); fear and love take their share of 0.1–30; triangles per body under 6,000. Run
  `python -m unittest tests.test_look` → FAIL.
  Done: FAIL (today's body needs a page for its skins: `document is not defined`).
- [x] Step 2: the builder in `beasts.js` (from the example's parts, merged per body, colours in the vertices); `PLAIN`,
  the skins and `beastModel`'s old plan removed; `bodyOf`, `bodyPicture`, `genesPicture`, `speciesPicture`, `BEASTS.key`
  and `BEASTS.make` kept. Run `python -m unittest tests.test_look tests.test_viewer` → OK (old pins of the far bodies
  in test_viewer moved to the new facts).
  Done: OK (139). The land test first compared triangle counts, which a legged and a tentacled body share; it now
  compares outlines (height and width ÷ length, each spread over 1.3×: 1.63× and 2.4×). Three old test_viewer pins of
  the old body's wording now name the new parts. The far bodies stay until Task 3 (built by the new builder, coat white).
- [x] Step 3: commit "Alien bodies from the genes".

### Task 3: The same body at every distance

**Files:** `src/static/planet.js`, `src/static/beasts.js`. Tests: `tests/test_viewer.py`.

- [ ] Step 1: tests first: `drawBeasts` has no distance test (`NEAR`, `DOT`, `farKey`, `farGeometry` gone from both
  files); every creature goes into a batch by `look.key(c)`; picking still reads each batch's ids. Run → FAIL.
- [ ] Step 2: the change. Run `python -m unittest tests.test_viewer` → OK.
- [ ] Step 3: the frame time as in Task 1, same world: within 10 % of Task 1's at both zooms. If not, stop and tell
  the owner with both numbers. A screenshot at the usual zoom.
- [ ] Step 4: commit "The same body at every distance".

### Task 4: Every place that shows a body

**Files:** none unless a place shows a fault (then stop and ask).

- [ ] Step 1: in the pane, half-size world: Make (move speed, gills, stamina, strike: the body changes live), the
  species card, the creature drawer, the legend; a screenshot each.

### Task 5: The suite

- [ ] Step 1: `python scripts/run_tests.py` → OK, or each file past the limit run alone and said plainly.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Different animals from the genes | `python -m unittest tests.test_look` | `OK` |
| 2 | No near/far bodies | `grep -n "NEAR\|DOT\|farKey\|farGeometry\|PLAIN" src/static/beasts.js src/static/planet.js` | nothing |
| 3 | Frame time | Task 1 and Task 3 Step 3 numbers | new ≤ 1.10 × today, both zooms |
| 4 | Every place shows it | Task 4 screenshots | the new bodies in Make, card, drawer, legend |
| 5 | The world unchanged | `python -m unittest tests.test_same_world` | `OK` |
| 6 | Everything else | `python scripts/run_tests.py` (slow files alone) | every file OK |
| 7 | One commit a task | `git log --oneline -3` | the two commits named above (Tasks 2, 3) |
