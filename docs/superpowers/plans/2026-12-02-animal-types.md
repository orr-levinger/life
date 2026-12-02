# Animal types from the genes: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a creature's body is the blend of 22 animal types nearest its genes, every gene changes the look, and each
type looks like its animal.

**Architecture:**
- A new module `src/static/animal_types.js` holds the type table and the blend. It is pure numbers, with no three.js.
  - `TYPES`: each type's point on the 11 body genes, its named extra genes, and its shape numbers.
  - `weights(g)`: each type's weight for gene shares `g`.
  - `shapeOf(g)`: the blended shape numbers, after the per-gene nudges.
- `src/static/beasts.js` keeps its public functions (`beastModel`, `bodyOf`, `bodyPicture`, `speciesPicture`,
  `genesPicture`, `BEASTS`). Its `grow` builds the skin from `shapeOf(g)` instead of from genes directly.
- `genesOf` gains `big`: the size gene as a log share, 0.5 → 0 and 20 → 1. `size` stays the drawing scale.
- `TYPICAL` gains `size`.

**Tech Stack:** JavaScript (three.js), Node for the tests, Python `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-02-animal-types-design.md` (approved by the owner, 2026-12-02: "Yes").

## Global Constraints

- The world, its genes and its rules do not change. Only `src/static/animal_types.js` (new) and
  `src/static/beasts.js` change under `src/`.
- Every screen keeps calling the same public functions, with no change to its own code.
- A body builds in under 1.5 s as one coloured geometry (`tests/test_look.py`'s cheap-body test).
- One commit per task.

## Review Focus

- **A creature far from every type** (all genes at 0, or all at 1). The weights still add to 1 and the body builds.
- **Types next to each other** (raptor and big cat, T. rex and bear, sauropod and elephant). Each type's own genes
  must make it the heaviest type. Task 1 tests every type.
- **Legs.** No knee bends backward against its posture, and no foot floats. Checked in Task 3's gallery for every type.
- **A tiny or a huge creature.** Size 0.5 and size 20 both build, shown in the gallery.
- **The species card and Make** still draw: run in the browser in Task 3.

### Task 1: The types and the blend

**Files:** `src/static/animal_types.js` (new); test `tests/test_animal_types.py` (new).

**Interfaces:**
- `export const BODY_GENES = ["big", "speed", "stamina", "reserve", "armour", "strike", "stealth", "gills", "lungs",
  "meat", "grass"]`: the gene shares as `genesOf` names them.
- `export const TYPES`: an array of `{ name, point: {11 body genes}, named: {gene: value}, shape: {...} }`, 22 entries
  named as in the spec's table ("T. rex", "Raptor", …, "Bear").
- The shape numbers, each 0..1:
  - posture: `twoLegs`, `noLegs`, `sprawl`
  - legs: `legLen`, `legThick`, `heelUp`
  - body: `bodyLen`, `girth`
  - neck: `neckLen`, `neckLift`
  - head: `headLen`, `headDepth`, `snout`, `teeth`, `beak`, `ears`, `noseHorn`, `browHorns`, `frill`, `crest`, `dome`,
    `trunk`, `tusks`
  - back: `plates`, `sail`, `shell`, `studs`, `backFin`
  - tail and limbs: `tailLen`, `tailClub`, `tailSpikes`, `finUpright`, `flukeFlat`, `flippers`
  - skin: `hue`, `pattern`
- `export function weights(g) -> Array<{ name, w }>`, using the spec's rule:
  - The squared distance is taken over the 11 body genes, plus the type's named genes at half weight.
  - Each weight is `exp(−d² / SPREAD²)`, normalised to add to 1.
  - `SPREAD` is a constant set in Task 3.
- `export function shapeOf(g) -> {shape numbers}`: the weighted mix, then the spec's nudges. Every gene in `genesOf`
  moves at least one number.

- [x] Step 1: tests first, in `tests/test_animal_types.py`. They run the module in Node, as `tests/test_tilt.py` does.
  For each test creature they use `genesOf(PLAIN)` with a type's point and named genes on top, written as `share(type)`
  below.
  - `test_each_type_is_heaviest_on_its_own_genes`: for all 22 types, the top weight's name is the type's name.
  - `test_weights_add_to_one`: within 1e-9, for `share(type)` and for all-0 and all-1 genes.
  - `test_every_gene_moves_the_shape`: for each gene of `genesOf`, the value 0 and the value 1 give different
    `shapeOf` numbers.
  - `test_the_blend_is_smooth`: moving one body gene by 0.01 changes no shape number by more than 0.1.
- [x] Step 2: run `python -m unittest tests.test_animal_types`. It must FAIL, with no module.
  - Done 2026-12-02: first a test bug (its helper `share` clashed with beasts.js's `share`; renamed `typeGenes`), then
    `FAILED (failures=4)`: `ERR_MODULE_NOT_FOUND ... animal_types.js`.
- [x] Step 3: write `src/static/animal_types.js` with the 22 types' first values, from their animals' known
  proportions. Run `python -m unittest tests.test_animal_types`: it must give `OK`.
  - Done 2026-12-02: `Ran 4 tests`, `OK`. The shape numbers also carry `grey` (elephants, rhinos, sharks) and the
    spec's small marks, which the list above left out though its every-gene rule needs them: `pouch`, `eyeSide`,
    `eyeSize`, `eyeShine`, `band`, `glow`, `faceMarks`, `knobs`, `lopsided`, `veins`. `SPREAD` starts at 0.4.
- [x] Step 4: commit "Animal types and their blend". Check: `git show --stat HEAD` shows only the new module, its test
  and this plan.

### Task 2: Bodies built from the blend

**Files:** `src/static/beasts.js`; test `tests/test_look.py`.

**Interfaces:**
- Consumes `shapeOf`, `weights` and `TYPES` from Task 1.
- `genesOf(c)` gains `big`. `TYPICAL` gains `"size"`.
- `beastModel(g)` sets `group.userData.type` to the heaviest type's name. `userData.plan` and the wings of skin go.

- [x] Step 1: tests first, in `tests/test_look.py`.
  - `TestDinosaurs.test_a_hunter_a_grazer_and_a_sea_reptile` becomes `test_each_type_draws_as_itself`. For each type,
    the body of `share(type)` has `userData.type` equal to its name, and the 22 fingerprints are all different.
  - `test_every_gene_changes_the_body` gains `size: (0.5, 20)` in `SHOWN`.
  - `test_one_coloured_geometry_built_fast` builds the 22 types' bodies. Each must have one opaque mesh, at most two
    meshes, and take under 1500 ms.
- [x] Step 2: run `python -m unittest tests.test_look`. It must FAIL: no `type`, and size changes nothing.
  - Done 2026-12-02: `FAILED`, all 3: `TypeError: genesOf is not a function` (the test needs `genesOf` exported to
    build a type's genes; it is exported in Step 3).
- [x] Step 3: the change. `grow(g, cells)` reads `shapeOf(g)` for every part:
  - posture
  - legs by posture: pillar, bird-like, heel-up mammal, sprawling
  - neck, head parts, back parts, tail and fins, and skin colours

  Its skin, colour and merging are kept. Run `python -m unittest tests.test_look tests.test_animal_types` → `OK`.
  - Done 2026-12-02: `Ran 7 tests in 19.306s`, `OK`.
- [x] Step 4: commit "Bodies built from the animal types". Check: `git show --stat HEAD` shows only
  `src/static/beasts.js`, `tests/test_look.py` and this plan.

### Task 2b: Sound bodies for any genes (amended 2026-12-02; approved by the owner: "Yes")

The owner, 2026-12-02, after the first gallery: "play with the genes, change and validate that the look doesn't become
too weird, or like the eyes are disappearing because I saw this happens. We should always like make sure that the shape
is biologically sound."

**Files:** `src/static/beasts.js`; test `tests/test_look.py`.

**Interfaces:** `beastModel(g)` sets `group.userData.checks`, measured on the skeleton before the skin is meshed:
- `eyes`: how far each eye's centre lies inside the skin, as a share of the eye's radius (the most buried eye);
- `lowest`: the lowest point of the body, in the body's own units;
- `feet`: the highest foot's height when the creature has legs (0 when it has none);
- `head`: the lowest point of the head.

- [x] Step 1: tests first, in `tests/test_look.py`: `test_any_genes_make_a_sound_body`. 200 random genomes (fixed seed,
  every gene drawn across its world range), plus each type's genes, built at a coarse skin. For every body:
  - the eyes show: `checks.eyes ≤ 0.5` (no eye more than half sunk in the skin);
  - nothing below the ground: `checks.lowest ≥ −0.02`;
  - the feet stand on it: `checks.feet ≤ 0.1`;
  - the head off the ground: `checks.head ≥ 0`.
- [x] Step 2: run `python -m unittest tests.test_look` → FAIL, naming genomes that break a check.
  - Done 2026-12-02: `FAILED (failures=1)`: `222 of 222 bodies are not sound` (no body had its checks yet, so no
    single genome was named before the fix).
- [x] Step 3: the fixes in `beasts.js`:
  - eyes set on the skin's surface;
  - the shell outside the body;
  - ears set by kind (upright, or hanging flaps);
  - few teeth for a little `teeth`;
  - and whatever Step 2 names.

  Run `python -m unittest tests.test_look tests.test_animal_types` → `OK`.
  - Done 2026-12-02: also the body kept off the ground (belly, tail, fins, flippers, head, trunk), feet standing on it,
    and the lowest point read before the body is placed (it read 0 for every body before). `OK`. Over the 222 bodies:
    eyes 0.29–0.32 sunk, lowest −0.020 to 0.154, feet 0, head ≥ 0.03.
- [x] Step 4: the gallery also shows 24 random genomes. They are looked at for anything a check misses: limbs off the
  body, parts crossing, a face that does not read. The fix goes into Step 3's code, and the test is rerun.
  - Done 2026-12-02 (seed 7): every mix stands, its eyes show, its limbs are on its body; sea-and-land mixes look like
    seals. The love glow and the kin band are too strong: softened in Task 3.
- [x] Step 5: commit "Sound bodies for any genes". Check: `git show --stat HEAD` shows only `src/static/beasts.js`,
  `tests/test_look.py` and this plan.

### Task 3: Tried against the animals until each reads right

**Files:** `src/static/animal_types.js` (its numbers and `SPREAD`), `src/static/beasts.js` (amended 2026-12-02: faults
the gallery shows in the builder); a gallery page in the scratchpad (not in the repository).

- [x] Step 1: the gallery page. It is served from the scratchpad, with `/static/` pointing at this worktree's
  `src/static`. It shows the 22 types' bodies from `share(type)`, each with its name, plus a tiny and a huge creature.
- [x] Step 2: for each type, look at its animal's encyclopedia page in the browser and at its body in the gallery.
  Correct its numbers until the body shows the animal's marks: outline, posture, neck, head, horns or fins, tail.
  Write one line per type in this plan: what was changed. Rerun
  `python -m unittest tests.test_animal_types tests.test_look` → `OK` after each round.
  - Done 2026-12-02: 5 rounds; each round's tests `OK`. Pages: Tyrannosaurus, Velociraptor, Spinosaurus,
    Brachiosaurus, Ankylosaurus, Stegosaurus, Triceratops, Parasaurolophus, Pachycephalosaurus, Mosasaurus,
    Plesiosauria, Great white shark, Parrotfish, Sea turtle, American alligator, Hippopotamus, Wolf, Leopard, African
    elephant, White rhinoceros, Red deer, Brown bear.
    - The builder, for all: front legs by `neckLift` (0.65–1.25 of the hind: a stegosaur's short, a brachiosaur's tall);
      a shell its own horn-brown and drawn only above 0.25 (a little armour is studs); parts were all brightened as if
      glowing (fixed); the love glow and kin band softened.
    - T. rex: as first set. Raptor: as first set. Spinosaurus: as first set. Sauropod: as first set.
    - Ankylosaurus: legs 0.3, head 0.45 on a short neck (its head showed). Stegosaurus: legs 0.55, neck lift 0 (front low,
      hips high).
    - Triceratops: neck lift 0.25. Parasaurolophus: two legs 0.75, tail 0.85, head 0.55, crest a thick tube from snout
      back over the head (it read as an antelope's horn). Pachycephalosaurus: dome bigger in the builder.
    - Mosasaur, Plesiosaur, Shark, Grazing fish, Alligator: as first set. Sea turtle: its shell now shows (colour fix).
    - Hippo: neck lift 0.45, tusks 0.15. Wolf: teeth 0.25, snout 0.55, ears 0.45 (few teeth, not a crocodile's row).
      Big cat: teeth 0.3, head deeper 0.7, snout 0.15.
    - Elephant: neck lift 0.55, girth 0.95, legs 0.75; ears great hanging flaps (the builder). Rhino: neck lift 0.45.
      Deer: legs 0.8. Bear: neck lift 0.45, head 0.6, deeper 0.65, girth 0.75, legs 0.5, ears 0.35, teeth 0.05.
- [x] Step 3: the Make page and a species card in a half-size world on this worktree's server. Each body draws.
  Screenshot.
  - Done 2026-12-02 (port 8771, `planet_radius` 18.5, `first_creatures` 100): Make draws its body; the Species page's
    tree, list and card draw the species' body; no console error from the bodies.
- [x] Step 4: send the owner the gallery screenshots (SendUserFile). Close the browser pane and stop the server.
- [x] Step 5: commit "Animal types tried against their animals". Check: `git show --stat HEAD` shows only
  `src/static/animal_types.js`, `src/static/beasts.js` and this plan.

### Task 4: All tests, pushed

- [x] Step 1: all tests: `python scripts/run_tests.py`. Files over its 300 s limit are run alone, and that is said
  plainly. Every file must be `ok`.
  - Done 2026-12-02: `run_tests.py` stopped at its 300 s limit with 27 files `ok`; the other 37 run alone, 4 at a time:
    36 `exit 0`, `test_viewer` `exit 1`: 4 checks read the old builder's code words (`g.lungs`, the old eye and colour
    lines).
- [x] Step 1b (amended 2026-12-02, the owner: "Yes, update them"): those 4 checks in `tests/test_viewer.py` read the
  new code instead (`shapeOf` in `src/static/animal_types.js`: each gene's nudge; `grow`: the eye from `eyeSize`, the
  skin from `hue`, `pattern`, `glow`, `veins`). `python -m unittest tests.test_viewer` → `Ran 146 tests`, `OK`. Commit
  "Old body checks read the animal types": `tests/test_viewer.py` and this plan.
- [ ] Step 2: push `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`. The owner approved this push ahead of time, 2026-12-02: "after
  it's all ready, let's push".

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Each type heaviest on its genes; smooth; every gene moves the shape | `python -m unittest tests.test_animal_types` | `OK`, after a FAIL in Task 1 Step 2 |
| 2 | Bodies drawn by type; every gene, size included, changes the body; cheap | `python -m unittest tests.test_look` | `OK`, after a FAIL in Task 2 Step 2 |
| 3 | Each type looks like its animal | Task 3's gallery, one line per type in this plan | 22 lines; screenshots sent to the owner |
| 3b | Any genes make a sound body | `python -m unittest tests.test_look` (Task 2b) | `OK`, after a FAIL naming the broken genomes |
| 4 | Screens still draw | Task 3 Step 3 screenshots | Make and a species card show bodies |
| 5 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file `ok` |
| 6 | Pushed | `git log origin/master -1` | Task 3's commit |
