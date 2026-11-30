# Training in Its Own Process, Then a Brain With Memory, Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The brains' PPO training runs in its own process (the world never waits for it); then a GRU brain with a
32-number notebook, compared with today's in two worlds.

**Architecture:**
- `src/learner.py`: `Learner.update` splits into `take_batch()` (the full stretches and lessons, as numpy) and
  `train(batch)` (the PPO passes, returning the trained slots' weights); `update()` = both, as today. Each slot gets a
  `generation` (raised at each `allocate`), carried with its batch and its weights, so weights trained for a dead
  creature never land on its slot's next one.
- `src/learner_process.py` (new): `LearnerApart`, the same methods the world calls (`act`, `record`, `watch`, `update`,
  `allocate`, `newcomer`, `baby`, `release`, `reshape`, `set_lr`, `set_gene`, `gene`, `lr`, `layers`, `brain_size`,
  `active_neurons`, `current`, `inborn`, `has_room`, `state`, `load_state`): a `Learner` in the world's process for
  choosing and bookkeeping, a worker process (`multiprocessing`, spawn) with its own `Learner` for training; queues
  carry births, deaths, edits and batches one way, trained weights (with their generations) back; `update()` sends the
  batch and takes in the weights that have arrived; `state()` waits for the worker's.
- `src/rules.py`: `learn_apart` (1, 0-1), `memory_cells` (0, 0-64). `src/evolve.py`: the learner by `learn_apart`; the
  kind "learning animals with memory" (`memory_cells` 32). Tests' small world and the recorded world: `learn_apart` 0.
- GRU (Task 4): `SHAPES` gain the GRU's weights (zero-sized use when `memory_cells` is 0); `_heads` reads the notebook;
  `act` carries each slot's notebook; a stretch keeps its first notebook; `train` replays the stretch in order
  (`tf.scan`); a baby's and a newcomer's notebook start empty; lessons are judged with an empty one.

**Tech Stack:** Python 3.12 (`multiprocessing`, unittest), TensorFlow.

**Spec:** `docs/superpowers/specs/2026-11-30-learning-process-and-gru-design.md`. Approved by the owner, 2026-11-30:
"Yes!" (to writing the spec and plan for both); to the plan, after "Babies shouldn't inherit memory?" and the answer
(they inherit the learned brain; the notebook starts empty): "Ok".

## Global Constraints

- `learn_apart` 0 gives today's world exactly (the recorded world's test); tests run with 0 except the worker's own.
- One commit per task. Tests small; suite < 300 s or each file alone, said plainly. A long run opens live graphs first.

## Review Focus

No weights land on the wrong creature (generations); a save is whole; the world never waits for training.

### Task 1: The learner's update in two halves, and generations

**Files:** `src/learner.py`. Tests: `tests/test_learner_apart.py` (new).

- [x] Step 1: tests first: `update()` equals `train(take_batch())` (same weights after, same seed); a slot's generation
  rises at `allocate`; `train` returns each trained slot's weights with the generation it trained; weights of an old
  generation are refused by `take_weights`. Run → FAIL.
  Done: FAIL (no `take_batch`, no `generation`).
- [x] Step 2: the change. Run `python -m unittest tests.test_learner_apart tests.test_learner tests.test_learning_genes
  tests.test_same_world` → OK (the recorded world unchanged).
  Done: all OK (5, 23, 11, 1) and `test_saves` 22: a save keeps each slot's generation, a learner's save of before
  loads with 0 (`_learner_generations`). Lessons are taken as arrays and judged by the watcher's value in `train`.
- [x] Step 3: commit "The learner's update in two halves".

### Task 2: The learner in its own process

**Files:** `src/learner_process.py` (new), `src/rules.py`, `src/evolve.py`, `src/saves.py`. Tests:
`tests/test_learner_apart.py`.

- [x] Step 1: tests first (a small learner, few slots): `LearnerApart` trains in its worker (a slot's weights change after
  a full stretch, within a few steps, without the world waiting); births, deaths and edits reach the worker in order; a
  baby born while its parent's weights are in flight gets the world's copy; a dead slot's late weights are dropped;
  `state()` waits and matches the worker's; `load_state` then goes on; the worker ends with the world. Run → FAIL.
  Done: FAIL (`No module named 'src.learner_process'`).
- [x] Step 2: the changes. Run `python -m unittest tests.test_learner_apart tests.test_saves tests.test_evolve_runs` → OK.
  Done: `Ran 10` (37 s: each worker test starts a real process), `22`, `22` OK, and `test_rules`. The small test world
  keeps `learn_apart` 0; `Learner.close()` ends nothing, `LearnerApart.close()` its worker; a run ends its learner.
- [x] Step 3: commit "The learner in its own process".

### Task 3: Measured

**Files:** none (scratch scripts). 

- [x] Step 1: the owner's size (radius 37, 600 creatures, seed 7), `learn_apart` 0 and 1, 128 steps after 60, twice each:
  ms a step; the time spent sending, measured.
  Done (`scratchpad/apart_speed_1130.py`, 4 cores): 0: 310.8 and 272.9 ms a step (98-114 ms in training); 1: 288.5 and
  237.3 ms (11-15 ms in the world's update: sending and taking back). About 10 % faster, not the 1.5× hoped: both
  processes' TensorFlow and numpy share the box's 4 cores, and the world's own work slowed by about 50 ms. A first try
  hung: a scratch script without a main guard is re-run by the worker (spawn); the runner (`-m src.evolve`) has one.
- [x] Step 2: a 1,000-step half-size world with `learn_apart` 1 learns: brains' weights change; steering to food against
  `learn_apart` 0 (live graphs open). Write both in the spec.
  Done (`scratchpad/apart_learns_1130.py`, 1,500 steps, a short run: no graphs): steering every 250 steps, 0: 0.024,
  0.013, 0.016, 0.015, 0.043, 0.039; 1: 0.023, 0.008, 0.006, 0.024, 0.035, 0.032; the first creatures' weights moved
  alike (15-115 in both).

### Task 3b: Split the cores (amendment, 2026-11-30; the owner: "Split the cores")

**Files:** `src/learner_process.py`. Tests: `tests/test_learner_apart.py`.

- [x] Step 1: tests first: `core_split(cores)` gives the world and the worker half each (4 → 2 and 2; 1 → 1 and 1; 10 → 5
  and 5); the worker sets TensorFlow's threads to its share before its learner, the world to its own before its local
  learner (when TensorFlow has not started yet). Run → FAIL.
  Done: FAIL (`cannot import name 'core_split'`).
- [x] Step 2: the change. Run `python -m unittest tests.test_learner_apart` → OK; Task 3 Step 1's measure again, twice
  each way; commit "Split the cores between the world and its training".
  Done: `Ran 11 tests … OK`. Measured (4 cores, `scratchpad/apart_speed_split_1130.txt`): `learn_apart` 1, 2 and 2
  threads: 240.2 and 239.6 ms a step; 0: 250.8 and 237.1 ms. No gain on this box: the world on 2 threads loses what
  training elsewhere saves. A box with more cores (the owner's Mac) is not measured.

### Task 4: A brain with memory (GRU)

**Files:** `src/learner.py`, `src/rules.py`, `src/evolve.py`, `src/viewer.html` (the kind in Start a world), `src/saves.py`.
Tests: `tests/test_memory.py` (new).

- [x] Step 1: tests first: with `memory_cells` 32 a slot's notebook changes from step to step and steers its choice (the
  same senses, two notebooks, two odds); `memory_cells` 0 acts exactly as today; a stretch replayed in order with its
  first notebook gives the odds recorded; a baby's notebook starts empty and its GRU weights are its parent's; a save
  keeps the GRU weights, a world of before loads with no memory; the kind is on Start a world. Run → FAIL.
  Done: 14 tests, 13 FAIL (no `memory`, no `notebook`, no kind "memory"); the 14th (a brain of no memory draws the
  world's dice as before) passes on today's code, as it must.
- [x] Step 2: the changes. Run `python -m unittest tests.test_memory tests.test_learner tests.test_learner_apart
  tests.test_saves tests.test_viewer` → OK.
  Done: OK (202). Also `tests.test_same_world` and every test file that makes a learner (learning genes, newcomers,
  calls, kin, place, history groups, exam): OK (91), so the recorded world is unchanged. A world of no memory keeps no
  GRU (no part, no save key); `memory_cells` is fixed when a world starts (with the planet's size: `FIXED_AT_START`).
  Needed beyond the listed files: `src/exam.py` (its learner takes the world's `memory_cells`), `src/world.py` (a
  running world keeps it), `src/learner_process.py` (the notebooks stay where the brains act; a save takes them from
  there; its test added to `tests/test_memory.py`); two old tests now name the new kind and skip the empty GRU parts.
  A half-size memory world, training apart, 400 steps: 110 alive, every one's notebook written, its exam runs, a
  resume keeps every notebook.
- [x] Step 3: commit "A brain with memory (GRU)".

### Task 5: The comparison

**Files:** none (scratch scripts and two check worlds).

- [ ] Step 1: two half-size worlds (radius 18.5, 100 first creatures, seed 1), plain and with memory, 20,000 steps each,
  live graphs open: steering to food, flees bigger, Performance, energy earned ÷ spent, ms a step, every 2,000 steps;
  a table and a chart for the owner.
- [ ] Step 2: `python scripts/run_tests.py` → OK (or each file alone, said plainly). Pushed when the owner says so.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Halves equal today | `python -m unittest tests.test_learner_apart` | `OK` |
| 2 | Today's world unchanged with 0 | `python -m unittest tests.test_same_world` | `OK` |
| 3 | Faster with 1 | Task 3 Step 1 | ms a step both ways, measured |
| 4 | It still learns | Task 3 Step 2 | weights change, steering rises |
| 5 | Memory works | `python -m unittest tests.test_memory` | `OK` |
| 6 | The comparison | Task 5 Step 1 | the table and chart |
| 7 | Everything else works | `python scripts/run_tests.py` | `OK`, or each file OK alone |

Anything not done or not proven is reported as such, first.
