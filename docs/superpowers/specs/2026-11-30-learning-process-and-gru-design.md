# Training in its own process, then a brain with memory (GRU)

**Date:** 2026-11-30. **The owner's words:** "could we run the game and the simulation in one process and do the learning
and training of the RNN in another process so we can parallelize it, and then the weight may be updated out of sync or
later, but at least it will improve performance?"; "I want to check it with GRU and see what it does"; to "build the
separate learning process first, then the GRU on top of it": "Yes!".

## Measured (before)

`scratchpad/teach_parts_1130.py`, the owner's size (radius 37, 600 creatures, 128 steps after 60): **243 ms a step**;
the brains' training (`Learner.update`, PPO) **87 ms (36 %)**; the rest of learning's bookkeeping 14 ms; senses about
19 %, moving and eating 17 %, choosing 10 % (`scratchpad/step_parts_1128.py`: 265 ms, learning 49 %).

## Part 1: training in its own process

- **Two processes.** The world's process steps the world and chooses with its copy of every brain (as today). A learner
  process holds the brains' training: their optimizer state and the PPO update.
- **What goes where.** Each step the world records, as today. When a creature's 64-step stretch is full, the world sends
  it (and the lessons it watched) to the learner; the learner trains that creature's brain and sends its new weights
  back. The world takes in whatever new weights have arrived at the start of each step and never waits for them.
- **Births and changes go both ways in order.** A newcomer's or a baby's brain is made in the world's process (a baby
  copies its parent's brain as the world has it then) and sent to the learner with a fresh optimizer; a death frees the
  slot in both; the owner's edits (learning speed, the learning genes, a brain's size) are sent too.
- **Stale weights.** A creature may act a few steps on weights before its newest training. Each step already records the
  odds it chose with; PPO's ratio to them and its caution (clip) correct for a few steps' lag.
- **Saves.** A save asks the learner for its state and waits for it (every brain's weights, optimizer and step counts
  as today): a save is whole.
- **One process, as today, when asked.** A rule `learn_apart` (1: the learner in its own process; 0: in the world's
  process, every step in order). New worlds: 1. Tests and the recorded world: 0, so the same seed still gives the same
  world. With 1 the same seed gives a world that differs by when weights land.
- **Check:** at the owner's size, 0 against 1, the same seed: ms a step (expected about 160 against 243; the cost of
  sending is measured, not guessed); a 1,000-step world with 1 learns (its brains' weights change, steering to food
  rises as with 0).

**Measured after (Task 3, 4 cores):** 0: 311 and 273 ms a step; 1: 289 and 237 ms (the world's update 11-15 ms, was
98-114): about 10 % faster, the two processes sharing 4 cores. It learns alike (steering 0.02 → 0.03-0.04 in 1,500
steps both ways).

## Part 2: a brain with memory (GRU), to compare

- **The notebook.** A brain may carry 32 numbers from one step to the next (`memory_cells`, a rule: 0 none, as today;
  32 a GRU). Each step its brain reads its senses and its notebook, chooses, and writes the next notebook through a GRU
  (an update gate: how much to keep; a reset gate: how much the old note matters). What to write is learned by PPO,
  replaying each 64-step stretch in order with the notebook it had at the stretch's start.
- **A new kind of world.** "Learning animals with memory" in Start a world: a learning world with `memory_cells` 32.
- **Babies and newcomers.** A baby copies its parent's GRU weights (the skill of remembering) and starts with an empty
  notebook (no memories); a newcomer as its brain (random, or borrowed: the model's GRU weights, an empty notebook). A
  lesson from another's step is judged with an empty notebook (the watcher cannot know the actor's).
- **Cost (to measure).** A 32-cell GRU adds 3 × (201 + 32) × 32 ≈ 22,000 weights a brain; choosing about twice its work
  (10 % of a step today → about 20 %); training 2-3 × (in order, not all steps at once): in the learner's process.
- **The check.** Two half-size worlds (radius 18.5, 100 first creatures), the same seed, 20,000 steps each, plain and
  with memory: steering to food, flees bigger, Performance, energy earned ÷ spent, ms a step; live graphs open while
  they run.

## Out of scope

LSTM; memory for instinct animals; the map memory; changing the senses.

## Done means

Part 1: the two processes run a world that learns; a save resumes; `learn_apart` 0 gives today's world exactly (the
recorded world); ms a step measured both ways. Part 2: a world with memory runs, saves and resumes, its brains carry a
notebook; the comparison measured and shown; the whole test suite passes.
