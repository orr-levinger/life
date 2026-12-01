# Smaller saves, fewer old saves in S3: plan

**Goal:** a save keeps only the living creatures' brains, at `float32`; S3 keeps a world's last 20,000 steps of saves
and one in each 10,000 steps before.

**Architecture:**
- `src/learner.py` keeps every inborn copy at `float32`: `allocate`, `reshape` and `load_state` round it (a private
  `_float32(weights) -> NetWeights`, its weight parts as `float32`, its `size` as it is); `state()` makes a free slot's
  inborn zeros as `float32`, so the stack stays `float32`. (Amended 2026-12-01: a newcomer's inborn copy was double
  precision, so writing it at `float32` would have changed a resumed world; the owner chose to keep it at `float32` from
  birth: "1".)
- `src/saves.py` writes only the used slots' rows of the per-slot brain arrays (`params.`, `m.`, `v.`, `inborn.`,
  `memory`), with `learner.used` (their slot numbers). On load it puts each row back in its slot and leaves the free
  slots at zero. A save without `learner.used` (of before) is read as it is.
- `src/upload.py`: after the uploader lists a world's saves in S3, it removes the old ones the thinning rule drops.

**Tech Stack:** Python, numpy, the `aws` tool. Tests: `unittest`, small hand-made worlds, the fake `aws`.

**Spec:** `docs/superpowers/specs/2026-12-01-smaller-saves-design.md` (approved by the owner, 2026-12-01: "Go").

## Global Constraints

- A loaded world goes on exactly as the saving world would. The world's rules do not change.
- A world's newest save is never removed from S3. A failed list removes nothing.
- One commit per task.

## Review Focus

Every used slot's numbers come back exactly, in their own slot. A free slot is never read before `allocate` fills it.

### Task 1: A save keeps only the living brains, at float32

**Files:** `src/learner.py`, `src/saves.py`; tests `tests/test_saves.py`.

**Interfaces:** `save_world` (as today), plus two private functions in `src/saves.py`:
- `_used_only(state) -> state`, at save;
- `_every_slot(arrays)`, at load.

The 1-D per-slot arrays (`t`, `lr`, `generation`, the learning genes, `free`, `has_inborn`, `size`, `inborn_size`) stay
whole: they are small, and `generation` counts a slot's creatures even while it is free.

- [x] Step 1: tests first, in `tests/test_saves.py`:
  - (a) `test_learners_keep_what_they_learned` changes its expectation. Every used slot's arrays are equal after the
    load; the freed slot's rows are zero; the 1-D arrays are equal whole.
  - (b) New: the save file's `learner.params.w1` has as many rows as living learners. Its `learner.inborn.w1` is
    `float32`. It has `learner.used`.
  - (c) New: a save written the old way (every slot, no `learner.used`) loads, and its state equals the saved one.
  - (d) `test_a_resumed_world_goes_on_as_the_old_one_did` is kept as it is.
  - (e) New: a newcomer's `learner.inborn(slot)` weight parts are `float32`, and so are those of a baby of inherit
    "inborn" whose weights changed; a learning-inborn world saved, loaded and stepped on equals the saving world stepped
    on (its creatures' brains and the learner's state).
  - Run `python -m unittest tests.test_saves` → FAIL ((a) and (b): the free slot's old numbers are still there, and
    the save holds 600 rows of `float64` inborn; (e): the inborn copies are `float64`).
  - Done 2026-12-01: FAIL, 3 tests: (b) `600 != 11`; (e) `dtype('float64') != float32`; (a) `params.w1` of the freed
    slot not zero.
- [x] Step 2: the change. Run `python -m unittest tests.test_saves tests.test_learner tests.test_learner_apart` → OK.
  - Done 2026-12-01: `Ran 59 tests in 247.753s`, `OK`.
- [x] Step 3: measure. A half-size world (`planet_radius` 18.5, `first_creatures` 100) run 1,000 steps with
  `python -m src.evolve`, once on the code before (`git archive` of the commit before this task, unpacked in the
  scratchpad) and once after, same seed. Record both save sizes (`ls -la`). The new one must be at least a third smaller.
  - Done 2026-12-01, and it failed: 46,652,699 → 33,929,045 bytes (27% smaller). The half-size world at step 1,000 had
    almost no slot of a dead creature; its never-used slots were zeros, already packed to nearly nothing.
  - Amended (the owner, 2026-12-01: "1"): measured instead on the owner's real save
    (`runs/frame_check/20261130-221629-2-learning/saves/step-0003000.npz`, 463 living), loaded and saved again with the
    new code: 150,276,874 → 133,520,517 bytes (11% smaller; by part: inborn 64.7 → 48.0 MB, params 48.1 → 48.1 MB,
    m and v 37.2 → 37.0 MB). Its 137 free slots had never held a creature, and the `float64` inborn copies were mostly
    `float32` numbers whose extra digits were zeros, so they packed well already. The spec's 85 MB estimate was wrong.
  - The owner kept the change ("Yes", 2026-12-01) with the measured 11%; the large saving is Task 2's thinning.
- [x] Step 4: commit "Saves keep only the living brains, at float32". Check: `git show --stat HEAD` shows only
  `src/learner.py`, `src/saves.py`, `tests/test_saves.py` and this plan.

### Task 2: S3 keeps fewer old saves

**Files:** `src/upload.py`; tests `tests/test_upload.py`, `tests/fake_aws.py` (the fake learns `rm` of one file).

**Interfaces:**
- `kept(steps) -> Set[int]`, in `src/upload.py`: every step within `RECENT` (20,000) of the newest, and the first step
  of each `OLD_EVERY` (10,000) block before that. A pure function.
- `S3.remove_file(key) -> bool`.
- In `Uploader._trim`, after S3's list: each listed step not in `kept` is removed from S3 and from the list.

- [x] Step 1: tests first:
  - (a) `kept` of 2,000 to 60,000 (every 2,000) gives 2,000, 10,000, 20,000, 30,000, 40,000 and 42,000 to 60,000
    (2,000: the first save of the first 10,000 steps; amended 2026-12-01, the owner: "Ok").
  - (b) `kept` of saves at 250-step spacing keeps the first of each 10,000 block (e.g. 250 when there is no 0).
  - (c) A world with only recent saves loses none.
  - (d) The uploader with the fake `aws` holding 2,000 to 60,000 leaves S3 with (a)'s steps, and `in_s3` says so.
  - (e) A failed list removes nothing.
  - Run `python -m unittest tests.test_upload` → FAIL (no `kept`).
  - Done 2026-12-01: `FAILED (failures=1, errors=3)`: `cannot import name 'kept'` (3), and S3 kept every save (d).
- [x] Step 2: the change. Run `python -m unittest tests.test_upload tests.test_viewer` → OK.
  - Done 2026-12-01: `Ran 162 tests`, `OK`.
- [x] Step 3: all tests: `python scripts/run_tests.py`; the files over its 300 s limit are run alone and said plainly.
  - Done 2026-12-01: `run_tests.py` stopped at its 300 s limit with 28 files `ok`; the other 35 were run alone, 4 at
    a time: all 35 `ok`. Over the limit alone: `test_evolve_runs` 327 s (`test_evolve` 280 s, `test_learner` 242 s).
- [x] Step 4: commit "S3 keeps fewer old saves". Check: `git show --stat HEAD` shows only `src/upload.py`,
  `tests/test_upload.py`, `tests/fake_aws.py` and this plan.

### Task 3: Pushed

- [ ] Step 1: ask the owner. On their yes, push `HEAD:evolve-from-scratch` and `HEAD:master`, after
  `git merge-base --is-ancestor origin/<branch> HEAD` for each. This push carries the S3 plan's four commits too.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | Saves keep living brains, float32, load exactly | `python -m unittest tests.test_saves` | `OK` |
| 2 | Smaller | Task 1 Step 3 sizes (amended, the owner's "Yes") | the real save smaller (measured: 11%) |
| 3 | Thinning | `python -m unittest tests.test_upload` | `OK` |
| 4 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file OK |
| 5 | Pushed (after the owner's yes) | `git log origin/master -1` | this plan's last commit |
