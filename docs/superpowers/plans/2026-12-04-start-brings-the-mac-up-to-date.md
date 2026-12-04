# `./start` brings the computer up to today's code by itself: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** `./start` sets up `.venv` when missing, installs changed packages and converts old worlds, every time, before
the page; a failure stops it with a plain message.

**Architecture:** the bash scripts `start` and `setup`.
- `start`, in order:
  1. no `.venv/bin/activate`: `./setup || stop`;
  2. `source .venv/bin/activate`;
  3. `cmp -s requirements.txt .venv/requirements.txt` fails: `python -m pip install -r requirements.txt && cp
     requirements.txt .venv/requirements.txt || stop`;
  4. `mkdir -p runs && python -m src.convert_to_db --runs runs || stop`;
  5. the page, as today.
- `stop` prints "start stopped: <what failed>" and exits 1.
- `setup` copies `requirements.txt` to `.venv/requirements.txt` after its install.
- `src/convert_to_db.py`: only its module note changes (start runs it every time). `README.md`: the `./start` row.

**Tech Stack:** bash; Python `unittest` with stand-in commands (`tests/test_scripts.py`).

**Spec:** `docs/superpowers/specs/2026-12-04-start-brings-the-mac-up-to-date-design.md`. The owner, 2026-12-04: "Fix it
asap! Start should always migrate the local env to work with latest master!"

## Global Constraints

- No world rule changes; no change to what the converter does.
- One commit per task, only this plan's files (the species work in the worktree stays out of it).

## Review Focus

- A failed step never opens the page.
- Nothing is installed when `requirements.txt` is unchanged.

### Task 1: `./start` brings the computer up to date

**Files:** `start`, `setup`, `src/convert_to_db.py` (note only), `README.md`; test `tests/test_scripts.py`.

- [x] **Step 1: tests first.** In `tests/test_scripts.py`:
  - add `test_start_brings_the_computer_up_to_date`: a `.venv` and no kept copy; the calls are, in order,
    `python -m pip install -r requirements.txt`, `python -m src.convert_to_db --runs runs`, `python -m src.viewer`;
    `.venv/requirements.txt` equals `requirements.txt`; a second start makes no pip call and still converts and starts
    the page.
  - add `test_start_without_a_venv_sets_it_up`: a stand-in `python3.12` that makes `.venv/bin/activate` and
    `.venv/bin/pip`; start calls `python3.12 -m venv .venv` and ends with `python -m src.viewer`.
  - add `test_start_stops_when_the_converter_fails`: a stand-in `python` that fails on `src.convert_to_db`; exit code
    not 0, "start stopped" in the output, no `src.viewer` call.
  - change `test_start_without_a_bucket`: its no-`.venv` half (the "./setup" message) goes; the new test covers it.
  - change `test_setup_makes_the_venv`: `.venv/requirements.txt` is kept.
  - The copied scripts get a `requirements.txt` in the test's life folder.
  Done 2026-12-04 (approved: the owner's "Yes").
- [x] **Step 2: run them before the change.** `python -m unittest tests.test_scripts`: the new and changed tests FAIL
  (no pip call, no converter call, the "./setup" stop, no kept copy); the others pass.
  Done: 3 FAIL, 1 ERROR (no kept copy), 4 others ok.
- [x] **Step 3: the change**, as in Architecture. `python -m unittest tests.test_scripts` gives `OK`.
  Done: `Ran 8 tests ... OK`.
- [x] **Step 4: the real converter twice.** Make a temp `runs` with one world in the old files (as
  `tests/test_convert_to_db.py` builds it); run `python -m src.convert_to_db --runs <temp>` twice: the first prints
  "<name>: converted", the second prints nothing and exits 0.
  Done: "old_world: converted", then nothing, exit 0 both.
- [x] **Step 5: commit "./start brings the computer up to today's code by itself".** The commit judge passes; `git show
  --stat HEAD` shows only `start`, `setup`, `src/convert_to_db.py`, `README.md`, `tests/test_scripts.py` and this plan.
  Done: this commit.

### Task 2: All tests, pushed

- [x] **Step 1: all tests.** `python scripts/run_tests.py`. Files over its 300 s limit run alone, 4 at a time, said
  plainly. Every file `ok`.
- [x] **Step 2: push, after the owner's yes.** Push `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`. Then tell the owner: on the Mac, `./update`, then `./start`.
  Done 2026-12-04: the run went over 300 s (24 files ok); the 39 others ran alone, 4 at a time, all ok
  (`test_evolve_runs` 330 s alone). Pushed on the owner's "Yes".

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | start sets up, installs, converts, then starts | `python -m unittest tests.test_scripts` | `OK`, after a FAIL in Step 2 |
| 2 | The converter is safe to run every time | Task 1 Step 4 | converted once, then nothing |
| 3 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file `ok` |
| 4 | Pushed (after the owner's yes) | `git log origin/master -1` | Task 1's commit |
| 5 | The Mac's History is back | the owner runs `./update`, `./start` | not checkable from here; said plainly |
