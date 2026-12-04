# A world's control file is never mixed by two writers: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** two writers of a world's file never mix their bytes; a `control.json` broken before the fix is repaired by
`./start`, so History lists every world again.

**Architecture:** `src/control.py` only, plus one call in `src/convert_to_db.py`.
- `write_json(path, data)`: `tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")`, write the JSON
  through that descriptor, then the same `os.replace` retries; on any failure the temporary file is removed and the
  error raised.
- `repair_control(folder) -> bool`: no `control.json`, or one that `json.loads` reads: False, nothing changed. Else
  `json.JSONDecoder().raw_decode` of its text: a dict at position 0 is written back with `write_json`, True. Anything
  else: `ValueError` naming the world folder.
- `convert_to_db.main`: for every world folder, after `convert_world`, `repair_control(folder)`; prints "<name>:
  control file repaired" when True.

**Tech Stack:** Python, `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-04-control-file-never-mixed-design.md`. The owner, 2026-12-04: a photo of the
crash; "Fix it asap!"; "I should NOT need to do this stuff!!!"

## Global Constraints

- No world rule changes. `read_control` still raises on a broken file.
- One commit per task, only this plan's files.

## Review Focus

- No temporary name is shared between two writes.
- The repair keeps only a whole first object and never guesses otherwise.

### Task 1: one temporary file per write, and the repair

**Files:** `src/control.py`, `src/convert_to_db.py`; tests `tests/test_control.py`, `tests/test_convert_to_db.py`.

- [x] **Step 1: tests first.**
  - `tests/test_control.py` `test_two_writers_never_share_a_temporary_file`: `os.replace` in `src.control` patched so
    that on its first call a second `write_json` of a shorter object to the same `control.json` runs whole first; then
    `control.json` holds the first writer's object (it renamed last), and the folder has no `.tmp` file.
  - `test_a_mixed_control_file_is_repaired`: a `control.json` written by `write_control`, its first 197 characters
    replaced by a whole shorter JSON (as on the Mac); `repair_control` gives True and `read_control` reads that shorter
    one; a second `repair_control` gives False; a good file gives False and is unchanged; a file `"{broken"` raises
    `ValueError` whose text names the folder.
  - `tests/test_convert_to_db.py` `test_the_command_repairs_a_mixed_control_file`: a converted world with a mixed
    `control.json`; `main(["--runs", ...])` prints "control file repaired" and `read_control` reads it.
  Done 2026-12-04 (the owner: "Fix it!!!"). The mixed file is made by `mixed_control` in `tests/test_control.py`.
- [x] **Step 2: run them before the change.** `python -m unittest tests.test_control tests.test_convert_to_db`: the
  race test fails with `FileNotFoundError`; the two repair tests fail (no `repair_control`); the others pass.
  Done: both modules fail to import `repair_control`; the race test's body on today's code: `FileNotFoundError ...
  control.json.tmp -> control.json`.
- [x] **Step 3: the change**, as in Architecture. The same command gives `OK`.
  Done: `Ran 25 tests ... OK`.
- [x] **Step 4: History lists a world whose control file was mixed.** In a temp `runs` with one world from
  `tests/test_viewer.py`'s helpers and a mixed `control.json`: `runs(folder)` raises "Extra data" before
  `python -m src.convert_to_db --runs <temp>`, and lists the world after it.
  Done: before "Extra data: line 1 column 186 (char 185)"; the command printed "...: control file repaired";
  after, `runs` lists the world. (Made from `tests/test_convert_to_db.py`'s old world, converted.)
- [x] **Step 5: commit "A world's control file is never mixed by two writers".** The commit judge passes; `git show
  --stat HEAD` shows only `src/control.py`, `src/convert_to_db.py`, the two test files and this plan.
  Done: this commit.

### Task 2: all tests, pushed

- [x] **Step 1: all tests.** `python scripts/run_tests.py`. Files over its 300 s limit run alone, 4 at a time, said
  plainly. Every file `ok`.
- [x] **Step 2: push, after the owner's yes.** `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`.
  Done 2026-12-04: the run went over 300 s (24 files ok); the other 43 ran alone, 4 at a time, all ok
  (`test_evolve_runs` 451 s, `test_evolve` 378 s alone). Pushed on the owner's "Push!" / "Fix it!!!".

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | No shared temporary file; mixed files repaired | `python -m unittest tests.test_control tests.test_convert_to_db` | `OK`, after the FAILs of Step 2 |
| 2 | History lists the repaired world | Task 1 Step 4 | "Extra data" before, the world listed after |
| 3 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file `ok` |
| 4 | Pushed (after the owner's yes) | `git log origin/master -1` | Task 1's commit |
| 5 | The Mac's History is back | the owner runs `./update`, `./start` | not checkable from here; said plainly |
