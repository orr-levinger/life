# A world's records in a database: plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** every record a page shows comes from the world's own SQLite file, `runs/<world>/world.db`.

**Architecture:** a new module, `src/worlddb.py`, is the only place that touches a world's database: its schema, its
writer and its reads. Python's built-in `sqlite3` is used in write-ahead-log mode, so a reader never waits for the
writer.

Each task moves one kind of record in all of its places at once, so every commit leaves the app working:
- the world writing it (`src/evolve.py`, `src/report.py`);
- the page server reading it (`src/viewer.py`);
- S3 (`src/upload.py`);
- the scripts;
- the tests.

The control room's next-world rules go in `runs/control.db`, through the same module. A conversion command turns
existing worlds' files into their databases.

**Tech Stack:** Python 3 `sqlite3` (no new dependency), `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-02-world-database-design.md` (approved by the owner, 2026-12-02: "Yes").

## Global Constraints

- **No server, no install:** the start script is unchanged.
- **Same answers:** every route keeps its shape, so the pages do not change.
- **One writer:** only the world writes its database. The page server reads it, except for `runs/control.db`, which the
  page server writes.
- **What stays a file:** saves, best brains, `water.png`, logs, `view.json`, `now.json`, `alive.json` and `control.json`
  are unchanged.
- **No old files read:** once a task lands, no code reads its old files, except the conversion command.
- **Tests:** small hand-made worlds, few steps; one commit per task.

## Review Focus

- **A reader during a write.** The page reads while the world writes a chart point, and the answer is whole, either the
  point before or after. Task 1 tests this.
- **A resumed world.** It carries its parent's rows only up to the save, in every table.
- **A paused world.** It still shows as running, through the heartbeat on `world.db`.
- **Archive, restore and delete.** They move `world.db` with the folder.
- **An old scoreboard layout during conversion.** It migrates the way `migrate_scoreboard` does today.

## Interfaces (`src/worlddb.py`)

- `DB_NAME = "world.db"`
- `class WorldDb:` the world's writer. `WorldDb(folder: Path)` opens the file or creates it with the schema, in WAL
  mode. It has:
  - `set_run(record: dict) -> None`
  - `add_update(step: int, at: str) -> None`
  - `set_seconds(seconds: Optional[float]) -> None`
  - `chart_point(step, row: dict, genes: dict, species_now: dict, book: dict) -> None`: one transaction for the
    scoreboard row, the genes row, every species' history row and the whole species book.
  - `event(record: dict)`, `state(record: dict)`, `error(record: dict)`
  - `copy_from(old: Path, step: int) -> None`: every table's rows up to `step`.
  - `heartbeat() -> None`: touches the file.
  - `close() -> None`
- Reads, each opening the database read-only and returning `None` or `[]` when the world has no database:
  - `run_record(folder) -> Optional[dict]`: the `run.json` shape, `updates` included.
  - `seconds(folder) -> Optional[float]`
  - `rows(folder) -> List[dict]`: the scoreboard rows; a key missing from an older row is `None`.
  - `species_book(folder) -> Optional[dict]`: the `species.json` shape.
  - `species_history(folder, species: int, points: int) -> List[dict]`
  - `genes(folder, since: int, points: int) -> List[dict]`
  - `events(folder)`, `states(folder)`, `errors(folder) -> List[dict]`
  - `written(folder) -> float`: the newest modification time of `world.db` and its `-wal` file.
- `snapshot(folder: Path, to: Path) -> None`: a consistent copy, through SQLite's backup.
- `class ControlDb(runs: Path)`: `next_rules() -> dict` and `set_next_rules(rules: dict) -> None`.

The tables are as the spec says:
- `run`, `run_updates`
- `scoreboard(step PRIMARY KEY, row JSON)`
- `species(id PRIMARY KEY, parent, ended, data JSON)`
- `species_history(species, step, data JSON, PRIMARY KEY(species, step))`
- `genes(step PRIMARY KEY, data JSON)`
- `events(id, step, kind, data JSON)`, indexed by step and by kind
- `state(step PRIMARY KEY, data JSON)`
- `errors(id, step, data JSON)`

`_thinned` moves into this module (from `viewer.py`).

### Task 1: The database module

**Files:** `src/worlddb.py` (new); test `tests/test_worlddb.py` (new).

- [x] Step 1: tests first, in `tests/test_worlddb.py`:
  - **Round trips:** each writer method, then its read, gives back the same record. For example, `chart_point` at steps
    250 and 500 is followed by `rows`, `genes(since=0, points=200)`, `species_history(1, 200)` and `species_book`.
  - **Thinning:** `species_history` and `genes` thin to `points` and keep the newest, like `_thinned` today.
  - **A reader during a write:** a second connection reads `rows` while a writer's transaction is open, and sees only
    the committed rows.
  - **`copy_from(old, 250)`:** it copies every table's rows up to step 250, and nothing after.
  - **`snapshot`:** it makes a file that opens with the same rows.
  - **`ControlDb`:** the rules round-trip.
  - **No database:** reading a folder without one gives `None` or `[]`.
- [x] Step 2: run `python -m unittest tests.test_worlddb` → FAIL (no module).
  - Done 2026-12-02: `FAILED (errors=1)`: `cannot import name 'worlddb'`.
- [x] Step 3: write `src/worlddb.py`. Run `python -m unittest tests.test_worlddb` → `OK`.
  - Done 2026-12-02: `Ran 11 tests`, `OK`. Its `thinned` is `viewer.py`'s `_thinned`; the viewer's own goes in Task 3,
    when its routes read the database. The species book's `next_id` and `alive` are a one-row `book` table.
- [x] Step 4: commit "The world database module". Check: `git show --stat HEAD` shows only the module, its test and
  this plan.

### Task 2: The run record and the charts

**Files:**
- Change: `src/evolve.py`, `src/viewer.py`, `src/upload.py`, `src/compare.py`, `src/check_proof.py`,
  `scripts/reward_check.py`
- Tests: `tests/test_evolve.py`, `tests/test_evolve_runs.py`, `tests/test_viewer.py`, `tests/test_scoreboard.py`,
  `tests/test_compare.py`, `tests/test_upload.py`, `tests/test_history_groups.py`, `tests/test_performance.py`

The world writes its record, its updates, its seconds and its scoreboard rows through `WorldDb`. A heartbeat replaces
`os.utime(csv_path)`. `--continue` clears `seconds` as it starts.

The page server changes in four places:
- **`runs()`:** reads `run_record`, `rows`, `seconds` and `written`. A folder counts as a world when its `world.db` has
  a run record.
- **`_ended`:** waits for `seconds`.
- **`_hand_over`:** no longer deletes anything.
- **`restore`:** fetches `world.db`.

The uploader also changes. `WHOLE_FILES` loses `run.json`, `time.txt` and `scoreboard.csv`, and it sends a `snapshot`
of `world.db` when the file has changed. The scripts read `rows()` and `seconds()`.

The tests build their hand-made worlds with `WorldDb` instead of writing those files. They check:
- the same `/data` answers;
- a resumed world's rows up to its save;
- a paused world shown as running;
- Update code ending and starting again.

- [x] Step 1: tests first, changed and added as above. Each test names the database read it expects. Run them, and
  they must FAIL: there is no `world.db`.
  - Done 2026-12-02: `test_compare`, `test_check_proof`, `test_upload`, `test_viewer.TestViewer`: `FAILED (failures=5,
    errors=17)`.
- [x] Step 2: the change. Delete `_history`, `migrate_scoreboard`'s use at resume, and the scoreboard file writer.
  Run the files listed → `OK`.
  - Done 2026-12-02: every file listed, with `test_worlddb`, `test_saves`, `test_report`: `OK` (`test_viewer` 146
    tests, `test_evolve` 25, `test_evolve_runs` 22). Found on the way and added:
    - `WorldDb.forget_after(step)`: Update code goes on from its own save, its rows after it forgotten (the CSV was
      rewritten up to it);
    - `written` counts the write-ahead log only while it holds writes: a reader makes an empty one, and a world silent
      for an hour showed as running (its test in `tests/test_worlddb.py`);
    - `scoreboard.numbers` skips `None`, the database's empty number;
    - `evolve.run` returns the world's folder; `tests/test_saves.py` and `tests/test_check_proof.py` build their worlds
      with the database too.
- [x] Step 3: commit "The run record and the charts in the world's database". Check: `git show --stat HEAD` lists only
  this task's files.
  - Done 2026-12-02: b461b21 "The run record and the charts in the world's database"; this marking went in a commit of
    the plan alone (the first marking did
    not match the plan's wording).

### Task 3: The species and the gene history

**Files:** `src/evolve.py`, `src/viewer.py`, `src/upload.py`; tests `tests/test_viewer.py`,
`tests/test_performance.py`, `tests/test_history_groups.py`, `tests/test_evolve.py`.

`chart_point` also writes the genes row, the species history rows and the species book. Three routes change:
- `/species` answers `species_book`;
- `/species_history` answers `species_history` (an indexed read of one species' rows);
- `/genes` answers `genes`.

`species.json`, `genes.jsonl` and `species_history.jsonl` leave `WHOLE_FILES`. `_lines_up_to` is deleted.

- [x] Step 1: tests first. The routes give the same answers from hand-made databases, and a resumed world carries its
  parent's species history up to the save. Run them → FAIL.
  - Done 2026-12-02: `FAILED (errors=4)`: a chart point with no tree (`None`), `/genes`, `/species_history` and
    `/species` from hand-made databases.
- [x] Step 2: the change. Run the files → `OK`.
  - Done 2026-12-02: `test_viewer`, `test_evolve`, `test_evolve_runs`, `test_history_groups`, `test_performance`,
    `test_saves`, `test_report`, `test_check_proof`, `test_compare`, `test_upload`, `test_worlddb`: all `exit 0`.
    `chart_point` takes `book=None` (a point that leaves the tree as it is: the tests' worlds); `WHOLE_FILES` is gone
    (only the database is sent whole); restore fetches `world.db`.
- [x] Step 3: measure the speed-up, on a hand-made world with 400 chart points × 60 species. Time `/species_history`
  for one species against the same lines read from a `.jsonl` file the way the old route did. Record both times in
  this plan.
  - Done 2026-12-02 (`scratchpad/db_t3_measure.py`, best of 5, the same answer): file 17.6 MB read whole 865 ms;
    the database (20.1 MB) 13.3 ms.
- [x] Step 4: commit "Species and gene history in the world's database". Check: `git show --stat HEAD`.

### Task 4: The world's report

**Files:** `src/report.py`, `src/evolve.py`, `src/upload.py`, `docs/mac-reports.md`; tests `tests/test_report.py`,
`tests/test_place.py`, `tests/test_upload.py`.

`Reporter` writes `event`, `state` and `error` through the world's `WorldDb` and keeps everything; `_append` and the
keep limits go. `report` leaves `FOLDERS`. `docs/mac-reports.md` says how a report is read from `world.db` in S3.

- [x] Step 1: tests first. Events, states and errors are read back with `events`, `states` and `errors`, and a placed
  creature's event is there. Run → FAIL.
  - Done 2026-12-02: `test_report`, `test_place`: `FAILED (failures=2, errors=2)`.
- [x] Step 2: the change. Run → `OK`.
  - Done 2026-12-02: `test_report`, `test_place`, `test_upload`, `test_viewer`, `test_evolve`, `test_worlddb`,
    `test_history_groups`, `test_performance` `exit 0`; `test_evolve_runs` once its Update-code test no longer expects a
    `report/` folder, `OK`. Also: restore fetches only `world.db` and the newest save; `S3.sync_down` and the fake
    `aws`'s download sync went with their last user.
- [x] Step 3: commit "The world's report in its database". Check: `git show --stat HEAD`.

### Task 5: The next world's rules

**Files:** `src/viewer.py`; test `tests/test_viewer.py`.

`next_rules` and `_next_rules` use `ControlDb(runs)`, and `NEXT_WORLD` goes.

- [x] Step 1: tests first. The Rules page's next-world changes round-trip through `runs/control.db`, and a rule no
  longer known is dropped. Run → FAIL.
  - Done 2026-12-02: `FAILED (failures=2)`.
- [x] Step 2: the change. Run → `OK`.
  - Done 2026-12-02: `python -m unittest tests.test_viewer`: `Ran 146 tests`, `OK`.
- [x] Step 3: commit "The next world's rules in the control database". Check: `git show --stat HEAD`.

### Task 6: Existing worlds converted

**Files:** `src/convert_to_db.py` (new); test `tests/test_convert_to_db.py` (new).

`python -m src.convert_to_db --runs runs [--s3 s3://bucket/prefix --profile p]`:
- **On the disk:** for each world folder with the old files, it builds `world.db` from them. Old scoreboard layouts
  migrate as `migrate_scoreboard` does. It checks the counts match, then deletes the folder's old record files.
- **In S3:** for each archived world with the old files, it fetches them to a temporary folder, builds the database
  and uploads `world.db`. It deletes nothing in S3.

The command prints one line per world.

- [x] Step 1: tests first, with a hand-made folder of today's files (an old scoreboard layout included) and the fake
  `aws`. Each converted world has every record, and the routes answer the same as the files did. The disk's old files
  go, and S3's old files stay. Run → FAIL.
  - Done 2026-12-02: `FAILED (errors=1)`: `No module named 'src.convert_to_db'`.
- [x] Step 2: write the command. Run → `OK`.
  - Done 2026-12-02: `Ran 7 tests`, `OK` (also: a running world stays running, a converted world and a folder that is
    no world are left alone, the next world's rules move to `control.db`, an archived world converts once).
- [x] Step 3: run it on the owner's memory world copied to this box
  (`runs/species_check/20261130-120425-1-memory`). Then open its pages on this worktree's server (port 8772) and take a
  screenshot of each:
  - Live and History charts;
  - the gene charts;
  - the Species page with a species card.

  Record the species card's history time, before (the old route, on the files) and after.
  - Done 2026-12-02: `20261130-120425-1-memory: converted`; its database 33.5 MB, 637 chart rows, 432 species.
    Species 88's history: the old route on the 24.5 MB file 345 ms, the database 19.8 ms, the same 200 points. On port
    8772: Live's charts (difficulty, alive, species, births, deaths, food) and the gene charts draw from it (`/genes`
    41 points × 31 genes); `/species` 432 species in 55 ms, `/species_history` 20 ms; the Species page lists 432 and
    species 88's card draws its body and its history (steps 23,250 to 159,250). History lists ended worlds only, and
    this copy has no end time (the Mac's world was running when copied): shown in Live, as before. The Species page
    still freezes while it builds 432 bodies (the living-tree plan's fix, not this one). Pane closed, server stopped.
- [x] Step 4: commit "Existing worlds convert to their database". Check: `git show --stat HEAD`.

### Task 7: All tests, pushed

- [x] Step 1: no old record file is read. Run
  `grep -rn "scoreboard.csv\|species_history.jsonl\|genes.jsonl\|species.json\|time.txt\|run.json\|events.jsonl\|state.jsonl\|errors.jsonl\|next_world.json" src scripts`,
  which may show only `src/convert_to_db.py`.
  - Done 2026-12-02: it showed, besides the command, only comments and two rule descriptions naming the old files
    (`src/rules.py` `report_every`: the Rules page's words; `src/scoreboard.py`, `src/static/beasts.js`,
    `src/viewer.html`, `src/worlddb.py` comments); reworded; run again: only `src/convert_to_db.py`.
- [x] Step 2: all tests. Run `python scripts/run_tests.py`; the files over its 300 s limit run alone, 4 at a time, and
  are said plainly. Every file must be `ok`.
  - Done 2026-12-02: `run_tests.py` stopped at its 300 s limit with 41 files `ok`; the other 26 run alone, 4 at a time:
    25 `exit 0`, `test_viewer` failed: this box's Python edits had left Windows line endings in the working copies
    (the commits were clean), and the page's function lookups split on plain ones. Every touched file set back to
    plain line endings; `test_viewer` again: `Ran 146 tests`, `OK`. All 67 files pass.
- [ ] Step 3: ask the owner. On their yes, push `HEAD:evolve-from-scratch` and `HEAD:master`, each after
  `git merge-base --is-ancestor origin/<branch> HEAD`. Tell the owner to run the conversion on the Mac.

## Must be completed to mark this as done

| # | Item | Command or check | What it must show |
|---|------|------------------|-------------------|
| 1 | The module works | `python -m unittest tests.test_worlddb` | `OK`, after a FAIL |
| 2 | Charts, species, genes, report and rules from the databases | each task's tests | `OK`, after a FAIL each |
| 3 | No old file read | Task 7 Step 1's grep | only `src/convert_to_db.py` |
| 4 | Existing worlds convert | `tests.test_convert_to_db`; the owner's world converted, its pages screenshotted | `OK`; the pages draw |
| 5 | Faster species history | Task 3 Step 3 and Task 6 Step 3 times | written in this plan |
| 6 | Nothing else broken | `python scripts/run_tests.py`, slow files alone | every file `ok` |
| 7 | Pushed (after the owner's yes) | `git log origin/master -1` | this plan's last commit |
