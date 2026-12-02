# A world's records in a database: design

## Goal (the owner, 2026-12-02)

"Should we start thinking about storing all the data in a database ..." Then: "If we're building a database, we need to
store there everything. All the different pages, all the data, the charts"; "we have to move everything to Docker
Compose, and it will no longer be like just a /start script" (answered: SQLite, a file, no server, the same start); "If
it's just a JSON, how do we optimize the searches?" (answered: tables and indexes); "Okay, do it now."

## Today (read in the code, 2026-12-02)

A world is a folder under `runs/`. Its records are files the world rewrites or appends while it runs, and the page
server reads them whole:

| File | Written | Read |
|---|---|---|
| `run.json` | at start; `updates` added at each continue | `/data` (every world, every call) |
| `time.txt` | at the end | `/data`: "finished" and its seconds |
| `scoreboard.csv` | a row every 250 steps (70 columns) | `/data` sends every row of every world on each call |
| `species.json` | rewritten whole every 250 steps | `/species` sends it whole |
| `species_history.jsonl` | a line every 250 steps, every species in it | `/species_history`: reads the whole file for one species |
| `genes.jsonl` | a line every 250 steps (20-bin histograms) | `/genes`: reads the whole file, keeps a step range |
| `report/events.jsonl`, `report/state.jsonl` | rewritten whole at each event (kept to the last 1000 / 500) | only sent to S3 |
| `runs/next_world.json` | the Rules page | `/start`, `/rules` |

The owner's memory world: `species_history.jsonl` 24.5 MB, `genes.jsonl` 2.4 MB, `scoreboard.csv` 0.6 MB,
`species.json` 1.1 MB (copied from S3, `ls -la`, 2026-12-02).

## What changes

**Every record above goes into SQLite** (Python's own `sqlite3`: no server, no install, the start script unchanged).

- **One database file per world:** `runs/<world>/world.db`. A world stays one folder, so delete, archive and restore
  still move one folder. The control room's own settings (the next world's rules) go in `runs/control.db`.
- **Tables** (one row per record, indexed by what the pages ask for):
  - `run` (one row: seed, kind, steps, started, from run and step, seconds when ended) and `run_updates` (step, at);
  - `scoreboard` (step, its chart numbers), keyed by step;
  - `species` (id, parent, began, ended, start, now, largest, facts, births, deaths), keyed by id;
  - `species_history` (species, step, alive, births, deaths, energy, …, genes, diet), keyed by species and step: one
    species' card reads only its rows;
  - `genes` (step, the histograms), keyed by step: a chart reads its step range;
  - `events` (step, time, kind, the rest), indexed by step and by kind; `state` (step, time, the rest), keyed by step;
    `errors` (time, step, the rest).
  Nested parts (a species' genes, a histogram) are JSON columns inside their row.
- **The world writes** its rows into its database in one transaction each 250 steps (and each event), instead of the
  files. The page server reads them at the same time (SQLite's write-ahead log: a reader never waits for the writer).
- **The page server answers from the database:** the same routes and the same answers, so the pages do not change;
  each answer reads only the rows it needs.
- **Stays as files:** saves and best brains (`saves/*.npz`, `best/*.npz`: 130–150 MB of numbers each, in S3 as today),
  the water picture (`water.png`), logs (`run.log`, `server.log`), and the live state the world replaces many times a
  second (`view.json`, `now.json`, `alive.json`, `control.json`).
- **S3:** the uploader sends a consistent copy of `world.db` (SQLite's own backup into a temporary file, then copied
  up), instead of the record files. Restore fetches `world.db`.
- **A resumed or continued world** copies its parent's rows up to the save's step into its new database, as it copies
  the files' lines today.
- **Existing worlds are converted** (no reading of old files kept in the code): a command converts each world folder on
  the disk and each archived world in S3 into a `world.db` and removes its old record files. It is run once on the Mac
  (the owner's worlds are there), then deleted from the code.
- **Scripts** that read the files (`compare.py`, `check_proof.py`, `scripts/reward_check.py`) read the database.

## Approaches

1. **One SQLite file per world (chosen, my call):** a world is still one folder; delete, archive, restore and S3 stay
   as simple as today; two worlds never write the same file.
2. One SQLite file for all worlds: one place to ask across worlds, but delete and archive become row deletes across
   every table, and two running worlds share one writer.
3. Postgres in Docker Compose: a server to run; worth it only when several machines or people share live worlds.

## Calls made in writing this (for the owner to check)

- One file per world (above). Asking across worlds (comparisons) opens several files; that is cheap.
- The events and state logs keep everything (today they keep only the last 1000 and 500 lines): a database row costs
  little, and nothing is lost.
- The conversion runs once on the Mac, by a command the owner starts; the page server does not convert by itself. In
  S3 it uploads each world's `world.db` and keeps the old record files there as a backup (nothing in S3 is deleted);
  the disk's old files go once their `world.db` is written. This work is done when the command is shipped and proven
  on the owner's memory world copied to this box; taking the command out of the code is a later change, after the
  owner has run it.
- `report/` (events, state, errors) goes into `world.db` too, as `events`, `state` and `errors` tables keeping
  everything; a report is read from the world's database in S3 (the file is downloaded, then asked).
- A finished world: `run.seconds` set (today `time.txt`). Only the world writes its database: `evolve --continue` clears
  `seconds` as it starts; the page server only reads it.
- The scoreboard's numbers are one JSON column per row, keyed by step: a new chart number needs no change to old
  databases.
- A resumed world (Go back, Update code) copies its parent's rows up to the save's step from every table: charts,
  species, genes, events, state and errors.

## Out of scope

The world's rules and behaviour; saves and brains (files); the pages' look; Postgres and Docker.

## How it is checked

- Tests: a small world run a few hundred steps writes its rows; the routes answer the same as from today's files; a
  resumed world carries its parent's rows; the uploader sends `world.db` and restore brings it back; the conversion
  turns a folder of today's files into the same rows.
- On this box: the owner's memory world (copied from S3) converted; its pages (Live charts, Species with a card, the
  gene charts) open, and the species card's history is measured before and after.
- All tests: `python scripts/run_tests.py`.

## Done means

Every record a page shows comes from the world's database; nothing reads the old record files; existing worlds
convert; the tests pass; pushed after the owner's yes.
