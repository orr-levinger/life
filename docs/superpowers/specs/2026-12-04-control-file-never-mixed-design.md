# A world's control file is never mixed by two writers

## The goal, in the owner's words

2026-12-04, a photo of the Mac's terminal: History's list crashed with
`json.decoder.JSONDecodeError: Extra data: line 1 column 198 (char 197)` in `read_control` (`src/control.py` line 90),
called by `runs` (`src/viewer.py` line 81). The owner, earlier that day: "Fix it asap!", "I should NOT need to do this
stuff!!!"

## What goes wrong (read 2026-12-04)

- `write_json` (`src/control.py`) writes `<file>.tmp`, then renames it over the file. The temporary name is the same
  for every writer.
- `control.json` has more than one writer: the world (`src/evolve.py` line 354) and the page server, whose requests run
  side by side (`src/viewer.py` lines 190, 440, 506).
- Two writers at once: both open `control.json.tmp`, the longer one writes first, the shorter one writes over its start.
  The file holds a whole short JSON followed by the end of the long one: "Extra data" at the short one's length (197).
  That file is renamed into place.
- One broken `control.json` makes `runs` raise, so the whole History list fails, for every world.

## The design

1. **Each write has its own temporary file:** `write_json` writes to a new unique file beside the target
   (`tempfile.mkstemp` in the same folder, named `<file>.<random>.tmp`), then renames it over the file, as today (same
   retries on Windows). Two writers never share bytes; the last rename wins, whole. If anything fails, the temporary
   file is removed and the error is raised.
2. **Files broken before this fix are repaired by `./start`** (general-coding-standards rule 40):
   `repair_control(folder)` in `src/control.py` reads a `control.json` that is not one JSON; when it starts with one
   whole JSON object (the shape the race makes), it keeps that object, written back with `write_json`, and prints
   "<world>: control file repaired". Anything else is raised, with the world's name. `python -m src.convert_to_db`
   calls it for every world folder, after converting, so `./start` runs it with no new step.
3. Nothing else changes: `read_control` still raises on a broken file (an error is never swallowed).

## Out of scope

- The world's other files written by `write_json` (`view.json`, `now.json`, `alive.json`) have one writer each; they
  get the unique temporary file too, since it is the same function.

## How it is checked

- `tests/test_control.py`:
  - two writers that overlap: `os.replace` is patched so that, just before the first writer renames, a second writer
    writes the same file whole. Both succeed, `control.json` is the first writer's whole JSON (the last rename), and
    no `.tmp` file is left. Today the second writer takes the shared temporary file and the first fails with
    `FileNotFoundError`. (The byte-mixing itself depends on timing; the shared name is what this test catches.)
  - `repair_control` on a file made exactly as the Mac's (a whole JSON of 197 characters followed by the tail of a
    longer one) leaves a file `read_control` reads, equal to the first object; on a good file it changes nothing; on
    a file that does not start with a whole JSON it raises with the world's name.
- `tests/test_convert_to_db.py`: the command repairs a broken control file in a world folder.
- On the Mac: `./update`, then `./start`; History lists the worlds (the owner's check; not checkable from here).

## Done means

- The tests fail before the change and pass after it; every test file passes; pushed after the owner's yes.
