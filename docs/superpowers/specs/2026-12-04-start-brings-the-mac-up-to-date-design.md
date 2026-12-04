# `./start` brings the computer up to today's code by itself

## The goal, in the owner's words

2026-12-04, after History came up empty on the Mac and the fix asked them to type commands:
- "I should NOT need to do this stuff!!!"
- "Fix it asap! Start should always migrate the local env to work with latest master!"

## What went wrong (read 2026-12-04)

- Since 2026-12-02, History lists only world folders with a `world.db` (`src/viewer.py` `runs`, line 67).
- The old worlds are turned into `world.db` by `python -m src.convert_to_db --runs runs`. It was run only on the
  Windows box. Nothing runs it on the Mac, so the Mac's History is empty.
- `./start` today: stops with "run ./setup first" when there is no `.venv`; never installs a package that was added
  later; never converts data.

## The design: `./start`, every time, before the page

1. **No `.venv`:** it runs `./setup` itself (no "run ./setup first"). If that fails, start stops.
2. **Packages:** when `requirements.txt` differs from the copy kept at `.venv/requirements.txt` (or there is no copy),
   it runs `python -m pip install -r requirements.txt`, then keeps the new copy. Unchanged: nothing is installed.
   `./setup` keeps the copy too, after its install.
3. **Data:** it runs `python -m src.convert_to_db --runs runs` (it makes `runs` first when missing). A world already
   converted is skipped, so with nothing to do it finishes at once (25 world folders checked in under a second on the
   Windows box, measured 2026-12-04).
4. Any of these fails: start prints "start stopped: <what failed>" and never opens the page.
5. Then the page, as today (with the bucket when `.life-bucket` exists).

- `src/convert_to_db.py` stays in the code: its note "it goes from the code once the owner has run it" becomes "`./start`
  runs it every time".
- `README.md`: the `./start` row says it brings the computer up to date first; the "run ./setup first" advice goes.
- The owner's rule is general-coding-standards rule 40: a later change to the packages or to the saved data's shape
  adds its step to `./start` in the same commit.

## Out of scope

- Pulling code (`./update` stays the way to get new code).
- Converting worlds archived in S3 (History reads the local worlds).
- Windows: it has no start script; its worlds are converted by hand today.

## How it is checked

- `tests/test_scripts.py` (bash, with stand-in commands):
  - start with a `.venv` and no kept copy: calls, in order, `python -m pip install -r requirements.txt`,
    `python -m src.convert_to_db --runs runs`, `python -m src.viewer`; the copy is kept.
  - start again, `requirements.txt` unchanged: no pip call; the converter and the page still run.
  - start without a `.venv`: it runs setup (`python3.12 -m venv .venv`), then goes on to the page.
  - the converter fails: start exits non-zero, says "start stopped", and the page is never started.
  - setup keeps the copy.
- The real converter, run twice on a folder with one world in the old files: the first run converts it, the second
  prints nothing.
- On the Mac: the owner runs `./update`, then `./start`; History lists the worlds.

## Done means

- The tests fail before the change and pass after it; every test file passes; pushed after the owner's yes.
