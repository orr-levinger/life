# Saves live in S3: design

## Goal (the owner's words, 2026-12-01)

"Everything we save locally should be saved to S3 ... I want it to not even ever be stored on my local machine. Maybe
just for caching or something. But saving a world should, like every 2000 steps save, should create a copy in S3
automatically."

Why now: the circling question needs a real world's creatures and brains, and S3 has only statistics (the uploader
never sends saves).

## What the owner gets

- Every save a world makes (every `save_every` steps, 2000 by default) is in S3 within about two minutes, at
  `<report-to>/<world>/saves/step-NNNNNNN.npz`, beside the reports already there.
- The brains of a finished world's best creatures (`best/`) go to S3 too.
- The Mac keeps **only each world's newest save**, as a cache. An older save is deleted from the Mac once S3 has it.
- Nothing the owner does changes: the world still lists every save, Go back still works to any step, Update code still
  works, `--resume` still works. A save not on the Mac is downloaded from S3 when it is needed, then trimmed again
  later.
- Without `--report-to` (no S3), nothing changes: every save stays on the disk, as today. A save is never deleted
  unless S3 has it.

## Delete, Archive and Restore (the owner, 2026-12-01)

"Also add delete button that deletes the files locally and archive that deletes it locally but not in S3 and show
archived to restore."

Each world's card in the list of worlds gets two buttons. Both work only on a world that is not running (stop it
first), and both ask "Are you sure?" before doing anything.

- **Delete:** the world is gone for good. Its folder is removed from the Mac and its folder in S3 is removed too.
- **Archive:** the world leaves the Mac but stays in S3. The uploader first sends everything the world still has to
  send (saves, `best/`, reports). Only once that succeeds is the folder removed from the Mac. If the send fails, nothing
  is removed, and the page says why.
- **Archived:** a section under the list of worlds lists the worlds in S3 that are not on the Mac (`aws s3 ls
  <target>/`), with their name and steps. Each has a **Restore** button. Restore downloads the world's record, its
  statistics and its newest save into `runs/<world>/`. The world is then back in the list as a stopped world. It can
  be watched in History, and it can go on from its save (Go back, or `--resume`); older saves come from S3 when needed.
- Without `--report-to` there is no S3, so Archive and the Archived section are hidden. Delete removes only the Mac's
  folder.

## The arithmetic

- A save is about 5 MB (`runs/20261125-183613-1-learning/saves`: 5.2-5.5 MB each, measured with `ls -la`).
- At one save per 2000 steps, a 140,000-step world makes 70 saves, about 350 MB in S3. The Mac keeps 5 MB per world.
- Sending 5 MB every few minutes is nothing for a home connection. S3 storage of 350 MB costs about one cent a month.
- The first run of the new code sends the saves already on the Mac (one world here had 580 MB, measured with `du -sh`)
  and then trims them. That first send may take some minutes. Nothing is deleted before S3 has it.

## How it works

All of it is in the page server's uploader (`src/upload.py`), which already holds the S3 target and the owner's
profile. The world process does not change: it writes its save to `saves/` as today.

1. **Send.** Each look (every 120 s), for each world, `aws s3 sync <world>/saves <target>/<world>/saves` and the same
   for `best/`. Sync sends only new files.
2. **Know what S3 has.** After a successful sync, `aws s3 ls <target>/<world>/saves/` gives the steps S3 holds. The
   uploader keeps that list in memory per world.
3. **Trim.** In each world's `saves/`, every save except the newest is deleted, but only if S3's list (step 2) has it.
4. **List.** A world's saves are the steps on the disk plus the steps in S3's list. This is what the page's save list
   (`/saves`), its saves count and Go back's check read. It is one function in `src/saves.py` that takes S3's steps
   as a value (no network inside it).
5. **Fetch.** When Go back, Update code or `--resume` needs a save that is not on the disk, the server downloads it
   (`aws s3 cp`) into that world's `saves/` first. Step 3 trims it later.

A failure (no network, no profile) is written to the server's log as today. Nothing is trimmed after a failed sync or
a failed list.

## Out of scope

- Moving reports (`report/`, the scoreboard and the other statistics) out of the Mac.
- Running a world with no local disk at all: the world writes its save to disk first, and the uploader sends it.
- Wandering numbers in the scoreboard (the second idea from 2026-12-01): its own spec if the owner wants it.
- `now.json`, `alive.json`, `control.json`, `view.json` and `run.log`: live working files, not saves.

## How it is checked

- Tests of the uploader with a fake `aws` (as `tests/test_upload.py` does today), in a small hand-made `runs/` folder:
  - A new save is synced to `<target>/<world>/saves`, and so is `best/`.
  - After S3 lists steps 2000, 4000 and 6000, the disk keeps only 6000.
  - A save S3 does not list is never deleted.
  - A failed sync or list deletes nothing.
  - Without a target, nothing is trimmed.
  - Delete removes the world's folder and its S3 folder; it refuses a running world.
  - Archive removes the folder only after a successful send; a failed send leaves it.
  - The Archived list is the S3 worlds not on the disk; Restore brings back the record, the statistics and the newest
    save.
- A test of the list: disk steps plus S3 steps, in order, without repeats.
- A test of the fetch: a save only in S3 is downloaded before Go back starts from it.
- On this box, a half-size world with a real S3 target (the owner's bucket, profile `orr-personal`), run past three
  saves. Then:
  - `aws s3 ls` shows its saves;
  - its `saves/` holds one file;
  - Go back to its first save starts a world.
  - Archive it, see it under Archived, Restore it, and see it back in the list.
- All tests: `python scripts/run_tests.py` under 5 minutes.

## Done means

Saves reach S3 automatically. The Mac keeps only each world's newest save. Every save stays usable from the page. Delete, Archive, Archived and
Restore work as above.
Tests pass. Pushed to `evolve-from-scratch` and `master` after the owner's yes.
