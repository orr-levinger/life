# The running world is sent to S3 first

## The goal, in the owner's words (2026-12-19)

"We're supposed to automatically upload data to S3 and not store it locally." "When it ran, it should have saved stuff
to S3. And it should have saved all my sessions. And one of them has over 1 million steps. And it should be in S3
already." The Mac runs only sometimes, not 24/7. Approved to write this: "Yes, write spec".

## What happened (read from the bucket, 2026-12-19)

- The bucket's newest file is from 2026-12-13 07:28 UTC. The Mac's page server ran twice that week while S3 was read:
  2026-12-12 14:43-14:49 and 2026-12-13 07:22-07:28 UTC.
- Each look of the uploader (`src/upload.py` `Uploader.once`) goes through the worlds in name order, oldest first,
  one at a time, and sends each world whole: all its saves, then its database.
- Both times the session ended while the uploader was still sending the 2026-12-04 world (3.4 GB of saves in the
  12-13 session alone). The worlds after it in name order were never reached: the 3.39-million-step world and the
  430,000-step world have nothing in S3. The server's log, sent last, never went either.
- Their saves are still on the Mac: a save is deleted from the disk only after S3 lists it.
- The bucket had a rule deleting every file after 7 days (`docs/mac-reports.md`); the owner removed it on 2026-12-19
  ("Yes"), and the setup note is changed to match.

## The change (no rule of the world changes)

Each look of the uploader, in this order:

1. The server's log.
2. The worlds, the one that wrote last first (its database or its newest save, whichever is newer). The world that
   is running writes all the time, so it goes first; a world that has stopped goes after.
3. In each world: its newest save is copied first, then its database, then the rest of its saves and its best brains
   (synced, as today), then the trim (as today).

Nothing else changes: what is sent, what S3 keeps (`kept`), and when the disk deletes a save.

## The one-minute arithmetic (measured from the bucket's file times)

- Upload speed of the owner's Mac: 3.42 GB of the 12-13 session's saves in 264 s, about 13 MB/s.
- The running world's newest save is 70-120 MB: 5-10 s. Its database: seconds to a minute.
- So within about a minute of the page server's start, the running world's newest save and its history are in S3,
  whatever the old worlds hold. A session of 6 minutes, like 12-13's, would have sent both big worlds' newest saves.

## The check that could prove it wrong

With two worlds on the disk, the older one with many saves: the uploader's first commands after the log are the newer
world's newest save and its database. If the old world's saves go first, it failed.

## Out of scope

- Remembering what was sent across page server restarts (each start sends every world's database again: small next
  to the saves; ordering puts it after the running world).
- The one-species question: waits for the 3.39-million-step world's save to reach S3.
