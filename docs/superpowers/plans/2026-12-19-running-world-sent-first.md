# Plan: the running world is sent to S3 first

Spec: `docs/superpowers/specs/2026-12-19-running-world-sent-first-design.md`.

## Goal

Each look of the uploader sends the server's log, then the world that wrote last, its newest save first; old worlds go
after.

## Design

`src/upload.py`:

- `Uploader.once`: the server's log first; then the world folders sorted by `last_written(folder)`, newest first (name
  as the tie-break, newest first).
- `last_written(folder) -> float`: the later of `worlddb.written(folder)` and the newest save's modification time (0
  when neither).
- `Uploader._world`: when the saves folder changed since it last went, its newest save (by `SAVE_NAME`, `.tmp` never)
  is copied with `S3.copy` first; then the database (as today); then the folders loop (sync and trim, as today). A
  failed copy is logged by `S3` and tried again next look, as every send is.

`docs/mac-reports.md`: the step that makes the 7-day lifecycle rule is removed (the owner removed the rule,
2026-12-19).

## Tests (written first, seen failing), in `tests/test_upload.py`

- The log goes before any world.
- With an old world (many saves) and a newer one, the newer world's commands come before the old world's.
- In one world, the copy of its newest save comes before its sync, and its database before its sync.
- The existing upload tests still pass (nothing else changes).

## Must be completed to mark this as done

| Item | Proof |
|---|---|
| The log is sent first | `test_the_log_goes_first` passes; seen failing before the change |
| The world written last goes first | `test_the_world_written_last_goes_first` passes; seen failing before |
| Newest save, then database, then the sync | `test_the_newest_save_and_database_go_before_the_rest` passes; seen failing before |
| Nothing else changed | `python -m unittest tests.test_upload tests.test_viewer` OK |
| Whole suite | `python scripts/run_tests.py` output (the 5-minute limit was not met on this busy box before this change; said if still so) |
| Setup note matches the bucket | `docs/mac-reports.md` has no 7-day rule; `aws s3api get-bucket-lifecycle-configuration` answers NoSuchLifecycleConfiguration (done 2026-12-19) |
| Pushed | commit on `origin/evolve-from-scratch` and `origin/master` |

## Notes while building

- Red run (2026-12-19): `python -m unittest tests.test_upload.TestTheRunningWorldGoesFirst`: 3 FAIL (the log: the
  world's `saves` came first; the order: `3 not less than 0`; one world: `['sync saves', 'cp world.db'] !=
  ['cp step-0006000.npz', 'cp world.db', 'sync saves']`).
- After: `python -m unittest tests.test_upload tests.test_viewer`: `Ran 184 tests ... OK`.
- NOT MET: the whole suite under 5 minutes. `python scripts/run_tests.py`: over 300 s, still running `test_evolve`,
  `test_evolve_runs`, `test_learner`, `test_learner_apart`; every file that ended was ok. With `--limit 1500` (only to
  see each file): `FAILED in 902.5 s: test_look, test_evolve_runs`; alone each passes (`test_look`: `Ran 4 tests in
  34.7s OK`; `test_evolve_runs`: `Ran 22 tests in 406.1s OK`). Neither touches the uploader; the box is shared with
  other sessions. The owner waived the limit for this push only: "Push now" (2026-12-19).
- The newest save is copied again once after each page server start (what went is kept in memory only): one save,
  5-10 s at the Mac's measured speed.
