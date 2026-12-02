# Reports from your Mac to Claude, through your S3 bucket

Your Mac's page server copies each world's database, `world.db` (its record, its charts, its tree of species and its
report: its state every 500 steps, its events, its errors), its saves and the server's own log to a private bucket in
your AWS account every 2 minutes. Claude reads the
bucket from its box. Both use your own AWS profile, `orr-personal`, already set up on the Mac and on Claude's box; Claude
never sees a key. Files are overwritten; the bucket deletes anything older than 7 days.

Below, `YOUR-BUCKET` is the bucket's name: pick your own (bucket names are global), and use it everywhere.

## 1. The bucket (AWS console, once)

1. S3 → **Create bucket**: name `YOUR-BUCKET`, any region; keep **Block all public access** on; create.
2. The bucket → **Management** → **Create lifecycle rule**: name `expire-after-7-days`, apply to all objects, action
   **Expire current versions of objects** after **7** days (and, if versioning is on, **Permanently delete noncurrent
   versions** after 1 day); create.

## 2. Connect, then start

On your Mac, in the `life` folder, once:

```
./connect-s3 YOUR-BUCKET
```

It says `connected` when your `orr-personal` profile reaches the bucket. From then on, `./start` sends the reports: it
says `reports copied to s3://YOUR-BUCKET/mac every 120 s (profile orr-personal)`. A failed copy is written to `runs/server.log`
("upload failed: ...") and tried again 2 minutes later; the game never stops for it.

## 3. Tell Claude the bucket's name

Claude then fetches a world's `world.db` (`aws s3 cp s3://YOUR-BUCKET/mac/<run>/world.db <a folder> --profile
orr-personal`), reads its tables with SQLite (`src/worlddb.py`: `states`, `events`, `errors`, `species_book`) and tells
you what it sees:
each world's state, its events (species splitting off and ending, Auto's nudges, starts, updates, stops), any error
with its traceback, the tree of species, and the server's log.

## What gets sent

| File | What | Kept |
|------|------|------|
| `<run>/world.db`, table `state` | every 500 steps: alive, species, generations, how smart, deaths by cause, Auto's level, every knob and cost, brain sizes | all |
| `<run>/world.db`, table `events` | starts, resumes, updates, stops; species splits and endings; Auto's nudges; placed creatures | all |
| `<run>/world.db`, table `errors` | every error in the world, with its traceback | all |
| `<run>/world.db`, tables `species`, `species_history` | the tree of species, and each species' numbers over time | all |
| `<run>/world.db`, tables `scoreboard`, `genes` | the world's whole history, a row every 250 steps (what the charts draw) | all |
| `<run>/world.db`, tables `run`, `run_updates` | the world's record: its seed, when it started, its updates, its seconds once ended | all |
| `<run>/saves/` | the world's saves | thinned (`src/upload.py`) |
| `server.log` | the page server's own log and errors | last 5,000 lines |
