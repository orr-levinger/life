"""Existing worlds converted to their database (the owner, 2026-12-02: everything in the database;
docs/superpowers/specs/2026-12-02-world-database-design.md). `./start` runs it every time (the owner, 2026-12-04: "Start
should always migrate the local env"); a world converted already is skipped:

    python -m src.convert_to_db --runs runs [--s3 s3://bucket/prefix --profile orr-personal]

- On the disk: each world folder with the files the code before wrote (its record, its seconds, its scoreboard, its
  tree, its histories, its report) gets its `world.db`; its counts are checked, then those files go.
- In S3 (with --s3): each archived world that has those files and no `world.db` is fetched to a temporary folder,
  converted, and its `world.db` sent up; nothing in S3 is deleted (the old files stay as a backup).
- The control room's `next_world.json` goes into `runs/control.db`.
- A world's `control.json` that two writers mixed (before 2026-12-04) is repaired (`control.repair_control`).

The only code that reads the old files.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import worlddb
from .control import repair_control
from .scoreboard import migrate_scoreboard, read_rows
from .upload import S3
from .worlddb import DB_NAME, ControlDb, WorldDb

RECORD_FILES = ("run.json", "time.txt", "scoreboard.csv", "species.json", "species_history.jsonl", "genes.jsonl")
REPORT_FILES = ("events.jsonl", "state.jsonl", "errors.jsonl")


def _cell(text: str) -> Any:
    """A scoreboard cell as the world writes it: a number, or None when empty."""
    if text == "":
        return None
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def _lines(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def convert_world(folder: Path) -> bool:
    """One world folder's old files into its `world.db`, checked, then removed; False when it is no world of before (no
    `run.json`) or is converted already."""
    folder = Path(folder)
    if not (folder / "run.json").exists() or worlddb.run_record(folder) is not None:
        return False
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    scoreboard = folder / "scoreboard.csv"
    if scoreboard.exists():
        migrate_scoreboard(scoreboard)  # an older layout: the numbers it lacks, empty
    rows = [{key: _cell(value) for key, value in row.items()} for row in read_rows(scoreboard)] if scoreboard.exists() else []
    genes = {line["step"]: line["genes"] for line in _lines(folder / "genes.jsonl")}
    species = {line["step"]: line["species"] for line in _lines(folder / "species_history.jsonl")}
    book = json.loads((folder / "species.json").read_text(encoding="utf-8")) if (folder / "species.json").exists() else None
    report = {name: _lines(folder / "report" / name) for name in REPORT_FILES}
    by_step = {row["step"]: row for row in rows}
    steps = sorted({*by_step, *genes, *species})
    with WorldDb(folder) as db:
        db.set_run(record)
        for update in record.get("updates", []):
            db.add_update(update["step"], update["at"])
        if (folder / "time.txt").exists():
            db.set_seconds(float((folder / "time.txt").read_text()))
        for k, step in enumerate(steps):
            db.chart_point(step, by_step.get(step, {"step": step}), genes.get(step, {}), species.get(step, {}),
                           book if k == len(steps) - 1 else None)
        if book is not None and not steps:
            db.chart_point(0, {"step": 0}, {}, {}, book)
        for event in report["events.jsonl"]:
            db.event(event)
        for state in report["state.jsonl"]:
            db.state(state)
        for error in report["errors.jsonl"]:
            db.error(error)
    found = (len(worlddb.rows(folder)), len(worlddb.events(folder)), len(worlddb.states(folder)), len(worlddb.errors(folder)))
    expected = (len(steps), len(report["events.jsonl"]), len({s["step"] for s in report["state.jsonl"]}),
                len(report["errors.jsonl"]))
    if found != expected:
        raise RuntimeError(f"{folder.name}: the database holds {found}, the files {expected}; the files are kept")
    for name in RECORD_FILES:
        (folder / name).unlink(missing_ok=True)
    shutil.rmtree(folder / "report", ignore_errors=True)
    return True


def convert_s3(s3: S3, runs: Path) -> List[str]:
    """Each archived world (in S3, not on the disk) with the old files and no `world.db` converted, its `world.db` sent
    up; the names of those converted."""
    converted = []
    for name in s3.worlds() or []:
        if (Path(runs) / name).exists():
            continue  # on the disk: converted there
        files = set(s3.names(s3.key(name)) or ())
        if DB_NAME in files or "run.json" not in files:
            continue
        place = Path(tempfile.mkdtemp(prefix="convert-"))
        try:
            folder = place / name
            folder.mkdir()
            went = all(s3.fetch(s3.key(name, file), folder / file) for file in RECORD_FILES if file in files)
            if "report/" in files:
                for file in set(s3.names(s3.key(name, "report")) or ()) & set(REPORT_FILES):
                    went = went and s3.fetch(s3.key(name, "report", file), folder / "report" / file)
            if not went:
                print(f"{name}: not all of it came from S3; left as it is", flush=True)
                continue
            convert_world(folder)
            if s3.copy(folder / DB_NAME, s3.key(name, DB_NAME)):
                converted.append(name)
        finally:
            shutil.rmtree(place, ignore_errors=True)
    return converted


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Convert existing worlds to their database (once).")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--s3", default=None, help="an S3 place (s3://bucket/prefix) whose archived worlds to convert")
    parser.add_argument("--profile", default="orr-personal")
    args = parser.parse_args(argv)
    for folder in sorted(p for p in args.runs.iterdir() if p.is_dir()):
        if convert_world(folder):
            print(f"{folder.name}: converted", flush=True)
        if repair_control(folder):  # mixed by two writers before 2026-12-04
            print(f"{folder.name}: control file repaired", flush=True)
    rules = args.runs / "next_world.json"
    if rules.exists():
        ControlDb(args.runs).set_next_rules(json.loads(rules.read_text(encoding="utf-8"))["rules"])
        rules.unlink()
        print("next world's rules: converted", flush=True)
    if args.s3:
        for name in convert_s3(S3(args.s3, args.profile), args.runs):
            print(f"{name}: converted in S3 (its old files kept there)", flush=True)


if __name__ == "__main__":
    main()
