"""A world's records in its own database (the owner, 2026-12-02: "we need to store there everything ... All the different
pages, all the data, the charts"; docs/superpowers/specs/2026-12-02-world-database-design.md): `runs/<world>/world.db`,
SQLite (Python's own: no server, nothing to install), in write-ahead-log mode so the page server reads while the world
writes, never waiting for it.

The only place that touches a world's database. `WorldDb` is the world's writer (only the world writes it); the
functions below read it (each opens it read-only, and a folder without one has no records). `ControlDb` is the control
room's own database, `runs/control.db`: the next world's rules. Saves, brains, pictures, logs and the live state stay
files.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DB_NAME = "world.db"
CONTROL_NAME = "control.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK (id = 1), data TEXT NOT NULL, seconds REAL);
CREATE TABLE IF NOT EXISTS run_updates (step INTEGER NOT NULL, at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS scoreboard (step INTEGER PRIMARY KEY, row TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS book (id INTEGER PRIMARY KEY CHECK (id = 1), data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS species (id INTEGER PRIMARY KEY, parent INTEGER, ended INTEGER, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS species_history (species INTEGER NOT NULL, step INTEGER NOT NULL, data TEXT NOT NULL,
                                            PRIMARY KEY (species, step));
CREATE TABLE IF NOT EXISTS genes (step INTEGER PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, step INTEGER, kind TEXT, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_by_step ON events (step);
CREATE INDEX IF NOT EXISTS events_by_kind ON events (kind, step);
CREATE TABLE IF NOT EXISTS state (step INTEGER PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS errors (id INTEGER PRIMARY KEY AUTOINCREMENT, step INTEGER, data TEXT NOT NULL);
"""
STEPPED = ("scoreboard", "genes", "species_history", "state")  # copied up to a step by their own `step`


def _path(folder: Path) -> Path:
    return Path(folder) / DB_NAME


class WorldDb:
    """The world's writer: its database opened (made with its tables the first time), in write-ahead-log mode."""

    def __init__(self, folder: Path) -> None:
        self.path = _path(folder)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, isolation_level=None)  # each write its own transaction, or one we open
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)

    def __enter__(self) -> WorldDb:
        return self

    def __exit__(self, *problem: Any) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    def _write(self, statements: Iterable[tuple]) -> None:
        """Several statements as one transaction: a reader sees all of them or none."""
        with self._db:
            self._db.execute("BEGIN")
            for sql, values in statements:
                self._db.execute(sql, values)

    def set_run(self, record: Dict[str, Any]) -> None:
        """The run's record (seed, kind, steps, started, where it came from); its updates are kept apart."""
        data = {k: v for k, v in record.items() if k != "updates"}
        self._write([("INSERT INTO run (id, data) VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET data = excluded.data",
                      (json.dumps(data),))])

    def add_update(self, step: int, at: str) -> None:
        self._write([("INSERT INTO run_updates (step, at) VALUES (?, ?)", (step, at))])

    def set_seconds(self, seconds: Optional[float]) -> None:
        """The seconds the run took once it ended (None: going on again)."""
        self._write([("UPDATE run SET seconds = ? WHERE id = 1", (seconds,))])

    def chart_point(self, step: int, row: Dict[str, Any], genes: Dict[str, Any], species_now: Dict[str, Any],
                    book: Optional[Dict[str, Any]]) -> None:
        """One chart point, whole: the scoreboard's row, the genes' histograms, each species' numbers, and the tree
        (None: the tree as it is)."""
        statements = [("INSERT OR REPLACE INTO scoreboard (step, row) VALUES (?, ?)", (step, json.dumps(row))),
                      ("INSERT OR REPLACE INTO genes (step, data) VALUES (?, ?)", (step, json.dumps(genes)))]
        statements += [("INSERT OR REPLACE INTO species_history (species, step, data) VALUES (?, ?, ?)",
                        (int(number), step, json.dumps(numbers))) for number, numbers in species_now.items()]
        if book is not None:
            statements += [("DELETE FROM species", ()),
                           ("INSERT OR REPLACE INTO book (id, data) VALUES (1, ?)",
                            (json.dumps({k: v for k, v in book.items() if k != "species"}),))]
            statements += [("INSERT INTO species (id, parent, ended, data) VALUES (?, ?, ?, ?)",
                            (s["id"], s["parent"], s["ended"], json.dumps(s))) for s in book["species"]]
        self._write(statements)

    def event(self, record: Dict[str, Any]) -> None:
        self._write([("INSERT INTO events (step, kind, data) VALUES (?, ?, ?)",
                      (record.get("step"), record.get("kind"), json.dumps(record)))])

    def state(self, record: Dict[str, Any]) -> None:
        self._write([("INSERT OR REPLACE INTO state (step, data) VALUES (?, ?)", (record["step"], json.dumps(record)))])

    def error(self, record: Dict[str, Any]) -> None:
        self._write([("INSERT INTO errors (step, data) VALUES (?, ?)", (record.get("step"), json.dumps(record)))])

    def copy_from(self, old: Path, step: int) -> None:
        """A resumed world's story so far: its parent's rows up to `step` in every table (the tree is the world's own,
        written at its first chart point)."""
        self._db.execute("ATTACH DATABASE ? AS old", (str(_path(old)),))
        try:
            with self._db:
                self._db.execute("BEGIN")
                for table in STEPPED:
                    self._db.execute(f"INSERT OR REPLACE INTO {table} SELECT * FROM old.{table} WHERE step <= ?", (step,))
                for table in ("events", "errors"):
                    columns = "step, kind, data" if table == "events" else "step, data"
                    self._db.execute(f"INSERT INTO {table} ({columns}) SELECT {columns} FROM old.{table} "
                                     f"WHERE step IS NULL OR step <= ? ORDER BY id", (step,))
        finally:
            self._db.execute("DETACH DATABASE old")

    def forget_after(self, step: int) -> None:
        """A world going on from its own save (Update code): its rows after that step forgotten in every table, as a
        resumed world keeps its parent's only up to the save."""
        statements = [(f"DELETE FROM {table} WHERE step > ?", (step,)) for table in STEPPED + ("events", "errors")]
        self._write(statements)

    def heartbeat(self) -> None:
        """Still alive (a paused world writes nothing): the page keeps it in Live."""
        os.utime(self.path)


# ---------- reads: each opens the database read-only; a folder without one has no records

def _reader(folder: Path) -> Optional[sqlite3.Connection]:
    path = _path(folder)
    if not path.exists():
        return None
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _all(folder: Path, sql: str, values: tuple = ()) -> List[tuple]:
    db = _reader(folder)
    if db is None:
        return []
    try:
        return db.execute(sql, values).fetchall()
    finally:
        db.close()


def run_record(folder: Path) -> Optional[Dict[str, Any]]:
    """The run's record (seed, kind, steps, started, where it came from): its updates in it when it has any."""
    found = _all(folder, "SELECT data FROM run WHERE id = 1")
    if not found:
        return None
    record = json.loads(found[0][0])
    updates = _all(folder, "SELECT step, at FROM run_updates ORDER BY rowid")
    if updates:
        record["updates"] = [{"step": step, "at": at} for step, at in updates]
    return record


def seconds(folder: Path) -> Optional[float]:
    found = _all(folder, "SELECT seconds FROM run WHERE id = 1")
    return found[0][0] if found else None


def rows(folder: Path) -> List[Dict[str, Any]]:
    """The scoreboard's rows, in step order."""
    return [json.loads(row) for (row,) in _all(folder, "SELECT row FROM scoreboard ORDER BY step")]


def species_book(folder: Path) -> Optional[Dict[str, Any]]:
    """The tree of species: next_id, alive, and every species in id order."""
    found = _all(folder, "SELECT data FROM book WHERE id = 1")
    if not found:
        return None
    return {**json.loads(found[0][0]),
            "species": [json.loads(d) for (d,) in _all(folder, "SELECT data FROM species ORDER BY id")]}


def thinned(lines: List[Dict], points: int) -> List[Dict]:
    """At most `points` of `lines`, evenly picked, the newest always."""
    if len(lines) <= points:
        return lines
    every = len(lines) / points
    return [lines[len(lines) - 1 - round(k * every)] for k in reversed(range(points))]


def species_history(folder: Path, species: int, points: int) -> List[Dict[str, Any]]:
    """One species' numbers at each chart point it was alive (its own rows only), at most `points` of them."""
    found = _all(folder, "SELECT step, data FROM species_history WHERE species = ? ORDER BY step", (species,))
    return thinned([{"step": step, **json.loads(data)} for step, data in found], points)


def genes(folder: Path, since: int, points: int) -> List[Dict[str, Any]]:
    """The genes' histograms from step `since` on, at most `points` of them."""
    found = _all(folder, "SELECT step, data FROM genes WHERE step >= ? ORDER BY step", (since,))
    return thinned([{"step": step, "genes": json.loads(data)} for step, data in found], points)


def events(folder: Path) -> List[Dict[str, Any]]:
    return [json.loads(d) for (d,) in _all(folder, "SELECT data FROM events ORDER BY id")]


def states(folder: Path) -> List[Dict[str, Any]]:
    return [json.loads(d) for (d,) in _all(folder, "SELECT data FROM state ORDER BY step")]


def errors(folder: Path) -> List[Dict[str, Any]]:
    return [json.loads(d) for (d,) in _all(folder, "SELECT data FROM errors ORDER BY id")]


def written(folder: Path) -> float:
    """When the world last wrote its database (its write-ahead log counts while it holds writes; a reader opening the
    database makes an empty one, which does not): 0 when it has none."""
    path, log = _path(folder), _path(folder).with_name(DB_NAME + "-wal")
    times = [path.stat().st_mtime] if path.exists() else []
    if log.exists() and log.stat().st_size > 0:
        times.append(log.stat().st_mtime)
    return max(times, default=0.0)


def snapshot(folder: Path, to: Path) -> None:
    """A consistent copy of the world's database at `to` (SQLite's own backup: whole even while the world writes)."""
    source, target = _reader(folder), sqlite3.connect(to)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()


class ControlDb:
    """The control room's own database (runs/control.db): the next world's rules."""

    def __init__(self, runs: Path) -> None:
        self.path = Path(runs) / CONTROL_NAME

    def _open(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path)
        db.execute("CREATE TABLE IF NOT EXISTS next_rules (name TEXT PRIMARY KEY, value REAL NOT NULL)")
        return db

    def next_rules(self) -> Dict[str, float]:
        if not self.path.exists():
            return {}
        db = self._open()
        try:
            return dict(db.execute("SELECT name, value FROM next_rules ORDER BY name").fetchall())
        finally:
            db.close()

    def set_next_rules(self, rules: Dict[str, float]) -> None:
        db = self._open()
        try:
            with db:
                db.execute("DELETE FROM next_rules")
                db.executemany("INSERT INTO next_rules (name, value) VALUES (?, ?)", sorted(rules.items()))
        finally:
            db.close()
