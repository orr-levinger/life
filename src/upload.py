"""The owner's Mac sends its worlds to their own S3 bucket (the owner, 2026-11-27: "a shared S3 bucket on my personal
AWS account"; 2026-12-01: "saving a world ... should create a copy in S3 automatically ... not even ever be stored on my
local machine. Maybe just for caching").

`S3`: the one place the AWS command-line tool runs (`aws s3 ...` with the owner's profile, which holds the keys, never
this code). A failure (no network, no tool, no profile) is written to the server's log and answered as False or None.

`Uploader`: every `EVERY` seconds, the page server's own log, then each world's changed parts are sent, the world that
wrote last first (the running one: the owner, 2026-12-19, "it should have saved all my sessions"; an old world's saves
once held it up past the Mac's whole session): its newest save, a consistent copy of its database `world.db` (every
record a page shows; copied), then its `saves/` and `best/` (synced). After its
saves are synced, S3's list of them is read, and
every save but the newest is deleted from the disk if S3 lists it and it has been on the disk for an hour (the owner,
2026-12-01: "very simple if the file is less then 1 hour old dont delte it": a save fetched for Go back is read by the
new world first): the disk keeps only a cache. S3 keeps a world's last `RECENT` steps of saves and the first save of
each `OLD_EVERY` steps before (`kept`); the uploader removes the rest. It never stops the page or a world.

`ServerLog`: the page server's own log (`runs/server.log`): what it prints and every error, each line with its time,
trimmed to its last `keep` lines.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

from . import worlddb
from .worlddb import DB_NAME

FOLDERS = ("saves", "best")  # a world's folders, synced: its saves and its best brains
SAVE_NAME = re.compile(r"^step-(\d{7})\.npz$")  # a save's file name (src/saves.py save_path)
RECENT = 20000  # S3 keeps every save of a world's last 20,000 steps (the owner, 2026-12-01: fewer old saves, "Yes")
OLD_EVERY = 10000  # and, before those, the first save of each 10,000 steps


def kept(steps: Set[int]) -> Set[int]:
    """The saves S3 keeps of a world's `steps`: every one within `RECENT` of the newest (the newest included), and the
    first of each `OLD_EVERY` steps before that."""
    if not steps:
        return set()
    newest = max(steps)
    recent = {step for step in steps if step >= newest - RECENT}
    first: Dict[int, int] = {}
    for step in sorted(steps - recent):
        first.setdefault(step // OLD_EVERY, step)
    return recent | set(first.values())


def newest_save(saves: Path) -> Optional[Path]:
    """A world's newest save on the disk (one being written, `.tmp`, never), or None."""
    if not saves.is_dir():
        return None
    found = [(int(m.group(1)), path) for path in saves.iterdir() if (m := SAVE_NAME.match(path.name))]
    return max(found)[1] if found else None


def last_written(folder: Path) -> float:
    """When a world last wrote: its database or its newest save, whichever is later (0 when neither)."""
    newest = newest_save(folder / "saves")
    return max(worlddb.written(folder), newest.stat().st_mtime if newest is not None else 0.0)


class ServerLog:
    KEEP = 5000

    def __init__(self, path: Path, keep: int = KEEP) -> None:
        self.path, self.keep = Path(path), keep
        self._lock = threading.Lock()
        self._lines: List[str] = self.path.read_text(encoding="utf-8").splitlines()[-keep:] if self.path.exists() else []

    def write(self, text: str) -> None:
        """Each line of `text`, with its time; the oldest dropped past `keep`."""
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        new = [f"{stamp} {line}" for line in text.splitlines() if line.strip()]
        if not new:
            return
        with self._lock:
            self._lines = (self._lines + new)[-self.keep:]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("\n".join(self._lines) + "\n", encoding="utf-8")

    def flush(self) -> None:  # a stream's
        pass


class S3:
    """The owner's bucket under `target` (e.g. s3://life-reports-e78c2aad/mac), reached with the AWS tool."""

    def __init__(self, target: str, profile: str, run: Callable = subprocess.run, log: Optional[ServerLog] = None) -> None:
        self.target, self.profile, self.run, self.log = target.rstrip("/"), profile, run, log

    def _aws(self, *words: str, none_is_empty: bool = False) -> Optional[str]:
        """The command's output, or None when it failed (said in the log). `none_is_empty`: a list of nothing, which
        the tool answers with exit 1 and no error, is an empty output."""
        quiet = [] if words[0] == "ls" else ["--only-show-errors"]  # ls has no such option (it fails with it)
        command = ["aws", "s3", *words, "--profile", self.profile, *quiet]
        try:
            done = self.run(command, capture_output=True, text=True, timeout=600)
            if none_is_empty and done.returncode == 1 and not (done.stderr or "").strip():
                return ""
            if done.returncode != 0:
                raise RuntimeError(done.stderr.strip() or f"exit {done.returncode}")
            return done.stdout or ""
        except Exception as problem:  # no network, no tool, no profile: said, and tried again next time
            if self.log is not None:
                self.log.write(f"upload failed: {' '.join(command[:5])}: {problem}")
            return None

    def key(self, *parts: str) -> str:
        return "/".join((self.target, *parts))

    def sync(self, local: Path, key: str) -> bool:
        return self._aws("sync", str(local), key, "--exclude", "*.tmp") is not None  # a save being written is not sent

    def copy(self, local: Path, key: str) -> bool:
        return self._aws("cp", str(local), key) is not None

    def fetch(self, key: str, local: Path) -> bool:
        return self._aws("cp", key, str(local)) is not None

    def names(self, key: str) -> Optional[List[str]]:
        """The names just under `key/` (a folder's end in "/"), or None when the list failed."""
        said = self._aws("ls", key.rstrip("/") + "/", none_is_empty=True)
        return None if said is None else [line.split()[-1] for line in said.splitlines() if line.strip()]

    def steps(self, world: str) -> Optional[Set[int]]:
        """The steps of the saves S3 holds of `world`, or None when the list failed."""
        names = self.names(self.key(world, "saves"))
        return None if names is None else {int(m.group(1)) for m in map(SAVE_NAME.match, names) if m}

    def worlds(self) -> Optional[List[str]]:
        """The worlds S3 holds (its folders), or None when the list failed."""
        names = self.names(self.target)
        return None if names is None else sorted(name.rstrip("/") for name in names if name.endswith("/"))

    def remove(self, world: str) -> bool:
        return self._aws("rm", self.key(world), "--recursive") is not None

    def remove_file(self, key: str) -> bool:
        return self._aws("rm", key) is not None


class Uploader:
    EVERY = 120.0  # seconds between two looks
    KEEP_NEW = 3600.0  # seconds a save stays on the disk at least, from when it came (`st_ctime`)

    def __init__(self, runs: Path, s3: S3, clock: Callable[[], float] = time.time) -> None:
        self.runs, self.s3, self.clock = Path(runs), s3, clock
        self.lock = threading.Lock()  # held while a world is sent, and by the page while it deletes or archives one
        self._sent: Dict[str, Tuple] = {}  # each part's look (its files and times) when it last went in full
        self._in_s3: Dict[str, Set[int]] = {}  # each world's saves in S3, at the last good list

    def in_s3(self, world: str) -> Set[int]:
        """The steps of `world`'s saves S3 held at the last good list (none before one)."""
        return set(self._in_s3.get(world, ()))

    @staticmethod
    def _look(path: Path) -> Tuple:
        """What a part is now: its files with their times (a file fetched with an old time still counts)."""
        if path.is_dir():
            return tuple(sorted((p.relative_to(path).as_posix(), p.stat().st_mtime) for p in path.rglob("*") if p.is_file()))
        return (path.stat().st_mtime,)

    def _trim(self, folder: Path) -> bool:
        """S3's list of the world's saves read; the old saves `kept` drops removed from S3; every save but the newest
        deleted from the disk if S3 listed it and it came over an hour ago. Whether the trim is complete (False: the
        list or a removal failed, or a save waits for its hour)."""
        listed = self.s3.steps(folder.name)
        if listed is None:
            return False
        complete = True
        in_s3 = set(listed)
        for step in sorted(listed - kept(listed)):
            if self.s3.remove_file(self.s3.key(folder.name, "saves", f"step-{step:07d}.npz")):
                in_s3.discard(step)
            else:
                complete = False  # tried again next time
        self._in_s3[folder.name] = in_s3
        disk = sorted((int(m.group(1)), p) for p in (folder / "saves").iterdir() if (m := SAVE_NAME.match(p.name)))
        for step, path in disk[:-1]:
            if step not in listed:
                continue
            if self.clock() - path.stat().st_ctime < self.KEEP_NEW:
                complete = False  # looked at again next time
                continue
            path.unlink()
        return complete

    def _world(self, folder: Path, force: bool) -> bool:
        """One world's changed parts sent (every part when `force`): its newest save first, then its database, then its
        folders, its saves then trimmed; whether all of them went."""
        went = True
        saves = folder / "saves"
        newest = newest_save(saves)
        if newest is not None and (force or self._sent.get(str(saves)) != self._look(saves)):
            went = self.s3.copy(newest, self.s3.key(folder.name, "saves", newest.name))  # sync then skips it
        database = folder / DB_NAME
        look = (worlddb.written(folder),)
        if database.exists() and (force or self._sent.get(str(database)) != look):
            sent = self._send_database(folder)
            went = went and sent
            if sent:
                self._sent[str(database)] = look
        for part in FOLDERS:
            path = folder / part
            if not path.exists() or (not force and self._sent.get(str(path)) == self._look(path)):
                continue
            look = self._look(path)
            sent = (self.s3.sync(path, self.s3.key(folder.name, part)) if path.is_dir()
                    else self.s3.copy(path, self.s3.key(folder.name, part)))
            went = went and sent
            if not sent:
                continue
            if part == "saves":
                if not self._trim(folder):
                    continue
                look = self._look(path)
            self._sent[str(path)] = look
        return went

    def _send_database(self, folder: Path) -> bool:
        """The world's database sent as a consistent copy (SQLite's backup, whole even while the world writes)."""
        place = Path(tempfile.mkdtemp(prefix="world-db-"))
        try:
            copy = place / DB_NAME
            worlddb.snapshot(folder, copy)
            return self.s3.copy(copy, self.s3.key(folder.name, DB_NAME))
        finally:
            shutil.rmtree(place, ignore_errors=True)

    def send_all(self, folder: Path) -> bool:
        """Every part of one world sent now (Archive's first step; the caller holds `lock`); True only if every one
        went."""
        return self._world(Path(folder), force=True)

    def forget(self, world: str) -> None:
        """A world gone from the disk (deleted or archived): what was sent of it, and its saves in S3, forgotten."""
        self._in_s3.pop(world, None)
        inside = str(self.runs / world)
        for path in [p for p in self._sent if p == inside or p.startswith(inside + "/") or p.startswith(inside + "\\")]:
            del self._sent[path]

    def once(self) -> None:
        """One look: the server's log, then every world's changed parts (its saves then trimmed), the world that wrote
        last first."""
        log = self.runs / "server.log"
        if log.exists() and self._sent.get(str(log)) != self._look(log):
            look = self._look(log)
            if self.s3.copy(log, self.s3.key("server.log")):
                self._sent[str(log)] = look
        worlds = sorted((p for p in self.runs.iterdir() if p.is_dir()), key=lambda p: (last_written(p), p.name),
                        reverse=True)
        for folder in worlds:
            with self.lock:
                if folder.exists():  # not deleted or archived meanwhile
                    self._world(folder, force=False)

    def start(self) -> threading.Thread:
        def forever() -> None:
            while True:
                try:
                    self.once()
                except Exception as problem:  # never the page's end
                    if self.s3.log is not None:
                        self.s3.log.write(f"upload failed: {problem}")
                time.sleep(self.EVERY)
        thread = threading.Thread(target=forever, daemon=True, name="upload")
        thread.start()
        return thread
