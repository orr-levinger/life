"""The viewer and control room: a page that redraws every 2 seconds from the runs' scoreboards, and starts, steers and
stops worlds.

    python -m src.viewer [--runs runs] [--port 8765]        then open http://localhost:8765

Live shows the worlds in progress (or says plainly that nothing is running) with Start, Stop, Pause, the Auto / Manual
switch and a slider for every knob; History keeps every past run. Any world's save can be resumed as a new world. The server listens on this machine only, and its two
writing requests accept JSON only, which another website cannot send to it.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set
from urllib.parse import parse_qs, unquote, urlparse

from .control import (HUNTERS, MODES, WATCH_LEASE, Control, knob_values, new_run_folder, read_control,
                      settings_from, watch_speed_from, write_control)
from .dial import KNOBS, LEVERS, TYPE_LEVERS, value
from .evolve import SPECIES
from .price import price
from .saves import FIRST_PLANET, FLAT_WORLD, SAVES, SaveError, save_format, save_header, save_path, saves_of
from .groups import groups
from .rules import (COST_NAMES, EDITABLE_GENES, GENE_MEANS, GROUPS, RULES, check, check_genes, gene_limits, means,
                    starting_rules)
from .scoreboard import ROW_KEYS
from . import worlddb
from .worlddb import DB_NAME, ControlDb
from .settings import START, Settings
from .upload import S3, ServerLog, Uploader

PAGE = Path(__file__).with_name("viewer.html")
STATIC = Path(__file__).with_name("static")  # three.js and the page's own scripts, served as they are
STATIC_TYPES = {".js": "text/javascript; charset=utf-8", ".html": "text/html; charset=utf-8", ".txt": "text/plain; charset=utf-8"}
REPO = Path(__file__).resolve().parent.parent
RUNNING_WITHIN = 180.0  # seconds: a run with no end that wrote its scoreboard this recently is still running
MAX_RUNNING = 2  # the box has 4 cores
MAX_BODY = 10_000  # bytes a request may send
HANDOVER_WAIT = 300.0  # seconds Update code waits for a world to save and end before giving up
HANDOVER_LOOK = 0.2
KNOB_LABELS = {  # what the page calls each knob, and how far one notch of its slider moves it
    "grass_per_patch": ("Grass per patch", 0.1),
    "max_fruit": ("Fruit pieces at most", 1.0),
    "max_critters": ("Critters at most", 1.0),
    "max_plankton": ("Plankton at most", 1.0),
    "food_energy": ("Energy per food", 0.5),
    "food_per_step": ("New food per step", 0.05),
    "fruit_rate": ("Fruit a tree drops per step", 0.002),
    "lifespan": ("Lifespan (steps)", 50.0),
}
Launch = Callable[[List[str], Path], object]  # starts a world: its command and its folder; returns its process


def runs(folder: Path, in_s3: Callable[[str], Set[int]] = lambda name: set()) -> List[Dict]:
    """Every run under `folder`, newest first: its record (seed, kind, steps asked for or None, when it started), its
    rows as numbers (an empty cell is None), the seconds it took once finished, its mode (Auto or Manual), and its
    status: "running" while it keeps writing, "finished" once it has ended, "stopped" when it ended without finishing."""
    found = []
    for run in folder.iterdir():
        record = worlddb.run_record(run) if run.is_dir() else None  # a world: a folder whose database has its record
        if record is None:
            continue
        seconds = worlddb.seconds(run)
        written = worlddb.written(run)
        picture = run / "view.json"  # a world watched slowly writes a row seldom but its picture every step
        if picture.exists():
            written = max(written, picture.stat().st_mtime)
        if seconds is not None:
            status = "finished"
        elif time.time() - written <= RUNNING_WITHIN:
            status = "running"
        else:
            status = "stopped"
        control = read_control(run)
        found.append({
            **record, "name": run.name, "status": status,
            "mode": control.mode if control is not None else "auto",
            "paused": control.paused if control is not None else False,
            "saves": len(saves_of(run, in_s3(run.name))),  # on the disk and in S3
            "rows": [{key: row.get(key) for key in ROW_KEYS} for row in worlddb.rows(run)],  # a newer number: None
            "seconds": seconds,
        })
    return sorted(found, key=lambda run: run["started"], reverse=True)


def knobs() -> Dict:
    """The sliders the page shows: every knob's ends and starting value, and the hunters switch."""
    sliders = []
    for knob in (k for k in KNOBS if not k.cost):  # the costs are rules: their sliders are listed below
        label, step = KNOB_LABELS[knob.name]
        sliders.append({"name": knob.name, "label": label, "easiest": knob.easiest, "hardest": knob.hardest,
                        "start": value(START, knob.name), "step": step})
    costs = [{"name": r.name, "label": r.words, "low": r.low, "high": r.high, "start": r.start, "step": r.high / 300.0}
             for r in RULES if r.group == "costs" and r.name in COST_NAMES]  # the owner's sliders, never Auto's
    helps = {"levers": list(LEVERS), "types": {kind: list(levers) for kind, levers in TYPE_LEVERS.items()}}  # Auto's
    # help by type (src/dial.py): each lever, and each type's levers
    return {"knobs": sliders, "costs": costs, HUNTERS: START.attacks, "helps": helps}


def _on_its_own() -> Dict:
    """How a world is started so it does not belong to the page server: restarting the server leaves it running."""
    if os.name == "nt":
        return {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                | subprocess.CREATE_BREAKAWAY_FROM_JOB}
    return {"start_new_session": True}


def _launch(command: List[str], folder: Path) -> subprocess.Popen:
    environment = {**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"}
    with open(folder / "run.log", "a") as log:  # the world keeps its own copy of the handle
        return subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                **_on_its_own())


class Refused(Exception):
    """A request the server will not carry out: its HTTP status and the reason in plain words."""

    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status = status


class Controls:
    """Starting, steering and stopping worlds under `folder`."""

    def __init__(self, folder: Path, launch: Launch, uploader: Optional[Uploader] = None) -> None:
        self.folder = folder
        self.launch = launch
        self.uploader = uploader  # with S3: the saves it holds, and where a save not on the disk is fetched from
        self.started: Dict[str, object] = {}  # this server's worlds by name: a world just started has no rows yet
        self.writing = threading.RLock()  # one change to the worlds' controls at a time: a pause is never written over

    def _running(self) -> Dict[str, Dict]:
        return {run["name"]: run for run in runs(self.folder, self.in_s3) if run["status"] == "running"}

    def _live_names(self) -> Set[str]:
        """The worlds alive now: running, or just started by this server (no rows yet)."""
        return set(self._running()) | {name for name, process in self.started.items() if process.poll() is None}

    def _pause_others(self, name: str) -> None:
        """Every live world but `name` paused, nothing else of it changed: one world runs at a time (the owner,
        2026-12-13: "it should be possible only to run 1 at a time the others must pouse")."""
        with self.writing:
            for other in self._live_names() - {name}:
                current = read_control(self.folder / other)
                if current is not None and not current.paused:
                    write_control(self.folder / other, dataclasses.replace(current, paused=True))

    def in_s3(self, name: str) -> Set[int]:
        """The steps of a world's saves in S3 (none without S3)."""
        return set() if self.uploader is None else self.uploader.in_s3(name)

    def _on_disk(self, save: Path) -> Path:
        """`save`, fetched from S3 first when the disk no longer has it."""
        if not save.exists() and self.uploader is not None:
            world = save.parent.parent.name
            if not self.uploader.s3.fetch(self.uploader.s3.key(world, SAVES, save.name), save):
                raise Refused(502, f"{world}: the save {save.name} could not be fetched from S3")
        return save

    def start(self, body: Dict) -> Dict:
        """A new world: of a species and seed, or resumed from a save (`from: {run, step}`)."""
        mode = body.get("mode")
        if mode not in MODES:
            raise Refused(400, f"mode must be one of {', '.join(MODES)}")
        settings = (self._settings(body.get("settings"), START, {**starting_rules(), **self._next_rules()})
                    if body.get("settings") is not None else None)
        if body.get("from") is not None:
            return {"name": self._start_from(self._save(body["from"]), mode, settings).name}
        species, seed = body.get("species"), body.get("seed")
        if species not in SPECIES:
            raise Refused(400, f"species must be one of {', '.join(SPECIES)}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise Refused(400, "seed must be a whole number, 0 or more")
        self._room_for_one()
        folder = self._launch_new(seed, species, ["--seed", str(seed), "--species", species], mode, settings,
                                  self._next_rules() or None)  # a new world: the owner's rules
        return {"name": folder.name}

    def _start_from(self, save: Path, mode: str, settings: Optional[Settings]) -> Path:
        """A new world from a save (its own rules, converted by the save loader when the save is from older code)."""
        save = self._on_disk(save)
        try:
            header = save_header(save)
        except SaveError as problem:  # a flat world from before the sphere, or a broken save: nothing starts
            raise Refused(409, str(problem)) from problem
        self._room_for_one()
        return self._launch_new(header["seed"], header["kind"], ["--resume", str(save.resolve())], mode, settings, None)

    def _room_for_one(self) -> None:
        if len(self._live_names()) >= MAX_RUNNING:
            raise Refused(409, f"{MAX_RUNNING} worlds are running already: stop one first")

    def _launch_new(self, seed: int, kind: str, how: List[str], mode: str, settings: Optional[Settings],
                    rules: Optional[Dict[str, float]]) -> Path:
        folder = new_run_folder(self.folder, seed, kind)
        folder.mkdir(parents=True)
        self._pause_others(folder.name)
        write_control(folder, Control(mode, settings, False, rules=rules))
        command = [sys.executable, "-m", "src.evolve", *how, "--forever", "--mode", mode, "--out", str(folder.resolve())]
        self.started[folder.name] = self.launch(command, folder)
        return folder

    def _run_folder(self, name: object) -> Path:
        if not isinstance(name, str) or name not in {run.name for run in self.folder.iterdir()}:
            raise Refused(404, f"no world called {name!r}")
        return self.folder / name

    def _save(self, source: object) -> Path:
        if not isinstance(source, dict):
            raise Refused(400, "from must say the world and the step: {run, step}")
        run, step = self._run_folder(source.get("run")), source.get("step")
        if step not in saves_of(run, self.in_s3(run.name)):
            raise Refused(404, f"{run.name} has no save at step {step}")
        return save_path(run, step)

    # ---- Delete, Archive, Archived and Restore (the owner, 2026-12-01: "add delete button that deletes the files
    # locally and archive that deletes it locally but not in s3 and show archived to restore"; Delete: "Yes, everywhere")
    def _ended_world(self, body: Dict) -> Path:
        folder = self._run_folder(body.get("run"))
        process = self.started.get(folder.name)
        if folder.name in self._running() or (process is not None and process.poll() is None):
            raise Refused(409, f"{folder.name} is running: stop it first")
        return folder

    def _with_s3(self, what: str) -> Uploader:
        if self.uploader is None:
            raise Refused(400, f"{what} needs S3, and this server has none (--report-to)")
        return self.uploader

    def delete(self, body: Dict) -> Dict:
        """A world gone for good: from the disk, and from S3 when there is one."""
        folder = self._ended_world(body)
        if self.uploader is None:
            shutil.rmtree(folder)
            return {"deleted": folder.name}
        with self.uploader.lock:
            shutil.rmtree(folder)
            self.uploader.forget(folder.name)
            if not self.uploader.s3.remove(folder.name):
                raise Refused(502, f"{folder.name}: deleted from this computer, but S3 did not remove it (see the "
                                   "server's log)")
        return {"deleted": folder.name}

    def archive(self, body: Dict) -> Dict:
        """A world off the disk, kept in S3: everything sent first; nothing removed unless all of it went."""
        uploader = self._with_s3("Archive")
        folder = self._ended_world(body)
        with uploader.lock:
            if not uploader.send_all(folder):
                raise Refused(502, f"{folder.name} not archived: S3 did not take it all (see the server's log)")
            shutil.rmtree(folder)
            uploader.forget(folder.name)
        return {"archived": folder.name}

    def archived(self) -> Dict:
        """The worlds in S3 that are not on the disk, each with its newest save's step (None: no saves)."""
        if self.uploader is None:
            return {"s3": False, "worlds": []}
        s3 = self.uploader.s3
        listed = s3.worlds()
        if listed is None:
            raise Refused(502, "S3 could not be read (see the server's log)")
        here = {path.name for path in self.folder.iterdir()}
        worlds = []
        for name in listed:
            if name not in here:
                steps = s3.steps(name)
                worlds.append({"name": name, "newest": max(steps) if steps else None})
        return {"s3": True, "worlds": worlds}

    def restore(self, body: Dict) -> Dict:
        """An archived world back on the disk: its database (its record, charts, species and report) and its newest
        save (older saves are fetched when needed)."""
        s3 = self._with_s3("Restore").s3
        name = body.get("run")
        listed = s3.worlds()
        if listed is None:
            raise Refused(502, "S3 could not be read (see the server's log)")
        if not isinstance(name, str) or name not in listed:
            raise Refused(404, f"S3 has no world called {name!r}")
        folder = self.folder / name
        if folder.exists():
            raise Refused(409, f"{name} is on this computer already")
        files = set(s3.names(s3.key(name)) or ())
        steps = s3.steps(name) if f"{SAVES}/" in files else set()
        went = DB_NAME not in files or s3.fetch(s3.key(name, DB_NAME), folder / DB_NAME)
        if steps:
            newest = save_path(folder, max(steps))
            went = went and s3.fetch(s3.key(name, SAVES, newest.name), newest)
        if not went or worlddb.run_record(folder) is None:
            shutil.rmtree(folder, ignore_errors=True)
            raise Refused(502, f"{name} not restored: S3 did not give it all (see the server's log)")
        return {"restored": name}

    def saves(self, name: Optional[str]) -> List[int]:
        folder = self._run_folder(name)
        return saves_of(folder, self.in_s3(folder.name))

    def now(self, name: Optional[str]) -> bytes:
        """The world's numbers right now (it writes them every 25 steps); null before its first ones (or for a world
        made by older code, which writes none)."""
        numbers = self._run_folder(name) / "now.json"
        return numbers.read_bytes() if numbers.exists() else b"null"

    def price(self, body: Dict) -> Dict:
        """What a creature of Make's genes costs and can do in a running world, by that world's rules now (src/price.py)."""
        genes = body.get("genes")
        if not isinstance(genes, dict):
            raise Refused(400, "genes must map each gene to its value")
        return price(genes, self._world_rules(self._run_folder(body.get("run"))))

    def genes(self, name: Optional[str], since: int, points: int) -> List[Dict]:
        """A world's genes at each chart point (the History heatmaps) from step `since` on, at most `points` of them,
        evenly picked, the newest always."""
        return worlddb.genes(self._run_folder(name), since, points)

    def species_history(self, name: Optional[str], number: str, points: int) -> List[Dict]:
        """One species' numbers at each chart point it was alive (only its own rows are read), at most `points` of
        them, evenly picked, the newest always."""
        folder = self._run_folder(name)
        return worlddb.species_history(folder, int(number), points) if number.isdigit() else []

    def alive(self, name: Optional[str]) -> bytes:
        """Every living creature of a world (it writes them every few seconds), each with its types (src/groups.py,
        worked out now); null before the first list."""
        folder = self._run_folder(name)
        living = folder / "alive.json"
        if not living.exists():
            return b"null"
        answer = json.loads(living.read_text(encoding="utf-8"))
        sizes = gene_limits(self._world_rules(folder), "size")
        for c in answer["creatures"]:
            c["groups"] = groups({**c, "love": c.get("love_of_babies")}, sizes)
        return json.dumps(answer).encode("utf-8")

    def _next_rules(self) -> Dict[str, float]:
        """The owner's changes to the rules of the next new world (kept in the control room's database)."""
        known = starting_rules()  # a rule that has since become a knob (a cost, 2026-11-26) is dropped
        return {name: value for name, value in ControlDb(self.folder).next_rules().items() if name in known}

    def next_rules(self, body: Dict) -> Dict:
        """Changes the rules the next new world starts on, each checked like a running world's."""
        given = body.get("rules")
        if not isinstance(given, dict):
            raise Refused(400, "rules must map each rule to its new value")
        values, changes = {**starting_rules(), **self._next_rules()}, self._next_rules()
        for name, value in given.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise Refused(400, f"{name} must be a number, not {value!r}")
            problem = check(values, name, float(value))
            if problem:
                raise Refused(400, problem)
            values[name] = changes[name] = float(value)
        ControlDb(self.folder).set_next_rules(changes)
        return {"rules": changes}

    def rules(self, name: Optional[str]) -> Dict:
        """Every rule with its value in the world now (its owner's change waiting for the world counts already); with
        no world named, the rules the next new world starts on."""
        values = self._world_rules(self._run_folder(name)) if name else {**starting_rules(), **self._next_rules()}
        return {"groups": [{"name": name, "title": title} for name, title in GROUPS], "genes": GENE_MEANS, "next": not name,
                "rules": [{"name": r.name, "group": r.group, "words": r.words, "means": means(r.name), "start": r.start,
                           "low": r.low, "high": r.high, "value": values.get(r.name, r.start)} for r in RULES]}

    def _world_rules(self, folder: Path) -> Dict[str, float]:
        numbers = folder / "now.json"
        now = json.loads(numbers.read_text()) if numbers.exists() else None
        values = dict(now["rules"]) if now and "rules" in now else starting_rules()
        pending = read_control(folder)
        return {**values, **(pending.rules if pending and pending.rules else {})}

    def _rule_changes(self, folder: Path, given: object, current: Optional[Dict[str, float]]) -> Dict[str, float]:
        """The owner's rule changes so far with `given` added, each checked against the world's rules."""
        if not isinstance(given, dict):
            raise Refused(400, "rules must map each rule to its new value")
        values, changes = self._world_rules(folder), dict(current or {})
        for name, value in given.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise Refused(400, f"{name} must be a number, not {value!r}")
            problem = check(values, name, float(value))
            if problem:
                raise Refused(400, problem)
            values[name] = changes[name] = float(value)
        return changes

    def control(self, body: Dict) -> Dict:
        with self.writing:
            return self._control(body)

    def _control(self, body: Dict) -> Dict:
        running = self._running()
        name = body.get("run")
        if name not in running:
            raise Refused(404, f"no world called {name!r} is running")
        folder = self.folder / name
        current = read_control(folder) or Control("auto", None, False)
        mode = body.get("mode", current.mode)
        if mode not in MODES:
            raise Refused(400, f"mode must be one of {', '.join(MODES)}")
        settings = current.settings if mode == "manual" else None
        hunters = current.hunters if mode == "auto" else None
        if body.get("settings") is not None:
            given = body["settings"]
            if mode != "manual" and isinstance(given, dict) and set(given) == {HUNTERS}:
                if not isinstance(given[HUNTERS], bool):
                    raise Refused(400, "hunters must be true or false")
                hunters = given[HUNTERS]  # the hunters switch works in Auto too
            elif mode != "manual":
                raise Refused(409, "switch to Manual to turn the knobs")
            else:
                settings = self._settings(given, settings or self._now(running[name]),
                                          self._world_rules(self._run_folder(name)))
        stop, paused = body.get("stop", current.stop), body.get("paused", current.paused)
        if not isinstance(stop, bool):
            raise Refused(400, "stop must be true or false")
        if not isinstance(paused, bool):
            raise Refused(400, "paused must be true or false")
        watch_until, watch_speed = current.watch_until, current.watch_speed
        if "watch_speed" in body:
            try:
                watch_speed = watch_speed_from(body["watch_speed"])
            except ValueError as problem:
                raise Refused(400, str(problem)) from problem
        if "watch" in body:
            if not isinstance(body["watch"], bool):
                raise Refused(400, "watch must be true or false")
            watch_until = time.time() + WATCH_LEASE if body["watch"] else None  # the page renews it while it watches
        rules = current.rules
        if "rules" in body:
            rules = self._rule_changes(folder, body["rules"], current.rules)
        edit = current.edit
        if "edit" in body:
            given = body["edit"]
            if not isinstance(given, dict) or isinstance(given.get("id"), bool) or not isinstance(given.get("id"), int):
                raise Refused(400, "edit must name a creature's id and its genes")
            problem = check_genes(self._world_rules(folder), given.get("genes"))
            if problem:
                raise Refused(400, problem)
            edit = {"seq": time.time_ns(), "id": given["id"], "genes": given["genes"]}
        follow = current.follow
        if "follow" in body:  # whom the owner follows: the world sends its pixels and ears
            follow = body["follow"]
            if follow is not None and (isinstance(follow, bool) or not isinstance(follow, int)):
                raise Refused(400, "follow must be a creature's id or null")
        place = current.place
        if "place" in body:  # the owner's creature, to be placed where they clicked
            place = {"seq": time.time_ns(), **self._place(folder, body["place"])}
        update = body.get("update", False)
        if not isinstance(update, bool):
            raise Refused(400, "update must be true or false")
        back_to = None
        if "back_to" in body:  # back in time: this world saves and ends, then a new world goes on from that save
            back_to = self._save({"run": name, "step": body["back_to"]})
            stop, paused = True, False
        if update:  # the world saves and ends; then it goes on from that save with today's code, in the same run
            saved = saves_of(folder)
            if saved and 0 < save_format(save_path(folder, saved[-1])) < FIRST_PLANET:
                raise Refused(409, f"{name}: {FLAT_WORLD} (it keeps running on the code it started with)")
            stop, paused = True, False
        write_control(folder, Control(mode, settings, stop, watch_until, watch_speed, paused, hunters, rules, edit,
                                      follow, place))
        if not paused and not stop:  # it runs: the others pause
            self._pause_others(name)
        if update:
            threading.Thread(target=self._hand_over, args=(folder,), daemon=True).start()
        if back_to is not None:
            threading.Thread(target=self._go_back, args=(folder, back_to, mode), daemon=True).start()
        return {"mode": mode, "settings": None if settings is None else knob_values(settings), "stop": stop,
                "paused": paused, "watching": watch_until is not None, "watch_speed": watch_speed, "updating": update,
                "going_back": None if back_to is None else body["back_to"],
                "placing": place["seq"] if "place" in body else None}

    def _ended(self, folder: Path, what: str) -> bool:
        """Waits for the world to save and end (its seconds in its database); False, said in the log, when it does not in
        time."""
        deadline = time.monotonic() + HANDOVER_WAIT
        while worlddb.seconds(folder) is None:
            if time.monotonic() > deadline:
                print(f"{what}: {folder.name} did not end within {HANDOVER_WAIT:.0f} s; nothing was started", flush=True)
                return False
            time.sleep(HANDOVER_LOOK)
        return True

    def _place(self, folder: Path, given: object) -> Dict:
        """The owner's creature to place, checked: a point (three numbers, not all 0), every gene within the world's
        limits, and a brain: new, the smartest's, or a creature's by its id."""
        if not isinstance(given, dict) or set(given) != {"spot", "genes", "brain"}:
            raise Refused(400, "place must say the spot, the genes and the brain")
        spot = given["spot"]
        if not (isinstance(spot, list) and len(spot) == 3 and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in spot)
                and any(spot)):
            raise Refused(400, "the spot must be a point: three numbers, not all 0")
        genes = given["genes"]
        missing = sorted({*EDITABLE_GENES, "layers", "neurons"} - set(genes if isinstance(genes, dict) else ()))
        if missing:
            raise Refused(400, f"a creature needs every gene; missing: {', '.join(missing)}")
        problem = check_genes(self._world_rules(folder), genes)
        if problem:
            raise Refused(400, problem)
        brain = given["brain"]
        kinds = {"new": set(), "smartest": set(), "creature": {"id"}}
        if not (isinstance(brain, dict) and brain.get("kind") in kinds and set(brain) == {"kind", *kinds[brain["kind"]]}
                and (brain["kind"] != "creature" or (isinstance(brain["id"], int) and not isinstance(brain["id"], bool)))):
            raise Refused(400, "the brain must be new, the smartest's, or a creature's: {kind: creature, id}")
        return {"spot": [float(x) for x in spot], "genes": genes, "brain": brain}

    def _go_back(self, folder: Path, save: Path, mode: str) -> None:
        """Back in time: once the world has saved and ended (it stays in History), a new world from the chosen save, in
        the same mode, with the knobs it had then (the save's own)."""
        if not self._ended(folder, "Go back"):
            return
        process = self.started.get(folder.name)
        deadline = time.monotonic() + HANDOVER_WAIT
        while process is not None and process.poll() is None and time.monotonic() < deadline:  # its process gone too
            time.sleep(HANDOVER_LOOK)
        try:
            self._start_from(save, mode, None)
        except Refused as problem:
            print(f"Go back: {folder.name} to {save.name}: {problem}", flush=True)

    def _hand_over(self, folder: Path) -> None:
        """Update code: waits for the world to save and end, then starts it again from its last save, same run."""
        if not self._ended(folder, "Update code"):
            return
        save = save_path(folder, saves_of(folder)[-1])  # the world, going on, clears its own seconds
        self._pause_others(folder.name)
        current = read_control(folder)
        write_control(folder, Control(current.mode, current.settings, False, current.watch_until, current.watch_speed,
                                      False, current.hunters, current.rules))  # the owner's rule changes wait on
        steps = worlddb.run_record(folder)["steps"]
        length = ["--forever"] if steps is None else ["--steps", str(steps)]
        command = [sys.executable, "-m", "src.evolve", "--resume", str(save.resolve()), "--continue", *length,
                   "--out", str(folder.resolve())]
        self.started[folder.name] = self.launch(command, folder)

    def species(self, name: Optional[str]) -> bytes:
        """A world's tree of species (written at each chart point)."""
        folder = self._run_folder(name)
        book = worlddb.species_book(folder)
        if book is None:
            raise Refused(404, "that world has no tree of species yet")
        sizes = gene_limits(self._world_rules(folder), "size")
        for s in book["species"]:  # each one's types then and now (src/groups.py, worked out now: 2026-12-05)
            s["groups"] = {when: groups(s[when], sizes) if s.get(when) else None for when in ("start", "now")}
        return json.dumps(book).encode("utf-8")

    def water(self, name: Optional[str]) -> bytes:
        """The picture of a world's water (`water.png`, written when it starts): its seas, lakes and rivers."""
        picture = self._run_folder(name) / "water.png"
        if not picture.exists():
            raise Refused(404, "that world has no water of its planet")
        return picture.read_bytes()

    def view(self, name: Optional[str]) -> bytes:
        """The picture a watched world last drew (it is drawn 10 to 30 times a second, so no scoreboard is read)."""
        folder = self._run_folder(name)
        control = read_control(folder)
        picture = folder / "view.json"
        if control is None or not control.watched(time.time()) or not picture.exists():
            raise Refused(404, "that world is not being watched")
        return picture.read_bytes()

    @staticmethod
    def _settings(given: object, base: Settings, rules: Dict[str, float]) -> Settings:
        """The owner's knob values, each checked against the world's own knob ends."""
        if not isinstance(given, dict):
            raise Refused(400, "settings must be an object of knob values")
        try:
            return settings_from(given, base, rules)
        except ValueError as problem:
            raise Refused(400, str(problem)) from problem

    @staticmethod
    def _now(run: Dict) -> Settings:
        """The world's settings as its last row shows them (the start, before its first row)."""
        if not run["rows"]:
            return START
        last = run["rows"][-1]  # a knob a row from before it has no number for keeps its start
        known = {k.name: last[k.name] for k in KNOBS if not k.cost and last.get(k.name) is not None}
        return settings_from({**known, HUNTERS: bool(last["hunters"])}, START, ends=False)  # the world's own numbers


@functools.lru_cache(maxsize=None)
def code_version() -> str:
    """The commit this page server's code is (its checkout's `git rev-parse --short HEAD`), read at the first ask
    (the owner, 2026-12-05: the page's address says "what version I'm in"); "unknown" when git cannot say, said in
    the log."""
    try:
        done = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True, timeout=10, check=True)
        return done.stdout.strip()
    except (OSError, subprocess.SubprocessError) as problem:
        print(f"code version unknown: {problem}")
        return "unknown"


def make_server(folder: Path, port: int, launch: Launch = _launch,
                uploader: Optional[Uploader] = None) -> ThreadingHTTPServer:
    controls = Controls(folder, launch, uploader)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.startswith("/data"):
                self._send(200, runs(folder, controls.in_s3))
            elif self.path.startswith("/knobs"):
                self._send(200, knobs())
            elif self.path.startswith("/version"):
                self._send(200, {"commit": code_version()})
            elif urlparse(self.path).path == "/species":  # not /species_history
                try:
                    self._raw(200, controls.species(parse_qs(urlparse(self.path).query).get("run", [None])[0]),
                              "application/json")
                except Refused as refused:
                    self._send(refused.status, {"error": str(refused)})
            elif self.path.startswith("/water"):
                try:
                    self._raw(200, controls.water(parse_qs(urlparse(self.path).query).get("run", [None])[0]), "image/png")
                except Refused as refused:
                    self._send(refused.status, {"error": str(refused)})
            elif self.path.startswith("/species_history"):
                query = parse_qs(urlparse(self.path).query)
                try:
                    self._send(200, controls.species_history(query.get("run", [None])[0], query.get("id", [""])[0],
                                                             max(1, int(query.get("points", ["200"])[0]))))
                except Refused as refused:
                    self._send(refused.status, {"error": str(refused)})
                except ValueError:
                    self._send(400, {"error": "points must be a whole number"})
            elif self.path.startswith("/genes"):
                query = parse_qs(urlparse(self.path).query)
                try:
                    self._send(200, controls.genes(query.get("run", [None])[0], int(query.get("from", ["0"])[0]),
                                                   max(1, int(query.get("points", ["200"])[0]))))
                except Refused as refused:
                    self._send(refused.status, {"error": str(refused)})
                except ValueError:
                    self._send(400, {"error": "from and points must be whole numbers"})
            elif self.path.startswith("/archived"):
                try:
                    self._send(200, controls.archived())
                except Refused as refused:
                    self._send(refused.status, {"error": str(refused)})
            elif self.path.startswith(("/view", "/saves", "/now", "/rules", "/alive")):
                try:
                    name = parse_qs(urlparse(self.path).query).get("run", [None])[0]
                    if self.path.startswith("/view"):
                        self._raw(200, controls.view(name), "application/json")
                    elif self.path.startswith("/now"):
                        self._raw(200, controls.now(name), "application/json")
                    elif self.path.startswith("/alive"):
                        self._raw(200, controls.alive(name), "application/json")
                    elif self.path.startswith("/rules"):
                        self._send(200, controls.rules(name))
                    else:
                        self._send(200, controls.saves(name))
                except Refused as refused:
                    self._send(refused.status, {"error": str(refused)})
            elif self.path.startswith("/static/"):
                name = unquote(urlparse(self.path).path[len("/static/"):])
                path = STATIC / name
                if "/" in name or "\\" in name or name.startswith(".") or not path.is_file() or path.suffix not in STATIC_TYPES:
                    self._send(404, {"error": f"no such file: {name}"})  # only the files in src/static, never a path out of it
                else:
                    self._raw(200, path.read_bytes(), STATIC_TYPES[path.suffix])
            else:
                body = PAGE.read_bytes()
                self._raw(200, body, "text/html; charset=utf-8")

        def do_POST(self) -> None:
            actions = {"/start": controls.start, "/control": controls.control, "/next-rules": controls.next_rules,
                       "/price": controls.price, "/delete": controls.delete, "/archive": controls.archive,
                       "/restore": controls.restore}
            try:
                if self.path not in actions:
                    raise Refused(404, f"no such request: {self.path}")
                if not self.headers.get("Content-Type", "").startswith("application/json"):
                    raise Refused(415, "send JSON (Content-Type: application/json)")
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_BODY:
                    raise Refused(413, "the request is too large")
                try:
                    body = json.loads(self.rfile.read(length) or b"null")
                except json.JSONDecodeError as problem:
                    raise Refused(400, f"not valid JSON: {problem}") from problem
                if not isinstance(body, dict):
                    raise Refused(400, "send a JSON object")
                self._send(200, actions[self.path](body))
            except Refused as refused:
                self._send(refused.status, {"error": str(refused)})

        def _send(self, status: int, answer: object) -> None:
            self._raw(status, json.dumps(answer).encode(), "application/json")

        def _raw(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:  # quiet: the page asks every 2 seconds
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the live viewer and control room of the runs.")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--report-to", default=None,
                        help="an S3 place (s3://bucket/prefix) the worlds' reports are copied to every 2 minutes")
    parser.add_argument("--report-profile", default="orr-personal",
                        help="the AWS profile whose keys copy them (the owner's own: orr-personal)")
    return parser.parse_args(argv)


class _Both:
    """A stream written to the terminal and to the server's log alike."""

    def __init__(self, terminal, log: ServerLog) -> None:
        self.terminal, self.log = terminal, log

    def write(self, text: str) -> int:
        self.log.write(text)
        return self.terminal.write(text)

    def flush(self) -> None:
        self.terminal.flush()


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    args.runs.mkdir(parents=True, exist_ok=True)
    log = ServerLog(args.runs / "server.log")  # what it prints, and every error (with its traceback)
    sys.stdout, sys.stderr = _Both(sys.stdout, log), _Both(sys.stderr, log)
    uploader = Uploader(args.runs, S3(args.report_to, args.report_profile, log=log)) if args.report_to else None
    server = make_server(args.runs, args.port, uploader=uploader)
    print(f"life viewer on http://localhost:{args.port} (runs: {args.runs})", flush=True)
    if uploader is not None:
        uploader.start()
        print(f"reports and saves copied to {args.report_to} every {Uploader.EVERY:.0f} s (profile {args.report_profile})",
              flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
