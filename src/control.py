"""How the live page talks to a running world: one small JSON file in the run's folder.

The page (through the viewer's server) writes it; the world reads it every few steps. It says the mode (Auto turns the
knobs itself, Manual leaves them to the owner), the knobs the owner set, whether to stop or pause, and whether the
owner has jumped into the world to watch it slowly (until when, and how many steps a second).
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Mapping, Optional

from .dial import KNOBS, knob_named, value, with_value
from .settings import START, Settings

MODES = ("auto", "manual")
CONTROL_FILE = "control.json"
HUNTERS = "hunters"  # the on/off switch beside the knobs
REPLACE_TRIES = 50  # the run may be reading the file at the moment it is replaced (Windows refuses then): try again
REPLACE_WAIT = 0.01
WATCH_SPEED = 10.0  # steps a second while the owner watches
WATCH_SPEEDS = (1.0, 30.0)  # the speed slider's ends
WATCH_LEASE = 10.0  # seconds a jump-in lasts unless the page renews it: a closed tab never leaves a world slow


@dataclass(frozen=True)
class Control:
    mode: str  # one of MODES
    settings: Optional[Settings]  # the owner's knobs; None: keep what the world has
    stop: bool
    watch_until: Optional[float] = None  # a time (time.time()): watched slowly until then; None: full speed
    watch_speed: float = WATCH_SPEED  # steps a second while watched
    paused: bool = False  # paused: the world takes no steps until it is continued
    hunters: Optional[bool] = None  # the owner's hunters switch while in Auto (in Manual it is part of `settings`)
    rules: Optional[Dict[str, float]] = None  # the owner's rule changes (only the changed rules); None: none
    edit: Optional[Dict] = None  # the owner's latest change to a creature's genes: {seq, id, genes}; None: none
    follow: Optional[int] = None  # the creature the owner follows: the world sends what it sees (its pixels, its ears)
    place: Optional[Dict] = None  # the owner's latest creature to place: {seq, spot, genes, brain}; None: none

    def watched(self, now: float) -> bool:
        return self.watch_until is not None and now < self.watch_until


def knob_values(settings: Settings) -> dict:
    """The settings as the page shows them: each knob's value and the hunters switch."""
    return {**{k.name: value(settings, k.name) for k in KNOBS if not k.cost}, HUNTERS: settings.attacks}


def settings_from(values: Mapping[str, object], base: Settings, rules: Optional[Mapping[str, float]] = None,
                  ends: bool = True) -> Settings:
    """`base` with the knobs named in `values` set. Refuses, in plain words, an unknown knob, a value that is not a
    number, and (with `ends`) one outside the knob's ends: the world's, by its `rules` (today's without them)."""
    settings = base
    for name, given in values.items():
        if name == HUNTERS:
            if not isinstance(given, bool):
                raise ValueError(f"hunters must be true or false, not {given!r}")
            settings = replace(settings, attacks=given)
            continue
        knob = knob_named(name, rules)
        if knob.cost:
            raise ValueError(f"{name} is a cost: it changes as a rule of the world")
        if isinstance(given, bool) or not isinstance(given, (int, float)) or not math.isfinite(given):
            raise ValueError(f"{name} must be a number, not {given!r}")
        low, high = sorted((knob.easiest, knob.hardest))
        if ends and not low <= given <= high:
            raise ValueError(f"{name} must be between {low:g} and {high:g}, not {given:g}")
        settings = with_value(settings, name, float(given), rules, hold=ends)
    return settings


def watch_speed_from(given: object) -> float:
    """A watching speed from the page, refused in plain words when it is not a number within the slider's ends."""
    if isinstance(given, bool) or not isinstance(given, (int, float)) or not math.isfinite(given):
        raise ValueError(f"watch speed must be a number, not {given!r}")
    low, high = WATCH_SPEEDS
    if not low <= given <= high:
        raise ValueError(f"watch speed must be between {low:g} and {high:g} steps a second, not {given:g}")
    return float(given)


def read_control(folder: Path) -> Optional[Control]:
    """The run's control file, or None when it has none."""
    path = folder / CONTROL_FILE
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if raw["mode"] not in MODES:
        raise ValueError(f"{path}: mode must be one of {MODES}, not {raw['mode']!r}")
    given = None if raw["settings"] is None else {name: value for name, value in raw["settings"].items()
                                                  if name != "max_food"}  # written when the grass cap was a knob
    settings = None if given is None else settings_from(given, START, ends=False)  # checked by the page
    if raw["hunters"] not in (None, True, False):
        raise ValueError(f"{path}: hunters must be true, false or null, not {raw['hunters']!r}")
    rules = raw.get("rules")  # optional: a control file without it holds no rule changes
    if rules is not None and not (isinstance(rules, dict) and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                                  for v in rules.values())):
        raise ValueError(f"{path}: rules must map each rule to a number, not {rules!r}")
    edit = raw.get("edit")  # optional: a control file without it holds no gene change
    if edit is not None and not (isinstance(edit, dict) and set(edit) == {"seq", "id", "genes"}):
        raise ValueError(f"{path}: edit must be {{seq, id, genes}}, not {edit!r}")
    follow = raw.get("follow")  # optional: a control file without it follows no one
    if follow is not None and (isinstance(follow, bool) or not isinstance(follow, int)):
        raise ValueError(f"{path}: follow must be a creature's id or null, not {follow!r}")
    place = raw.get("place")  # optional: a control file without it places no one
    if place is not None and not (isinstance(place, dict) and set(place) == {"seq", "spot", "genes", "brain"}):
        raise ValueError(f"{path}: place must be {{seq, spot, genes, brain}}, not {place!r}")
    return Control(raw["mode"], settings, bool(raw["stop"]), raw["watch_until"], watch_speed_from(raw["watch_speed"]),
                   bool(raw["paused"]), raw["hunters"], None if rules is None else {k: float(v) for k, v in rules.items()},
                   edit, follow, place)


def write_control(folder: Path, control: Control) -> None:
    """Written whole to a temporary file and renamed, so the run never reads half a file."""
    if control.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {control.mode!r}")
    settings = None if control.settings is None else knob_values(control.settings)
    write_json(folder / CONTROL_FILE, {"mode": control.mode, "settings": settings, "stop": control.stop,
                                       "watch_until": control.watch_until, "watch_speed": control.watch_speed,
                                       "paused": control.paused, "hunters": control.hunters, "rules": control.rules,
                                       "edit": control.edit, "follow": control.follow, "place": control.place})


def write_json(path: Path, data: object) -> None:
    """Written whole to a temporary file of its own and renamed, so a reader never sees half a file and two writers at
    once never mix their bytes (the world and the page both write control.json; a shared temporary name mixed them on
    the owner's Mac, 2026-12-04)."""
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(json.dumps(data))
        for attempt in range(REPLACE_TRIES):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == REPLACE_TRIES - 1:
                    raise
                time.sleep(REPLACE_WAIT)
    finally:
        temporary.unlink(missing_ok=True)  # renamed already, or a failed write: nothing left behind


def repair_control(folder: Path) -> bool:
    """A control file two writers mixed before each write had its own temporary file: a whole JSON object followed by
    the end of another. Keeps that first object; True when it repaired. No file or a good one: False. Anything else
    is raised, with the world's name."""
    path = folder / CONTROL_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    try:
        json.loads(text)
        return False
    except json.JSONDecodeError:
        pass
    try:
        first, _ = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{folder.name}: its control file is broken and holds no whole JSON to keep: {error}") from error
    if not isinstance(first, dict):
        raise ValueError(f"{folder.name}: its control file starts with {type(first).__name__}, not a control")
    write_json(path, first)
    return True


def new_run_folder(runs: Path, seed: int, kind: str) -> Path:
    """Where a new run keeps its files: dated, so no run ever overwrites another."""
    return runs / f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}-{kind}"
