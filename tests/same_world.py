"""A small fixed world and what happens in it, step by step: what every creature senses, who perceives whom after
moving, the lessons and rewards a learner would be given, and where everything ends up. Recorded once from the code of
2026-11-28 (scripts/record_same_world.py) so a change that should only make a step faster can prove it changed
nothing (tests/test_same_world.py)."""
from __future__ import annotations

import tempfile
from dataclasses import replace
from typing import Dict, List

import numpy as np

from src import evolve
from src.senses import perceived, sense_all

RULES = {"planet_radius": 12.0, "first_creatures": 40, "obstacles": 6, "trees": 8, "lone_trees": 3, "forests": 1,
         "forest_spread": 4.0, "islands": 1, "rivers": 1, "algae_beds": 4}
STEPS = 30
RECORDING = "tests/data/same_world/recording.npz"


class StandIn:
    """A learner that only writes down what it is given."""

    def __init__(self) -> None:
        self.given: List[tuple] = []

    def record(self, slot, reward, died) -> None:
        self.given.append((0, slot, -1, float(reward), float(died)))

    def watch(self, watcher, actor, reward, weight) -> None:
        self.given.append((1, watcher, actor, float(reward), float(weight)))

    def update(self) -> None:
        pass


def _world():
    with tempfile.TemporaryDirectory() as tmp:
        args = evolve.parse_args(["--species", "instinct", "--seed", "3", "--steps", "1", "--out", tmp])
        world, _ = evolve._new_world(args, RULES)
    world.settings = replace(world.settings, attacks=True, max_critters=20.0, max_plankton=20.0)
    return world


def _taught(world, acting, energy_before) -> np.ndarray:
    """What `_teach` gives a learner this step, every creature taken as a learner for this call only."""
    kept = [(c, c.policy, c.slot) for c in acting]
    stand_in, learner = StandIn(), world.learner
    for c in acting:
        c.policy, c.slot = "learner", c.id
    world.learner = stand_in
    try:
        world._teach(acting, energy_before)
    finally:
        world.learner = learner
        for c, policy, slot in kept:
            c.policy, c.slot = policy, slot
    return np.array(sorted(stand_in.given), dtype=float).reshape(-1, 5)


def run(steps: int = STEPS) -> Dict[str, np.ndarray]:
    """Every step's record of the fixed world, as named arrays."""
    world = _world()
    out: Dict[str, np.ndarray] = {}
    for step in range(steps):
        acting = list(world.creatures)
        sensed = sense_all(world, acting)
        index = {id(f): k for k, f in enumerate(world.foods)}
        out[f"senses_{step}"] = np.stack([s.vector for s in sensed])
        out[f"picked_{step}"] = np.array([[index[id(s.food)] if s.food is not None else -1,
                                           index[id(s.on_food)] if s.on_food is not None else -1,
                                           s.other.id if s.other is not None else -1,
                                           s.heard.id if s.heard is not None else -1] for s in sensed])
        energy_before = [c.energy for c in acting]
        world.step()
        everyone = list(world.creatures)
        if everyone:
            seen = perceived(everyone, everyone, world)
            actor, watcher = np.nonzero(seen)
            out[f"perceived_{step}"] = np.array(sorted(zip(np.array([c.id for c in everyone])[actor].tolist(),
                                                           np.array([c.id for c in everyone])[watcher].tolist())))
        out[f"taught_{step}"] = _taught(world, acting, energy_before)
    out["creatures"] = np.array([[c.id, *c.p, c.energy] for c in world.creatures])
    out["foods"] = np.array([[*f.p, f.energy, f.fruit, f.meat, f.algae, f.critter == "land", f.critter == "water"]
                             for f in world.foods], dtype=float)
    return out
