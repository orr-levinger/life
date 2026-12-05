"""Small animals (the owner, 2026-11-28): critters on the land and plankton in the water. They have no brain: each step
they keep together with their own kind (as a flock does: the same way, toward the middle, not too close), run from
the nearest creature, and go on at their kind's constant speed, never off their own ground. Each is a piece of meat
food (`Food.critter` says which kind); they come back at random up to their caps, as grass does, and a caught one lies
still as a corpse (src/creature.py, `_eat`).
"""
from __future__ import annotations

import itertools
import math
import random
from typing import TYPE_CHECKING, Optional

import numpy as np
from scipy.spatial import cKDTree

from .food import Food
from .sphere import random_point

if TYPE_CHECKING:
    from .world import World

NEAR = 3.0  # it keeps with its own kind within this distance
CLOSE = 0.5  # ... but no closer than this
RADIUS = 0.15  # how big one is (eaten: what it was made with is `Food.full`)
TOGETHER, MIDDLE, APART, WANDER = 0.5, 0.3, 0.6, 0.3  # how much each pull turns it in a step
KINDS = (("land", "max_critters", "critter_speed", "critters"), ("water", "max_plankton", "plankton_speed", "plankton"))
LEVER = {kind: lever for kind, _, _, lever in KINDS}  # each kind's help (src/dial.py)
_KEYS = itertools.count(1)  # each small animal's own number, for the page to glide it (only the drawing uses it)


def _tangent(p: np.ndarray, v: np.ndarray) -> np.ndarray:
    """v made flat to the ground at p (rows of unit points and vectors), each a unit vector."""
    flat = v - np.sum(v * p, axis=-1, keepdims=True) * p
    size = np.linalg.norm(flat, axis=-1, keepdims=True)
    return flat / np.maximum(size, 1e-12)


def critter(p: np.ndarray, kind: str, world: World, rng: random.Random) -> Food:
    """A new one of `kind` ("land" or "water") at p, heading a random way."""
    food = Food(p, remaining_duration=-1, energy=world.rules["critter_energy"] * world.helps[LEVER[kind]], meat=True,
                critter=kind)  # richer with its kind's help (2026-12-05)
    food.radius = RADIUS
    food.key = next(_KEYS)
    way = np.array([rng.gauss(0.0, 1.0) for _ in range(3)])
    food.heading = _tangent(food.p, way)
    return food


def _on_its_ground(world: World, p: np.ndarray, land: np.ndarray) -> np.ndarray:
    """For each point: a critter (`land`) stays on the land, off the rocks; plankton in the water, off the rocks."""
    ground, ok = world.terrain, np.zeros(len(land), dtype=bool)
    ok[land] = ~ground.blocked_all(p[land], RADIUS)
    ok[~land] = ground.in_pond_all(p[~land]) & ~ground.blocked_all(p[~land], RADIUS, swims=True)
    return ok


def _spot(world: World, kind: str) -> Optional[np.ndarray]:
    """A random spot for a new one, three quarters of them on the lit half as grass grows; None when it is not on its
    ground (a try lost, as a grass candidate with no room is)."""
    rng = world.food_rng
    if kind == "water":
        if not world.terrain.has_water():
            return None
        def wet() -> np.ndarray:  # a spot in the water; a dry one, rejected below, when none was found
            spot = world.terrain.pond_spot(rng)
            return random_point(rng) if spot is None else spot
        p = world._in_the_light(wet)
    else:
        p = world._in_the_light(lambda: random_point(rng))
    return p if bool(_on_its_ground(world, p[None, :], np.array([kind == "land"]))[0]) else None


def replenish(world: World) -> None:
    """`critters_per_step` new ones of each kind are tried a step, while fewer than its cap live."""
    rng = world.food_rng
    per_step = world.rules["critters_per_step"]
    for kind, cap, _, lever in KINDS:
        alive = sum(f.critter == kind for f in world.foods)
        tries = int(per_step) + (rng.random() < per_step - int(per_step))
        for _ in range(tries):
            if alive >= int(getattr(world.settings, cap) * world.helps[lever]):  # more with its kind's help
                break
            p = _spot(world, kind)
            if p is not None:
                made = critter(p, kind, world, rng)
                world.foods.append(made)
                world.food_grown += made.energy
                alive += 1


def step(world: World) -> None:
    """Each one turns by its flock and the nearest creature, then goes on at its kind's speed, if that keeps it on its
    ground; else it stays and turns back."""
    moving = [f for f in world.foods if f.critter]
    if not moving:
        return
    R = world.radius
    p = np.stack([f.p for f in moving])
    heading = np.stack([f.heading for f in moving])
    kind = np.array([f.critter == "land" for f in moving])
    together, middle, apart = np.zeros_like(p), np.zeros_like(p), np.zeros_like(p)
    pairs = cKDTree(p).query_pairs(2.0 * math.sin(NEAR / (2.0 * R)), output_type="ndarray")
    if len(pairs):
        pairs = pairs[kind[pairs[:, 0]] == kind[pairs[:, 1]]]  # each keeps with its own kind
        i, j = pairs[:, 0], pairs[:, 1]
        np.add.at(together, i, heading[j])
        np.add.at(together, j, heading[i])
        np.add.at(middle, i, p[j] - p[i])
        np.add.at(middle, j, p[i] - p[j])
        gap = np.linalg.norm(p[i] - p[j], axis=1) * R
        close = gap < CLOSE
        push = (p[i] - p[j])[close] / np.maximum(gap[close], 1e-6)[:, None] ** 2
        np.add.at(apart, i[close], push)
        np.add.at(apart, j[close], -push)
    noise = world.np_rng.normal(size=p.shape)
    turned = (heading + TOGETHER * _tangent(p, together) * (np.linalg.norm(together, axis=1, keepdims=True) > 0)
              + MIDDLE * _tangent(p, middle) * (np.linalg.norm(middle, axis=1, keepdims=True) > 0)
              + APART * _tangent(p, apart) * (np.linalg.norm(apart, axis=1, keepdims=True) > 0)
              + WANDER * _tangent(p, noise))
    if world.creatures:
        hunters = np.stack([c.p for c in world.creatures])
        gap, nearest = cKDTree(hunters).query(p, distance_upper_bound=2.0 * math.sin(world.rules["critter_flee"] / (2.0 * R)))
        fleeing = np.isfinite(gap)
        if fleeing.any():  # the nearest creature near: it runs straight away
            turned[fleeing] = _tangent(p[fleeing], p[fleeing] - hunters[nearest[fleeing]]) + 0.1 * noise[fleeing]
    heading = _tangent(p, turned)
    speed = np.where(kind, world.rules["critter_speed"], world.rules["plankton_speed"])[:, None]
    went = p + heading * speed / R
    went /= np.linalg.norm(went, axis=1, keepdims=True)
    ok = _on_its_ground(world, went, kind)[:, None]  # where its ground ends, it stays and turns back
    p, heading = np.where(ok, went, p), np.where(ok, _tangent(went, heading), -heading)
    for food, there, way in zip(moving, p, heading):
        food.p, food.heading = there, way
