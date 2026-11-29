"""What a creature of given genes costs and can do in a world of given rules (Make's table: the owner, 2026-11-29, "add a
table that shows me how much a step in the world will cost for each action"). Every number is the world's own: the
creature's methods the world charges with, on land and in water."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, Mapping

import numpy as np

from . import body
from .creature import Creature

WHOLE_GENES = ("calls", "eye_pixels", "mutations", "layers")  # genes counted in wholes


class _Place:
    """A stand-in world: the rules' costs, and land or water under the creature."""

    def __init__(self, rules: Mapping[str, float], wet: bool) -> None:
        self.rules = rules
        self.terrain = SimpleNamespace(in_pond=lambda p: wet)

    def cost(self, name: str) -> float:
        return self.rules[name]


def _made(genes: Mapping[str, Any], rules: Dict[str, float]) -> Creature:
    """A creature of these genes (Make's: its brain's neurons a number per layer), full."""
    size = float(genes.get("size", 1.0))
    creature = Creature(0, np.array([1.0, 0.0, 0.0]), size, 0.0, "random", rules=rules)
    for gene, value in genes.items():
        if gene == "neurons":
            creature.neurons = int(sum(value)) if isinstance(value, (list, tuple)) else int(value)
        elif gene != "learning_speed" and hasattr(creature, gene):
            setattr(creature, gene, int(value) if gene in WHOLE_GENES else float(value))
    creature.radius = size * rules["body_radius"]
    creature.refresh_body()
    creature.energy = creature.max_energy
    return creature


def price(genes: Mapping[str, Any], rules: Mapping[str, float]) -> Dict[str, Any]:
    """Its living a step (by part), a step of moving at cruising and at top speed, how long a full tank lasts standing,
    on land and in water; an attack's cost and its hit (plain and a strike); eating at nothing; what it can do."""
    rules = dict(rules)
    c = _made(genes, rules)
    out: Dict[str, Any] = {}
    for where, wet in (("land", False), ("water", True)):
        place = _Place(rules, wet)
        living, pace, home = c.living_parts(place), c._pace(place), c._home_factor(place)
        cruise, top = c.velocity * pace, c.top_speed * pace
        out[where] = {"living": living, "cruise_speed": cruise, "top_speed": top,
                      "move_cruise": c.move_cost(cruise, cruise, home, place), "move_top": c.move_cost(top, cruise, home, place),
                      "standing_steps": c.max_energy / living["total"] if living["total"] > 0 else None}
    land = _Place(rules, False)
    c.health = 0.0  # wounded: what one rested step heals at a full tank
    heal = c.heal_step()
    c.health = c.max_health
    out.update(attack_cost=c.attack_cost(land), hit=c.hit(land, False), strike_hit=c.hit(land, c.strike > 0),
               max_health=c.max_health, heal_step=heal, heal_cost=rules["heal_cost"],
               eat_miss=land.cost("eat_miss"), tank=c.max_energy, sprint_steps=c.sprint_steps(),
               bite=body.bite(c.size, rules), lunge=c.lunge(), strike_rest=rules["strike_rest"],
               sees=c.vision_reach, sees_width=c.vision_width, hears=c.hearing, eye_pixels=c.eye_pixels, size=c.size)
    return out
