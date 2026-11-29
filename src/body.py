"""A body by nature's size formulas (the owner, 2026-11-28: "I want it to be as much close as what literature about
nature says"). A creature's size is its length; its weight is size³; a size-1 creature weighs `size_kg` (10) kg.

- The tank grows with weight: fat grows with body mass (Lindstedt & Boyce 1985, Am. Nat.).
- Living grows as weight^0.75 (Kleiber's law).
- Moving a unit of distance grows as weight^0.68 (net cost of transport per kg ∝ weight^−0.32: Taylor, Heglund &
  Maloiy 1982, 90+ species).
- Top speed follows the running curve of Hirt et al. 2017 (Nature Ecology & Evolution, Supplementary Table 4):
  v = 25.5 × M^0.26 × (1 − e^(−22 × M^−0.6)) km/h for M kg, rising to a peak at about 89 kg and falling after; size 1
  keeps the world's own top speed (`sprint_speed`), other sizes its share of the curve. Cruising grows the same way.
- The bite (the most eaten a step) grows as weight^0.7, about as an animal's intake does.
"""
from __future__ import annotations

import math

from .rules import Rules

LIVING_POWER = 0.75  # Kleiber
MOVING_POWER = 0.68  # Taylor et al. 1982
BITE_POWER = 0.7
HEAL_POWER = -0.25  # a body's metabolism per unit of weight: a small one heals faster for its size


def weight(size: float) -> float:
    return size ** 3


def tank(size: float, rules: Rules) -> float:
    return rules["tank"] * weight(size)


def living_scale(size: float) -> float:
    return weight(size) ** LIVING_POWER


def moving_scale(size: float) -> float:
    return weight(size) ** MOVING_POWER


def _running(kg: float) -> float:
    """Hirt et al. 2017: the top running speed of an animal of `kg`, in km/h."""
    return 25.5 * kg ** 0.26 * (1.0 - math.exp(-22.0 * kg ** -0.6))


def top_speed(size: float, rules: Rules) -> float:
    return rules["sprint_speed"] * _running(rules["size_kg"] * weight(size)) / _running(rules["size_kg"])


def cruise_speed(size: float, rules: Rules) -> float:
    return rules["cruise_speed"] * top_speed(size, rules) / rules["sprint_speed"]


def max_health(size: float, rules: Rules) -> float:
    """Its most health: `health` × its weight (the owner, 2026-11-29: "health should be relative to size")."""
    return rules["health"] * weight(size)


def hit_scale(size: float) -> float:
    """A hit grows as the bite does, weight^0.7: a big body takes many hits to kill, a small one few."""
    return weight(size) ** BITE_POWER


def heal_scale(size: float) -> float:
    """A small body heals faster for its size (its metabolism, weight^-0.25 a unit of weight)."""
    return weight(size) ** HEAL_POWER


def bite(size: float, rules: Rules) -> float:
    return rules["bite"] * weight(size) ** BITE_POWER
