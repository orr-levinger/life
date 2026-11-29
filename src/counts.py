"""The world's counts that both the Live page (src/evolve.py world_now) and the History charts (src/scoreboard.py) show:
one place for each count."""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

if TYPE_CHECKING:
    from .world import World


def food_counts(world: World) -> Dict[str, int]:
    """The pieces of each food in the world: grass never counts a small animal (alive or caught); meat is the corpses
    (a small animal on the move is meat too, src/critters.py, but counted as its own kind)."""
    foods = world.foods
    return {"grass": sum(not (f.fruit or f.meat or f.algae) and f.critter is None and f.key is None for f in foods),
            "algae": sum(f.algae for f in foods), "fruit": sum(f.fruit for f in foods),
            "meat": sum(f.meat and f.critter is None for f in foods),
            "crickets": sum(f.critter == "land" for f in foods), "plankton": sum(f.critter == "water" for f in foods)}


def species_alive(world: World) -> int:
    return len({c.species for c in world.creatures})


def health_shares(world: World) -> List[float]:
    """Each living creature's health as a share of its most."""
    return [max(c.health, 0.0) / c.max_health for c in world.creatures]


def wounded(shares: Sequence[float]) -> int:
    return sum(s < 1.0 - 1e-9 for s in shares)


def death_ages(world: World, since: int) -> List[int]:
    """The ages of those that died after step `since` (the world keeps the deaths of its last steps: src/world.py)."""
    return [age for step, age in world.death_ages if step > since]


def spread(values: Sequence[float]) -> Optional[List[float]]:
    """Lowest, average, highest (None with nothing to measure)."""
    return [min(values), sum(values) / len(values), max(values)] if values else None
