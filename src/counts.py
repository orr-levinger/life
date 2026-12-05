"""The world's counts that both the Live page (src/evolve.py world_now) and the History charts (src/scoreboard.py) show:
one place for each count."""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

if TYPE_CHECKING:
    from .creature import Creature
    from .world import World


def food_counts(world: World) -> Dict[str, int]:
    """The pieces of each food in the world: grass never counts a small animal (alive or caught); meat is the corpses
    (a small animal on the move is meat too, src/critters.py, but counted as its own kind)."""
    foods = world.foods
    return {"grass": sum(f.kind == "grass" and f.key is None for f in foods),
            "algae": sum(f.algae for f in foods), "fruit": sum(f.fruit for f in foods),
            "treetop": sum(f.treetop for f in foods), "seeds": sum(f.seed for f in foods),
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
    return [age for step, age, _, _ in world.death_ages if step > since]


def lived_shares(world: World, since: int, species: Optional[int] = None) -> List[float]:
    """Each death's age ÷ its lifespan, of those that died after step `since` (of one species, if given)."""
    return [age / lifespan for step, age, lifespan, kind in world.death_ages
            if step > since and lifespan and (species is None or kind == species)]  # one made by hand has none


def upkeep(world: World, creatures: Sequence[Creature]) -> float:
    """What `creatures`' bodies cost a step to keep alive, standing still (src/creature.py living_parts)."""
    return sum(c.living_parts(world)["total"] for c in creatures)


def performance(hardness: Optional[float], spread: Optional[float], survival: Optional[float]) -> Optional[float]:
    """Performance = Hardness × Spread × Survival (the owner, 2026-11-29): thriving where food is scarce for its bodies,
    spreading, and living out its lives; None while one part has nothing to measure."""
    if hardness is None or spread is None or survival is None:
        return None
    return hardness * spread * survival


def spread_of(births: int, deaths: int) -> float:
    """Births ÷ deaths, at most 2 (2 with no deaths)."""
    return 2.0 if deaths == 0 else min(2.0, births / deaths)


def spread(values: Sequence[float]) -> Optional[List[float]]:
    """Lowest, average, highest (None with nothing to measure)."""
    return [min(values), sum(values) / len(values), max(values)] if values else None
