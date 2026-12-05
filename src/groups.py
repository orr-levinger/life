"""The types of creatures, the one rule the Species page and Auto both use (the owner, 2026-12-05: a predator is "Meat
gut 70, herbivore [gut] 30", by the genes; "auto should count specific creature types").

A creature (or a species' typical member) is, by its genes: a carnivore (meat gut 0.7 or more and grass gut 0.3 or
less), a herbivore (the other way round) or an omnivore; a sea animal (gills 0.7 or more and lungs 0.3 or less), a land
animal (the other way round) or amphibious; small, medium or large by the thirds of its world's size range; armoured,
camouflaged and a fast runner when that gene is 0.6 or more; caring for its young when its love of babies is 20 or more.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

ABILITY_AT = 0.6  # a defence gene at least this: the creature has that defence
SIDE, OTHER = 0.7, 0.3  # an organ at least SIDE with its other one at most OTHER: that side; anything else in between
CARES_AT = 20.0  # love of babies at least this: it cares for its young
DEFENCES = (("armour", "armoured"), ("stealth", "camouflaged"), ("speed", "fast runner"))
TYPES = ("carnivore", "herbivore", "omnivore", "sea animal", "land animal", "amphibious", "small", "medium", "large",
         "armoured", "camouflaged", "fast runner")  # every type Auto counts


def _side(one: float, other: float, first: str, second: str, between: str) -> str:
    if one >= SIDE and other <= OTHER:
        return first
    if other >= SIDE and one <= OTHER:
        return second
    return between


def size_class(size: float, size_range: Tuple[float, float]) -> str:
    """Small, medium or large: the thirds of its world's size range."""
    low, high = size_range
    third = (high - low) / 3.0
    return "small" if size < low + third else "medium" if size < low + 2 * third else "large"


def groups(genes: Mapping[str, Any], size_range: Tuple[float, float]) -> Dict[str, Any]:
    """The types of a creature or a typical member, from its genes (a gene it lacks counts as 0; no size: no size
    group) and its world's size range."""
    gene = lambda name: float(genes.get(name) or 0.0)
    size: Optional[str] = size_class(gene("size"), size_range) if genes.get("size") is not None else None
    defences = [word for name, word in DEFENCES if gene(name) >= ABILITY_AT]
    return {
        "diet": _side(gene("meat_gut"), gene("grass_gut"), "carnivore", "herbivore", "omnivore"),
        "home": _side(gene("gills"), gene("lungs"), "sea animal", "land animal", "amphibious"),
        "size": size,
        "defences": defences or ["no defence"],
        "parenting": "cares for young" if gene("love") >= CARES_AT else "leaves young",
    }


def creature_genes(creature: Any) -> Dict[str, float]:
    """The genes `groups` reads, of a living creature."""
    return {"meat_gut": creature.meat_gut, "grass_gut": creature.grass_gut, "gills": creature.gills,
            "lungs": creature.lungs, "size": creature.size, "armour": creature.armour, "stealth": creature.stealth,
            "speed": creature.speed, "love": creature.love_of_babies}


def shares(creatures: Sequence[Any], size_range: Tuple[float, float]) -> Dict[str, float]:
    """Each type's share of `creatures` (0 to 1; every type, 0 when none or no one is alive)."""
    counts = dict.fromkeys(TYPES, 0)
    for creature in creatures:
        found = groups(creature_genes(creature), size_range)
        for word in (found["diet"], found["home"], found["size"], *found["defences"]):
            if word in counts:
                counts[word] += 1
    alive = len(creatures)
    return {kind: (count / alive if alive else 0.0) for kind, count in counts.items()}
