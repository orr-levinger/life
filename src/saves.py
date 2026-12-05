"""Saves: a whole world at one step, written to one file, from which a new world can go on.

A save holds everything that makes the world what it is at that step: every creature, every brain as it is now (a
learning animal's learned and inborn networks, learning speed and learning state), every piece of food, the knobs and
Auto's state, the counters, and the random generators' state. Only a learning animal's unfinished experience (fewer
steps than one rollout) is not kept.

Each save says its format. A change of code that changes what a save holds brings the conversion of older saves with
it; a save this code cannot read is refused, never half-loaded. Saves from before the sphere (format 26 and older)
hold a flat world and cannot be resumed (the brains learned east and north, which a ball does not have).
"""
from __future__ import annotations

import json
import os
import random
import zipfile
from types import SimpleNamespace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from .brain import Brain
from .creature import FIRST_SEEN, Creature
from .dial import Dial, settings_from_state, settings_state
from .food import RADIUS_PER_ENERGY, Food
from .rules import COST_NAMES, HAND_MADE, KNOB_ENDS, ROOM_SLOTS, STUDY_GENES, TODAY_COSTS, starting_rules
from .species import SpeciesBook
from .terrain import Terrain, place_beds
from .water import Water
from .world import World

SAVE_FORMAT = 28  # 28: the planet's water (seas, islands, rivers); 27: the planet (points on a sphere, facings in the
# ground, caps; its ponds are its water), still read; every older format held a flat world (git history: formats 1-26)
FIRST_PLANET = 27  # a save before this format is a flat world
FLAT_WORLD = "a flat world from before the sphere: it cannot be resumed"
SAVES = "saves"  # the folder of a run's saves
BRAIN_PARTS = ("w1", "b1", "w2", "b2")
LEARNER = "learner."

class SaveError(Exception):
    """A save that cannot be loaded: broken, or of a format this code does not read."""


def save_path(run: Path, step: int) -> Path:
    return run / SAVES / f"step-{step:07d}.npz"


def saves_of(run: Path, also: Iterable[int] = ()) -> List[int]:
    """The steps a run has saves of, in order: on the disk, and `also` (the ones S3 holds, src/upload.py)."""
    return sorted({int(path.stem.split("-")[1]) for path in (run / SAVES).glob("step-*.npz")} | set(also))


def random_state(rng: random.Random) -> list:
    return list(rng.getstate())


def set_random_state(rng: random.Random, state: list) -> None:
    version, internal, gauss = state
    rng.setstate((version, tuple(internal), gauss))


def save_world(path: Path, world: World, dial: Dial, extra: Dict[str, Any]) -> None:
    """Writes the world at its current step (to a temporary file, then renamed, so a save is never half written)."""
    brains = [c.brain for c in world.creatures if c.brain is not None]
    brain_of, next_brain = [], 0
    for creature in world.creatures:
        brain_of.append(None if creature.brain is None else next_brain)
        next_brain += creature.brain is not None
    about = {
        "format": SAVE_FORMAT, "step": world.step_count, "species": world.species, "inherit": world.inherit,
        "rules": dict(world.rules), "settings": settings_state(world.settings), "level": world.level,
        "terrain": world.terrain.state(), "species_book": world.species_book.state(),
        "water": None if world.terrain.water is None else world.terrain.water.state(),
        "dial": dial.state(),
        "counters": {"births": world.births, "newcomers": world.newcomers, "deaths": dict(world.deaths),
                     "total_bites": world.total_bites, "energy_earned": world.energy_earned,
                     "energy_spent": world.energy_spent, "creature_steps": world.creature_steps,
                     "food_grown": world.food_grown,
                     "bites_by": [[species, kind, n] for (species, kind), n in world.bites_by.items()],
                     "next_id": world._next_id},  # the id the next creature will get
        "random": {"rng": random_state(world.rng), "food_rng": random_state(world.food_rng),
                   "np_rng": world.np_rng.bit_generator.state},
        "creatures": [{"id": c.id, "slot": c.slot, "p": list(map(float, c.p)), "size": c.size, "policy": c.policy,
                       "parent_id": c.parent_id, "generation": c.generation, "energy": c.energy, "age": c.age,
                       "lifespan": c.lifespan, "food_eaten": c.food_eaten, "last_action": c.last_action,
                       "intent": c.intent, "heading": list(c.intended_vector), "brain": brain,
                       "earned": c.earned, "spent": c.spent, "in_water": c.in_water, "vision_width": c.vision_width,
                       "vision_reach": c.vision_reach, "hearing": c.hearing, "facing": list(map(float, c.facing)),
                       "fear_of_death": c.fear_of_death, "love_of_babies": c.love_of_babies,
                       "learns_from_others": c.learns_from_others, "mutations": c.mutations,
                       "mutation_size": c.mutation_size, "grass_gut": c.grass_gut, "meat_gut": c.meat_gut, "calls": c.calls,
                       "kin": c.kin, "gills": c.gills, "lungs": c.lungs, "moved": c.moved, "stealth": c.stealth,
                       "armour": c.armour, "speed": c.speed, "stamina": c.stamina, "reserve": c.reserve,
                       "strike": c.strike, "sprinted": c.sprinted, "tired": c.tired, "strike_rest": c.strike_rest,
                       "healing": c.healing, "health": c.health, "since_hit": c.since_hit,
                       "eye_pixels": c.eye_pixels, "species": c.species,
                       "hurt": None if c.hurt is None else list(c.hurt)}
                      for c, brain in zip(world.creatures, brain_of)],
        "foods": [{"p": list(map(float, f.p)), "energy": f.energy, "remaining_duration": f.remaining_duration, "fruit": f.fruit,
                   "algae": f.algae, "treetop": f.treetop, "seed": f.seed, "critter": f.critter, "full": f.full,
                   "key": f.key,
                   "heading": None if f.heading is None else list(map(float, f.heading)),
                   "meat": f.meat, "radius": f.radius} for f in world.foods],  # a food keeps the radius it was made with as it is eaten
        "calls": [{"id": c.id, "p": list(map(float, c.p)), "size": c.size, "meat_gut": c.meat_gut, "gills": c.gills,
                   "stealth": c.stealth,
                   "kind": kind, "volume": volume} for c, kind, volume in world.calls],  # heard in the next step
        "extra": extra,
    }
    arrays: Dict[str, np.ndarray] = {"about": np.array(json.dumps(about))}
    if brains:
        arrays.update({f"brain.{part}": np.stack([getattr(b, part) for b in brains]) for part in BRAIN_PARTS})
    if world.learner is not None:
        arrays.update({LEARNER + key: value for key, value in _used_only(world.learner.state()).items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(temporary, path)


def _per_slot_brain(key: str) -> bool:
    """A learner's array with a brain's worth of numbers per slot (its weights, moments, inborn weights, notebook)."""
    return key.startswith(("params.", "m.", "v.", "inborn.")) or key == "memory"


def _used_only(state: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """A learner's state with only the used slots' brains (the owner, 2026-12-01: smaller saves), and `used`: their
    slots. The small per-slot arrays stay whole (a free slot's `generation` still counts its creatures)."""
    used = np.flatnonzero(~state["free"])
    return {**{key: value[used] if _per_slot_brain(key) else value for key, value in state.items()}, "used": used}


def _every_slot(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """A learner's saved state with each used slot's brain back in its own slot, the free slots at zero (nothing reads
    a free slot before a birth fills it). A save of before (no `used`) held every slot: it is read as it is."""
    if "used" not in arrays:
        return arrays
    used, slots = arrays.pop("used"), len(arrays["free"])
    for key in [key for key in arrays if _per_slot_brain(key)]:
        whole = np.zeros((slots,) + arrays[key].shape[1:], arrays[key].dtype)
        whole[used] = arrays[key]
        arrays[key] = whole
    return arrays


def _read(path: Path) -> Dict[str, np.ndarray]:
    try:
        with np.load(path) as data:
            arrays = {name: data[name] for name in data.files}
        about = json.loads(str(arrays["about"]))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as problem:
        raise SaveError(f"{path} cannot be read: {problem}") from problem
    if isinstance(about.get("format"), int) and about["format"] < FIRST_PLANET:
        raise SaveError(f"{path}: {FLAT_WORLD}")
    if about.get("format") not in (FIRST_PLANET, SAVE_FORMAT):
        raise SaveError(f"{path} is save format {about.get('format')}; this code reads format {SAVE_FORMAT}")
    arrays["about"] = about
    return arrays


def _food(saved: Dict[str, Any]) -> Food:
    food = Food(np.array(saved["p"]), saved["remaining_duration"], saved["energy"], fruit=saved["fruit"], meat=saved["meat"],
                algae=saved["algae"], critter=saved["critter"], treetop=saved["treetop"], seed=saved["seed"])
    food.radius, food.full = saved["radius"], saved["full"]
    food.heading = None if saved["heading"] is None else np.array(saved["heading"])
    food.key = saved["key"]
    return food


def save_format(path: Path) -> int:
    """The format a save says it is (0 when it cannot be read): what the page checks before it stops a world."""
    try:
        with np.load(path) as data:
            return int(json.loads(str(data["about"])).get("format", 0))
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return 0


def save_header(path: Path) -> Dict[str, Any]:
    """The step a save is of, and the seed and kind of the run that made it."""
    about = _read(path)["about"]
    return {"step": about["step"], "seed": about["extra"]["seed"], "kind": about["extra"]["kind"]}


def _no_body_genes(about: Dict[str, Any]) -> None:
    """A save of before the four body genes (2026-11-28): each of its creatures has none of them, and no sprint or
    strike behind it."""
    for saved in about["creatures"]:
        for name in ("speed", "stamina", "reserve", "strike", "sprinted", "tired", "strike_rest"):
            saved.setdefault(name, 0)


def _costs_kept(rules: Dict[str, float]) -> None:
    """A saved cost above its top (Auto pushed it there before costs had one) is kept: its top rises to it (the owner,
    2026-12-03: "Reload should set the world exactly as it was")."""
    for name in COST_NAMES:
        if rules[name] > rules[f"cost.{name}.top"]:
            rules[f"cost.{name}.top"] = rules[name]


def _auto_together(about: Dict[str, Any]) -> None:
    """A save of when Auto turned one knob at a time (before 2026-11-29): it goes on moving every knob together by 2 %,
    with food and life's new far hard ends; the least step is dropped."""
    rules = about["rules"]
    if "auto_least_nudge" in rules:
        rules.pop("auto_least_nudge")
        rules["auto_nudge"] = 0.02
        for name, _, hard, _ in KNOB_ENDS:
            rules[f"knob.{name}.hard"] = hard


def _health(about: Dict[str, Any]) -> None:
    """A save of before health (2026-11-29): its creatures are whole and rested, with no Healing; a hit is its new rule
    (10 × weight^0.7 of health, no longer a cost Auto turned); a corpse holds what the dead had (its rule dropped)."""
    for saved in about["creatures"]:
        saved.setdefault("healing", 0.0)
        saved.setdefault("health", None)
        saved.setdefault("since_hit", 10 ** 6)
    rules = about["rules"]
    if "health" not in rules:
        rules.pop("attack_damage", None)
        for settings in (about["settings"], *(about.get("dial") or {}).get("taken", [])):
            if settings is not None:
                settings.pop("attack_damage", None)
    rules.pop("corpse_energy", None)


STUDY_RULES = {"patience": "learn_discount", "credit": "learn_credit", "caution": "learn_clip",
               "curiosity": "learn_explore", "passes": "learn_passes"}  # the rules each learning gene was until 2026-11-29


def _learning_genes(arrays: Dict[str, Any], about: Dict[str, Any]) -> None:
    """A save of before the learning genes (2026-11-29): every slot learns by the values its world's rules had (one made
    by hand's where it had none), kept within each gene's limits today; those rules are dropped."""
    rules, start = about["rules"], starting_rules()
    for gene, old in STUDY_RULES.items():
        value = rules.pop(old, HAND_MADE[gene])
        key = f"{LEARNER}gene.{gene}"
        if key not in arrays and f"{LEARNER}lr" in arrays:
            low, high = start[f"gene.{gene}.low"], start[f"gene.{gene}.high"]
            arrays[key] = np.full(len(arrays[f"{LEARNER}lr"]), min(max(float(value), low), high))


GENTLER_AUTO = {"auto_per_creatures": (8.0, 50.0), "auto_max_nudges": (4.0, 2.0), "auto_measure": (1000.0, 3000.0)}  # the
# old starting value and the new one (2026-11-29: "the nudges are too strong")


def _gentler_auto(about: Dict[str, Any]) -> None:
    """A save of before the gentler Auto, all three at their old starting values (8, 4, 1,000), gets the new ones; a save
    with any of them set otherwise (by the owner, or a small test world) keeps all three."""
    rules = about["rules"]
    if all(rules.get(name) == old for name, (old, _) in GENTLER_AUTO.items()):
        rules.update({name: new for name, (_, new) in GENTLER_AUTO.items()})


def _exam_at_world_costs(about: Dict[str, Any]) -> None:
    """A save of before the test took the world's costs (2026-11-30): the test's own two cost rules are dropped."""
    for name in ("exam_move_cost", "exam_step_cost"):
        about["rules"].pop(name, None)


def _no_food_grown(about: Dict[str, Any]) -> None:
    """A save of before the world counted the food it grows and each species' bites (2026-11-29): it counts from its
    load on."""
    about["counters"].setdefault("food_grown", 0.0)
    about["counters"].setdefault("bites_by", [])


def _learner_generations(arrays: Dict[str, Any]) -> None:
    """A learner's save of before slots counted their creatures (2026-11-30): every slot starts at 0."""
    if f"{LEARNER}lr" in arrays and f"{LEARNER}generation" not in arrays:
        arrays[f"{LEARNER}generation"] = np.zeros(len(arrays[f"{LEARNER}lr"]), dtype=np.int64)


def _water_steps(about: Dict[str, Any]) -> None:
    """A save of before creatures counted their steps in water (2026-11-28): each counts from its load on."""
    for saved in about["creatures"]:
        saved.setdefault("in_water", 0)


def _algae_beds(world: Any, about: Dict[str, Any]) -> None:
    """A save of before algae beds (2026-11-28): its world gets them now, placed in its own water by its rules, seeded
    by the step it was saved at (the same beds each time it is loaded)."""
    if "beds" not in about["terrain"]:
        world.terrain.beds = place_beds(world.terrain, world.rules, random.Random(about["step"]))


def _no_critters_before(about: Dict[str, Any]) -> None:
    """A save of before the small animals (2026-11-28): none of its food moves, each knew its full energy by its
    radius; its world gets the small animals' caps at their start (100 each), in its settings, Auto's and every nudge
    Auto can take back."""
    for saved in about["foods"]:
        saved.setdefault("critter", None)
        saved.setdefault("heading", None)
        saved.setdefault("key", None)
        saved.setdefault("full", saved["radius"] / RADIUS_PER_ENERGY)
    dial = about.get("dial") or {}
    for settings in (about["settings"], dial.get("settings"), *dial.get("taken", [])):
        if settings is not None:
            settings.setdefault("max_critters", 100.0)
            settings.setdefault("max_plankton", 100.0)


def _no_new_foods_before(about: Dict[str, Any]) -> None:
    """A save of before treetop fruit and seeds (2026-12-05): none of its food is either."""
    for saved in about["foods"]:
        saved.setdefault("treetop", False)
        saved.setdefault("seed", False)


def _no_algae_before(about: Dict[str, Any]) -> None:
    """A save of before algae beds: none of its food is algae."""
    for saved in about["foods"]:
        saved.setdefault("algae", False)


def _bodies_by_nature(about: Dict[str, Any]) -> None:
    """A save of before bodies followed nature's formulas (2026-11-28): the old size powers dropped; its creatures keep
    their sizes, its babies held to the new range (1 to 8)."""
    if "tank_power" not in about["rules"]:  # saved since: its rules are today's, the owner's changes kept
        return
    for name in ("tank_power", "living_power", "speed_power", "gene.size.low", "gene.size.high", "gene.size.new_low",
                 "gene.size.new_high"):
        about["rules"].pop(name, None)


def _honest_hits(about: Dict[str, Any]) -> None:
    """A save of when a hit gave the hunter 0.8 × what it took × 2 (before 2026-11-29): a hit now gives its meat gut ×
    what it took, so the share rule is dropped."""
    about["rules"].pop("hunter_share", None)


def _no_year(about: Dict[str, Any]) -> None:
    """A save of when food rose and fell over a year (before 2026-11-28): day and night replace the year."""
    for name in ("season_depth", "year_steps"):
        about["rules"].pop(name, None)


def _grass_by_patch(about: Dict[str, Any]) -> None:
    """A save of when grass had one planet-wide cap as its knob (before 2026-11-28): its world grows grass by the patch
    (the knob at its start, 3) and its planet-wide cap is today's fixed 5,000, in its settings, Auto's and every nudge
    Auto can take back."""
    dial = about.get("dial") or {}
    for settings in (about["settings"], dial.get("settings"), *dial.get("taken", [])):
        if settings is not None and "grass_per_patch" not in settings:
            settings.update(max_food=5000.0, grass_per_patch=3.0)


def _fruit_room(about: Dict[str, Any]) -> None:
    """A save of when the fruit cap was a rule (before 2026-11-28): its world goes on with that cap as its knob, in its
    settings, Auto's and every nudge Auto can take back; the rule is dropped."""
    cap = about["rules"].pop("max_fruit", 300.0)
    dial = about.get("dial") or {}
    for settings in (about["settings"], dial.get("settings"), *dial.get("taken", [])):
        if settings is not None:
            settings.setdefault("max_fruit", cap)


def _meat_and_corpses(about: Dict[str, Any]) -> None:
    """A save of before meat was worth double (2026-11-28): its world goes on with the new meat and corpses (the owner:
    meat "double the energy", corpses lying 100 steps × their size); its lying corpses keep the steps they had left."""
    rules = about["rules"]
    if "meat_value" not in rules:
        rules.update(meat_value=2.0, corpse_steps=100.0)


def _easier_prey(about: Dict[str, Any]) -> None:
    """A save of before prey a beginner can catch (2026-12-05; the owner: the world being played gets them too): its
    eyes cost a quarter, where Auto had them and at their top; its critters' and plankton's start speeds (0.25, 0.15)
    become 0.2 and 0.1, a speed the owner set is kept; `critter_flee` comes from the starting rules."""
    rules = about["rules"]
    if "critter_flee" in rules:  # saved since: as saved
        return
    for name in ("vision_cost", "cost.vision_cost.top"):
        if name in rules:
            rules[name] *= 0.25
    for name, was, now in (("critter_speed", 0.25, 0.2), ("plankton_speed", 0.15, 0.1)):
        if rules.get(name) == was:
            rules[name] = now


def _two_guts(about: Dict[str, Any]) -> None:
    """A save of before the two guts (2026-11-27), made one of now in place: diet d becomes a meat gut d and a grass gut
    1 - d, water w gills w and lungs 1 - w, so each creature eats, moves and pays as it did; the hit it felt shows the
    hitter's grass gut and lungs the same way, and each species' typical member too; the old genes' limits are dropped
    (the new ones start at theirs)."""
    for saved in about["creatures"]:
        if "diet" in saved:
            diet, water = saved.pop("diet"), saved.pop("water")
            saved.update(meat_gut=diet, grass_gut=1.0 - diet, gills=water, lungs=1.0 - water)
            hurt = saved.get("hurt")
            if hurt is not None and len(hurt) == 4 + FIRST_SEEN:  # share, where, how far, then the hitter's 18 genes
                saved["hurt"] = [*hurt, 1.0 - hurt[5], 1.0 - hurt[6]]  # its diet and water stood 2nd and 3rd (0-1)
    for saved in about.get("calls", []):
        if "diet" in saved:
            saved["meat_gut"], saved["gills"] = saved.pop("diet"), saved.pop("water")
    for gene in ("diet", "water"):
        for part in ("low", "high", "new_low", "new_high"):
            about["rules"].pop(f"gene.{gene}.{part}", None)
    for entry in (about.get("species_book") or {}).get("species", []):  # each species' typical member, then and now
        for typical in (entry.get("start"), entry.get("now")):
            if typical and "diet" in typical:
                diet, water = typical.pop("diet"), typical.pop("water")
                typical.update(meat_gut=diet, grass_gut=1.0 - diet, gills=water, lungs=1.0 - water)


def load_world(path: Path, learner_seed: int) -> Tuple[World, Dial, Dict[str, Any]]:
    """The saved world, Auto's state, and the extra the runner kept with it."""
    arrays = _read(path)
    about = arrays.pop("about")
    learner = None
    _learning_genes(arrays, about)
    _learner_generations(arrays)
    if about["species"] == "learner":
        from .learner_process import make_learner  # TensorFlow is loaded only for learning animals

        kept = {**starting_rules(), **about["rules"]}  # a save of before memory: none (memory_cells 0)
        learner = make_learner(ROOM_SLOTS, learner_seed, bool(kept["learn_apart"]), round(kept["memory_cells"]))
        learner.load_state(_every_slot({key[len(LEARNER):]: value for key, value in arrays.items()
                                        if key.startswith(LEARNER)}))
    _two_guts(about)
    _gentler_auto(about)
    _exam_at_world_costs(about)
    _no_food_grown(about)
    _water_steps(about)
    _health(about)
    _auto_together(about)
    _no_body_genes(about)
    _meat_and_corpses(about)
    _fruit_room(about)
    _grass_by_patch(about)
    _no_algae_before(about)
    _no_critters_before(about)
    _no_new_foods_before(about)
    _no_year(about)
    _honest_hits(about)
    _bodies_by_nature(about)
    _easier_prey(about)
    rules = {**starting_rules(), **about["rules"]}  # a rule born after the save starts at its start value
    if "step_cost" not in about["rules"]:  # saved before the costs were rules (2026-11-27): it keeps the costs it paid
        for name in COST_NAMES:
            rules[name] = about["settings"].get(name, about["rules"].get(name, TODAY_COSTS[name]))
    for name in COST_NAMES:  # a cost born after the save: what it was then (nothing to pay for, as before)
        if name not in about["rules"] and "step_cost" in about["rules"]:
            rules[name] = TODAY_COSTS[name]
    _costs_kept(rules)
    world = World(rules["planet_radius"], settings_from_state(about["settings"], rules), about["species"],
                  random.Random(), np.random.default_rng(), random.Random(), learner=learner, inherit=about["inherit"],
                  rules=dict(rules))
    world.set_settings(world.settings, about["level"])
    set_random_state(world.rng, about["random"]["rng"])
    set_random_state(world.food_rng, about["random"]["food_rng"])
    world.np_rng.bit_generator.state = about["random"]["np_rng"]
    counters = about["counters"]
    world.step_count = about["step"]
    world.births, world.newcomers, world.total_bites = counters["births"], counters["newcomers"], counters["total_bites"]
    world.deaths.update(counters["deaths"])
    world.energy_earned, world.energy_spent = counters["energy_earned"], counters["energy_spent"]
    world.creature_steps, world.food_grown = counters["creature_steps"], counters["food_grown"]
    world.bites_by.update({(species, kind): n for species, kind, n in counters["bites_by"]})
    world._next_id = counters["next_id"]
    for saved in about["creatures"]:
        brain = None if saved["brain"] is None else Brain(*(arrays[f"brain.{part}"][saved["brain"]] for part in BRAIN_PARTS))
        creature = Creature(saved["id"], np.array(saved["p"]), saved["size"], saved["energy"], saved["policy"], brain,
                            parent_id=saved["parent_id"], generation=saved["generation"], slot=saved["slot"],
                            rules=world.rules)
        creature.energy, creature.age, creature.lifespan = saved["energy"], saved["age"], saved["lifespan"]
        creature.food_eaten, creature.last_action, creature.intent = saved["food_eaten"], saved["last_action"], saved["intent"]
        creature.intended_vector = tuple(saved["heading"])
        creature.earned, creature.spent, creature.in_water = saved["earned"], saved["spent"], saved["in_water"]
        creature.vision_width, creature.vision_reach = saved["vision_width"], saved["vision_reach"]
        creature.hearing, creature.facing = saved["hearing"], np.array(saved["facing"])
        creature.fear_of_death, creature.love_of_babies = saved["fear_of_death"], saved["love_of_babies"]
        creature.learns_from_others = saved["learns_from_others"]
        creature.mutations, creature.mutation_size = saved["mutations"], saved["mutation_size"]
        creature.grass_gut, creature.meat_gut = saved["grass_gut"], saved["meat_gut"]
        creature.calls, creature.kin = saved["calls"], saved["kin"]
        creature.eye_pixels = saved.get("eye_pixels", creature.eye_pixels)  # saved before eyes had pixels: a sharp eye
        creature.species = saved.get("species", 1)  # saved before species: first life
        creature.gills, creature.lungs = saved["gills"], saved["lungs"]
        creature.moved = saved["moved"]  # a mover is heard next step
        creature.stealth, creature.armour = saved["stealth"], saved["armour"]
        for name in ("speed", "stamina", "reserve", "strike", "sprinted", "tired", "strike_rest", "healing", "since_hit"):
            setattr(creature, name, saved[name])
        creature.health = creature.max_health if saved["health"] is None else saved["health"]
        energy = creature.energy
        creature.refresh_body()  # its tank by its reserve
        creature.energy = energy
        creature.hurt = None if saved["hurt"] is None else tuple(saved["hurt"])
        world.add_creature(creature)
    world.foods = [_food(f) for f in about["foods"]]
    water = about.get("water")  # none in a format-27 save: its ponds are its water
    world.terrain = Terrain.from_state(about["terrain"], None if water is None else Water.from_state(water))
    _algae_beds(world, about)
    world.species_book = SpeciesBook.from_state(about.get("species_book"))  # a save of before: everyone first life
    living = {c.id: c for c in world.creatures}
    world.calls = [(living.get(saved["id"]) or SimpleNamespace(p=np.array(saved["p"]), **{k: saved[k] for k in (
                        "id", "size", "meat_gut", "gills", "stealth")}),
                    saved["kind"], saved["volume"]) for saved in about.get("calls", [])]  # a caller since gone still heard
    world.count_neurons()
    dial = Dial.from_state(about["dial"], rules)
    world.helps = dict(dial.helps)  # Auto's help by type goes on where it was
    return world, dial, about["extra"]
