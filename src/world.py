"""The living world: food, creatures, and one step of time. Nothing here ranks creatures or picks parents:
a creature does what its brain chooses, has a baby when it has the energy, and dies only with low energy: when its
energy runs out (or a hunter takes it), or when it is past its lifespan and poorly fed."""
from __future__ import annotations

import math
import random
from collections import Counter, deque
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from .brain import Brain
from . import body, critters
from .creature import Creature, alike, kin_genes, similarity
from .sphere import arc, exp_map, local_frame, random_point, walk
from .food import Food
from .policies import Action, decide_all
from .senses import Senses, display_intent, perceived, sense_all
from .species import FIRST, MIN_SPENT, SpeciesBook
from .dial import LEVERS
from .rules import EDITABLE_GENES, FIXED_AT_START, STUDY_GENES, Rules, gene_limits, starting_rules
from .terrain import Terrain
from .settings import Settings

if TYPE_CHECKING:  # the world never imports TensorFlow: a learner is handed to it
    from .learner import Learner

Observer = Callable[[Creature, Senses, Action], None]
INHERIT = ("learned", "inborn")
COST_LEVERS = {"armour_cost": "armour", "stealth_cost": "stealth", "sprint_power": "sprint"}  # each cost Auto's help
# divides, and its lever
DEATH_AGES_STEPS = 1000  # the Live page's ages at death: of the deaths of the last this many steps
FOOD_SPOT_TRIES = 50  # tries for a food spot by the pond edges' thickness
FREE_SPOT_TRIES = 1000  # tries to find a newcomer a spot that no obstacle covers
BODY_GENES = ("vision_width", "vision_reach", "hearing", "fear_of_death", "love_of_babies", "learns_from_others",
              "grass_gut", "meat_gut", "calls", "kin", "gills", "lungs", "stealth", "armour", "eye_pixels", "mutations",
              "mutation_size", "speed", "stamina", "reserve", "strike", "healing")  # a newcomer's genes besides its size and
# brain, in the order the soup draws them


class PlaceRefused(Exception):
    """Why the owner's creature cannot be placed there, in plain words."""
GENES = ("size", "vision_width", "vision_reach", "hearing", "fear", "love", "learns", "learning_speed",
         "layers", "neurons", "weights", "mutations", "mutation_size", "grass_gut", "meat_gut", "calls", "kin", "gills",
         "lungs", "stealth", "armour", "speed", "stamina", "reserve", "strike", "healing",
         "eye_pixels", *STUDY_GENES)  # a baby changes its parent's `mutations` of them


def newcomer_chance(species: int, alive: int, rules: Rules) -> float:
    """The chance a step brings a random newcomer of the soup of few species (the owner, 2026-11-29: "based on 2
    numbers. How many species and how many creatures"): 1 in `soup_species_every` × the share of `soup_species` still
    missing × the share of the room still free; none at `soup_species` species or more, none with the room full."""
    most, room = rules["soup_species"], rules["room"]
    if most <= 0 or room <= 0:
        return 0.0
    return max(0.0, (most - species) / most) * max(0.0, (room - alive) / room) / max(1.0, rules["soup_species_every"])


class World:
    MIN_SPAWN_DISTANCE = 0.5  # gap kept between new food and anything already there
    PREFILL_STEPS = 100  # food spawn passes before a fresh world starts, so it doesn't begin empty

    def __init__(self, radius: float, settings: Settings, species: str, rng: random.Random,
                 np_rng: np.random.Generator, food_rng: random.Random, evolving: bool = True,
                 learner: Optional[Learner] = None, inherit: str = "learned", rules: Optional[Rules] = None) -> None:
        """`species` is what this world's newcomers are. `evolving=False` is an exam world: nobody is born, dies,
        ages or learns, and food is placed without looking at creatures. `inherit` says what a learning baby gets:
        the parent's brain as it is now ("learned") or as the parent was born ("inborn"). `rules` are the world's own
        (default: the starting rules); `radius` is its planet's (its rule `planet_radius`)."""
        if species not in Creature.POLICIES:
            raise ValueError(f"species must be one of {Creature.POLICIES}, got {species!r}")
        if inherit not in INHERIT:
            raise ValueError(f"inherit must be one of {INHERIT}, got {inherit!r}")
        self.rules: Rules = starting_rules() if rules is None else rules
        if learner is not None:
            learner.rules = self.rules  # learning's numbers are the world's rules
        self.rules["planet_radius"] = float(radius)
        self.settings = settings  # how hard survival is right now; the dial changes it
        self.level = 0  # how many of the dial's nudges are in force
        self.species_book = SpeciesBook()  # the tree of species (src/species.py)
        self.helps: Dict[str, float] = dict.fromkeys(LEVERS, 1.0)  # Auto's help by type (src/dial.py): none yet
        self.species = species
        self.rng = rng  # decisions, placement and size mutation
        self.np_rng = np_rng  # brains and their mutation
        self.food_rng = food_rng  # food placement, separate so two exam copies get the same food
        self.evolving = evolving
        self.learner = learner
        self.inherit = inherit
        self._had_baby = set()  # id() of each learner that had a baby last step: its love of babies joins this step's reward
        self.creatures: List[Creature] = []
        self.foods: List[Food] = []
        self.terrain = Terrain.empty()  # its obstacles and trees (a new world's are made by the runner)
        self.step_count = 0
        self.foods_created_this_step: Set[int] = set()
        self.deaths: Counter = Counter()
        self.death_ages: deque = deque()  # (step, age, lifespan, species) of each death of the last DEATH_AGES_STEPS steps (or a chart
        # point's window, if longer), for Live and History (a save does not keep them: after a resume they fill again)
        self.births = 0
        self.bites_by: Counter = Counter()  # bites so far by (species, food kind): each species' diet (a save keeps it)
        self.food_grown = 0.0  # the energy of every grass, fruit, algae and small animal grown so far (never a corpse):
        # Performance's hardness (src/scoreboard.py), kept by a save
        self.newcomers = 0
        self.species_newcomers = 0  # the soup's of few species: not what Auto reads as dying out (src/dial.py)
        self.placed: Optional[Dict[str, Any]] = None  # the owner's last creature to place: {seq, id} or {seq, why}
        self.calls: List[Tuple[Creature, int, float]] = []  # the last step's calls: caller, kind, volume
        self.total_bites = 0
        self.energy_earned = 0.0  # by eating and hunting
        self.energy_spent = 0.0  # on moving, living, eating at nothing and attacking
        self.creature_steps = 0
        self.dead_this_step: List[Creature] = []
        self._next_id = 1

    def next_id(self) -> int:
        new_id = self._next_id
        self._next_id += 1
        return new_id

    @property
    def radius(self) -> float:
        """Its planet's radius: distances along the ground are angles × this."""
        return self.rules["planet_radius"]

    def cost(self, name: str) -> float:
        """What `name` costs in this world now: its rule (Auto and the owner turn it between 0 and nature), ÷ Auto's
        help for the type that pays it (armour, stealth, sprinting: src/dial.py)."""
        lever = COST_LEVERS.get(name)
        return self.rules[name] / self.helps[lever] if lever else self.rules[name]

    def grass_cap(self) -> float:
        """Grass pieces at most within a patch: the knob × grass's help."""
        return self.settings.grass_per_patch * self.helps["grass"]

    def cap_of(self, lever: str) -> int:
        """Fruit or algae pieces at most at once: fruit at most × that kind's help."""
        return int(self.settings.max_fruit * self.helps[lever])

    def share_cap(self, lever: str) -> int:
        """Treetop fruit or seeds at most at once: their share of fruit at most × their help."""
        share = self.rules["treetop_share" if lever == "treetop" else "seed_share"]
        return int(self.settings.max_fruit * share * self.helps[lever])

    def food_energy(self, lever: str, energy: float) -> float:
        """A new plant's energy (drawn from energy per food) × its kind's help."""
        return energy * self.helps[lever]

    def change_rules(self, changes: Rules) -> None:
        """The owner's rule changes, at once (a running world keeps its own planet's size and its brains' notebooks)."""
        self.rules.update({k: v for k, v in changes.items() if k not in FIXED_AT_START})

    def edit_genes(self, creature_id: int, genes: Dict[str, Any]) -> None:
        """The owner's change to a living creature's genes (checked by rules.check_genes); a creature gone is left be.
        Its body follows a new size; a new brain size is its learner's."""
        creature = next((c for c in self.creatures if c.id == creature_id), None)
        if creature is None:
            return
        for name, value in genes.items():
            if name == "learning_speed":
                if creature.policy == "learner":
                    self.learner.set_lr(creature.slot, float(value))
            elif name in STUDY_GENES:
                if creature.policy == "learner":
                    self.learner.set_gene(creature.slot, name, float(value))
            elif name == "mutations":
                creature.mutations = int(value)
            elif name in EDITABLE_GENES:
                setattr(creature, name, float(value))
        if "size" in genes:
            creature.radius = creature.size * self.rules["body_radius"]
        creature.refresh_body()
        if "layers" in genes and creature.policy == "learner":
            self.learner.reshape(creature.slot, int(genes["layers"]), [int(n) for n in genes["neurons"]])
            self._brain_size(creature)

    def add_creature(self, creature: Creature) -> None:
        creature.rules = self.rules
        self.creatures.append(creature)

    def set_settings(self, settings: Settings, level: int) -> None:
        self.settings = settings
        self.level = level

    def kill(self, creature: Creature, cause: str) -> None:
        """A death, of any cause (hunger, old age, a hit): its corpse holds the energy it had, nothing more (the owner,
        2026-11-29: "when a creature dies, all the energy it has is available for the eater"), where it died, at its
        body's size, lying its size × the corpse's steps (a big body lies longer); a starved one leaves nothing."""
        if creature.energy > 0:
            corpse = Food(creature.p.copy(), remaining_duration=round(self.rules["corpse_steps"] * creature.size),
                          energy=creature.energy, meat=True)
            corpse.radius = creature.radius  # drawn and reached at its body's size
            self.foods.append(corpse)
            self.foods_created_this_step.add(id(corpse))
        self.creatures.remove(creature)
        self.species_book.died(creature.species, cause)
        self.deaths[cause] += 1
        self.death_ages.append((self.step_count, creature.age, creature.lifespan, creature.species))
        kept = max(DEATH_AGES_STEPS, round(self.rules["row_every"]))  # Live's last 1,000 steps; a chart point's window
        while self.death_ages[0][0] <= self.step_count - kept:
            self.death_ages.popleft()
        self.dead_this_step.append(creature)

    def mutation_boost_now(self) -> float:
        """How much bigger a baby's gene changes are now: 1 + `mutation_boost` × the share of `soup_species` missing (the
        species counted at the last chart point; none counted yet: 1, first life); 1 at `soup_species` or more."""
        most = self.rules["soup_species"]
        if most <= 0:
            return 1.0
        species = self.species_book.alive if self.species_book.alive is not None else 1
        return 1.0 + self.rules["mutation_boost"] * max(0.0, (most - species) / most)

    def _species_newcomer_due(self) -> bool:
        """Whether this step brings a newcomer of the soup of few species: a draw against `newcomer_chance` (the species
        counted at the last chart point; none counted yet: none alive)."""
        species = self.species_book.alive or 0
        return self.rng.random() < newcomer_chance(species, len(self.creatures), self.rules)

    def add_newcomer(self, counted: bool = True) -> Creature:
        """A creature of this world's species at a random spot, its body and behavior genes drawn at random: the first
        creatures (step 0: a random brain), and the primordial soup (later: a new body with a borrowed mind, a copy of a
        random living creature's brain as it has learned it; the owner, 2026-11-29: "if they start with random brain
        99% they would just die"; never the smartest: no ranking). Not `counted` (the soup of few species): kept apart
        from `newcomers`, which Auto reads."""
        r = self.rules
        spot = self._free_spot(r["gene.size.new_high"] * r["body_radius"])
        size = self.rng.uniform(r["gene.size.new_low"], r["gene.size.new_high"])
        thinking = [c for c in self.creatures if c.brain is not None or c.slot is not None]
        model = self.rng.choice(thinking) if self.step_count > 0 and thinking else None
        brain = (model.brain if model is not None else Brain.random(self.np_rng)) if self.species == "brain" else None
        drawn = lambda gene: self.rng.uniform(r[f"gene.{gene}.new_low"], r[f"gene.{gene}.new_high"])  # noqa: E731
        whole = lambda gene: self.rng.randint(round(r[f"gene.{gene}.new_low"]), round(r[f"gene.{gene}.new_high"]))  # noqa: E731
        slot = None
        if self.species == "learner" and model is not None:  # its mind borrowed: network, size, learning genes
            learner = self.learner
            slot = learner.baby(model.slot, self.np_rng, learner.lr(model.slot), "learned", [], self.rng, r,
                                {gene: learner.gene(model.slot, gene) for gene in STUDY_GENES})
        elif self.species == "learner":
            neurons = [whole("neurons") for _ in range(whole("layers"))]  # every layer its own count
            study = {gene: float(whole(gene)) if gene == "passes" else drawn(gene) for gene in STUDY_GENES}
            slot = self.learner.newcomer(self.np_rng, drawn("learning_speed"), neurons, r["learn_spread"], study)
        newcomer = self._arrive(spot, size, brain, slot)
        self._set_up(newcomer, {
            "vision_width": drawn("vision_width"), "vision_reach": drawn("vision_reach"), "hearing": drawn("hearing"),
            "fear_of_death": drawn("fear"), "love_of_babies": drawn("love"), "learns_from_others": drawn("learns"),
            "grass_gut": drawn("grass_gut"), "meat_gut": drawn("meat_gut"), "calls": whole("calls"),
            "kin": drawn("kin"), "gills": drawn("gills"), "lungs": drawn("lungs"), "stealth": drawn("stealth"),
            "armour": drawn("armour"), "eye_pixels": whole("eye_pixels"), "mutations": whole("mutations"),
            "mutation_size": drawn("mutation_size"), "speed": drawn("speed"), "stamina": drawn("stamina"),
            "reserve": drawn("reserve"), "strike": drawn("strike"), "healing": drawn("healing")})
        if counted:
            self.newcomers += 1
        else:
            self.species_newcomers += 1
        return newcomer

    def _arrive(self, spot: np.ndarray, size: float, brain: Optional[Brain], slot: Optional[int]) -> Creature:
        """A newcomer's body at `spot`: a newcomer's energy, facing any way, a lifespan by its size."""
        r = self.rules
        energy = self.rng.uniform(r["newcomer_energy_low"], r["newcomer_energy_high"])
        creature = Creature(self.next_id(), spot, size, energy, self.species, brain, slot=slot, rules=r)
        creature.facing = local_frame(spot)[0] if self.rng.random() < 0.5 else -local_frame(spot)[1]  # any way
        creature.lifespan = self._lifespan(size)
        return creature

    def _set_up(self, creature: Creature, genes: Dict[str, Any]) -> None:
        """Its genes (`BODY_GENES`) and brain size; then it is in the world."""
        for gene in BODY_GENES:
            setattr(creature, gene, int(genes[gene]) if gene in ("calls", "eye_pixels", "mutations") else float(genes[gene]))
        creature.refresh_body()
        self._brain_size(creature)
        self.creatures.append(creature)

    def place(self, spot: Any, genes: Dict[str, Any], brain: Dict[str, Any]) -> Creature:
        """The owner's creature (the owner, 2026-11-27: "spawn it if I wish in map where ever I click"): at the point
        of the ball `spot` points to, with `genes` (checked by rules.check_genes) and a new brain, the smartest's or a
        chosen creature's copied exactly (its size then the brain's own). Lives as a newcomer does, but is not counted
        as one (Auto reads newcomers as "nearly died out"). Raises PlaceRefused where it cannot live."""
        r = self.rules
        p = np.asarray(spot, dtype=float)
        p = p / np.linalg.norm(p)
        size = float(genes["size"])
        if len(self.creatures) >= r["room"] or (self.species == "learner" and not self.learner.has_room()):
            raise PlaceRefused("the world is full: there is no room for one more")
        if self.terrain.blocked(p, size * r["body_radius"], swims=True):
            raise PlaceRefused("there is a rock there")
        if float(genes["gills"]) == 0 and self.terrain.blocked(p, size * r["body_radius"]):
            raise PlaceRefused("that is water, and it has no gills")
        model = None
        if brain["kind"] == "smartest":
            model = self.smartest()
            if model is None:
                raise PlaceRefused("no creature has lived long enough yet to tell which is the smartest")
        elif brain["kind"] == "creature":
            model = next((c for c in self.creatures if c.id == brain["id"]), None)
            if model is None:
                raise PlaceRefused("that creature is no longer alive")
        lr, slot, network = float(genes["learning_speed"]), None, None
        study = {gene: float(genes[gene]) for gene in STUDY_GENES}
        if self.species == "learner":
            slot = (self.learner.newcomer(self.np_rng, lr, [int(n) for n in genes["neurons"]], r["learn_spread"], study)
                    if model is None else self.learner.baby(model.slot, self.np_rng, lr, "learned", [], self.rng, r, study))
        elif self.species == "brain":
            network = Brain.random(self.np_rng) if model is None else model.brain
        creature = self._arrive(p, size, network, slot)
        creature.species = FIRST if model is None else model.species
        eye = self.rng.randint(round(r["gene.eye_pixels.new_low"]), round(r["gene.eye_pixels.new_high"]))  # a newcomer's eye
        self._set_up(creature, {**genes, "eye_pixels": eye})
        return creature

    def smartest(self) -> Optional[Creature]:
        """The creature that earns the most for each energy it spends (of those that have spent enough to tell)."""
        tried = [c for c in self.creatures if c.spent >= MIN_SPENT]
        return max(tried, key=lambda c: c.earned / c.spent) if tried else None

    def _free_spot(self, radius: float) -> np.ndarray:
        """A random spot anywhere on the planet where a body of `radius` touches no obstacle."""
        for _ in range(FREE_SPOT_TRIES):
            p = random_point(self.rng)
            if not self.terrain.blocked(p, radius):
                return p
        raise RuntimeError("the obstacles leave no room for a newcomer")

    def spawn_food(self) -> None:
        """The same number of candidates every step, so two worlds with the same food seed draw the same food."""
        per_step = self.settings.food_per_step
        whole = int(per_step)  # e.g. 2.4 per step: 2 every step and a third 40 % of the time
        extra = self.food_rng.random() < per_step - whole
        ponds = self.terrain.has_water()
        crowd = self._crowd()  # where everything is, gathered once for this step's new food
        fruit = sum(f.fruit for f in self.foods)  # fruit has its own room (the max_fruit knob); the rest share max_food
        small = sum(f.critter is not None for f in self.foods)  # the small animals have their own rooms (src/critters.py)
        algae = sum(f.algae for f in self.foods)  # algae has a room of the same size, its own
        treetop = sum(f.treetop for f in self.foods)  # treetop fruit and seeds: their own rooms (2026-12-05)
        seeds = sum(f.seed for f in self.foods)
        for _ in range(whole + extra):
            p = self._in_the_light(lambda: self._land_spot() if ponds else random_point(self.food_rng))
            energy = self.food_energy("grass", self.food_rng.uniform(*self.settings.food_energy))
            wet = ponds and self.food_rng.random() < self.rules["pond_food_share"]  # some grows in a pond
            if wet:
                p = self._in_the_light(lambda: self.terrain.pond_spot(self.food_rng))
            if (len(self.foods) - fruit - algae - small - treetop - seeds >= int(self.settings.max_food)
                    or not self.grass_room(p)):
                continue
            food = Food(p, remaining_duration=-1, energy=energy)
            if self._fits(food, crowd, wet):
                self.foods.append(food)
                self.food_grown += food.energy
                self.foods_created_this_step.add(id(food))
                crowd = self._joined(crowd, food)
        for tree in self.terrain.trees:  # each tree drops a fruit now and then, near its trunk; more in the light
            if self.food_rng.random() >= self.settings.fruit_rate * self._light(np.array(tree.p)):
                continue
            angle, away = self.food_rng.uniform(0.0, 2.0 * math.pi), self.food_rng.uniform(0.0, self.rules["fruit_spread"])
            trunk = np.array(tree.p)
            e1, e2 = local_frame(trunk)
            p = exp_map(trunk, e1, e2, away * math.cos(angle), away * math.sin(angle), self.radius)
            dropped = Food(p, remaining_duration=-1,
                           energy=self.food_energy("fruit", self.food_rng.uniform(*self.settings.food_energy)), fruit=True)
            if fruit < self.cap_of("fruit") and self._fits(dropped, crowd):
                self.foods.append(dropped)
                self.food_grown += dropped.energy
                self.foods_created_this_step.add(id(dropped))
                crowd = self._joined(crowd, dropped)
                fruit += 1
        for bed in self.terrain.beds:  # each algae bed grows algae now and then, near it, in the water; more in the light
            if self.food_rng.random() >= self.settings.fruit_rate * self._light(np.array(bed.p)):
                continue
            angle, away = self.food_rng.uniform(0.0, 2.0 * math.pi), self.food_rng.uniform(0.0, bed.spread)
            middle = np.array(bed.p)
            e1, e2 = local_frame(middle)
            p = exp_map(middle, e1, e2, away * math.cos(angle), away * math.sin(angle), self.radius)
            grown = Food(p, remaining_duration=-1,
                         energy=self.food_energy("algae", self.food_rng.uniform(*self.settings.food_energy)), algae=True)
            if algae < self.cap_of("algae") and self.terrain.in_pond(p) and self._fits(grown, crowd, wet=True):
                self.foods.append(grown)
                self.food_grown += grown.energy
                self.foods_created_this_step.add(id(grown))
                crowd = self._joined(crowd, grown)
                algae += 1
        crowns = self._joined_all([f for f in self.foods if f.treetop])  # treetop fruit hangs in the crowns: it
        # crowds only itself, never the food on the ground
        for tree in self.terrain.trees:  # each tree's crown bears treetop fruit now and then, like fruit (2026-12-05)
            if self.food_rng.random() >= self.settings.fruit_rate * self._light(np.array(tree.p)):
                continue
            angle, away = self.food_rng.uniform(0.0, 2.0 * math.pi), self.food_rng.uniform(0.0, tree.canopy)
            trunk = np.array(tree.p)
            e1, e2 = local_frame(trunk)
            p = exp_map(trunk, e1, e2, away * math.cos(angle), away * math.sin(angle), self.radius)
            high = Food(p, remaining_duration=-1,
                        energy=self.food_energy("treetop", self.food_rng.uniform(*self.settings.food_energy)), treetop=True)
            if treetop < self.share_cap("treetop") and self._fits(high, crowns):
                self.foods.append(high)
                self.food_grown += high.energy
                self.foods_created_this_step.add(id(high))
                crowns = self._joined(crowns, high)
                treetop += 1
        for rock in self.terrain.obstacles:  # each rock grows seeds in the cracks beside it, at the fruit rate (2026-12-05)
            if rock.kind != "rock":
                continue
            middle, radius = rock.caps[self.food_rng.randrange(len(rock.caps))]
            middle = np.array(middle)
            if self.food_rng.random() >= self.settings.fruit_rate * self._light(middle):
                continue
            angle = self.food_rng.uniform(0.0, 2.0 * math.pi)
            away = radius + self.rules["seed_gap"]
            e1, e2 = local_frame(middle)
            p = exp_map(middle, e1, e2, away * math.cos(angle), away * math.sin(angle), self.radius)
            grown = Food(p, remaining_duration=-1,
                         energy=self.food_energy("seeds", self.food_rng.uniform(*self.settings.food_energy)), seed=True)
            if (seeds < self.share_cap("seeds") and not self.terrain.in_pond(p)
                    and not self.terrain.blocked(p, grown.radius) and self._fits(grown, crowd)):
                self.foods.append(grown)
                self.food_grown += grown.energy
                self.foods_created_this_step.add(id(grown))
                crowd = self._joined(crowd, grown)
                seeds += 1
    def grass_room(self, p: np.ndarray) -> bool:
        """Room for one more grass piece at `p`: fewer than `grass_per_patch` grass pieces lie within `patch` of it
        (the owner, 2026-11-28: grass by the patch, so grass nobody reaches never stops it growing where they graze)."""
        grass = [f.p for f in self.foods if f.kind == "grass"]
        if not grass:
            return True
        chord = np.linalg.norm(np.array(grass) - p, axis=1)
        close = 2.0 * self.radius * np.arcsin(np.minimum(1.0, chord / 2.0)) <= self.rules["patch"]
        return int(close.sum()) < self.grass_cap()

    def _land_spot(self) -> np.ndarray:
        """A spot for new food on the land, food growing `pond_edge_food` times as thick near a pond's edge: a spot
        away from the edges is kept 1 time in `pond_edge_food` (the same food a step, more of it by the water). On a
        planet with seas, a spot in the water is tried again (the pond share is what grows in the water)."""
        thicker, width = self.rules["pond_edge_food"], self.rules["pond_edge_width"]
        for _ in range(FOOD_SPOT_TRIES):
            p = random_point(self.food_rng)
            if self.terrain.water is not None and self.terrain.in_pond(p):
                continue
            if thicker <= 1.0 or self.terrain.near_pond(p, width) or self.food_rng.random() < 1.0 / thicker:
                return p
        return p

    def sun(self) -> np.ndarray:
        """Where the sun stands: a point on the planet's equator, going round once every `day_steps` (the owner,
        2026-11-28: "imagine the earth is spinning. Half of it is facing the sun, half of it is night")."""
        turned = 2.0 * math.pi * self.step_count / self.rules["day_steps"]
        return np.array([math.cos(turned), math.sin(turned), 0.0])

    def lit(self, p: np.ndarray) -> bool:
        """Whether `p` is on the half facing the sun."""
        return float(np.dot(p, self.sun())) > 0.0

    def _light(self, p: np.ndarray) -> float:
        """How much more a tree or bed grows here: 2 × `day_share` in the light, 2 × (1 − it) in the dark, the same
        in all (an exam world: 1, it has no day and night)."""
        if not self.evolving:
            return 1.0
        share = self.rules["day_share"]
        return 2.0 * share if self.lit(p) else 2.0 * (1.0 - share)

    def _in_the_light(self, pick: Callable[[], np.ndarray]) -> np.ndarray:
        """A spot for new grass, `day_share` of them on the lit half: a dark spot is kept (1 − share) ÷ share of the
        time, else the next spot is tried, so the same amount grows (an exam world: the first spot)."""
        p = pick()
        if not self.evolving:
            return p
        share = self.rules["day_share"]
        for _ in range(FOOD_SPOT_TRIES):
            if self.lit(p) or self.food_rng.random() < (1.0 - share) / share:
                return p
            p = pick()
        return p

    def prefill_food(self) -> None:
        for _ in range(self.PREFILL_STEPS):
            self.spawn_food()

    def _crowd(self) -> Tuple[np.ndarray, np.ndarray]:
        """Where every food (and, in a living world, every creature) is and how big: gathered once a step for new food."""
        return self._joined_all(list(self.foods) + (list(self.creatures) if self.evolving else []))

    @staticmethod
    def _joined_all(there: List[Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Where each of `there` is, and how big."""
        if not there:
            return np.zeros((0, 3)), np.zeros(0)
        return np.stack([n.p for n in there]), np.array([n.radius for n in there])

    @staticmethod
    def _joined(crowd: Tuple[np.ndarray, np.ndarray], food: Food) -> Tuple[np.ndarray, np.ndarray]:
        return np.vstack([crowd[0], food.p[None, :]]), np.append(crowd[1], food.radius)

    def _fits(self, food: Food, crowd: Tuple[np.ndarray, np.ndarray], wet: bool = False) -> bool:
        """Food fits where nothing else is (`crowd`: where everything is, and how big) and no obstacle stands (a pond's
        own food, where no rock stands)."""
        if self.terrain.blocked(food.p, food.radius, swims=wet):
            return False
        where, radii = crowd
        if not len(radii):
            return True
        room = radii + food.radius + self.MIN_SPAWN_DISTANCE
        return bool(np.all(arc(food.p[None, :], where, self.radius) >= room))

    def step(self, observer: Optional[Observer] = None) -> None:
        self.step_count += 1
        self.foods_created_this_step.clear()
        self.dead_this_step = []
        self.spawn_food()
        if self.evolving:  # the small animals: no brain, no lifespan; meat on the move (src/critters.py)
            critters.step(self)
            critters.replenish(self)

        acting = list(self.creatures)
        senses = sense_all(self, acting)
        for creature in acting:
            creature.hurt = None  # pain is felt for one step: sensed just now, gone unless hit again
        actions = decide_all(self, acting, senses)
        for creature, sensed, action in zip(acting, senses, actions):
            creature.intent = display_intent(creature, action, sensed)
            creature.intended_vector = action[1] if action[0] == "MOVE" else (0.0, 0.0)
            if observer is not None:
                observer(creature, sensed, action)
        self.creature_steps += len(acting)
        energy_before = [creature.energy for creature in acting]

        self.calls = []  # this step's calls, heard in the next step's senses
        for phase in ("CALL", "ATTACK", "EAT", "MOVE"):
            for creature, action in zip(acting, actions):
                if action[0] == phase and creature in self.creatures:
                    creature.apply_action(action, self)

        for creature in list(self.creatures):
            if self.evolving:
                creature.age += 1
                if self.terrain.in_pond(creature.p):
                    creature.in_water += 1
            if not self.evolving:
                creature.energy = max(creature.energy, 0.0)  # nobody dies in an exam
            elif creature.energy <= 0:
                self.kill(creature, "hunger")
            elif (creature.lifespan is not None and creature.age >= creature.lifespan
                  and creature.energy < self.rules["low_energy"] * creature.max_energy):
                self.kill(creature, "age")  # past its lifespan, only a creature with low energy dies

        if self.learner is not None and self.evolving:
            self._teach(acting, energy_before)  # before births: the energy given to a baby is never a penalty
            for dead in self.dead_this_step:
                if dead.policy == "learner":
                    self.learner.release(dead.slot)
        if self.evolving:
            self._births()
            if len(self.creatures) < self.rules["soup"]:
                self.add_newcomer()
            if self._species_newcomer_due():
                self.add_newcomer(counted=False)  # few species, room left: a newcomer now and then (newcomer_chance)
        self._decay_food()

    def _teach(self, acting: List[Creature], energy_before: List[float]) -> None:
        """Each learner creature's reward for this step is its change in energy, valued by its own genes: plus its love
        of babies for a baby it had the step before, minus its fear of death if it died (which ends its experience).
        Each learner's step is also a lesson for every other living learner that sees or hears it."""
        alive = set(map(id, self.creatures))
        events = {}
        perceiving = self._perceiving(acting)
        shared = self._kin_shares(acting, energy_before, perceiving)
        for creature, before in zip(acting, energy_before):
            if creature.policy == "learner":
                died, baby = id(creature) not in alive, id(creature) in self._had_baby
                events[id(creature)] = (creature.energy - before, died, baby)
                reward = self._valued(creature, *events[id(creature)]) + shared.get(id(creature), 0.0)
                self.learner.record(creature.slot, reward, died)
        self._had_baby.clear()
        self._show(acting, events, perceiving)
        self.learner.update()

    def _perceiving(self, acting: List[Creature]) -> Tuple[List[Creature], np.ndarray, np.ndarray]:
        """Who perceives whom after this step's moves, worked out once for the kin shares and the lessons: the watchers
        (the learners that acted, then the other living learners) and the (actor in `acting`, watcher) pairs."""
        watchers = [c for c in acting if c.policy == "learner"]
        counted = set(map(id, watchers))
        watchers += [c for c in self.creatures if c.policy == "learner" and id(c) not in counted]
        if not watchers:
            empty = np.zeros(0, dtype=int)
            return watchers, empty, empty
        actor, watcher = perceived(watchers, acting, self)
        return watchers, actor, watcher

    def _kin_shares(self, acting: List[Creature], energy_before: List[float],
                    perceiving: Tuple[List[Creature], np.ndarray, np.ndarray]) -> Dict[int, float]:
        """Each caring learner's share of what happened to those it perceives this step: its kin gene × Σ how alike
        each one is × that one's change in energy (never its own)."""
        carers = [c for c in acting if c.policy == "learner" and c.kin > 0]
        if not carers:
            return {}
        changes = np.array([c.energy - before for c, before in zip(acting, energy_before)])
        watchers, actor, watcher = perceiving
        place = {id(c): k for k, c in enumerate(carers)}
        carer = np.array([place.get(id(c), -1) for c in watchers])[watcher]
        actor, carer = actor[carer >= 0], carer[carer >= 0]
        others = np.array([id(c) for c in carers])[carer] != np.array([id(c) for c in acting])[actor]  # never itself
        order = np.lexsort((actor[others], carer[others]))
        carer, actor = carer[others][order], actor[others][order]  # only the pairs that perceive each other: how
        # alike is asked of those alone
        how_alike = np.ones(len(carer))
        genes = kin_genes(self.rules)  # with no gene to tell them apart, all are alike
        if genes and len(carer):
            spans = np.array([self.rules[f"gene.{g}.high"] - self.rules[f"gene.{g}.low"] for g in genes])
            mine = np.array([[getattr(c, g) for g in genes] for c in carers]) / spans
            theirs = np.array([[getattr(c, g) for g in genes] for c in acting]) / spans
            how_alike = alike(mine[carer], theirs[actor], genes)
        share = np.bincount(carer, weights=how_alike * changes[actor], minlength=len(carers))
        return {id(c): c.kin * s for c, s in zip(carers, share)}

    @staticmethod
    def _valued(valuer: Creature, change: float, died: bool, baby: bool) -> float:
        """A step's reward as `valuer`'s genes value it: the change in energy, minus its fear of death if the one who
        lived it died, plus its love of babies if that one had a baby."""
        return change - valuer.fear_of_death * died + valuer.love_of_babies * baby

    def _show(self, acting: List[Creature], events: dict,
              perceiving: Tuple[List[Creature], np.ndarray, np.ndarray]) -> None:
        """Every living learner that sees or hears a learner that acted takes its step as a lesson, valued by the
        watcher's own genes and weighed by its own learning from others."""
        actors = [c for c in acting if c.policy == "learner"]
        watchers = [c for c in self.creatures if c.policy == "learner"]
        if not actors or not watchers:
            return
        everyone, actor, watcher = perceiving
        as_actor = {id(c): k for k, c in enumerate(actors)}
        as_watcher = {id(c): k for k, c in enumerate(watchers)}
        actor = np.array([as_actor.get(id(c), -1) for c in acting])[actor]
        watcher = np.array([as_watcher.get(id(c), -1) for c in everyone])[watcher]
        both = (actor >= 0) & (watcher >= 0)
        order = np.lexsort((watcher[both], actor[both]))  # by actor, then watcher, as ever
        for i, j in zip(actor[both][order], watcher[both][order]):
            watcher, actor = watchers[j], actors[i]
            if watcher is not actor:
                reward = self._valued(watcher, *events[id(actor)])
                self.learner.watch(watcher.slot, actor.slot, reward=reward, weight=watcher.learns_from_others)

    def _births(self) -> None:
        """A creature with enough energy has a baby; the safety limit only pauses births."""
        for parent in list(self.creatures):
            if len(self.creatures) >= self.rules["room"]:
                return
            if parent.energy >= self.rules["birth_at"] * parent.max_energy:
                self._birth(parent)

    def _birth(self, parent: Creature) -> None:
        """The baby gets a share of the parent's energy and the parent's brain with mutations (a learner's brain as
        the world's `inherit` says: as it is now, or as the parent was born)."""
        slot = None
        picked = set(self.rng.sample(GENES, min(parent.mutations, len(GENES))))  # the genes this baby changes;
        change = parent.mutation_size * self.mutation_boost_now()  # each by up to this share (bigger while species are
        # few); it copies every other exactly
        if parent.policy == "learner":
            if not self.learner.has_room():
                return
            lr = self._inherited(self.learner.lr(parent.slot), "learning_speed", picked, change)
            study = {gene: self._inherited(self.learner.gene(parent.slot, gene), gene, picked, change)
                     for gene in STUDY_GENES if gene != "passes"}
            low, high = gene_limits(self.rules, "passes")
            step = self.rng.choice((-1, 1)) if "passes" in picked else 0  # a count: one pass more or one fewer
            study["passes"] = float(min(max(round(self.learner.gene(parent.slot, "passes")) + step, low), high))
            brain_genes = [g for g in ("layers", "neurons", "weights") if g in picked]
            slot = self.learner.baby(parent.slot, self.np_rng, lr, self.inherit, brain_genes, self.rng, self.rules, study)
        gift = self.rules["baby_share"] * parent.energy
        size = self._inherited(parent.size, "size", picked, change)
        ahead, left = self.rng.uniform(-1.0, 1.0), self.rng.uniform(-1.0, 1.0)  # beside its parent
        spot, facing = walk(parent.p, parent.facing, ahead, left, math.hypot(ahead, left), self.radius)
        if self.terrain.blocked(spot, size * self.rules["body_radius"]):  # never born inside an obstacle
            spot, facing = parent.p.copy(), parent.facing
        brain = parent.brain
        if brain is not None and "weights" in picked:  # an instinct brain changes only when its weights are the gene
            brain = brain.mutate(self.np_rng, self.rules["gene.weights.share"], self.rules["gene.weights.size"])
        parent.energy -= gift
        parent.had_baby_at = self.step_count
        baby = Creature(self.next_id(), spot, size, gift, parent.policy, brain,
                        parent_id=parent.id, generation=parent.generation + 1, slot=slot, rules=self.rules)
        baby.lifespan = self._lifespan(size)
        baby.facing = facing
        baby.vision_width = self._inherited(parent.vision_width, "vision_width", picked, change)
        baby.vision_reach = self._inherited(parent.vision_reach, "vision_reach", picked, change)
        baby.hearing = self._inherited(parent.hearing, "hearing", picked, change)
        baby.fear_of_death = self._inherited(parent.fear_of_death, "fear", picked, change)
        baby.love_of_babies = self._inherited(parent.love_of_babies, "love", picked, change)
        baby.learns_from_others = self._inherited(parent.learns_from_others, "learns", picked, change)
        baby.mutation_size = self._inherited(parent.mutation_size, "mutation_size", picked, change)
        baby.grass_gut = self._inherited(parent.grass_gut, "grass_gut", picked, change)
        baby.meat_gut = self._inherited(parent.meat_gut, "meat_gut", picked, change)
        baby.kin = self._inherited(parent.kin, "kin", picked, change)
        baby.gills = self._inherited(parent.gills, "gills", picked, change)
        baby.lungs = self._inherited(parent.lungs, "lungs", picked, change)
        baby.stealth = self._inherited(parent.stealth, "stealth", picked, change)
        baby.armour = self._inherited(parent.armour, "armour", picked, change)
        for gene in ("speed", "stamina", "reserve", "strike", "healing"):
            setattr(baby, gene, self._inherited(getattr(parent, gene), gene, picked, change))
        baby.refresh_body()
        low, high = gene_limits(self.rules, "mutations")
        step = self.rng.choice((-1, 1)) if "mutations" in picked else 0  # a count: one more or one fewer
        baby.mutations = int(min(max(parent.mutations + step, low), high))
        low, high = gene_limits(self.rules, "calls")
        step = self.rng.choice((-1, 1)) if "calls" in picked else 0  # a count: one call more or one fewer
        baby.calls = int(min(max(parent.calls + step, low), high))
        low, high = gene_limits(self.rules, "eye_pixels")
        step = self.rng.choice((-1, 1)) if "eye_pixels" in picked else 0  # a pixel sharper or blurrier
        baby.eye_pixels = int(min(max(parent.eye_pixels + step, low), high))
        baby.species = parent.species  # a baby is in its parent's species
        self.species_book.born(parent.species)
        self._brain_size(baby)
        self.creatures.append(baby)
        self.births += 1
        if parent.policy == "learner":
            self._had_baby.add(id(parent))

    def _brain_size(self, creature: Creature) -> None:
        """A learner's brain size, from its network (what it pays for each step)."""
        if creature.policy == "learner":
            creature.neurons, creature.layers = self.learner.active_neurons(creature.slot), self.learner.layers(creature.slot)

    def count_neurons(self) -> None:
        """Every creature's brain size, from the learner (after a load, or creatures added by hand)."""
        for creature in self.creatures:
            self._brain_size(creature)

    def _lifespan(self, size: float) -> int:
        """Steps a body of `size` lives: drawn from the world's lifespan, longer for a bigger body."""
        return round(self.rng.uniform(*self.settings.lifespan) * size ** self.rules["lifespan_power"])

    def _inherited(self, value: float, gene: str, picked: Set[str], change: float) -> float:
        """A parent's gene for its baby: a picked gene ± up to `change` (the parent's mutation size) of the gene's whole
        range, never less than the smallest change's share of it; any other copied; kept in the gene's limits (which
        may have changed since the parent was born)."""
        low, high = gene_limits(self.rules, gene)
        if gene in picked:
            step = max(change, self.rules["gene_min_change"]) * (high - low)
            value += self.rng.uniform(-step, step)
        return min(max(value, low), high)

    def _decay_food(self) -> None:
        kept = []
        for food in self.foods:
            if id(food) not in self.foods_created_this_step:
                food.decay()
            if not food.is_expired() and food.energy > 0:
                kept.append(food)
        self.foods = kept
