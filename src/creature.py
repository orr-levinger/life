"""A creature: its body, its energy, and what its actions do to it and to the world."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple


import numpy as np

from . import body
from .sphere import arc, bearing, local_frame, walk
from .groups import size_class
from .rules import HAND_MADE, Rules, gene_limits, rule, starting_rules
from .settings import TODAY_SENSES

if TYPE_CHECKING:
    from .brain import Brain
    from .food import Food
    from .world import World


# Every gene another creature shows to one that sees it, or that it hits (the owner, 2026-11-27: "they should see all
# the DNA of the other creature"); each scaled 0-1 by the gene's range, learning speed on a log scale. The meat gut
# and gills stand where diet and water stood (the same values in a world of before); the grass gut and lungs, born
# 2026-11-27, come last (their senses are at the end of a brain's senses: src/senses.py).
SEEN_GENES = ("size", "meat_gut", "gills", "stealth", "armour", "vision_width", "vision_reach", "hearing", "calls", "kin",
              "fear", "love", "learns", "learning_speed", "mutations", "mutation_size", "neurons", "layers",
              "grass_gut", "lungs")
FIRST_SEEN = 18  # the seen genes a brain had before the grass gut and lungs
GENE_ATTRS = {"fear": "fear_of_death", "love": "love_of_babies", "learns": "learns_from_others"}  # a gene's name on a
# creature, where it differs
BODY_ONLY = ("speed", "stamina", "reserve", "strike", "healing")  # genes of the body others do not see (2026-11-28)


def genes_table(creatures: Sequence["Creature"], world: Any) -> np.ndarray:
    """[creature, gene]: the genes each of `creatures` shows (SEEN_GENES), each 0-1 by its range."""
    rules, out = world.rules, np.zeros((len(creatures), len(SEEN_GENES)))
    if not len(creatures):
        return out
    for k, gene in enumerate(SEEN_GENES):
        low, high = rules[f"gene.{gene}.low"], rules[f"gene.{gene}.high"]
        if gene == "learning_speed":
            learner = getattr(world, "learner", None)
            values = np.array([learner.lr(c.slot) if learner is not None and c.policy == "learner" and c.slot is not None
                               else 0.0 for c in creatures])
            if low > 0 and high > low:
                share = (np.log10(np.maximum(values, 1e-300)) - math.log10(low)) / (math.log10(high) - math.log10(low))
                out[:, k] = np.where(values > 0, np.clip(share, 0.0, 1.0), 0.0)
            continue
        attr = GENE_ATTRS.get(gene, gene)
        values = np.fromiter((getattr(c, attr, 0.0) or 0.0 for c in creatures), dtype=float, count=len(creatures))
        out[:, k] = np.clip((values - low) / (high - low), 0.0, 1.0) if high > low else 0.0
    return out


def genes_seen(other: "Creature", world: Any) -> np.ndarray:
    """The genes one creature shows (see `genes_table`)."""
    return genes_table([other], world)[0]


KIN_GENES = ("size", "grass_gut", "meat_gut", "gills", "lungs", "stealth", "armour", "vision_width", "vision_reach",
             "hearing")


HALF_TRAITS = ("grass_gut", "meat_gut", "gills", "lungs")  # each pair is one trait (what it eats, where it lives):
# each organ weighs half, so a world of before (grass = 1 - meat, lungs = 1 - gills) is as alike as it was with diet
# and water


def kin_genes(rules: Rules) -> list:
    """The genes that tell creatures apart in this world: those it has, each with a range."""
    return [g for g in KIN_GENES if f"gene.{g}.low" in rules and rules[f"gene.{g}.high"] > rules[f"gene.{g}.low"]]


def alike(mine: np.ndarray, theirs: np.ndarray, genes: Sequence[str]) -> np.ndarray:
    """How alike pairs are: 1 minus the weighted mean difference of `genes` (each row already a share of its range)."""
    weights = np.array([0.5 if g in HALF_TRAITS else 1.0 for g in genes])
    return 1.0 - (np.abs(mine - theirs) @ weights) / weights.sum()


def similarity(a: Creature, b: Creature, rules: Rules) -> float:
    """How alike two creatures' genes are: 1 minus the mean difference (`alike`), each gene as a share of its range (1 =
    twins, 0 = as unlike as the genes allow). A gene the world does not have yet, or one the owner closed to a single
    value, is left out."""
    genes = kin_genes(rules)
    if not genes:
        return 1.0
    spans = np.array([rules[f"gene.{g}.high"] - rules[f"gene.{g}.low"] for g in genes])
    return float(alike(np.array([getattr(a, g) for g in genes]) / spans,
                       np.array([getattr(b, g) for g in genes]) / spans, genes))


def is_family(a: Creature, b: Creature) -> bool:
    """Parent, child, or the same non-zero parent (the hand-written yardstick spares family; the world does not)."""
    return a.id == b.parent_id or b.id == a.parent_id or (a.parent_id != 0 and a.parent_id == b.parent_id)





class Creature:
    SENSE_RANGE = 3.0  # the rules policy's own fixed sense range; every other creature senses by its genes
    POLICIES = ("brain", "learner", "random", "rules")

    def __init__(self, id: int, p: np.ndarray, size: float, energy: float, policy: str,
                 brain: Optional[Brain] = None, parent_id: int = 0, generation: int = 0,
                 slot: Optional[int] = None, vision_width: float = TODAY_SENSES[0],
                 vision_reach: float = TODAY_SENSES[1], hearing: float = TODAY_SENSES[2],
                 fear_of_death: float = HAND_MADE["fear"], love_of_babies: float = HAND_MADE["love"],
                 learns_from_others: float = HAND_MADE["learns"], rules: Optional[Rules] = None) -> None:
        """`rules` are its world's (a creature outside any world follows the starting rules); its tank and radius are
        set at birth from them, its speeds and attack follow them as they change."""
        if policy not in self.POLICIES:
            raise ValueError(f"policy must be one of {self.POLICIES}, got {policy!r}")
        if policy == "brain" and brain is None:
            raise ValueError("a brain creature needs a brain")
        if policy == "learner" and slot is None:
            raise ValueError("a learner creature needs its slot in the world's learner")
        self.id = id
        self.slot = slot  # where a learner creature's network lives in the world's learner
        self.p = np.asarray(p, dtype=float)  # where it is: a point on the planet (a unit vector)
        self.size = size
        self.policy = policy
        self.brain = brain
        self.parent_id = parent_id
        self.generation = generation

        self.rules = starting_rules() if rules is None else rules
        self.max_energy = body.tank(size, self.rules)
        self.energy = min(energy, self.max_energy)
        self.radius = size * self.rules["body_radius"]
        self.vision_width = vision_width  # degrees of its vision cone: a gene
        self.vision_reach = vision_reach  # how far it sees: a gene
        self.hearing = hearing  # how far it hears, all around: a gene
        self.facing = local_frame(self.p)[0]  # where its cone points: a ground direction, the way it last moved
        self.fear_of_death = fear_of_death  # how bad dying feels to its learning: a gene
        self.love_of_babies = love_of_babies  # how good a baby feels to its learning: a gene
        self.learns_from_others = learns_from_others  # how much a lesson from another counts: a gene
        self.mutations = round(HAND_MADE["mutations"])  # how many genes each of its babies changes: a gene
        self.mutation_size = HAND_MADE["mutation_size"]  # how much each of those changes: a gene
        self.grass_gut = HAND_MADE["grass_gut"]  # the share of a plant or fruit bite it gets: a gene
        self.meat_gut = HAND_MADE["meat_gut"]  # the share of a meat bite or a hit it gets: a gene
        self.calls = round(HAND_MADE["calls"])  # how many kinds of call it can make: a gene
        self.kin = HAND_MADE["kin"]  # how much what happens to those like it counts as its own: a gene
        self.stealth = HAND_MADE["stealth"]  # how hard it is to notice: a gene
        self.armour = HAND_MADE["armour"]  # how well it takes a hit, slower and dearer to keep: a gene
        self.speed = HAND_MADE["speed"]  # fast muscles: top speed × (1 + this); a light body (armour ≤ 1 − this): a gene
        self.stamina = HAND_MADE["stamina"]  # sprint steps in a row 3 + 27 × this; living × (1 + this): a gene
        self.reserve = HAND_MADE["reserve"]  # fat: tank × (1 + this); moving × (1 + this ÷ 2): a gene
        self.strike = HAND_MADE["strike"]  # a lunge and a hard bite, then a rest; living × (1 + 0.3 × this): a gene
        self.healing = HAND_MADE["healing"]  # how fast its wounds heal after a rest; living × (1 + 0.3 × this): a gene
        self.health = body.max_health(size, self.rules)  # a hit takes it; none left: it dies
        self.since_hit = round(self.rules["heal_wait"])  # steps since it was last hit (a newborn is rested)
        self.sprinted = 0  # sprint steps lately (a cruising step takes one back)
        self.tired = 0  # steps left of its rest after its sprints ran out: it can only cruise
        self.strike_rest = 0  # steps left before it can strike again
        self.species = 1  # its species in the world's tree (src/species.py): its parent's, or 1, first life
        self.eye_pixels = HAND_MADE["eye_pixels"]  # how sharp its eye is (real pixels, 1-16), dearer when sharper: a gene
        self.gills = HAND_MADE["gills"]  # 0 cannot enter a pond; above 0 it swims at this share of its speed: a gene
        self.lungs = HAND_MADE["lungs"]  # 1 walks at full speed on land; less walks slower and pays more there: a gene
        self.called: Optional[Tuple[int, float]] = None  # this step's call: its kind and how far it carries (display)
        self.target: Optional[int] = None  # the id of the one it attacked this step (display only)
        self.had_baby_at: Optional[int] = None  # the step it last had a baby (display only)
        self.neurons = 0  # the neurons its brain uses (a learner's, which the world sets); each costs energy
        self.layers = 0
        self.moved = False  # it moved in its last step: only then can it be heard
        self.bumped = False  # its last move ran into an obstacle (display only)
        self.hurt: Optional[Tuple[float, ...]] = None  # a hit, a step: share, where, how far, whose genes

        self.age = 0
        self.lifespan: Optional[int] = None  # steps it lives; the world sets it when the creature is born
        self.food_eaten = 0.0
        self.earned = 0.0  # energy it got by eating and hunting, over its life: with `spent`, its own intelligence
        self.spent = 0.0  # energy it used on moving, living, eating at nothing and attacking
        self.in_water = 0  # the steps of its life it spent in water (with its age: where it really lives)
        self.last_action = "NONE"
        self.intent = "REST"  # display only
        self.intended_vector: Tuple[float, float] = (0.0, 0.0)  # display only: its last move (ahead, left)

    @property
    def velocity(self) -> float:
        """Cruising speed: by its size, as its top speed (src/body.py)."""
        return body.cruise_speed(self.size, self.rules) * self._armoured()

    @property
    def top_speed(self) -> float:
        """Sprinting: by the animals' running curve for its weight (src/body.py); never below cruising."""
        return max(self.velocity, body.top_speed(self.size, self.rules) * self._armoured() * (1.0 + self.speed))

    @property
    def max_health(self) -> float:
        return body.max_health(self.size, self.rules)

    def sprint_steps(self) -> int:
        """How many sprint steps it can take before it must cruise to rest: 3 to 30 by its stamina."""
        return round(3 + 27 * self.stamina)

    def refresh_body(self) -> None:
        """Its body after its genes are set: a fast body is light (armour at most 1 − speed); its tank by its size and
        its reserve."""
        self.armour = min(self.armour, 1.0 - self.speed)
        self.max_energy = body.tank(self.size, self.rules) * (1.0 + self.reserve)
        self.energy = min(self.energy, self.max_energy)
        self.health = min(self.health, self.max_health)

    def _armoured(self) -> float:
        """Its speed's share for its armour: 1 - armour × the armour slowness."""
        return 1.0 - self.armour * self.rules["armour_slow"]

    def attack_damage(self, world: Any) -> float:
        """The health its hit takes: the rule × its weight^0.7, more for a meat eater."""
        return self.rules["attack_damage"] * body.hit_scale(self.size) * (1.0 + self.meat_gut * self.rules["diet_bite"])

    def attack_cost(self, world: Any) -> float:
        """What an attack costs it, by the world's cost: × its size."""
        return self.size * world.cost("attack_cost")

    def reaches(self, food: Food) -> bool:
        """Whether its body can get at `food` at all: treetop fruit only a large body, seeds only a small one (the
        thirds of its world's size range, src/groups.py); every other food any body."""
        if not (food.treetop or food.seed):
            return True
        size = size_class(self.size, gene_limits(self.rules, "size"))
        return size == ("large" if food.treetop else "small")

    def can_reach(self, food: Food) -> bool:
        """The one eat-range rule: close enough to take a bite."""
        reach = (self.radius + food.radius) * self.rules["reach"]
        return float(arc(self.p, food.p, self.rules["planet_radius"])) <= reach  # along the ground

    def vision_area(self) -> float:
        return self.vision_width / 360.0 * math.pi * self.vision_reach ** 2

    def hearing_area(self) -> float:
        return math.pi * self.hearing ** 2

    def sense_area(self) -> float:
        """The ground its senses cover: its cone's area plus its hearing circle's."""
        return self.vision_area() + self.hearing_area()

    def _spend(self, amount: float, world: World) -> None:
        self.spent += amount
        world.energy_spent += amount

    def _earn(self, amount: float, world: World) -> None:
        self.earned += amount
        world.energy_earned += amount

    def apply_action(self, action: Tuple[str, Any], world: World) -> None:
        kind, param = action
        self.target = param.id if kind == "ATTACK" and param is not None else None  # whom it went for (display only)
        self.moved = self.bumped = False
        self.called = None
        self.tired, self.strike_rest = max(0, self.tired - 1), max(0, self.strike_rest - 1)  # resting, a step at a time
        self.since_hit += 1
        self._heal(world)
        if kind == "MOVE":
            self._move(param, world)
        elif kind == "EAT":
            self._eat(param, world)
        elif kind == "ATTACK":
            self._attack(param, world)
        elif kind == "CALL":
            self._call(*param, world)
        else:
            raise ValueError(f"unknown action {kind!r}")
        living = self.living_parts(world)["total"]
        self.energy = min(self.energy - living, self.max_energy)
        self._spend(living, world)

    def living_parts(self, world: Any) -> Dict[str, float]:
        """A step of living, as its parts (what Make shows) and their total (what the world takes): the body by
        weight^0.75 (a bigger body pays more, less than its weight), × endurance and jaw muscles to keep, × stealth,
        × armour, × its guts, × its gills and lungs; then its eyes, ears, neurons and eye pixels; all × where it is."""
        cost = world.cost
        total = cost("step_cost") * body.living_scale(self.size)
        parts = {"body": total}
        for name, factor in (("stamina", 1.0 + self.stamina), ("strike", 1.0 + 0.3 * self.strike),
                             ("healing", 1.0 + 0.3 * self.healing),
                             ("stealth", 1.0 + self.stealth * cost("stealth_cost")),
                             ("armour", 1.0 + self.armour * cost("armour_cost")),
                             ("guts", 1.0 + (self.grass_gut + self.meat_gut) * cost("gut_cost")),
                             ("gills and lungs", 1.0 + (self.gills + self.lungs) * cost("breath_cost"))):
            grown = total * factor
            parts[name], total = grown - total, grown
        for name, extra in (("eyes", cost("vision_cost") * self.vision_area()),
                            ("ears", cost("hearing_cost") * self.hearing_area()),
                            ("brain", cost("neuron_cost") * self.neurons), ("eye pixels", cost("pixel_cost") * self.eye_pixels)):
            parts[name], total = extra, total + extra
        home = self._home_factor(world)
        return {**{name: part * home for name, part in parts.items()}, "total": total * home}

    def heal_step(self) -> float:
        """How much health it heals in a rested step: the heal rate × its Healing × how full its tank is × its
        weight^-0.25 × its most health, never past its most."""
        rate = (self.rules["heal_rate"] * self.healing * max(self.energy, 0.0) / self.max_energy
                * body.heal_scale(self.size) * self.max_health)
        return min(rate, self.max_health - self.health)

    def _heal(self, world: Any) -> None:
        """Wounds heal after `heal_wait` steps without a hit, paid in energy (the owner, 2026-11-29)."""
        if self.since_hit < self.rules["heal_wait"] or self.health >= self.max_health:
            return
        healed = self.heal_step()
        if healed <= 0:
            return
        self.health += healed
        cost = healed * self.rules["heal_cost"]
        self.energy -= cost
        self._spend(cost, world)

    def move_cost(self, distance: float, cruise: float, home: float, world: Any) -> float:
        """What moving `distance` in a step costs: by its weight^0.68, faster than cruising costs more, priced where it
        starts (`home`), and its fat to carry."""
        sprint = max(1.0, distance / max(cruise, 1e-9)) ** world.cost("sprint_power")
        return (distance * world.cost("move_cost") * body.moving_scale(self.size) * sprint * home  # weight^0.68
                * (1.0 + 0.5 * self.reserve))

    def lunge(self) -> float:
        """How far a strike lunges first: up to 3 body lengths, by its strike."""
        return 3.0 * self.strike * 2.0 * self.radius

    def hit(self, world: Any, striking: bool) -> float:
        """The health its hit takes before armour: a strike × (1 + 2 × its strike)."""
        return self.attack_damage(world) * ((1.0 + 2.0 * self.strike) if striking else 1.0)

    def _home_factor(self, world: World) -> float:
        """What its gills and lungs make of its moving and living costs where it is: less in water by its gills, more
        on land by the lungs it lacks."""
        if world.terrain.in_pond(self.p):
            return 1.0 - self.gills * self.rules["swim_saving"]
        return 1.0 + (1.0 - self.lungs) * self.rules["land_cost"]

    def _pace(self, world: World) -> float:
        """Its share of its speed where it is: its gills in a pond, 1 - (1 - lungs) × the land penalty on land."""
        if world.terrain.in_pond(self.p):
            return self.gills
        return 1.0 - (1.0 - self.lungs) * self.rules["land_penalty"]

    def _call(self, kind: int, volume: float, world: World) -> None:
        """A call of `kind` (one its genes let it make) at `volume` 0-1: everyone within volume × the call reach hears
        it next step. It costs nothing but the step and being heard."""
        if not 0 <= kind < self.calls:
            self.last_action = "CALL_MISS"
            return
        volume = min(max(volume, 0.0), 1.0)
        world.calls.append((self, kind, volume))
        self.called = (kind, volume * self.rules["call_reach"])
        self.last_action = "CALL"

    def _eat(self, food: Optional[Food], world: World) -> None:
        """The creature chose to eat: one bite of `food` if it is still there and within reach, otherwise a miss."""
        if (food is None or food not in world.foods or food.energy <= 0 or not self.reaches(food)
                or not self.can_reach(food)):
            self.energy -= world.cost("eat_miss")
            self._spend(world.cost("eat_miss"), world)
            self.last_action = "EAT_MISS"
            return
        amount = min(body.bite(self.size, self.rules) * (self.rules["meat_value"] if food.meat else 1.0),
                     food.energy)  # a bigger mouth takes more; meat is eaten faster (never worth more than it held)
        food.energy -= amount
        world.bites_by[(self.species, food.kind)] += 1  # its species' diet (the species card), before a catch makes it meat
        if food.critter:  # caught: it lies still as a corpse (src/critters.py)
            food.critter, food.heading = None, None
            food.remaining_duration = round(self.rules["corpse_steps"] * 0.5)
        gained = amount * (self.meat_gut if food.meat else self.grass_gut)  # its gut for that food
        self.energy += gained
        self.food_eaten += gained
        world.total_bites += 1
        self._earn(gained, world)
        if food.energy <= 0:
            world.foods.remove(food)
        self.last_action = "EAT"

    def _move(self, vector: Tuple[float, float], world: World) -> None:
        """A move in its own view: (ahead, left), as long as it wants to go, capped by its pace there."""
        dx, dy = vector
        distance = math.hypot(dx, dy)
        pace = self._pace(world)  # in water × its gills, on land slower by the lungs it lacks
        home = self._home_factor(world)  # a move is priced where it starts
        top, cruise = self.top_speed * pace, self.velocity * pace
        if self.tired:  # its sprints ran out: it cruises till rested
            top = cruise
        if distance > top:
            dx, dy = dx * top / distance, dy * top / distance
            distance = top
        to, facing = walk(self.p, self.facing, dx, dy, distance, world.radius)
        if distance > 0:
            self.facing = facing  # it faces the way it moved, even when an obstacle stops it
        if distance > 0 and world.terrain.blocked(to, self.radius, swims=self.gills > 0):  # it runs into an obstacle: it stays, and it hurts
            self.bumped = True
            self.energy -= world.cost("bump_cost")
            self._spend(world.cost("bump_cost"), world)
            self.last_action = "MOVE"
            return
        self.p = to
        self.moved = distance > 0  # a step that went somewhere makes a sound
        cost = self.move_cost(distance, cruise, home, world)
        if distance > cruise + 1e-12:
            self.sprinted += 1
            if self.sprinted >= self.sprint_steps():
                self.sprinted, self.tired = 0, self.sprint_steps()
        else:
            self.sprinted = max(0, self.sprinted - 1)
        self.energy -= cost
        self._spend(cost, world)
        self.last_action = "MOVE"

    def _attack(self, target: Creature, world: World) -> None:
        if not world.settings.attacks:
            self.last_action = "ATTACK_OFF"
            return
        self.energy -= self.attack_cost(world)
        self._spend(self.attack_cost(world), world)
        reach = (self.radius + target.radius) * self.rules["reach"]
        striking = self.strike > 0 and not self.strike_rest
        lunge = self.lunge() if striking else 0.0  # in the same step
        away = float(arc(self.p, target.p, world.radius))
        if target not in world.creatures or target.health <= 0 or away > reach + lunge:
            self.last_action = "ATTACK_MISS"
            return
        if away > reach:  # the lunge: it ends within reach of its prey
            share = (away - 0.95 * reach) / away  # just inside reach
            p = (1.0 - share) * self.p + share * target.p
            self.p = p / np.linalg.norm(p)
        damage = self.hit(world, striking)
        if striking:
            self.strike_rest = round(self.rules["strike_rest"])
        taken = min(target.health, damage * (1.0 - target.armour * self.rules["armour_strength"]))
        target.health -= taken  # a hit takes health, never energy, and gives the hitter nothing (the owner, 2026-11-29)
        target.since_hit = 0
        ahead, left = bearing(target.p, target.facing, self.p)  # in the one hit's own view: where the hitter stands
        target.hurt = (taken / target.max_health, float(ahead), float(left),  # how much, and where the hitter stands
                       float(arc(self.p, target.p, world.radius)), *map(float, genes_seen(self, world)))  # how far, who
        self.last_action = "ATTACK"
        target.last_action = "HIT_BY_ATTACK"
        if target.health <= 0:
            world.kill(target, "attack")  # its corpse holds the energy it had: the hunter's meal

    def get_color(self) -> str:
        return "purple" if self.policy in ("brain", "learner") else "green"

    def __repr__(self) -> str:
        return (f"<Creature {self.id} {self.policy} at {np.round(self.p, 3)} size={self.size:.2f} "
                f"energy={self.energy:.2f}/{self.max_energy:.2f}>")
