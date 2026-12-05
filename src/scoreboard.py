"""The scoreboard: numbers that say how life is going and whether the creatures are getting smarter, one row per window
of steps."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Union

import numpy as np

from collections import deque

from . import counts
from .dial import LEVERS
from .groups import TYPES
from .groups import shares as shares_of
from .rules import gene_limits
from .species import CAUSES, typical
from .sphere import cross, bearing
from .senses import Senses

if TYPE_CHECKING:
    from .creature import Creature
    from .exam import ExamResult
    from .policies import Action
    from .world import World

ROW_KEYS = (
    "step", "level", "population", "energy", "births", "newcomers", "generation", "bites_per_creature_step",
    "toward_food", "flee", "direction_concentration", "efficiency", "intelligence", "wanderers", "deaths_hunger",
    "deaths_attack", "deaths_age", "max_food", "food_energy", "food_per_step", "move_cost", "step_cost", "lifespan",
    "hunters", "manual", "chase", "attacks", "vision_width", "vision_reach", "hearing", "fear_of_death",
    "love_of_babies", "learns_from_others", "neurons", "layers", "fruit_rate",
    "sprint_power", "eat_miss", "attack_cost", "attack_damage", "bump_cost", "vision_cost", "hearing_cost", "neuron_cost",
    "stealth_cost", "armour_cost", "max_fruit", "grass_per_patch",
    "pixel_cost", "gut_cost", "breath_cost", "max_critters", "max_plankton",
    "species_alive", "grass", "algae", "fruit", "meat", "crickets", "plankton", "health", "wounded", "death_age",
    "death_age_low", "death_age_high",
    "hardness", "spread", "survival", "performance",
    *(f"help_{lever}" for lever in LEVERS), *("share_" + kind.replace(" ", "_") for kind in TYPES),
    "treetop", "seeds",  # the new foods' pieces (2026-12-05)
)
BEFORE_HELPS = ROW_KEYS[:-(len(LEVERS) + len(TYPES) + 2)]  # the columns of scoreboards written before Auto's help by type
# (2026-12-05)
BEFORE_PERFORMANCE = BEFORE_HELPS[:-4]  # the columns of scoreboards written before Performance (2026-11-29)
BEFORE_HISTORY_GROUPS = BEFORE_PERFORMANCE[:-12]  # the columns of scoreboards written before History charted the world's counts
# (2026-11-29: food, species, health, ages at death)
BEFORE_SMALL_ANIMALS = BEFORE_HISTORY_GROUPS[:-5]  # the columns of scoreboards written before every knob had one (2026-11-28: the
# small animals' caps and three costs)
BEFORE_PATCHES = BEFORE_SMALL_ANIMALS[:-1]  # the columns of scoreboards written before grass grew by the patch (2026-11-28)
BEFORE_FRUIT_ROOM = BEFORE_PATCHES[:-1]  # the columns of scoreboards written before the fruit cap was a knob (2026-11-28)
BEFORE_COSTS = BEFORE_FRUIT_ROOM[:-10]  # the columns of scoreboards written before every cost was a knob (2026-11-26)
BEFORE_FRUIT = BEFORE_COSTS[:-1]  # the columns of scoreboards written before trees dropped fruit (2026-11-25)
BEFORE_BRAIN = BEFORE_FRUIT[:-2]  # the columns of scoreboards written before the brain's size was a gene (2026-11-24)
BEFORE_VALUES = BEFORE_BRAIN[:-3]  # the columns of scoreboards written before values were genes (2026-11-24)
BEFORE_SENSES = BEFORE_VALUES[:-3]  # the columns of scoreboards written before senses were genes (2026-11-24)
BEFORE_HUNTING = BEFORE_SENSES[:-2]  # the columns of scoreboards written before the chase and attacks columns
OLDER_LAYOUTS = (BEFORE_HELPS, BEFORE_PERFORMANCE, BEFORE_HISTORY_GROUPS, BEFORE_SMALL_ANIMALS, BEFORE_PATCHES, BEFORE_FRUIT_ROOM, BEFORE_COSTS, BEFORE_FRUIT, BEFORE_BRAIN, BEFORE_VALUES, BEFORE_SENSES, BEFORE_HUNTING)  # read with the columns they lack empty
DEATH_CAUSES = ("hunger", "attack", "age")
Value = Union[int, float, None]


FOOD_KINDS = ("grass", "fruit", "algae", "treetop", "seeds", "crickets", "plankton", "meat")  # a species' diet (src/food.py Food.kind)
SPREAD_STEPS = 1000  # Spread and Survival count the births and deaths of this many last steps


def read_rows(path: Path) -> List[Dict[str, str]]:
    """A run's scoreboard CSV as rows of text; an empty cell is a score with nothing to measure."""
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def migrate_scoreboard(path: Path) -> bool:
    """Gives a scoreboard written before the chase and attacks, the senses or the values columns the columns it
    lacks, empty. Returns whether it changed it. A scoreboard of any other columns is refused."""
    with open(path, newline="") as f:
        header = tuple(next(csv.reader(f), ()))
    if header == ROW_KEYS:
        return False
    if header not in OLDER_LAYOUTS:
        raise ValueError(f"{path} has columns this code does not know how to bring up to date")
    rows = read_rows(path)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ROW_KEYS)
        writer.writeheader()
        writer.writerows({**{key: "" for key in ROW_KEYS}, **row} for row in rows)
    temporary.replace(path)
    return True


def numbers(rows: List[Dict], key: str) -> List[float]:
    return [float(row[key]) for row in rows if row.get(key) not in ("", None)]  # an empty cell: nothing measured


def last_steps(rows: List[Dict[str, str]], steps: int) -> List[Dict[str, str]]:
    """The rows of a run's last `steps` steps, however often its rows were written."""
    end = int(float(rows[-1]["step"])) if rows else 0
    return [row for row in rows if int(float(row["step"])) > end - steps]


def _cosine(ax: float, ay: float, bx: float, by: float) -> float:
    lengths = math.hypot(ax, ay) * math.hypot(bx, by)
    return (ax * bx + ay * by) / lengths if lengths > 0 else 0.0  # one on the same spot: no direction


def _mean(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


class Scoreboard:
    """Scores, births, newcomers and deaths cover the window since the last row; `generation` is the deepest alive;
    `level` and the settings are the dial's, as in force during the window (ranges are shown by their middle);
    `energy` is the average, over the window, of each creature's energy as a share of its own maximum;
    `efficiency` is the living world's energy earned ÷ energy spent; `intelligence` and `wanderers` are the same
    measure from the exam in the fixed test world, in the rows that have an exam; `manual` is 1 while the owner holds
    the knobs, 0 while Auto does; `chase` is the share of moves toward a smaller stranger in sight, `attacks` the
    attacks tried in the window."""

    def __init__(self) -> None:
        self._clear_samples()
        self._seen = {"bites": 0, "steps": 0, "births": 0, "newcomers": 0, "earned": 0.0, "spent": 0.0}
        self._deaths_seen = {cause: 0 for cause in DEATH_CAUSES}
        self._last_step = -1  # the step of the last row: the window's deaths are those after it
        self._food_seen = 0.0  # the world's food grown at the last row
        self._ledger: deque = deque()  # at each row: (step, births, deaths, {species: (births, deaths)}), for the last
        # 1,000 steps' spread
        self._species_seen: Dict[int, tuple] = {}  # each species' births and deaths by cause at the last row
        self.species_now: Dict[int, Dict] = {}  # each living species' numbers at the last row (its own history)
        self._bites_seen: Dict[tuple, int] = {}

    def ledger_state(self) -> List[list]:
        """The spread's last rows, for a save: [step, births, deaths, {species: [births, deaths]}] each."""
        return [[step, births, deaths, {str(n): list(v) for n, v in kinds.items()}]
                for step, births, deaths, kinds in self._ledger]

    def start_at(self, world: World, ledger: List[list]) -> None:
        """The first window starts at the world's step now (a resumed world's counters do not start at zero), with
        the spread's last rows the save kept (2026-12-05: a resumed world counts the same Spread as before its save)."""
        self._ledger = deque((step, births, deaths, {int(n): tuple(v) for n, v in kinds.items()})
                             for step, births, deaths, kinds in ledger)
        self._seen = {"bites": world.total_bites, "steps": world.creature_steps, "births": world.births,
                      "newcomers": world.newcomers, "earned": world.energy_earned, "spent": world.energy_spent}
        self._deaths_seen = {cause: world.deaths[cause] for cause in DEATH_CAUSES}
        self._last_step = world.step_count
        self._food_seen = world.food_grown
        self._note(world)

    def _note(self, world: World) -> None:
        """This row's births and deaths, the world's and each species' (the spread's last 1,000 steps)."""
        book = world.species_book.species
        self._ledger.append((world.step_count, world.births, sum(world.deaths.values()),
                             {n: (e["births"], sum(e["deaths"].values())) for n, e in book.items()}))
        while len(self._ledger) > 1 and self._ledger[1][0] <= world.step_count - SPREAD_STEPS:
            self._ledger.popleft()
        self._species_seen = {n: (e["births"], dict(e["deaths"])) for n, e in book.items()}
        self._bites_seen = dict(world.bites_by)  # each species' bites by kind at this row

    def _past(self, world: World) -> tuple:
        """The row the spread counts from: the last at or before 1,000 steps ago, else the oldest kept."""
        older = [entry for entry in self._ledger if entry[0] <= world.step_count - SPREAD_STEPS]
        return older[-1] if older else self._ledger[0]

    def _species(self, world: World, grown: float, past: tuple) -> Dict[int, Dict]:
        """Each living species' numbers now (its own History on the Species page): alive, births and deaths by cause
        since the last row, average energy and health, age at death, steering to food, its Performance (its hardness:
        its bodies' upkeep ÷ its share of the food grown, by its share of the living), and its genes' averages."""
        members: Dict[int, List[Creature]] = {}
        for c in world.creatures:
            members.setdefault(c.species, []).append(c)
        book, total, out = world.species_book.species, len(world.creatures), {}
        r = lambda v: None if v is None else float(f"{float(v):.4g}")  # noqa: E731 (4 significant digits: a learning
        # speed of 0.000153 stays itself, never 0.0002 or 0)
        for number, mine in members.items():
            entry = book.get(number, {"births": 0, "deaths": {}})
            births, deaths = self._species_seen.get(number, (0, {}))
            then = past[3].get(number, (0, 0))
            share = grown * len(mine) / total if total else 0.0
            hardness = counts.upkeep(world, mine) / share if share > 0 else None
            spread = counts.spread_of(entry["births"] - then[0], sum(entry["deaths"].values()) - then[1])
            survival = _mean(counts.lived_shares(world, world.step_count - SPREAD_STEPS, number))
            died = [age for step, age, _, kind in world.death_ages if step > self._last_step and kind == number]
            out[number] = {
                "alive": len(mine), "births": entry["births"] - births,
                "deaths": {cause: entry["deaths"].get(cause, 0) - deaths.get(cause, 0) for cause in CAUSES},
                "energy": r(_mean([c.energy / c.max_energy for c in mine])),
                "health": r(_mean([max(c.health, 0.0) / c.max_health for c in mine])),
                "death_age": r(_mean(died)), "to_food": r(_mean(self._toward_by.get(number, []))),
                "hardness": r(hardness), "spread": r(spread), "survival": r(survival),
                "performance": r(counts.performance(hardness, spread, survival)),
                "genes": {gene: r(value) for gene, value in typical(mine, world).items()},
                "diet": {kind: world.bites_by[(number, kind)] - self._bites_seen.get((number, kind), 0) for kind in FOOD_KINDS},
            }
        return out

    def _clear_samples(self) -> None:
        self._toward_food: List[float] = []
        self._fled: List[float] = []
        self._unit_moves: List[tuple[float, float]] = []
        self._energy_shares: List[float] = []
        self._chased: List[float] = []
        self._attacks = 0
        self._toward_by: Dict[int, List[float]] = {}  # each species' steering to food

    def observe(self, creature: Creature, senses: Senses, action: Action) -> None:
        kind, param = action
        self._energy_shares.append(creature.energy / creature.max_energy)
        moving = kind == "MOVE" and math.hypot(*param) > 0
        if moving:
            dx, dy = param
            way = dx * np.asarray(creature.facing) + dy * cross(creature.p, creature.facing)
            self._unit_moves.append(way / np.linalg.norm(way))  # the way it went, on the planet
            if senses.food is not None:
                ahead, left = bearing(creature.p, creature.facing, senses.food.p)
                if float(ahead) or float(left):  # food on its own spot has no direction
                    toward = _cosine(dx, dy, float(ahead), float(left))
                    self._toward_food.append(toward)
                    self._toward_by.setdefault(creature.species, []).append(toward)
        other = senses.other  # any bigger one is a threat, any smaller one prey
        if other is not None and other.size > creature.size:
            away = moving and _cosine(param[0], param[1], *map(float, bearing(creature.p, creature.facing, other.p))) < 0
            self._fled.append(1.0 if away else 0.0)
        if other is not None and other.size < creature.size:
            toward = moving and _cosine(param[0], param[1], *map(float, bearing(creature.p, creature.facing, other.p))) > 0
            self._chased.append(1.0 if toward else 0.0)
        if kind == "ATTACK":
            self._attacks += 1

    def row(self, world: World, exam: Optional[ExamResult], manual: bool) -> Dict[str, Value]:
        now = {"bites": world.total_bites, "steps": world.creature_steps, "births": world.births,
               "newcomers": world.newcomers, "earned": world.energy_earned, "spent": world.energy_spent}
        window = {key: now[key] - self._seen[key] for key in now}
        if self._unit_moves:  # how much the ways moved agree on the planet: 1 all one way, 0 every way
            concentration: Optional[float] = float(np.linalg.norm(np.mean(self._unit_moves, axis=0)))
        else:
            concentration = None
        deaths = {cause: world.deaths[cause] - seen for cause, seen in self._deaths_seen.items()}
        shares = counts.health_shares(world)
        ages = counts.spread(counts.death_ages(world, self._last_step))
        settings = world.settings
        if not self._ledger:
            self._note(world)
        grown = (world.food_grown - self._food_seen) / max(1, world.step_count - self._last_step)  # food a step
        past = self._past(world)
        hardness = counts.upkeep(world, world.creatures) / grown if grown > 0 else None
        spread = counts.spread_of(world.births - past[1], sum(world.deaths.values()) - past[2])
        lived = counts.lived_shares(world, world.step_count - SPREAD_STEPS)
        survival = _mean(lived)
        self.species_now = self._species(world, grown, past)
        row: Dict[str, Value] = {
            "step": world.step_count,
            "level": world.level,
            "population": len(world.creatures),
            "energy": _mean(self._energy_shares),
            "births": window["births"],
            "newcomers": window["newcomers"],
            "generation": max((c.generation for c in world.creatures), default=None),
            "bites_per_creature_step": window["bites"] / window["steps"] if window["steps"] > 0 else None,
            "toward_food": _mean(self._toward_food),
            "flee": _mean(self._fled),
            "direction_concentration": concentration,
            "efficiency": window["earned"] / window["spent"] if window["spent"] > 0 else None,
            "intelligence": exam.intelligence if exam is not None else None,
            "wanderers": exam.wanderers if exam is not None else None,
            "deaths_hunger": deaths["hunger"],
            "deaths_attack": deaths["attack"],
            "deaths_age": deaths["age"],
            "max_food": settings.max_food,
            "food_energy": sum(settings.food_energy) / 2,
            "food_per_step": settings.food_per_step,
            "move_cost": world.cost("move_cost"),  # the costs paid now (the world's rules)
            "step_cost": world.cost("step_cost"),
            "lifespan": sum(settings.lifespan) / 2,
            "hunters": int(settings.attacks),
            "manual": int(manual),
            "chase": _mean(self._chased),
            "attacks": self._attacks,
            "vision_width": _mean([c.vision_width for c in world.creatures]),
            "vision_reach": _mean([c.vision_reach for c in world.creatures]),
            "hearing": _mean([c.hearing for c in world.creatures]),
            "fear_of_death": _mean([c.fear_of_death for c in world.creatures]),
            "love_of_babies": _mean([c.love_of_babies for c in world.creatures]),
            "learns_from_others": _mean([c.learns_from_others for c in world.creatures]),
            "neurons": _mean([c.neurons for c in world.creatures if c.layers]),  # learners: the ones whose brains grow
            "layers": _mean([c.layers for c in world.creatures if c.layers]),
            "fruit_rate": settings.fruit_rate,
            **{name: world.cost(name) for name in ("sprint_power", "eat_miss", "attack_cost", "attack_damage",
                                                    "bump_cost", "vision_cost", "hearing_cost", "neuron_cost",
                                                    "stealth_cost", "armour_cost")},
            "max_fruit": settings.max_fruit,
            "grass_per_patch": settings.grass_per_patch,
            **{name: world.cost(name) for name in ("pixel_cost", "gut_cost", "breath_cost")},
            "max_critters": settings.max_critters,
            "max_plankton": settings.max_plankton,
            "species_alive": counts.species_alive(world),
            **counts.food_counts(world),
            "health": _mean(shares),
            "wounded": counts.wounded(shares) / len(shares) if shares else None,  # a share of the living
            "death_age": ages[1] if ages else None, "death_age_low": ages[0] if ages else None,
            "death_age_high": ages[2] if ages else None,
            "hardness": hardness, "spread": spread, "survival": survival,
            "performance": counts.performance(hardness, spread, survival),
            **{f"help_{lever}": world.helps[lever] for lever in LEVERS},
            **{"share_" + kind.replace(" ", "_"): share
               for kind, share in shares_of(world.creatures, gene_limits(world.rules, "size")).items()},
        }
        row = {key: row[key] for key in ROW_KEYS}  # in the columns' order (the new foods' counts are at the end)
        self._last_step = world.step_count
        self._food_seen = world.food_grown
        self._note(world)
        self._clear_samples()
        self._seen = now
        self._deaths_seen = {cause: world.deaths[cause] for cause in DEATH_CAUSES}
        return row
