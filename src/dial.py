"""The difficulty dial: the hardness of survival drives intelligence, and it is turned delicately.

Auto steers the number alive toward 64, 80 % of the room (the owner: "80 creatures means too easy, 40 too hard"). Every
look it takes one step, in nudges of 5 %, sized like gradient descent: alpha times how far the creatures are from 64,
plus alpha times how fast their number moves (and how fast their energy falls), rounded and clipped to 4. Harder nudges
turn one knob at a time; easier ones take back Auto's own newest harder nudges first.
In Manual the owner turns the knobs (`Dial.set`); Auto goes on from wherever they are.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .groups import TYPES
from .rules import COSTS, KNOB_ENDS, Rules, starting_rules
from .settings import START, Settings

TOLERANCE = 1e-9
# Auto's help by type (the owner, 2026-12-05: "I want to create nudges for every type that we have in the game"): each
# lever a help from 1 (none) to `help_most`: a food kind's multiplies how many there can be and a new one's energy; a
# cost's divides that cost (src/world.py).
LEVERS = ("grass", "fruit", "algae", "critters", "plankton", "treetop", "seeds", "armour", "stealth", "sprint")
HALF = 0.5  # a type in between (omnivore, amphibious, medium) moves both sides' levers at half the step
TYPE_LEVERS = {  # each type: its levers, each with its share of the step
    "carnivore": {"critters": 1.0, "plankton": 1.0},
    "herbivore": {"grass": 1.0, "fruit": 1.0, "algae": 1.0},
    "omnivore": {"critters": HALF, "plankton": HALF, "grass": HALF, "fruit": HALF, "algae": HALF},
    "land animal": {"grass": 1.0, "fruit": 1.0, "critters": 1.0},
    "sea animal": {"algae": 1.0, "plankton": 1.0},
    "amphibious": {"grass": HALF, "fruit": HALF, "critters": HALF, "algae": HALF, "plankton": HALF},
    "large": {"treetop": 1.0},
    "small": {"seeds": 1.0},
    "medium": {"treetop": HALF, "seeds": HALF},
    "armoured": {"armour": 1.0},
    "camouflaged": {"stealth": 1.0},
    "fast runner": {"sprint": 1.0},
}
assert set(TYPE_LEVERS) == set(TYPES) and all(set(v) <= set(LEVERS) for v in TYPE_LEVERS.values())


@dataclass(frozen=True)
class Knob:
    name: str  # a field of Settings; a range is turned by its middle
    harder: int  # -1: less is harder (food, lifespan); +1: more is harder (costs)
    easiest: float  # the ends of the knob's slider: it never passes them
    hardest: float
    cost: bool = False  # a cost: its value is the world's rule (src/rules.py, COSTS), not a setting

    @property
    def span(self) -> float:
        return abs(self.hardest - self.easiest)

    def nudged(self, number: float, nudge: float, harder: bool) -> float:
        """The knob one nudge harder (or easier): × or ÷ (1 + nudge), the same share for every knob (the owner,
        2026-11-29: "nudges are all moving relatively the same"); a cost at 0 starts at a hundredth of nature."""
        up = harder == (self.harder > 0)  # more is harder for a cost; less for food and life
        if number <= 0.0:
            return 0.01 * max(self.hardest, self.easiest) if up else 0.0
        return number * (1.0 + nudge) if up else number / (1.0 + nudge)

    def nudges(self, number: float, start: float, nudge: float) -> float:
        """How many nudges harder than `start` the knob is at `number` (below zero: easier)."""
        if number <= 0.0 or start <= 0.0:
            return 0.0
        return self.harder * math.log(number / start) / math.log(1.0 + nudge)


# Today's ends (src/rules.py, KNOB_ENDS): every cost 0 at its easy end (the owner, 2026-11-26). The difficulty is
# counted on these; a world's own ends are its rules (`knobs_of`).
KNOBS = (tuple(Knob(name, -1 if easy > hard else +1, easiest=easy, hardest=hard) for name, easy, hard, _ in KNOB_ENDS)
         + tuple(Knob(name, +1, easiest=0.0, hardest=nature, cost=True) for name, nature, _ in COSTS))  # never above nature
STARTS = starting_rules()  # where a new world's costs start (a tenth of nature): the difficulty counts from there


def knobs_of(rules: Optional[Mapping[str, float]]) -> Tuple[Knob, ...]:
    """The knobs with a world's own ends (its rules `knob.<name>.easy` and `.hard`, a cost's `cost.<name>.top`;
    today's without them)."""
    if not rules:
        return KNOBS
    return tuple(replace(k, hardest=rules.get(f"cost.{k.name}.top", k.hardest)) if k.cost
                 else replace(k, easiest=rules.get(f"knob.{k.name}.easy", k.easiest),
                              hardest=rules.get(f"knob.{k.name}.hard", k.hardest)) for k in KNOBS)


def knob_named(name: str, rules: Optional[Mapping[str, float]] = None) -> Knob:
    for knob in knobs_of(rules):
        if knob.name == name:
            return knob
    raise ValueError(f"no knob called {name!r}; the knobs are {', '.join(k.name for k in KNOBS)}")


def value(settings: Settings, name: str) -> float:
    """A knob's value: the setting itself, or the middle of a range."""
    current = getattr(settings, name)
    return sum(current) / 2 if isinstance(current, tuple) else current


def _held(knob: Knob, number: float) -> float:
    low, high = sorted((knob.easiest, knob.hardest))
    return min(max(number, low), high)


def with_value(settings: Settings, name: str, number: float, rules: Optional[Mapping[str, float]] = None,
               hold: bool = True) -> Settings:
    """`settings` with one knob at `number`, held within the knob's ends (the world's, by its `rules`) unless `hold` is
    off; a range keeps its shape around its middle."""
    if hold:
        number = _held(knob_named(name, rules), number)
    current = getattr(settings, name)
    if isinstance(current, tuple):
        scale = number / value(settings, name)
        return replace(settings, **{name: tuple(end * scale for end in current)})
    return replace(settings, **{name: number})


def within_ends(settings: Settings, rules: Optional[Mapping[str, float]]) -> Settings:
    """`settings` with every knob outside the world's ends brought to the nearer end (a cost: its rule, in place)."""
    for knob in knobs_of(rules):
        if knob.cost:
            if rules is not None and knob.name in rules:
                rules[knob.name] = _held(knob, rules[knob.name])  # type: ignore[index]
            continue
        number = value(settings, knob.name)
        if _held(knob, number) != number:
            settings = with_value(settings, knob.name, number, rules)
    return settings


def difficulty(settings: Settings, nudge: float, rules: Optional[Mapping[str, float]] = None) -> float:
    """How many nudges harder than the easy start `settings` are (below zero: easier), counted on the food and life knobs
    (every nudge moves them all; the costs stop at nature); hunters count as one."""
    food = [k for k in KNOBS if not k.cost]
    nudges = sum(k.nudges(value(settings, k.name), value(START, k.name), nudge) for k in food) / len(food)
    return nudges + (settings.attacks - START.attacks)


def settings_state(settings: Settings) -> Dict:
    return asdict(settings)


def settings_from_state(state: Dict, rules: Optional[Mapping[str, float]] = None) -> Settings:
    """Settings from a save. A save from when costs were knobs holds them too: they are its rules now (src/saves.py
    moves them), so they are left out here."""
    known = {f.name for f in fields(Settings)}
    return Settings(**{name: tuple(value) if isinstance(value, list) else value for name, value in state.items()
                       if name in known})


def slope(points: Sequence[Tuple[float, float]]) -> Optional[float]:
    """The slope of the straight line closest to (step, value) points (least squares), per 1,000 steps."""
    if len(points) < 2:
        return None
    mean_x = sum(x for x, _ in points) / len(points)
    mean_y = sum(y for _, y in points) / len(points)
    spread = sum((x - mean_x) ** 2 for x, _ in points)
    return 1000.0 * sum((x - mean_x) * (y - mean_y) for x, y in points) / spread if spread else None


def rates(rows: Sequence[Mapping[str, float]]) -> Tuple[Optional[float], Optional[float]]:
    """From scoreboard rows: how fast the number alive moves (as a share of it) and how fast the average energy moves
    (in shares of a full tank), each per 1,000 steps."""
    alive = slope([(row["step"], row["population"]) for row in rows])
    mean_alive = sum(row["population"] for row in rows) / len(rows) if rows else 0
    energy = slope([(row["step"], row["energy"]) for row in rows if row["energy"] is not None])
    return (alive / mean_alive if alive is not None and mean_alive else None), energy


def step_for(alive: int, alive_rate: Optional[float], energy_rate: Optional[float], newcomers: int, rules: Rules) -> int:
    """Auto's step, in nudges (+ harder, - easier): the distance from the target and the rates, each times its alpha.
    A rate not measured yet counts as steady; rising energy never eases."""
    most = round(rules["auto_max_nudges"])
    if newcomers > 0:
        return -most  # the world nearly died out
    step = (alive - rules["auto_target"]) / rules["auto_per_creatures"]
    step += (alive_rate or 0.0) / rules["auto_per_alive_rate"]
    step += min(energy_rate or 0.0, 0.0) / rules["auto_per_energy_rate"]
    return max(-most, min(most, round(step)))


def _at(number: float, end: float) -> bool:
    return abs(number - end) <= TOLERANCE * max(1.0, abs(end))


class Dial:
    def __init__(self, settings: Settings = START, max_level: Optional[int] = None) -> None:
        self._settings = settings
        self._taken: List[Tuple[Settings, Dict[str, float]]] = []  # the settings and costs before each harder nudge
        # Auto can still take back
        self._hunters: Optional[bool] = None  # the owner's hunters switch, in Auto: Auto leaves hunters as set
        self.max_level = max_level
        self.rules: Rules = starting_rules()  # the world's rules (its target and when hunters come): the runner hands them
        self.helps: Dict[str, float] = dict.fromkeys(LEVERS, 1.0)  # Auto's help by type: none yet

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def level(self) -> float:
        """The difficulty now."""
        return difficulty(self._settings, self.rules["auto_nudge"], self.rules)

    def state(self) -> Dict:
        """What a save keeps: the knobs, the nudges Auto can take back, and the top level."""
        return {"settings": settings_state(self._settings), "taken": [settings_state(s) for s, _ in self._taken],
                "taken_costs": [costs for _, costs in self._taken], "max_level": self.max_level,
                "hunters": self._hunters, "helps": dict(self.helps)}

    @staticmethod
    def from_state(state: Dict, rules: Optional[Mapping[str, float]] = None) -> "Dial":
        dial = Dial(settings_from_state(state["settings"], rules), state["max_level"])
        costs = state.get("taken_costs") or [{} for _ in state["taken"]]  # a save from before: no cost to take back
        dial._taken = [(settings_from_state(s, rules), c) for s, c in zip(state["taken"], costs)]
        dial._hunters = state["hunters"]
        dial.helps = {**dial.helps, **state.get("helps", {})}  # a save of before the helps (2026-12-05): none yet
        return dial

    def set(self, settings: Settings) -> None:
        """The owner's settings. Auto goes on from here; the nudges it made before are no longer its to take back."""
        self._settings = settings
        self._taken = []
        self._hunters = None  # the owner's full settings say whether hunters are on

    def set_hunters(self, on: bool) -> None:
        """The owner's hunters switch while Auto turns the knobs: Auto never changes it afterwards."""
        self._hunters = on
        self._settings = replace(self._settings, attacks=on)

    def review(self, alive: int, alive_rate: Optional[float], energy_rate: Optional[float], newcomers: int) -> int:
        """One look: takes the step `step_for` says and returns the nudges it made (+ harder, - easier, 0 none)."""
        self._settings = within_ends(self._settings, self.rules)  # ends the owner narrowed since
        wanted, made = step_for(alive, alive_rate, energy_rate, newcomers, self.rules), 0  # (ends kept just above)
        while made < wanted and self._harder() == "harder":
            made += 1
        while made > wanted and self._easier() == "easier":
            made -= 1
        return made

    def help(self, shares: Mapping[str, float]) -> None:
        """One look's help by type (`shares`: each type's share of the creatures, src/groups.py): each lever rises by
        `help_step` × its biggest push from a type under `help_below`, or, when none of its types is short, falls back
        by `help_step`; always within 1 and `help_most`."""
        step, most = self.rules["help_step"], self.rules["help_most"]
        push = dict.fromkeys(LEVERS, 0.0)
        for kind, levers in TYPE_LEVERS.items():
            if shares[kind] < self.rules["help_below"]:
                for lever, share in levers.items():
                    push[lever] = max(push[lever], share)
        for lever, by in push.items():
            now = self.helps[lever] * (1.0 + step * by) if by else self.helps[lever] / (1.0 + step)
            self.helps[lever] = min(max(now, 1.0), most)

    def turn_to(self, level: float) -> None:
        """Nudge harder until the difficulty is `level` (for a world that begins harder than the easy start)."""
        while self.level < level - TOLERANCE and self._harder() == "harder":
            pass

    def _harder(self) -> str:
        if self.max_level is not None and self.level >= self.max_level - TOLERANCE:
            return "hold"
        if self._hunters is None and not self._settings.attacks and self.level >= self.rules["auto_hunters_at"] - TOLERANCE:
            self._remember()
            self._settings = replace(self._settings, attacks=True)
            return "harder"
        return "harder" if self._move_all(harder=True) else "hold"  # every knob at its hardest: hold

    def _move_all(self, harder: bool) -> bool:
        """Every knob not yet at its end one nudge harder (or easier), together; whether any moved."""
        knobs = [k for k in knobs_of(self.rules) if not _at(self._now(k), k.hardest if harder else k.easiest)]
        if not knobs:
            return False
        if harder:
            self._remember()
        for knob in knobs:
            self._turn(knob, knob.nudged(self._now(knob), self.rules["auto_nudge"], harder))
        return True

    def _now(self, knob: Knob) -> float:
        """A knob's value: a cost is the world's rule, the rest are settings."""
        return self.rules[knob.name] if knob.cost else value(self._settings, knob.name)

    def _turn(self, knob: Knob, number: float) -> None:
        if knob.cost:
            self.rules[knob.name] = _held(knob, number)  # the world's own rule: it pays it at once
        else:
            self._settings = with_value(self._settings, knob.name, number, self.rules)

    def _remember(self) -> None:
        """The settings and costs before a harder nudge, for Auto to take back."""
        self._taken.append((self._settings, {k.name: self.rules[k.name] for k in KNOBS if k.cost}))

    def _easier(self) -> str:
        if self._taken:
            taken, costs = self._taken.pop()
            self._settings = taken if self._hunters is None else replace(taken, attacks=self._hunters)
            self.rules.update(costs)
            return "easier"
        if self._hunters is None and self._settings.attacks:
            self._settings = replace(self._settings, attacks=False)
            return "easier"
        return "easier" if self._move_all(harder=False) else "hold"  # every knob at its easiest: hold
