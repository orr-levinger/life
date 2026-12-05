import math
import unittest
from dataclasses import fields, replace

from src.dial import (KNOBS, Dial, difficulty, knob_named, rates, slope, step_for, value,
                      with_value)
from src.settings import START, Settings

from src.rules import rule  # noqa: E402
from src.rules import starting_rules  # noqa: E402
from unittest import mock  # noqa: E402

from tests.helpers import SMALL_WORLD  # noqa: E402

RULES = {**starting_rules(), **SMALL_WORLD}  # Auto's arithmetic is checked around a target of 64
_RULES = mock.patch("src.dial.starting_rules", lambda: dict(RULES))  # a new Dial starts on them too


def setUpModule():
    _RULES.start()


def tearDownModule():
    _RULES.stop()


TARGET_ALIVE, HUNTERS_AT, MAX_NUDGES = RULES["auto_target"], RULES["auto_hunters_at"], round(RULES["auto_max_nudges"])
EASY = (TARGET_ALIVE + 8, 0.0, 0.0, 0)  # 8 above the target, steady: one nudge harder
HARD = (TARGET_ALIVE - 8, 0.0, 0.0, 0)  # 8 below the target, steady: one nudge easier


def changed_fields(a: Settings, b: Settings) -> list:
    return [f.name for f in fields(Settings) if getattr(a, f.name) != getattr(b, f.name)]


def knob(name: str):
    return next(k for k in KNOBS if k.name == name)


def is_harder(old: Settings, new: Settings, name: str) -> bool:
    if name == "attacks":
        return new.attacks and not old.attacks
    return (value(new, name) - value(old, name)) * knob(name).harder > 0


def rows(alive, energy, start=250):
    """Scoreboard points 250 steps apart."""
    return [{"step": start + 250 * i, "population": a, "energy": e} for i, (a, e) in enumerate(zip(alive, energy))]


class TestRates(unittest.TestCase):
    def test_grass_per_patch_is_a_knob(self):  # the owner, 2026-11-28: "the grass patch"
        knob = knob_named("grass_per_patch")
        self.assertEqual((knob.easiest, knob.hardest), (10.0, 0.03))  # hard: a hundredth of the start (2026-11-29)
        self.assertNotIn("max_food", {k.name for k in KNOBS})  # the planet-wide cap: a fixed setting now

    def test_auto_turns_the_fruit_cap(self):  # the owner, 2026-11-28: "total fruts should also be nobed"
        knob = knob_named("max_fruit")
        self.assertEqual((knob.easiest, knob.hardest), (800.0, 3.0))
        self.assertLess(knob.nudged(300.0, 0.02, True), 300.0)  # harder: fewer fruit at most

    def test_slope_of_a_straight_line(self):
        self.assertAlmostEqual(slope([(250, 10.0), (500, 12.0), (750, 14.0), (1000, 16.0)]), 8.0)  # per 1,000 steps
        self.assertIsNone(slope([(250, 10.0)]))

    def test_one_odd_point_does_not_swing_it(self):
        steady = slope([(250, 60.0), (500, 60.0), (750, 60.0), (1000, 60.0)])
        odd = slope([(250, 60.0), (500, 70.0), (750, 60.0), (1000, 60.0)])
        self.assertEqual(steady, 0.0)
        self.assertLess(abs(odd), 10.0)  # a jump of 10 in one point moves the slope by less than that

    def test_rates_are_shares_and_points_per_1000_steps(self):
        alive_rate, energy_rate = rates(rows([60, 63, 66, 69], [0.5, 0.45, 0.4, 0.35]))
        self.assertAlmostEqual(alive_rate, 12.0 / 64.5)  # 12 more a 1,000 steps, out of about 64
        self.assertAlmostEqual(energy_rate, -0.2)  # 20 points less a 1,000 steps
        self.assertEqual(rates(rows([60], [0.5])), (None, None))


class TestStep(unittest.TestCase):
    def test_at_the_target_and_steady_holds(self):
        self.assertEqual(step_for(64, 0.0, 0.0, 0, RULES), 0)

    def test_full_and_steady_two_harder(self):
        self.assertEqual(step_for(80, 0.0, 0.0, 0, RULES), 2)

    def test_forty_and_steady_three_easier(self):
        self.assertEqual(step_for(40, 0.0, 0.0, 0, RULES), -3)

    def test_recovering_world_is_left_alone(self):
        self.assertEqual(step_for(50, 0.20, 0.0, 0, RULES), 0)  # below the target but rising 20 % a 1,000 steps

    def test_the_owner_s_crash_eases_four(self):
        crash = rows([80, 68, 55, 45], [0.82, 0.65, 0.48, 0.36], start=16250)
        alive_rate, energy_rate = rates(crash)
        self.assertEqual(step_for(45, alive_rate, energy_rate, 0, RULES), -4)

    def test_falling_energy_eases(self):
        self.assertEqual(step_for(64, 0.0, -0.10, 0, RULES), -2)  # 10 points a 1,000 steps

    def test_rising_energy_alone_never_eases(self):
        self.assertEqual(step_for(64, 0.0, 0.30, 0, RULES), 0)

    def test_newcomers_ease_four(self):
        self.assertEqual(step_for(80, 0.5, 0.2, 2, RULES), -MAX_NUDGES)

    def test_never_more_than_four(self):
        self.assertEqual(step_for(80, 1.0, 0.0, 0, RULES), MAX_NUDGES)
        self.assertEqual(step_for(10, -1.0, -1.0, 0, RULES), -MAX_NUDGES)

    def test_nothing_measured_counts_as_steady(self):
        self.assertEqual(step_for(72, None, None, 0, RULES), 1)


class TestDial(unittest.TestCase):
    def test_food_sliders_reach_further(self):  # the owner, 2026-11-26: 20 a step, 100 energy; 2026-11-28: by the patch
        ends = {k.name: k.easiest for k in KNOBS}
        self.assertEqual((ends["grass_per_patch"], ends["food_per_step"], ends["food_energy"]), (10.0, 20.0, 100.0))
        self.assertEqual((START.grass_per_patch, START.food_per_step, START.food_energy), (3.0, 6.0, (20, 40)))

    def test_fruit_slider_reaches_one(self):  # the owner, 2026-11-26
        self.assertEqual({k.name: k.easiest for k in KNOBS}["fruit_rate"], 1.0)
        self.assertEqual(START.fruit_rate, 0.02)  # a new world starts as before

    def test_starts_at_the_easy_start(self):
        dial = Dial()
        self.assertEqual((dial.level, dial.settings), (0, START))

    def test_a_step_of_two_nudges_moves_every_knob_twice(self):  # together (2026-11-29)
        dial = Dial()
        self.assertEqual(dial.review(80, 0.0, 0.0, 0), 2)
        changed = changed_fields(START, dial.settings)
        self.assertEqual(len(changed), len([k for k in KNOBS if not k.cost]))
        self.assertTrue(all(is_harder(START, dial.settings, name) for name in changed))
        self.assertAlmostEqual(dial.level, 2.0)

    def test_easier_takes_back_the_newest_harder_nudges_first(self):
        dial = Dial()
        dial.review(*EASY)
        after_one = dial.settings
        dial.review(80, 0.0, 0.0, 0)  # two more
        self.assertEqual(dial.review(48, 0.0, 0.0, 0), -2)  # 16 below: two back
        self.assertEqual(dial.settings, after_one)
        dial.review(*HARD)
        self.assertEqual(dial.settings, START)

    def test_holds_at_the_target(self):
        dial = Dial()
        dial.review(*EASY)
        settings = dial.settings
        self.assertEqual(dial.review(64, 0.0, 0.0, 0), 0)
        self.assertEqual(dial.settings, settings)

    def test_auto_can_go_easier_than_the_start(self):
        dial = Dial()
        self.assertEqual(dial.review(*HARD), -1)
        changed = changed_fields(START, dial.settings)
        self.assertEqual(len(changed), len([k for k in KNOBS if not k.cost]))  # every knob, together
        self.assertFalse(any(is_harder(START, dial.settings, name) for name in changed))
        self.assertAlmostEqual(dial.level, -1.0)

    def test_knobs_stay_within_their_ends(self):
        hard, easy = Dial(), Dial()
        for _ in range(300):  # enough nudges for every knob to reach its end
            hard.review(80, 1.0, 0.0, 0)
            easy.review(10, -1.0, -1.0, 0)
        for k in KNOBS:
            low, high = sorted((k.easiest, k.hardest))
            self.assertAlmostEqual(hard._now(k), k.hardest, msg=k.name)  # a cost: at nature, never above
            self.assertAlmostEqual(easy._now(k), k.easiest, msg=k.name)
            for dial in (hard, easy):
                self.assertTrue(low - 1e-9 <= dial._now(k) <= high + 1e-9, k.name)
        self.assertTrue(hard.settings.attacks)
        self.assertEqual(hard.review(80, 1.0, 0.0, 0), 0)  # nothing left to make harder

    def test_auto_eases_up_to_the_worlds_end(self):  # a knob's ends are the world's rules (the owner, 2026-11-27)
        d = Dial(replace(START, fruit_rate=1.0))
        d.rules = {**RULES, "knob.fruit_rate.easy": 5.0}
        seen = []
        for _ in range(3000):
            d._easier()
            seen.append(d.settings.fruit_rate)
        self.assertGreater(max(seen), 1.0)  # past today's end
        self.assertAlmostEqual(max(seen), 5.0)  # and never past the world's

    def test_difficulty_does_not_move_with_the_ends(self):  # counted on today's ends: the line never jumps
        settings = replace(START, fruit_rate=0.5, lifespan=(2000.0, 3000.0))
        a, b = Dial(settings), Dial(settings)
        b.rules = {**RULES, "knob.fruit_rate.easy": 5.0, "knob.lifespan.hard": 300.0}
        self.assertEqual(a.level, b.level)

    def test_a_knob_outside_narrower_ends_comes_inside(self):
        d = Dial(replace(START, fruit_rate=1.0))
        d.rules = {**RULES, "knob.fruit_rate.easy": 0.5}
        d.review(round(RULES["auto_target"]), 0.0, 0.0, 0)  # at the target: no nudge, but within the world's ends
        self.assertLessEqual(d.settings.fruit_rate, 0.5)

    def test_hunters_come_as_their_own_nudge(self):
        dial = Dial()
        while dial.level < HUNTERS_AT - 1e-9:
            dial.review(*EASY)
            self.assertFalse(dial.settings.attacks)
        before = dial.settings
        dial.review(*EASY)
        self.assertEqual(changed_fields(before, dial.settings), ["attacks"])

    def test_difficulty_of_the_owner_s_settings(self):
        settings = START
        for k in KNOBS:
            if not k.cost:  # every food and life knob 3 nudges harder
                settings = with_value(settings, k.name, value(START, k.name) / 1.02 ** 3)
        self.assertAlmostEqual(difficulty(settings, 0.02), 3.0)
        one = with_value(START, "food_energy", 30 / 1.02 ** 8)  # one knob 8 nudges: an eighth of the way each
        self.assertAlmostEqual(difficulty(one, 0.02), 8 / len([k for k in KNOBS if not k.cost]))

    def test_set_forgets_the_nudges_to_take_back(self):
        dial = Dial()
        dial.review(*EASY)
        mine = with_value(START, "max_fruit", 150)
        dial.set(mine)
        self.assertEqual(dial.settings, mine)
        dial.review(*HARD)  # nothing to take back: an easier nudge from the owner's settings
        changed = changed_fields(mine, dial.settings)
        self.assertEqual(len(changed), len([k for k in KNOBS if not k.cost]))
        self.assertFalse(any(is_harder(mine, dial.settings, name) for name in changed))

    def test_a_range_keeps_its_shape(self):
        settings = with_value(START, "food_energy", 15)
        self.assertEqual(settings.food_energy, (10.0, 20.0))
        self.assertEqual(with_value(START, "max_fruit", 10 ** 6).max_fruit, knob("max_fruit").easiest)

    def test_max_level_stops_the_dial(self):
        dial = Dial(max_level=2)
        for _ in range(5):
            dial.review(80, 0.0, 0.0, 0)
        self.assertAlmostEqual(dial.level, 2)

    def test_turn_to_is_the_same_as_that_many_nudges(self):
        by_reviews, turned = Dial(), Dial()
        for _ in range(7):
            by_reviews.review(*EASY)
        turned.turn_to(7)
        self.assertEqual(turned.settings, by_reviews.settings)


    def test_owner_s_hunters_stay_as_set(self):
        dial = Dial()
        dial.set_hunters(True)
        self.assertTrue(dial.settings.attacks)
        for _ in range(6):
            dial.review(*HARD)  # easing never takes the owner's hunters away
        self.assertTrue(dial.settings.attacks)
        off = Dial()
        off.set_hunters(False)
        while off.level < HUNTERS_AT + 2:
            off.review(*EASY)  # nor does Auto switch them on at difficulty 24
        self.assertFalse(off.settings.attacks)

    def test_the_owner_s_hunters_are_kept_in_a_save(self):
        dial = Dial()
        dial.set_hunters(True)
        dial.review(*EASY)
        again = Dial.from_state(dial.state())
        again.review(*HARD)
        again.review(*HARD)
        self.assertTrue(again.settings.attacks)


class TestEveryKnobTogether(unittest.TestCase):
    """The owner, 2026-11-29: "nudges are all moving relatively the same"; one nudge moves every knob by 2 %; costs stop
    at nature; food and life have no end Auto stops at."""

    def dial(self):
        d = Dial()
        d.rules = {**starting_rules(), "auto_hunters_at": 10 ** 6}  # hunters out of the way
        return d

    def now(self, d, k):
        return d.rules[k.name] if k.cost else value(d.settings, k.name)

    def test_one_nudge_moves_every_knob_two_percent(self):
        d = self.dial()
        before = {k.name: self.now(d, k) for k in KNOBS}
        self.assertEqual(d._harder(), "harder")
        for k in KNOBS:
            want = before[k.name] * 1.02 if k.harder > 0 else before[k.name] / 1.02
            self.assertAlmostEqual(self.now(d, k), want, msg=k.name)

    def test_costs_stop_at_nature(self):
        d = self.dial()
        d.rules["step_cost"] = 0.0995  # nature: 0.1
        d._harder()
        self.assertAlmostEqual(d.rules["step_cost"], 0.1)
        d._harder()
        self.assertAlmostEqual(d.rules["step_cost"], 0.1)  # held there while the rest go on

    def test_fruit_slides_never_collapses(self):  # the owner: "I don't understand how fruits dropped to 0"
        d, nudges = self.dial(), 0
        while value(d.settings, "fruit_rate") > 0.002 + 1e-12:
            d._harder()
            nudges += 1
        self.assertEqual(nudges, math.ceil(math.log(10) / math.log(1.02)))  # 117 nudges, not 2

    def test_easier_takes_back_the_newest_nudge(self):
        d = self.dial()
        d._harder()
        d._harder()
        two = (d.settings, dict(d.rules))
        d._harder()
        d._easier()
        self.assertEqual(d.settings, two[0])
        self.assertEqual(d.rules, two[1])

    def test_the_difficulty_counts_nudges(self):
        d = self.dial()
        for _ in range(5):
            d._harder()
        self.assertAlmostEqual(d.level, 5.0)

    def test_no_least_step(self):
        self.assertNotIn("auto_least_nudge", starting_rules())
        self.assertEqual(starting_rules()["auto_nudge"], 0.02)

class TestCostTops(unittest.TestCase):
    def test_a_cost_is_held_to_its_worlds_top(self):  # the owner, 2026-12-03: a reload keeps its costs
        rules = {**RULES, "cost.step_cost.top": 0.2}
        self.assertEqual(knob_named("step_cost", rules).hardest, 0.2)
        dial = Dial()
        dial.rules = {**rules, "step_cost": 0.15}
        dial.review(*EASY)
        self.assertAlmostEqual(dial.rules["step_cost"], 0.153)


class TestHelps(unittest.TestCase):
    """The owner, 2026-12-05: "whenever a type is under 10%, we increase the nudge that can help it specifically"."""

    def fine(self, **short):
        """Every type at 0.5 (fine), but the ones given."""
        from src.groups import TYPES
        return {**{kind: 0.5 for kind in TYPES}, **short}

    def test_a_short_type_raises_its_levers(self):
        from src.dial import LEVERS
        dial = Dial()
        self.assertEqual(dial.helps, {lever: 1.0 for lever in LEVERS})
        dial.help(self.fine(carnivore=0.0))
        self.assertAlmostEqual(dial.helps["critters"], 1.02)
        self.assertAlmostEqual(dial.helps["plankton"], 1.02)
        self.assertEqual(dial.helps["grass"], 1.0)  # a fine type's lever never goes below 1
        for _ in range(80):
            dial.help(self.fine(carnivore=0.0))
        self.assertAlmostEqual(dial.helps["critters"], RULES["help_most"])  # never past the most

    def test_a_mixed_type_moves_half(self):
        dial = Dial()
        dial.help(self.fine(omnivore=0.0))
        self.assertAlmostEqual(dial.helps["critters"], 1.01)
        self.assertAlmostEqual(dial.helps["grass"], 1.01)

    def test_a_shared_lever_rises_if_any_of_its_types_is_short(self):
        dial = Dial()
        dial.help(self.fine(**{"sea animal": 0.0}))  # plankton: the carnivores' and the sea animals'
        self.assertAlmostEqual(dial.helps["plankton"], 1.02)
        self.assertAlmostEqual(dial.helps["algae"], 1.02)
        self.assertEqual(dial.helps["critters"], 1.0)

    def test_a_recovered_type_lets_its_levers_fall_back(self):
        dial = Dial()
        dial.help(self.fine(carnivore=0.0))
        dial.help(self.fine())
        self.assertAlmostEqual(dial.helps["critters"], 1.0)
        dial.help(self.fine())
        self.assertEqual(dial.helps["critters"], 1.0)

    def test_the_helps_are_saved(self):
        dial = Dial()
        dial.help(self.fine(large=0.0))
        again = Dial.from_state(dial.state())
        self.assertEqual(again.helps, dial.helps)
        before = dial.state()
        before.pop("helps")  # a save of before the helps: none yet
        self.assertEqual(Dial.from_state(before).helps["treetop"], 1.0)


if __name__ == "__main__":
    unittest.main()
