import contextlib
import csv
import io
import json
import math
import random
import tempfile
import unittest
import zipfile
from src import worlddb
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.dial import Dial
from src.evolve import parse_args, run
from src.learner import Learner
from src.saves import FLAT_WORLD, SAVE_FORMAT, SaveError, _costs_kept, load_world, save_format, save_world, saves_of
from src.rules import ROOM_SLOTS as MAX_CREATURES
from src.settings import START
from src.terrain import make_terrain
from tests.helpers import at, add, make_world, populate, small_world
from tests.test_learner import live
from src.brain import N_SENSES
from src.rules import TODAY_COSTS, rule

TARGET_ALIVE = rule("auto_target").start


def quiet_run(argv):
    with small_world(), contextlib.redirect_stdout(io.StringIO()):  # the small test world, whatever the starting rules
        return run(parse_args(argv))


def rows_of(folder: Path):
    """A world's scoreboard rows (its database: src/worlddb.py)."""
    return worlddb.rows(folder)


def picture(world):
    """Everything about a world that a save must keep."""
    return {
        "creatures": [(c.id, c.slot, tuple(c.p), tuple(c.facing), c.size, c.policy, c.parent_id, c.generation, c.energy, c.age,
                       c.lifespan, c.food_eaten, c.last_action, tuple(c.intended_vector), c.earned, c.spent, c.moved,
                       None if c.brain is None else tuple(a.tobytes() for a in (c.brain.w1, c.brain.b1, c.brain.w2, c.brain.b2)))
                      for c in world.creatures],
        "foods": [(tuple(f.p), f.energy, f.remaining_duration, f.radius) for f in world.foods],
        "counters": (world.step_count, world.births, world.newcomers, dict(world.deaths), world.total_bites,
                     world.energy_earned, world.energy_spent, world.creature_steps, world.next_id()),
        "settings": (world.settings, world.level, world.species, world.inherit),
        "random": (world.rng.random(), float(world.np_rng.random()), world.food_rng.random()),
    }


class TestSaves(unittest.TestCase):
    def test_save_and_load_give_the_same_world(self):
        world = make_world(replace(START, max_food=50), seed=3)
        populate(world, 25)
        world.prefill_food()
        for _ in range(300):
            world.step()
        world.set_settings(world.settings, 2.5)
        dial = Dial(world.settings)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, dial, {"note": "kept"})
            loaded, loaded_dial, extra = load_world(path, learner_seed=0)
        self.assertEqual(extra, {"note": "kept"})
        self.assertEqual(loaded_dial.settings, dial.settings)
        self.assertEqual(picture(loaded), picture(world))

    def test_a_resumed_world_goes_on_as_the_old_one_did(self):
        with tempfile.TemporaryDirectory() as old, tempfile.TemporaryDirectory() as new:
            whole = rows_of(quiet_run(["--seed", "4", "--steps", "800", "--species", "instinct", "--out", old]))
            save = Path(old) / "saves" / "step-0000400.npz"
            resumed = rows_of(quiet_run(["--resume", str(save), "--steps", "800", "--out", new]))
        self.assertEqual(resumed, whole)  # the first 2,000 steps copied, the next 2,000 lived again the same way

    def test_a_save_from_older_code_goes_on(self):
        """Going back to a save written by older code (the owner, 2026-11-27: "it should still work"): today's rules,
        its costs kept as they were, above nature too (the owner, 2026-12-03: "Reload should set the world exactly as
        it was"), and the world goes on."""
        world, dial, _ = load_world(Path(__file__).parent / "data" / "before_guts" / "save.npz", learner_seed=0)
        self.assertEqual(world.rules["bump_cost"], TODAY_COSTS["bump_cost"])  # 0.5, above nature (0.2)
        dial.rules = world.rules
        dial.review(round(world.rules["auto_target"]), None, None, 0)  # at the target: no nudge, the ends kept
        self.assertEqual(world.rules["bump_cost"], TODAY_COSTS["bump_cost"])
        for _ in range(3):
            world.step()
        for c in world.creatures:
            for gene in ("grass_gut", "meat_gut", "gills", "lungs"):
                self.assertTrue(0.0 <= getattr(c, gene) <= 1.0, gene)

    def test_a_save_from_before_has_no_year(self):
        """Day and night replace the year's seasons (2026-11-28): a save from before loses its year."""
        world, _, _ = load_world(Path(__file__).parent / "data" / "before_guts" / "save.npz", learner_seed=0)
        self.assertNotIn("season_depth", world.rules)
        self.assertNotIn("year_steps", world.rules)
        self.assertEqual(world.rules["day_steps"], 10000.0)
        self.assertNotIn("hunter_share", world.rules)  # a hit gives its meat gut × what it took (2026-11-29)

    def test_a_save_from_before_gets_patches(self):
        """A world saved before grass grew by the patch: the patch knob at its start, the planet-wide cap 5,000."""
        world, dial, _ = load_world(Path(__file__).parent / "data" / "before_guts" / "save.npz", learner_seed=0)
        self.assertEqual((world.settings.grass_per_patch, world.settings.max_food), (3.0, 5000.0))
        self.assertEqual((dial.settings.grass_per_patch, dial.settings.max_food), (3.0, 5000.0))

    def test_a_save_from_before_keeps_its_fruit_cap(self):
        """A world saved when the fruit cap was a rule goes on with it as its knob."""
        world, _, _ = load_world(Path(__file__).parent / "data" / "before_guts" / "save.npz", learner_seed=0)
        self.assertEqual(world.settings.max_fruit, 300.0)
        self.assertNotIn("max_fruit", world.rules)

    def test_a_save_from_before_gets_the_new_meat(self):
        """A world saved before meat was worth double (2026-11-28) goes on with the new meat and corpses."""
        world, _, _ = load_world(Path(__file__).parent / "data" / "before_guts" / "save.npz", learner_seed=0)
        self.assertEqual((world.rules["meat_value"], world.rules["corpse_steps"]), (2.0, 100.0))
        self.assertNotIn("corpse_energy", world.rules)  # a corpse holds what the dead had (2026-11-29)
        self.assertEqual(world.rules["attack_damage"], 10.0)  # a hit's health, a rule
        self.assertTrue(all(c.health == c.max_health and c.healing == 0.0 for c in world.creatures))

    def test_a_save_from_before_has_no_water_steps(self):
        world, _, _ = load_world(Path(__file__).parent / "data" / "before_guts" / "save.npz", learner_seed=0)
        self.assertTrue(world.creatures)
        self.assertEqual({c.in_water for c in world.creatures}, {0})  # counted from its load on
        world.creatures[0].in_water = 7
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            loaded, _, _ = load_world(path, learner_seed=0)
        self.assertEqual(loaded.creatures[0].in_water, 7)  # a save of today keeps it

    def learners_with_a_dead_one(self, inherit: str = "learned"):
        """A learning world of 11 living creatures, three of which learned, and a freed slot in the middle (its dead
        creature's brain still in it)."""
        learner = Learner(MAX_CREATURES, 0)
        world = make_world(learner=learner, species="learner", seed=1, inherit=inherit)
        populate(world, 12)
        for creature in world.creatures[:3]:
            live(learner, creature.slot, 65)
        learner.update()
        freed = world.creatures[5].slot
        learner.release(freed)
        world.creatures.pop(5)
        return world, learner, freed

    def test_learners_keep_what_they_learned(self):
        world, learner, freed = self.learners_with_a_dead_one()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            loaded, _, _ = load_world(path, learner_seed=0)
        before, after = learner.state(), loaded.learner.state()
        self.assertEqual(sorted(before), sorted(after))
        used = sorted(c.slot for c in world.creatures)
        for key in before:
            if before[key].ndim > 1 and len(before[key]) == MAX_CREATURES and key not in ("size", "inborn_size"):
                np.testing.assert_array_equal(before[key][used], after[key][used], err_msg=key)  # each in its own slot
                self.assertFalse(after[key][freed].any(), key)  # the dead one's brain is not kept
            else:
                np.testing.assert_array_equal(before[key], after[key], err_msg=key)
        self.assertEqual([c.slot for c in loaded.creatures], [c.slot for c in world.creatures])
        self.assertEqual(loaded.learner.allocate(learner.inborn(0), 1e-3), freed)  # the free slot is still free

    def test_a_save_keeps_only_the_living_brains_at_float32(self):
        world, _, _ = self.learners_with_a_dead_one()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            with np.load(path) as data:
                self.assertEqual(len(data["learner.params.w1"]), len(world.creatures))
                self.assertEqual(data["learner.inborn.w1"].dtype, np.float32)
                np.testing.assert_array_equal(data["learner.used"], sorted(c.slot for c in world.creatures))

    def test_a_save_with_every_slot_still_loads(self):  # written before saves kept only the living brains
        from src.saves import LEARNER
        world, learner, _ = self.learners_with_a_dead_one()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.npz"
            save_world(path, world, Dial(), {})
            with np.load(path) as data:
                arrays = {name: data[name] for name in data.files if not name.startswith(LEARNER)}
            arrays.update({LEARNER + key: value for key, value in learner.state().items()})
            np.savez_compressed(path, **arrays)
            loaded, _, _ = load_world(path, learner_seed=0)
        before, after = learner.state(), loaded.learner.state()
        for key in before:
            np.testing.assert_array_equal(before[key], after[key], err_msg=key)

    def test_inborn_brains_are_float32_and_a_learning_inborn_world_resumes_the_same(self):
        world, learner, _ = self.learners_with_a_dead_one("inborn")
        parent = world.creatures[0].slot
        self.assertEqual(learner.inborn(parent).w1.dtype, np.float32)  # a newcomer's
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            twin, _, _ = load_world(path, learner_seed=0)
        babies = []
        for one in (world, twin):
            for _ in range(5):
                one.step()
            babies.append(one.learner.baby(parent, np.random.default_rng(7), 1e-3, "inborn", ["weights"],
                                           random.Random(7), one.rules, {}))
        self.assertEqual(babies[0], babies[1])
        self.assertEqual(learner.inborn(babies[0]).w1.dtype, np.float32)  # a baby whose weights changed
        before, after = learner.state(), twin.learner.state()
        for key in before:
            np.testing.assert_array_equal(before[key], after[key], err_msg=key)
        self.assertEqual(picture(twin), picture(world))

    def test_auto_keeps_its_nudges(self):
        world = make_world(seed=2)
        dial = Dial()
        for _ in range(3):
            dial.review(TARGET_ALIVE + 8, 0.0, 0.0, 0)
        world.set_settings(dial.settings, dial.level)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, dial, {})
            _, loaded, _ = load_world(path, learner_seed=0)
        for kept in (dial, loaded):
            kept.review(TARGET_ALIVE - 8, 0.0, 0.0, 0)  # take one back
            kept.review(TARGET_ALIVE + 8, 0.0, 0.0, 0)  # and the next harder one comes from the same turn
        self.assertEqual(loaded.settings, dial.settings)
        self.assertEqual(loaded.level, dial.level)

    def test_a_save_keeps_the_helps(self):  # Auto's help by type (2026-12-05)
        world = make_world(seed=2)
        dial = Dial()
        dial.helps["critters"] = 1.3
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, dial, {})
            loaded_world, loaded, _ = load_world(path, learner_seed=0)
            with np.load(path) as data:
                arrays = {name: data[name] for name in data.files}
            about = json.loads(str(arrays["about"]))
            about["dial"].pop("helps")  # a save of before the helps
            arrays["about"] = np.array(json.dumps(about))
            np.savez_compressed(path, **arrays)
            old_world, old, _ = load_world(path, learner_seed=0)
        self.assertEqual((loaded.helps["critters"], loaded_world.helps["critters"]), (1.3, 1.3))
        self.assertEqual((old.helps["critters"], old_world.helps["critters"]), (1.0, 1.0))

    def test_a_save_keeps_the_new_foods(self):  # treetop fruit and seeds (2026-12-05)
        from src.food import Food
        world = make_world(seed=2)
        world.foods += [Food(at(3, 3), -1, 9.0, treetop=True), Food(at(4, 4), -1, 9.0, seed=True)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            kept, _, _ = load_world(path, learner_seed=0)
            with np.load(path) as data:
                arrays = {name: data[name] for name in data.files}
            about = json.loads(str(arrays["about"]))
            for saved in about["foods"]:  # a save of before them
                saved.pop("treetop")
                saved.pop("seed")
            arrays["about"] = np.array(json.dumps(about))
            np.savez_compressed(path, **arrays)
            old, _, _ = load_world(path, learner_seed=0)
        self.assertEqual(sorted(f.kind for f in kept.foods)[-2:], ["seeds", "treetop"])
        self.assertEqual({f.kind for f in old.foods}, {"grass"})

    def test_a_save_of_another_format_is_refused(self):
        world = make_world()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            with zipfile.ZipFile(path) as z:
                arrays = {name[:-4]: np.load(z.open(name)) for name in z.namelist()}
            about = json.loads(str(arrays["about"]))
            about["format"] = SAVE_FORMAT + 1
            arrays["about"] = np.array(json.dumps(about))
            np.savez(path, **arrays)
            with self.assertRaisesRegex(SaveError, f"save format {SAVE_FORMAT + 1}; this code reads format {SAVE_FORMAT}"):
                load_world(path, learner_seed=0)
            (Path(tmp) / "broken.npz").write_text("not a save")
            with self.assertRaisesRegex(SaveError, "cannot be read"):
                load_world(Path(tmp) / "broken.npz", learner_seed=0)

    def test_saves_of_lists_the_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_folder = Path(tmp)
            self.assertEqual(saves_of(run_folder), [])
            (run_folder / "saves").mkdir()
            for step in (4000, 2000, 16000):
                (run_folder / "saves" / f"step-{step:07d}.npz").write_bytes(b"")
            (run_folder / "saves" / "step-0004000.npz.tmp").write_bytes(b"")  # half written: not a save
            self.assertEqual(saves_of(run_folder), [2000, 4000, 16000])


    def test_a_save_keeps_the_last_steps_calls(self):
        world = make_world(seed=22)
        caller, gone = add(world, 10, 10), add(world, 20, 10)
        caller.calls = gone.calls = 3
        caller.apply_action(("CALL", (2, 0.5)), world)
        gone.apply_action(("CALL", (1, 1.0)), world)
        world.creatures.remove(gone)  # it called, then died: its call is still heard next step
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            loaded, _, _ = load_world(path, learner_seed=0)
        kept = [(c.id, tuple(np.round(c.p, 12)), kind, volume) for c, kind, volume in loaded.calls]
        self.assertEqual(kept, [(caller.id, tuple(np.round(caller.p, 12)), 2, 0.5), (gone.id, tuple(np.round(gone.p, 12)), 1, 1.0)])

    def test_an_old_save_keeps_its_costs(self):  # saved when costs were knobs (its settings) or older (its rules)
        from src.rules import COST_NAMES
        world = make_world(seed=3)
        populate(world, 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.npz"
            save_world(path, world, Dial(), {})
            with np.load(path) as data:
                arrays = {name: data[name] for name in data.files}
            about = json.loads(str(arrays["about"]))
            for name in COST_NAMES:
                about["rules"].pop(name)
            for state in (about["settings"], about["dial"]["settings"]):  # a save of 2026-11-26: costs were knobs
                state.update({"move_cost": 0.33, "step_cost": 0.04, "eat_miss": 0.7})
            about["rules"]["attack_cost"] = 2.5  # older still: the owner had changed it when it was a rule
            arrays["about"] = np.array(json.dumps(about))
            np.savez_compressed(path, **arrays)
            loaded, dial, _ = load_world(path, learner_seed=0)
        self.assertEqual([loaded.rules[n] for n in ("move_cost", "step_cost", "eat_miss", "attack_cost")],
                         [0.33, 0.04, 0.7, 2.5])
        self.assertEqual((loaded.rules["sprint_power"], loaded.rules["bump_cost"]), (2.0, 0.5))  # today's (Auto's next
        # look brings a cost above nature down to nature: tests/test_costs.py)

    def test_an_old_save_gets_the_rules_added_since(self):  # a rule born after the save starts at its start value
        world = make_world(seed=4)
        populate(world, 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.npz"
            save_world(path, world, Dial(), {})
            with np.load(path) as data:
                arrays = {name: data[name] for name in data.files}
            about = json.loads(str(arrays["about"]))
            for name in ("auto_every", "water_share", "islands"):
                about["rules"].pop(name)
            arrays["about"] = np.array(json.dumps(about))
            np.savez_compressed(path, **arrays)
            loaded, dial, _ = load_world(path, learner_seed=0)
        self.assertEqual((loaded.rules["auto_every"], loaded.rules["water_share"], loaded.rules["islands"]),
                         (500.0, 0.5, 8.0))
        dial.rules = loaded.rules
        self.assertTrue(math.isfinite(dial.level))  # what the runner asks first

    def test_a_sphere_save_resumes_the_same_world(self):
        world = make_world(replace(START, max_food=200), seed=23)
        world.rules["planet_radius"] = 12.0
        world.terrain = make_terrain({**world.rules, "obstacles": 6.0, "trees": 8.0, "forests": 2.0}, random.Random(2), 12.0)
        populate(world, 25)
        world.prefill_food()
        for _ in range(30):
            world.step()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            twin, _, _ = load_world(path, learner_seed=0)
        for _ in range(50):
            world.step()
            twin.step()
        self.assertEqual(picture(twin), picture(world))

    def test_a_save_keeps_the_water(self):
        world = make_world(replace(START, max_food=200), seed=25)
        world.rules["planet_radius"] = 12.0
        world.terrain = make_terrain(world.rules, random.Random(3), 12.0)
        self.assertTrue(world.terrain.water.any_water())
        populate(world, 10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            twin, _, _ = load_world(path, learner_seed=0)
        self.assertEqual(twin.terrain.water.state(), world.terrain.water.state())
        p = np.random.default_rng(1).normal(size=(5000, 3))
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        np.testing.assert_array_equal(twin.terrain.water.is_water(p), world.terrain.water.is_water(p))

    def test_a_planet_save_of_before_resumes(self):  # format 27: ponds as caps, no water of the planet
        from src.terrain import Obstacle, Terrain
        world = make_world(seed=26)
        world.terrain = Terrain([Obstacle("pond", ((tuple(at(0.0, 0.0)), 3.0),))], [], world.radius)
        populate(world, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            with zipfile.ZipFile(path) as z:
                arrays = {name[:-4]: np.load(z.open(name)) for name in z.namelist()}
            about = json.loads(str(arrays["about"]))
            about["format"] = 27
            about.pop("water", None)
            arrays["about"] = np.array(json.dumps(about))
            np.savez(path, **arrays)
            twin, _, _ = load_world(path, learner_seed=0)
        self.assertIsNone(twin.terrain.water)
        self.assertTrue(twin.terrain.in_pond(at(0.0, 0.0)))  # its pond is still its water

    def test_a_save_of_before_resumes(self):  # brains of 47 senses (before 2026-11-27): their new senses weigh nothing
        world = make_world(seed=8)
        populate(world, 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.npz"
            save_world(path, world, Dial(), {})
            with np.load(path) as data:
                arrays = {name: data[name] for name in data.files}
            old = arrays["brain.w1"][:, :47, :].copy()
            arrays["brain.w1"] = old
            np.savez_compressed(path, **arrays)
            loaded, _, _ = load_world(path, learner_seed=0)
        w1 = loaded.creatures[0].brain.w1
        self.assertEqual(w1.shape, (N_SENSES, 16))
        np.testing.assert_array_equal(w1[:47], old[0])
        self.assertFalse(w1[47:].any())

    def test_the_book_survives_a_save(self):  # the tree of species goes on after a resume
        world = make_world(seed=9)
        everyone = [add(world, 3.0 * k, 0.0) for k in range(12)]
        for c in everyone[:6]:
            c.meat_gut, c.grass_gut, c.armour = 1.0, 0.0, 1.0
        world.species_book.look(world, 250)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            loaded, _, _ = load_world(path, learner_seed=0)
        self.assertEqual(loaded.species_book.state(), world.species_book.state())
        self.assertEqual([c.species for c in loaded.creatures], [c.species for c in world.creatures])

    def test_a_flat_save_is_refused_in_plain_words(self):
        world = make_world(seed=24)
        populate(world, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            with zipfile.ZipFile(path) as z:
                arrays = {name[:-4]: np.load(z.open(name)) for name in z.namelist()}
            about = json.loads(str(arrays["about"]))
            about["format"] = 26
            arrays["about"] = np.array(json.dumps(about))
            np.savez(path, **arrays)
            with self.assertRaises(SaveError) as refused:
                load_world(path, learner_seed=0)
            self.assertIn(FLAT_WORLD, str(refused.exception))
            self.assertEqual(save_format(path), 26)

    def test_rules_are_kept_in_a_save(self):
        world = make_world(seed=8)
        populate(world, 3)
        world.rules["diet_bite"], world.rules["gene.size.high"] = 0.7, 1.6
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            loaded, _, _ = load_world(path, learner_seed=0)
        self.assertEqual((loaded.rules["diet_bite"], loaded.rules["gene.size.high"]), (0.7, 1.6))
        kept = dict(world.rules)
        _costs_kept(kept)  # a cost above its top (the test world's older costs) raises its top
        self.assertEqual(loaded.rules, kept)


class TestReloadKeepsCosts(unittest.TestCase):
    """The owner, 2026-12-03: "Reload should set the world exactly as it was" (a world's costs above today's top were
    cut by Auto's first look after a reload)."""

    def test_a_reload_keeps_costs_above_todays_top(self):
        world = make_world(seed=4)
        world.rules["eat_miss"] = 0.441  # above today's top (0.1), as Auto had pushed it before costs had a top
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            loaded, dial, _ = load_world(path, learner_seed=0)
        self.assertEqual(loaded.rules["eat_miss"], 0.441)
        self.assertEqual(loaded.rules["cost.eat_miss.top"], 0.441)
        dial.rules = loaded.rules
        dial.review(round(dial.rules["auto_target"]), None, None, 0)  # at the target: no nudge, the ends kept
        self.assertEqual(dial.rules["eat_miss"], 0.441)

    def test_a_save_from_before_gets_easier_prey(self):  # the owner, 2026-12-05: the world being played gets them too
        from src.settings import SEEING

        def reloaded(**rules):
            """A world saved with `rules` in its saved rules and without `critter_flee` unless given, reloaded."""
            world = make_world(seed=4)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "old.npz"
                save_world(path, world, Dial(), {})
                with np.load(path) as data:
                    arrays = {name: data[name] for name in data.files}
                about = json.loads(str(arrays["about"]))
                about["rules"].pop("critter_flee", None)
                about["rules"].update(rules)
                arrays["about"] = np.array(json.dumps(about))
                np.savez_compressed(path, **arrays)
                return load_world(path, learner_seed=0)[0].rules

        before = reloaded(vision_cost=SEEING / 2.0, **{"cost.vision_cost.top": SEEING / 2.0}, critter_speed=0.25,
                          plankton_speed=0.15)
        self.assertAlmostEqual(before["vision_cost"], SEEING / 8.0)
        self.assertAlmostEqual(before["cost.vision_cost.top"], SEEING / 8.0)
        self.assertEqual((before["critter_speed"], before["plankton_speed"], before["critter_flee"]), (0.2, 0.1, 3.0))
        self.assertEqual(reloaded(critter_speed=0.5)["critter_speed"], 0.5)  # the owner set it: kept
        since = reloaded(critter_flee=5.0, vision_cost=0.0004, critter_speed=0.25)  # saved after the change: as saved
        self.assertEqual((since["critter_flee"], since["vision_cost"], since["critter_speed"]), (5.0, 0.0004, 0.25))


if __name__ == "__main__":
    unittest.main()
