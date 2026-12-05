import csv
import tempfile
import unittest
from pathlib import Path

from src.exam import ExamResult
from src.food import Food
from src.scoreboard import BEFORE_FRUIT_ROOM, BEFORE_HELPS, BEFORE_PATCHES, OLDER_LAYOUTS, ROW_KEYS, Scoreboard
from src.senses import sense
from tests.helpers import at, add, make_world

STILL = ("MOVE", (0.0, 0.0))


def food_world():
    w = make_world()
    me = add(w, 10, 10)
    w.foods.append(Food(at(12, 10), remaining_duration=-1, energy=10.0))
    return w, me


def hunter_world():
    w = make_world()
    me = add(w, 10, 10, size=1.0)
    add(w, 12, 10, size=2.0)
    return w, me


class TestScoreboard(unittest.TestCase):
    def test_straight_at_food_scores_one(self):
        w, me = food_world()
        board = Scoreboard()
        board.observe(me, sense(me, w), ("MOVE", (1.0, 0.0)))
        self.assertAlmostEqual(board.row(w, None, False)["toward_food"], 1.0)

    def test_sideways_scores_zero(self):
        w, me = food_world()
        board = Scoreboard()
        board.observe(me, sense(me, w), ("MOVE", (0.0, 1.0)))
        self.assertAlmostEqual(board.row(w, None, False)["toward_food"], 0.0)

    def test_flee_counts_moving_away(self):
        w, me = hunter_world()
        board = Scoreboard()
        s = sense(me, w)
        board.observe(me, s, ("MOVE", (-1.0, 0.0)))
        board.observe(me, s, ("MOVE", (1.0, 0.0)))
        self.assertAlmostEqual(board.row(w, None, False)["flee"], 0.5)

    def test_a_slightly_bigger_one_counts_for_fleeing(self):
        w = make_world()
        me = add(w, 10, 10, size=1.0)
        add(w, 12, 10, size=1.1)
        board = Scoreboard()
        board.observe(me, sense(me, w), ("MOVE", (-1.0, 0.0)))
        self.assertAlmostEqual(board.row(w, None, False)["flee"], 1.0)

    def test_standing_still_beside_a_hunter_is_not_fleeing(self):
        w, me = hunter_world()
        board = Scoreboard()
        board.observe(me, sense(me, w), STILL)
        self.assertEqual(board.row(w, None, False)["flee"], 0.0)

    def test_concentration_one_direction_is_one(self):
        w, me = food_world()
        board = Scoreboard()
        for _ in range(3):
            board.observe(me, sense(me, w), ("MOVE", (0.5, 0.0)))
        self.assertAlmostEqual(board.row(w, None, False)["direction_concentration"], 1.0)

    def test_concentration_four_directions_is_zero(self):
        w, me = food_world()
        board = Scoreboard()
        for move in ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)):
            board.observe(me, sense(me, w), ("MOVE", move))
        self.assertAlmostEqual(board.row(w, None, False)["direction_concentration"], 0.0)

    def test_concentration_is_the_planets_not_each_ones_view(self):
        from tests.helpers import face
        w = make_world()
        a, b = add(w, 0.0, 0.0), add(w, 5.0, 0.0)
        face(a, 1.0, 0.0)
        face(b, -1.0, 0.0)  # both walk "ahead", the opposite ways on the planet
        board = Scoreboard()
        for c in (a, b):
            board.observe(c, sense(c, w), ("MOVE", (0.5, 0.0)))
        self.assertAlmostEqual(board.row(w, None, False)["direction_concentration"], 0.0, places=4)

    def test_no_samples_is_none(self):
        row = Scoreboard().row(make_world(), None, False)
        for key in ("energy", "bites_per_creature_step", "toward_food", "flee", "direction_concentration",
                    "efficiency", "intelligence", "wanderers", "generation"):
            self.assertIsNone(row[key], key)

    def test_a_direction_to_one_on_the_same_spot_is_none(self):
        from src.scoreboard import _cosine
        self.assertEqual(_cosine(1.0, 0.0, 0.0, 0.0), 0.0)  # a baby born on its parent's spot: no direction
        self.assertEqual(_cosine(0.0, 0.0, 1.0, 0.0), 0.0)

    def test_row_reports_efficiency_and_average_energy(self):
        w = make_world()
        half_full = add(w, 10, 10, size=1.0, energy=50.0)  # 50 of 100
        part_full = add(w, 30, 10, size=2.0, energy=50.0)  # 50 of 100 × 2^1.3
        board = Scoreboard()
        for creature in (half_full, part_full):
            board.observe(creature, sense(creature, w), STILL)
        w.energy_earned, w.energy_spent = 6.0, 4.0
        first = board.row(w, None, False)
        self.assertAlmostEqual(first["energy"], (0.5 + 50.0 / part_full.max_energy) / 2)  # each one's share of its own tank, averaged
        self.assertAlmostEqual(first["efficiency"], 1.5)  # energy earned ÷ energy spent in the window
        board.observe(half_full, sense(half_full, w), STILL)
        w.energy_earned, w.energy_spent = 7.0, 8.0
        second = board.row(w, None, False)
        self.assertAlmostEqual(second["energy"], 0.5)
        self.assertAlmostEqual(second["efficiency"], 0.25)  # 1 earned and 4 spent since the first row

    def test_row_resets_window(self):
        w, me = food_world()
        board = Scoreboard()
        board.observe(me, sense(me, w), ("MOVE", (1.0, 0.0)))
        w.step()
        w.births, w.newcomers = 3, 2
        first = board.row(w, ExamResult(1.7, 0.6), False)
        second = board.row(w, None, False)
        self.assertIsNotNone(first["toward_food"])
        self.assertIsNotNone(first["bites_per_creature_step"])
        self.assertEqual((first["intelligence"], first["wanderers"], first["births"], first["newcomers"]),
                         (1.7, 0.6, 3, 2))
        self.assertIsNone(second["toward_food"])
        self.assertEqual((second["intelligence"], second["births"], second["newcomers"]), (None, 0, 0))

    def test_row_has_exact_keys(self):
        self.assertEqual(ROW_KEYS, (
            "step", "level", "population", "energy", "births", "newcomers", "generation", "bites_per_creature_step",
            "toward_food", "flee", "direction_concentration", "efficiency", "intelligence", "wanderers",
            "deaths_hunger", "deaths_attack", "deaths_age", "max_food", "food_energy", "food_per_step", "move_cost",
            "step_cost", "lifespan", "hunters", "manual", "chase", "attacks", "vision_width", "vision_reach", "hearing",
            "fear_of_death", "love_of_babies", "learns_from_others", "neurons", "layers", "fruit_rate",
            "sprint_power", "eat_miss", "attack_cost", "attack_damage", "bump_cost", "vision_cost", "hearing_cost",
            "neuron_cost", "stealth_cost", "armour_cost",  # every cost a knob (2026-11-26)
            "max_fruit",  # the fruit cap a knob (2026-11-28)
            "grass_per_patch",  # grass by the patch (2026-11-28)
            "pixel_cost", "gut_cost", "breath_cost",  # cost knobs that had no column till 2026-11-28
            "max_critters", "max_plankton",  # the small animals' caps, knobs (2026-11-28)
            "species_alive", "grass", "algae", "fruit", "meat", "crickets", "plankton", "health", "wounded",
            "death_age", "death_age_low", "death_age_high",  # the world's counts on History (2026-11-29)
            "hardness", "spread", "survival", "performance",  # Performance (2026-11-29)
            "help_grass", "help_fruit", "help_algae", "help_critters", "help_plankton", "help_treetop", "help_seeds",
            "help_armour", "help_stealth", "help_sprint",  # Auto's help by type (2026-12-05)
            "share_carnivore", "share_herbivore", "share_omnivore", "share_sea_animal", "share_land_animal",
            "share_amphibious", "share_small", "share_medium", "share_large", "share_armoured", "share_camouflaged",
            "share_fast_runner",  # each type's share of the creatures (2026-12-05)
            "treetop", "seeds",  # the new foods' pieces (2026-12-05)
        ))
        w, me = food_world()
        me.generation = 4
        row = Scoreboard().row(w, None, False)
        self.assertEqual(tuple(row.keys()), ROW_KEYS)
        self.assertEqual((row["level"], row["population"], row["generation"]), (0, 1, 4))

    def test_row_shows_the_settings_in_force(self):
        w, _ = food_world()
        w.set_settings(w.settings, 7)
        row = Scoreboard().row(w, None, False)
        self.assertEqual(row["level"], 7)
        self.assertEqual((row["max_food"], row["food_energy"], row["food_per_step"]), (0, 30.0, 0))  # ranges: the middle
        self.assertEqual((row["move_cost"], row["step_cost"], row["lifespan"], row["hunters"]), (0.5, 0.05, 5000.0, 0))
        self.assertEqual((row["manual"], Scoreboard().row(w, None, True)["manual"]), (0, 1))


    def test_chase_counts_moving_toward_smaller(self):
        w = make_world()
        me = add(w, 10, 10, size=1.5)
        add(w, 12, 10, size=0.6)  # at most two-thirds my size: prey
        board = Scoreboard()
        s = sense(me, w)
        board.observe(me, s, ("MOVE", (1.0, 0.0)))  # toward it
        board.observe(me, s, ("MOVE", (-1.0, 0.0)))  # away
        board.observe(me, s, STILL)
        self.assertAlmostEqual(board.row(w, None, False)["chase"], 1 / 3)

    def test_attacks_are_counted(self):
        w, me = hunter_world()
        board = Scoreboard()
        s = sense(me, w)
        board.observe(me, s, ("ATTACK", w.creatures[1]))
        board.observe(me, s, ("ATTACK", w.creatures[1]))
        board.observe(me, s, STILL)
        first = board.row(w, None, False)
        self.assertEqual(first["attacks"], 2)
        self.assertEqual(board.row(w, None, False)["attacks"], 0)

    def test_an_old_scoreboard_goes_on(self):  # written before every cost was a knob: the new columns come empty
        from src.scoreboard import BEFORE_COSTS, ROW_KEYS, migrate_scoreboard, read_rows
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scoreboard.csv"
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=BEFORE_COSTS)
                writer.writeheader()
                writer.writerow({key: "1" for key in BEFORE_COSTS})
            self.assertTrue(migrate_scoreboard(path))
            row = read_rows(path)[0]
        self.assertEqual(tuple(row), ROW_KEYS)
        self.assertEqual((row["step"], row["eat_miss"]), ("1", ""))

    def test_scoreboard_has_the_senses(self):
        import csv
        import tempfile
        from pathlib import Path
        from src.scoreboard import migrate_scoreboard
        w = make_world()
        a, b = add(w, 10, 10), add(w, 20, 10)
        a.vision_width, a.vision_reach, a.hearing = 100.0, 2.0, 1.0
        b.vision_width, b.vision_reach, b.hearing = 300.0, 4.0, 2.0
        row = Scoreboard().row(w, None, False)
        self.assertEqual((row["vision_width"], row["vision_reach"], row["hearing"]), (200.0, 3.0, 1.5))
        from src.scoreboard import BEFORE_SENSES
        old_keys = list(BEFORE_SENSES)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scoreboard.csv"
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=old_keys)
                writer.writeheader()
                writer.writerow({k: "1" for k in old_keys})
            self.assertTrue(migrate_scoreboard(path))
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(tuple(rows[0]), ROW_KEYS)
        self.assertEqual((rows[0]["hearing"], rows[0]["chase"]), ("", "1"))

    def test_scoreboard_has_the_values(self):
        import csv
        import tempfile
        from pathlib import Path
        from src.scoreboard import BEFORE_VALUES, migrate_scoreboard  # noqa: F401
        w = make_world()
        a, b = add(w, 10, 10), add(w, 20, 10)
        a.fear_of_death, a.love_of_babies, a.learns_from_others = 4.0, 8.0, 0.2
        b.fear_of_death, b.love_of_babies, b.learns_from_others = 6.0, 12.0, 0.4
        row = Scoreboard().row(w, None, False)
        self.assertEqual((row["fear_of_death"], row["love_of_babies"]), (5.0, 10.0))
        self.assertAlmostEqual(row["learns_from_others"], 0.3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scoreboard.csv"
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(BEFORE_VALUES))
                writer.writeheader()
                writer.writerow({k: "1" for k in BEFORE_VALUES})
            self.assertTrue(migrate_scoreboard(path))
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(tuple(rows[0]), ROW_KEYS)
        self.assertEqual((rows[0]["fear_of_death"], rows[0]["hearing"]), ("", "1"))

    def test_scoreboard_reports_brain_size(self):
        w = make_world()
        a, b = add(w, 10, 10), add(w, 20, 10)
        a.neurons, a.layers, b.neurons, b.layers = 32, 1, 64, 2
        row = Scoreboard().row(w, None, False)
        self.assertEqual((row["neurons"], row["layers"]), (48.0, 1.5))

    def test_old_scoreboards_get_the_new_columns(self):
        import csv
        import tempfile
        from pathlib import Path
        from src.scoreboard import migrate_scoreboard
        from src.scoreboard import BEFORE_HUNTING
        old_keys = list(BEFORE_HUNTING)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scoreboard.csv"
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=old_keys)
                writer.writeheader()
                writer.writerow({k: "1" for k in old_keys})
            self.assertTrue(migrate_scoreboard(path))
            self.assertFalse(migrate_scoreboard(path))  # already in today's columns
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(tuple(rows[0]), ROW_KEYS)
        self.assertEqual((rows[0]["chase"], rows[0]["attacks"], rows[0]["step"]), ("", "", "1"))

if __name__ == "__main__":
    unittest.main()


class TestFruitRoom(unittest.TestCase):
    def test_the_scoreboard_keeps_the_fruit_cap(self):
        self.assertEqual(BEFORE_HELPS[-23], "max_fruit")  # then 5 knob columns, History's 12 counts, Performance's 4
        self.assertEqual(BEFORE_FRUIT_ROOM, BEFORE_HELPS[:-23])  # a scoreboard of before: read with it empty
        self.assertIn(BEFORE_FRUIT_ROOM, OLDER_LAYOUTS)

    def test_the_scoreboard_keeps_the_patch(self):
        self.assertEqual(BEFORE_HELPS[-22], "grass_per_patch")
        self.assertEqual(BEFORE_PATCHES, BEFORE_HELPS[:-22])
        self.assertIn(BEFORE_PATCHES, OLDER_LAYOUTS)


class TestEveryKnob(unittest.TestCase):  # the owner, 2026-11-28: "why no chatrs!?" (the page read a knob with no column)
    def test_every_knob_is_a_scoreboard_column(self):
        from src.dial import KNOBS
        self.assertEqual([k.name for k in KNOBS if k.name not in ROW_KEYS], [])

    def test_the_small_animals_caps_are_recorded(self):
        from dataclasses import replace
        from src.scoreboard import BEFORE_SMALL_ANIMALS
        w, _ = food_world()
        w.settings = replace(w.settings, max_critters=120.0, max_plankton=80.0)
        row = Scoreboard().row(w, None, False)
        self.assertEqual((row["max_critters"], row["max_plankton"]), (120.0, 80.0))
        self.assertEqual(BEFORE_SMALL_ANIMALS, BEFORE_HELPS[:-21])  # a scoreboard of before: read with them empty
        self.assertIn(BEFORE_SMALL_ANIMALS, OLDER_LAYOUTS)

    def test_a_resumed_board_keeps_the_spreads_last_steps(self):  # 2026-12-05: Spread forgot the steps before a save
        w = make_world()
        add(w, 10, 10)
        board = Scoreboard()
        board.row(w, None, False)
        w.step_count, w.births = 500, 3
        kept = board.ledger_state()
        again = Scoreboard()
        again.start_at(w, kept)
        self.assertEqual(again.ledger_state()[:len(kept)], kept)  # the old rows, then this one
        self.assertEqual(again._past(w), board._past(w))

    def test_each_help_and_each_types_share_is_recorded(self):  # the owner, 2026-12-05: help by type
        from src.dial import LEVERS
        from src.groups import TYPES
        w = make_world()
        hunter = add(w, 10, 10)
        hunter.meat_gut, hunter.grass_gut = 1.0, 0.0
        add(w, 14, 10).grass_gut = 1.0
        w.helps["critters"] = 1.5
        row = Scoreboard().row(w, None, False)
        self.assertEqual(row["help_critters"], 1.5)
        self.assertEqual({row[f"help_{lever}"] for lever in LEVERS if lever != "critters"}, {1.0})
        self.assertEqual(row["share_carnivore"], 0.5)
        for kind in TYPES:
            self.assertIn("share_" + kind.replace(" ", "_"), ROW_KEYS)
        self.assertIn(BEFORE_HELPS, OLDER_LAYOUTS)  # a scoreboard of before: read with them empty
