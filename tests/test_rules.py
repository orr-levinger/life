import unittest
from dataclasses import replace

from src.rules import RULES, check, starting_rules
from tests.helpers import LIVING, add, make_world


class TestRules(unittest.TestCase):
    def test_every_rule_starts_inside_its_range(self):
        names = [rule.name for rule in RULES]
        self.assertEqual(len(names), len(set(names)))  # each rule once
        for rule in RULES:
            self.assertIn(rule.group, [name for name, _ in __import__("src.rules", fromlist=["GROUPS"]).GROUPS])
            self.assertTrue(rule.low <= rule.start <= rule.high, rule.name)
        self.assertEqual(starting_rules(), {rule.name: rule.start for rule in RULES})

    def test_the_help_by_type_rules(self):  # the owner, 2026-12-05
        rules = starting_rules()
        self.assertEqual((rules["help_below"], rules["help_step"], rules["help_most"]), (0.10, 0.02, 4.0))
        self.assertEqual((rules["treetop_share"], rules["seed_share"]), (0.25, 0.25))
        from src.rules import MEANS
        for name in ("help_below", "help_step", "help_most", "treetop_share", "seed_share"):
            self.assertIn(name, MEANS)

    def test_a_value_outside_its_range_is_refused(self):
        rules = starting_rules()
        self.assertIsNone(check(rules, "diet_bite", 0.3))
        self.assertIn("at most 5", check(rules, "diet_bite", 6.0))
        self.assertIn("at least 0", check(rules, "diet_bite", -1.0))
        self.assertIn("lowest", check(rules, "gene.size.low", 9.0))  # above the gene's highest (8)
        self.assertIsNone(check(rules, "gene.size.low", 1.0))
        self.assertIn("unknown", check(rules, "no_such_rule", 1.0))

    def test_a_cone_is_at_most_120(self):
        from src.rules import rule
        self.assertEqual((rule("gene.vision_width.high").start, rule("gene.vision_width.high").high), (120.0, 120.0))
        self.assertEqual(rule("gene.vision_width.new_high").start, 120.0)
        self.assertIn("at most 120", check(starting_rules(), "gene.vision_width.high", 200.0))
        self.assertEqual(rule("gene.vision_reach.high").start, 30.0)  # farther than it hears (4); 30: the owner
        w = make_world(seed=2)
        self.assertTrue(all(w.add_newcomer().vision_width <= 120.0 for _ in range(40)))

    def test_how_a_baby_changes_is_in_its_genes(self):
        names = {r.name: r for r in RULES}
        self.assertFalse([n for n in names if n.startswith("gene.") and n.endswith(".change")])  # no fixed share left
        self.assertIn("gene.mutations.high", names)
        self.assertIn("gene.mutation_size.high", names)

    def test_the_water_rules(self):  # seas, islands and rivers (the owner, 2026-11-26)
        from src.rules import means
        by_name = {r.name: r for r in RULES}
        want = {"water_share": (0.5, 0.0, 0.8), "islands": (8.0, 0.0, 30.0), "island_gap": (6.0, 0.0, 20.0),
                "rivers": (3.0, 0.0, 10.0), "river_crossings": (2.0, 0.0, 6.0), "river_width": (1.5, 0.5, 4.0)}
        for name, (start, low, high) in want.items():
            r = by_name[name]
            self.assertEqual((r.start, r.low, r.high, r.group), (start, low, high, "world"), name)
            self.assertGreater(len(means(name)), 15, name)
        self.assertNotIn("pond", by_name["obstacles"].words)  # obstacles are rocks now

    def test_the_swimming_cost_rules(self):  # swimmers pay less in water, more on land (the owner, 2026-11-27)
        from src.rules import means
        by_name = {r.name: r for r in RULES}
        for name, want in (("swim_saving", (0.5, 0.0, 1.0)), ("land_cost", (0.5, 0.0, 2.0))):
            r = by_name[name]
            self.assertEqual((r.start, r.low, r.high, r.group), (*want, "body"), name)
            self.assertGreater(len(means(name)), 15, name)

    def test_the_lone_trees_rule(self):  # trees all over the land (the owner, 2026-11-27)
        from src.rules import means
        r = {r.name: r for r in RULES}["lone_trees"]
        self.assertEqual((r.start, r.low, r.high, r.group), (40.0, 0.0, 200.0, "world"))
        self.assertGreater(len(means("lone_trees")), 15)

    def test_the_knob_ends_are_rules(self):  # the owner, 2026-11-27: a knob's min and max set on the Rules page
        from src.dial import KNOBS
        from src.rules import GROUPS, means
        by_name = {r.name: r for r in RULES}
        self.assertIn(("knobs", "Knob ends"), GROUPS)
        for k in (k for k in KNOBS if not k.cost):  # a cost's range is its own rule's (0 to nature)
            top = 10.0 * max(abs(k.easiest), abs(k.hardest))
            for end, today in (("easy", k.easiest), ("hard", k.hardest)):
                r = by_name[f"knob.{k.name}.{end}"]
                self.assertEqual((r.start, r.low, r.high, r.group), (today, 0.0, top, "knobs"), r.name)
                self.assertGreater(len(means(r.name)), 15, r.name)

    def test_a_wrong_way_knob_end_is_refused(self):  # an easy end stays on its easy side of the hard end
        rules = starting_rules()
        self.assertIsNone(check(rules, "knob.fruit_rate.easy", 5.0))
        self.assertIn("easy end", check(rules, "knob.fruit_rate.easy", 0.0001))  # less fruit than the hard end
        self.assertIn("easy end", check(rules, "knob.fruit_rate.hard", 2.0))
        self.assertIn("easy end", check(rules, "knob.lifespan.hard", 20000.0))  # a shorter life is the harder end
        self.assertIsNone(check(rules, "knob.lifespan.easy", 9000.0))

    def test_the_fruit_limit_is_a_knob(self):  # its own room (2026-11-27), a knob (the owner, 2026-11-28)
        from src.rules import KNOB_ENDS
        self.assertIn(("max_fruit", 800.0, 3.0, "Fruit pieces at most"), KNOB_ENDS)  # hard: a hundredth of the start
        self.assertNotIn("max_fruit", {r.name for r in RULES})

    def test_vision_reaches_30(self):  # the owner, 2026-11-27: "set max vision to 30"
        by_name = {r.name: r for r in RULES}
        high = by_name["gene.vision_reach.high"]
        self.assertEqual((high.start, high.high), (30.0, 50.0))
        self.assertIsNone(check(starting_rules(), "gene.vision_reach.high", 30.0))

    def test_every_rule_and_gene_says_what_it_means(self):
        from src.rules import GENE_MEANS, means
        for r in RULES:
            self.assertGreater(len(means(r.name)), 15, r.name)
        genes = {r.name.split(".")[1] for r in RULES if r.name.startswith("gene.") and not r.name.startswith("gene.weights")}
        self.assertEqual(genes - set(GENE_MEANS), set())

    def test_a_new_planet_has_its_numbers(self):
        from src.rules import ROOM_SLOTS, rule
        wanted = {"planet_radius": (37.0, 2000.0), "room": (600.0, 600.0), "auto_target": (480.0, 600.0),
                  "first_creatures": (200.0, 600.0), "soup": (80.0, 600.0), "obstacles": (70.0, 300.0),
                  "trees": (92.0, 400.0), "forests": (4.0, 20.0)}
        for name, (start, high) in wanted.items():
            self.assertEqual((rule(name).start, rule(name).high), (start, high), name)
        self.assertEqual(ROOM_SLOTS, 600)
        names = {r.name for r in RULES}
        self.assertFalse({"world_width", "world_height"} & names)  # a planet has no width or height

    def test_no_rule_decides_who_is_a_threat(self):
        self.assertNotIn("threat_ratio", {r.name for r in RULES})  # the creatures learn whom to flee or chase

    def test_one_reach_for_eating_and_attacking(self):
        names = {r.name for r in RULES}
        self.assertIn("reach", names)
        self.assertFalse({"eat_range", "attack_range"} & names)

    def test_every_gene_of_a_newcomer_is_drawn_from_a_range(self):
        names = {r.name for r in RULES}
        genes = {n.split(".")[1] for n in names if n.startswith("gene.") and not n.startswith("gene.weights")}
        self.assertFalse([n for n in names if n.startswith("gene.") and n.endswith(".start")])  # no fixed start left
        for gene in genes:
            self.assertIn(f"gene.{gene}.new_low", names)
            self.assertIn(f"gene.{gene}.new_high", names)

    def test_every_rule_has_a_group(self):
        from src.rules import GROUPS
        self.assertEqual([g for g, _ in GROUPS], ["costs", "knobs", "world", "body", "senses", "birth", "genes", "learning", "auto", "exam", "runner"])
        for r in RULES:
            self.assertIn(r.group, dict(GROUPS))
        for name in ("learn_rollout", "learn_guess", "learn_spread", "auto_per_creatures", "auto_per_alive_rate", "auto_per_energy_rate",
                     "auto_max_nudges", "auto_measure", "gene.weights.share", "gene.weights.size", "gene.layers.low",
                     "gene.neurons.low"):
            self.assertIn(name, starting_rules())
        self.assertEqual((starting_rules()["gene.weights.share"], starting_rules()["gene.weights.size"]), (0.02, 0.02))

    def test_auto_reads_its_rules(self):
        from src.dial import step_for
        rules = {**starting_rules(), "auto_target": 64.0, "auto_per_creatures": 8.0, "auto_max_nudges": 4.0}  # a small world's alpha
        self.assertEqual(step_for(72, 0.0, 0.0, 0, rules), 1)  # 8 above the target of 64: one nudge harder
        self.assertEqual(step_for(72, 0.0, 0.0, 0, {**rules, "auto_target": 72.0}), 0)
        self.assertEqual(step_for(72, 0.0, 0.0, 0, {**rules, "auto_per_creatures": 4.0}), 2)
        self.assertEqual(step_for(80, 1.0, 0.0, 0, {**rules, "auto_max_nudges": 2.0}), 2)

    def test_the_world_reads_its_rules(self):
        w = make_world()
        c = add(w, 10, 10)
        w.rules.update(eat_miss=1.0)  # a cost: the world's knob
        before = c.energy
        c.apply_action(("EAT", None), w)  # nothing within reach
        self.assertAlmostEqual(before - c.energy, 1.0 + LIVING)
        w.rules["cruise_speed"] = 0.5
        self.assertAlmostEqual(c.velocity, 0.5)  # a speed reaches everyone at once


class TestCostTops(unittest.TestCase):
    def test_a_cost_is_checked_against_its_worlds_top(self):  # the owner, 2026-12-03: a reload keeps its costs
        self.assertIsNotNone(check({**starting_rules(), "cost.eat_miss.top": 0.1}, "eat_miss", 0.3))
        self.assertIsNone(check({**starting_rules(), "cost.eat_miss.top": 0.441}, "eat_miss", 0.3))


if __name__ == "__main__":
    unittest.main()
