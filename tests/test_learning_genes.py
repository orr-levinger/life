"""Learning genes (the owner, 2026-11-29: "Let's make as many of those param genes, but only if it's not making learning
steps slower"): patience, credit, caution, curiosity and passes are each creature's own, inherited and mutated."""
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.dial import Dial
from src.learner import LEARNING_RATE, Learner, NetWeights
from src.rules import HAND_MADE, ROOM_SLOTS, STUDY_GENES, check_genes, starting_rules
from src.saves import load_world, save_world
from tests.helpers import add, make_world, populate
from tests.test_learner import live

RANGES = {"patience": (0.9, 0.999, 0.95, 0.995, 0.99), "credit": (0.8, 1.0, 0.9, 0.98, 0.95),
          "caution": (0.05, 0.3, 0.1, 0.3, 0.2), "curiosity": (0.0, 0.05, 0.002, 0.02, 0.01),
          "passes": (1.0, 4.0, 2.0, 4.0, 4.0)}  # lowest, highest, a newcomer's, one made by hand (today's rules)


def learner_world(seed=0):
    learner = Learner(ROOM_SLOTS, seed)
    return make_world(learner=learner, species="learner", seed=seed), learner


class TestTheGenes(unittest.TestCase):
    def test_their_ranges(self):
        rules = starting_rules()
        self.assertEqual(STUDY_GENES, tuple(RANGES))
        for gene, (low, high, new_low, new_high, hand) in RANGES.items():
            self.assertEqual([rules[f"gene.{gene}.{part}"] for part in ("low", "high", "new_low", "new_high")],
                             [low, high, new_low, new_high], gene)
            self.assertEqual(HAND_MADE[gene], hand, gene)

    def test_the_rules_they_replace_are_gone(self):
        rules = starting_rules()
        for name in ("learn_discount", "learn_credit", "learn_clip", "learn_explore", "learn_passes"):
            self.assertNotIn(name, rules)
        for name in ("learn_rollout", "learn_guess", "learn_spread"):
            self.assertIn(name, rules)  # these stay the world's

    def test_a_newcomer_draws_each(self):
        w, learner = learner_world()
        newcomers = [w.add_newcomer() for _ in range(30)]
        for gene, (_, _, new_low, new_high, _) in RANGES.items():
            values = [learner.gene(c.slot, gene) for c in newcomers]
            self.assertGreater(len(set(values)), 1, gene)
            self.assertTrue(all(new_low <= v <= new_high for v in values), (gene, values))
        self.assertTrue(all(float(v).is_integer() for v in (learner.gene(c.slot, "passes") for c in newcomers)))

    def test_a_baby_copies_them_and_a_changed_one_stays_in_its_limits(self):
        w, learner = learner_world()
        populate(w, 1)
        parent = w.creatures[0]
        parent.energy = parent.max_energy
        parent.mutations = 0  # copies every gene exactly
        w._birth(parent)
        baby = w.creatures[-1]
        for gene in STUDY_GENES:
            self.assertEqual(learner.gene(baby.slot, gene), learner.gene(parent.slot, gene), gene)
        parent.mutations, parent.mutation_size = 99, 0.2  # every gene changes
        passes = set()
        for _ in range(20):
            parent.energy = parent.max_energy
            w._birth(parent)
            baby = w.creatures[-1]
            for gene, (low, high, _, _, _) in RANGES.items():
                self.assertTrue(low <= learner.gene(baby.slot, gene) <= high, gene)
            passes.add(learner.gene(baby.slot, "passes") - learner.gene(parent.slot, "passes"))
        self.assertTrue(passes <= {-1.0, 0.0, 1.0} and passes & {-1.0, 1.0}, passes)  # one more or one fewer

    def test_the_owner_sets_them_and_passes_stays_within_four(self):
        w, learner = learner_world()
        slot = learner.allocate(NetWeights.random(w.np_rng), LEARNING_RATE)
        c = add(w, 10, 10, policy="learner", slot=slot)
        w.edit_genes(c.id, {"patience": 0.95, "curiosity": 0.0, "passes": 2})
        self.assertEqual([learner.gene(slot, g) for g in ("patience", "curiosity", "passes")], [0.95, 0.0, 2.0])
        self.assertIsNotNone(check_genes(w.rules, {"passes": 5}))
        self.assertIsNone(check_genes(w.rules, {"passes": 4}))


class TestEachLearnsByItsOwn(unittest.TestCase):
    def twins(self, a, b):
        """Two slots with the same network and the same life, each with its own genes; their weights after one update."""
        learner = Learner(2, 0)
        weights = NetWeights.random(np.random.default_rng(3))
        slots = [learner.allocate(weights, LEARNING_RATE, genes) for genes in (a, b)]
        for slot in slots:
            learner._gen.reset_from_seed(5)  # the same dice for both lives
            live(learner, slot, 65)
        learner.update()
        return learner, [learner.current(slot) for slot in slots]

    def test_alike_in_all_they_learn_the_same(self):
        _, (one, two) = self.twins({}, {})
        for name in ("w1", "wc", "wv"):
            np.testing.assert_array_equal(getattr(one, name), getattr(two, name))

    def test_curiosity_alone_makes_them_learn_differently(self):
        _, (one, two) = self.twins({"curiosity": 0.0}, {"curiosity": 0.05})
        self.assertFalse(np.array_equal(one.wc, two.wc))

    def test_each_goes_over_its_steps_its_own_number_of_times(self):
        learner, _ = self.twins({"passes": 1}, {"passes": 4})
        self.assertEqual(list(learner._t[:2]), [1, 4])  # Adam steps: one for each pass


class TestSeenEverywhere(unittest.TestCase):
    def test_a_save_keeps_them(self):
        w, learner = learner_world(1)
        populate(w, 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, w, Dial(), {})
            loaded, _, _ = load_world(path, learner_seed=0)
        for c in w.creatures:
            for gene in STUDY_GENES:
                self.assertEqual(loaded.learner.gene(c.slot, gene), learner.gene(c.slot, gene), gene)

    def test_a_save_of_before_gets_its_rules_values(self):
        w, learner = learner_world(2)
        populate(w, 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.npz"
            save_world(path, w, Dial(), {})
            with np.load(path) as data:
                arrays = {name: data[name] for name in data.files if not name.startswith("learner.gene.")}
            about = json.loads(str(arrays["about"]))
            about["rules"].update({"learn_discount": 0.97, "learn_credit": 0.9, "learn_clip": 0.25, "learn_explore": 0.02,
                                   "learn_passes": 3.0})
            for gene in STUDY_GENES:
                for part in ("low", "high", "new_low", "new_high"):
                    about["rules"].pop(f"gene.{gene}.{part}")
            arrays["about"] = np.array(json.dumps(about))
            np.savez_compressed(path, **arrays)
            loaded, _, _ = load_world(path, learner_seed=0)
        slot = loaded.creatures[0].slot
        self.assertEqual([loaded.learner.gene(slot, g) for g in STUDY_GENES], [0.97, 0.9, 0.25, 0.02, 3.0])
        self.assertNotIn("learn_discount", loaded.rules)
        self.assertEqual(loaded.rules["gene.passes.high"], 4.0)

    def test_the_views_carry_them(self):
        from src.evolve import _creature_view, world_now
        from src.species import typical
        w, learner = learner_world(3)
        populate(w, 3)
        for c in w.creatures:
            w.edit_genes(c.id, {"caution": 0.15})
        view = _creature_view(w.creatures[0], w)
        now = world_now(w)
        member = typical(w.creatures, w)
        for gene in STUDY_GENES:
            self.assertIn(gene, view)
            self.assertIn(gene, now["genes"])
            self.assertIn(gene, member)
        self.assertEqual(view["caution"], 0.15)
        self.assertEqual(now["genes"]["caution"], [0.15, 0.15, 0.15])
        self.assertAlmostEqual(member["caution"], 0.15)


if __name__ == "__main__":
    unittest.main()
