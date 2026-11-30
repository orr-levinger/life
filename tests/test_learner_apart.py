"""Training in its own process (the owner, 2026-11-30: "do the learning and training ... in another process so we can
parallelize it"): the learner's update in two halves, generations so late weights never land on a newer creature."""
import unittest

import numpy as np

from src.learner import LEARNING_RATE, Learner, NetWeights
from tests.test_learner import live


def lived(seed=0, slots=3):
    """A learner whose slots each lived a full stretch (the same dice in both copies)."""
    learner = Learner(slots, seed)
    rng = np.random.default_rng(5)
    for _ in range(slots):
        learner.allocate(NetWeights.random(rng), LEARNING_RATE)
    for slot in range(slots):
        live(learner, slot, 65)
    return learner


def weights(learner, slot):
    w = learner.current(slot)
    return [w.w1.copy(), w.wc.copy(), w.wv.copy()]


class TestTheTwoHalves(unittest.TestCase):
    def test_update_is_train_of_take_batch(self):
        one, two = lived(), lived()
        one.update()
        batch = two.take_batch()
        two.train(batch)
        for slot in range(3):
            for a, b in zip(weights(one, slot), weights(two, slot)):
                np.testing.assert_array_equal(a, b)

    def test_nothing_full_nothing_taken(self):
        self.assertIsNone(Learner(2, 0).take_batch())


class TestGenerations(unittest.TestCase):
    def test_a_new_creature_in_a_slot_is_a_new_generation(self):
        learner = Learner(2, 0)
        slot = learner.allocate(NetWeights.random(np.random.default_rng(1)), LEARNING_RATE)
        first = learner.generation(slot)
        learner.release(slot)
        self.assertEqual(learner.allocate(NetWeights.random(np.random.default_rng(2)), LEARNING_RATE), slot)
        self.assertEqual(learner.generation(slot), first + 1)

    def test_trained_weights_land_only_on_their_generation(self):
        trainer, world = lived(), lived()
        batch = trainer.take_batch()
        world.take_batch()  # the world's copy sent its stretches (and keeps its own weights until the trained come back)
        trainer.train(batch)
        sent = trainer.weights_of(batch["slots"])
        world.release(1)
        world.allocate(NetWeights.random(np.random.default_rng(9)), LEARNING_RATE)  # slot 1: a newborn, a new generation
        newborn = weights(world, 1)
        world.take_weights(batch["slots"], batch["generations"], sent)
        for a, b in zip(weights(world, 0), weights(trainer, 0)):
            np.testing.assert_array_equal(a, b)  # slot 0: its trained weights
        for a, b in zip(weights(world, 1), newborn):
            np.testing.assert_array_equal(a, b)  # slot 1: the late weights of the dead one are refused

    def test_a_batch_of_a_dead_creature_is_not_trained(self):
        learner = lived()
        batch = learner.take_batch()
        learner.release(2)
        learner.allocate(NetWeights.random(np.random.default_rng(4)), LEARNING_RATE)
        newborn = weights(learner, 2)
        trained = learner.train(batch)
        self.assertEqual(trained, [0, 1])
        for a, b in zip(weights(learner, 2), newborn):
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
