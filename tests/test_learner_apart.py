"""Training in its own process (the owner, 2026-11-30: "do the learning and training ... in another process so we can
parallelize it"): the learner's update in two halves, generations so late weights never land on a newer creature."""
import unittest
from pathlib import Path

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


def wait_for(check, seconds=60.0):
    """Asks `check()` until it is true (the worker trains while the world goes on), at most `seconds`."""
    import time
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return True
        time.sleep(0.2)
    return False


class TestTheLearnerApart(unittest.TestCase):
    """The worker is a real process: each test starts one (TensorFlow loads in it) and ends it."""

    def apart(self, slots=3):
        from src.learner_process import LearnerApart
        learner = LearnerApart(slots, 0)
        self.addCleanup(learner.close)
        rng = np.random.default_rng(5)
        for _ in range(slots):
            learner.allocate(NetWeights.random(rng), LEARNING_RATE)
        return learner

    def test_it_trains_in_its_worker_and_the_world_never_waits(self):
        import time
        learner = self.apart()
        before = weights(learner, 0)
        for slot in range(3):
            live(learner, slot, 65)
        started = time.perf_counter()
        self.assertEqual(learner.update(), 3)  # three stretches sent
        self.assertLess(time.perf_counter() - started, 1.0)  # it does not wait for the training
        self.assertTrue(wait_for(lambda: learner.update() >= 0 and not np.array_equal(weights(learner, 0)[0], before[0])))

    def test_births_deaths_and_edits_reach_the_worker(self):
        learner = self.apart()
        learner.set_gene(1, "curiosity", 0.03)
        learner.set_lr(1, 0.002)
        learner.release(2)
        state = learner.state()  # waits for the worker's
        self.assertAlmostEqual(state["gene.curiosity"][1], 0.03)
        self.assertAlmostEqual(state["lr"][1], 0.002)
        self.assertTrue(state["free"][2])

    def test_late_weights_of_a_dead_creature_are_dropped(self):
        learner = self.apart()
        for slot in range(3):
            live(learner, slot, 65)
        learner.update()  # sent
        learner.release(2)
        learner.allocate(NetWeights.random(np.random.default_rng(8)), LEARNING_RATE)  # slot 2: a newborn
        newborn = weights(learner, 2)
        learner.state()  # every training before it has come back by now
        for a, b in zip(weights(learner, 2), newborn):
            np.testing.assert_array_equal(a, b)

    def test_a_save_is_whole_and_goes_on(self):
        from src.learner_process import LearnerApart
        learner = self.apart()
        for slot in range(3):
            live(learner, slot, 65)
        learner.update()
        state = learner.state()
        for slot in range(3):  # the world's copy has every trained weight the save holds
            np.testing.assert_array_equal(weights(learner, slot)[0], state["params.w1"][slot])
        again = LearnerApart(3, 0)
        self.addCleanup(again.close)
        again.load_state(state)
        np.testing.assert_array_equal(again.state()["params.w1"], state["params.w1"])

    def test_the_cores_split_half_each(self):  # the owner, 2026-11-30: "Split the cores"
        from src.learner_process import core_split
        self.assertEqual([core_split(n) for n in (4, 1, 10, 3)], [(2, 2), (1, 1), (5, 5), (2, 1)])
        source = (Path(__file__).resolve().parent.parent / "src" / "learner_process.py").read_text(encoding="utf-8")
        self.assertIn("set_intra_op_parallelism_threads", source)  # each process uses only its share

    def test_the_worker_ends_with_the_world(self):
        from src.learner_process import LearnerApart
        learner = LearnerApart(2, 0)
        learner.close()
        self.assertFalse(learner.worker_alive())


if __name__ == "__main__":
    unittest.main()
