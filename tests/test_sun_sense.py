"""A sense for the sun (the owner, 2026-11-29: "the creatures should feel the is there a sun or no sun"; "yes lets add
this sensor")."""
import unittest

import numpy as np

from src.brain import N_SENSES, Brain
from src.senses import SUN_AT, sense
from tests.helpers import add, make_world


class TestTheSunSense(unittest.TestCase):
    def test_lit_and_dark(self):
        w = make_world()
        lit, dark = add(w, 10, 10), add(w, 20, 10)
        lit.p = np.array([1.0, 0.0, 0.0])  # the sun stands over (1, 0, 0) at step 0
        dark.p = np.array([-1.0, 0.0, 0.0])
        self.assertEqual(sense(lit, w).vector[SUN_AT], 1.0)
        self.assertEqual(sense(dark, w).vector[SUN_AT], 0.0)

    def test_one_more_input(self):
        self.assertEqual((N_SENSES, SUN_AT), (201, 200))

    def test_an_instinct_brain_of_before_loads(self):
        old = Brain.random(np.random.default_rng(1))
        before = Brain(old.w1[:200], old.b1, old.w2, old.b2)  # 200 inputs, as saved before
        self.assertEqual(before.w1.shape, (201, Brain.N_HIDDEN))
        np.testing.assert_array_equal(before.w1[200], np.zeros(Brain.N_HIDDEN))  # the sun weighs nothing at first

    def test_a_learner_of_before_loads(self):
        from src.learner import Learner
        learner = Learner(2, 0)
        state = learner.state()
        for name in ("params.w1", "m.w1", "v.w1", "inborn.w1", "params.wh", "m.wh", "v.wh", "inborn.wh"):
            state[name] = state[name][:, :200]  # 200 senses, as saved before
        fresh = Learner(2, 0)
        fresh.load_state(state)
        self.assertEqual(fresh._params["w1"].shape[1], 201)


if __name__ == "__main__":
    unittest.main()
