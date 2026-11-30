"""A brain with memory (the owner, 2026-11-30: "I want to check it with GRU and see what it does"): a notebook of
`memory_cells` numbers carried from step to step through a GRU, learned by PPO replaying each stretch in order."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

import src.learner as L
from src.brain import N_SENSES
from src.dial import Dial
from src.learner import LEARNING_RATE, Learner, NetWeights
from src.rules import HAND_MADE, ROOM_SLOTS, STUDY_GENES, starting_rules
from tests.helpers import make_world, populate

CELLS = 32
STUDY = {gene: HAND_MADE[gene] for gene in STUDY_GENES}


def remembering(slots=1, seed=0, room=0):
    """A learner of brains with a notebook of 32, each slot a random brain (and `room` free slots for babies)."""
    learner = Learner(slots + room, seed, memory=CELLS)
    rng = np.random.default_rng(seed)
    for _ in range(slots):
        learner.allocate(NetWeights.random(rng, memory=CELLS), LEARNING_RATE)
    return learner


def tensors(weights: NetWeights):
    """One brain's weights as the learner's maths take them: a batch of one."""
    return {name: tf.constant(getattr(weights, name)[None], tf.float32) for name in L.shapes(weights.gn.shape[0])}


def odds(weights: NetWeights, senses: np.ndarray, notebook):
    """Its choice odds for `senses` [T, inputs] with the notebook it reads at each step [T, cells] (None: none)."""
    x = tf.constant(senses[None], tf.float32)
    size = tf.constant(weights.size[None], tf.float32)
    ones = tf.ones((1, len(senses)))
    read = None if notebook is None else tf.constant(notebook[None], tf.float32)
    logits = L._heads(tensors(weights), x, ones, tf.zeros((1, len(senses))), size, read)[0]
    return tf.nn.softmax(logits).numpy()[0]


def wander(learner, slot, steps, seed=3):
    """`steps` steps of life, each with its own senses."""
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        learner.act([slot], rng.uniform(-1.0, 1.0, (1, N_SENSES)), attacks_on=True)
        learner.record(slot, float(rng.normal()), False)


class TestTheNotebook(unittest.TestCase):
    def test_it_changes_from_step_to_step_and_steers_the_choice(self):
        learner = remembering()
        self.assertFalse(learner.notebook(0).any())  # a newborn's notebook is empty
        senses = np.full((1, N_SENSES), 0.5)
        learner.act([0], senses, attacks_on=True)
        first = learner.notebook(0).copy()
        learner.act([0], senses, attacks_on=True)
        self.assertTrue(first.any())
        self.assertFalse(np.allclose(first, learner.notebook(0)))
        weights = learner.current(0)
        empty, written = odds(weights, senses, np.zeros((1, CELLS))), odds(weights, senses, first[None])
        self.assertFalse(np.allclose(empty, written, atol=1e-6))  # the same senses, two notebooks, two odds

    def test_without_memory_there_is_no_notebook(self):
        learner = Learner(1, 0)
        weights = NetWeights.random(np.random.default_rng(0))
        for name in ("gx", "gn", "gb", "wn"):
            self.assertEqual(getattr(weights, name).size, 0)
        learner.allocate(weights, LEARNING_RATE)
        learner.act([0], np.full((1, N_SENSES), 0.5), attacks_on=True)
        self.assertEqual(learner.notebook(0).size, 0)

    def test_a_brain_of_no_memory_draws_its_dice_as_before(self):  # the world's dice go on as they did
        mine, before = np.random.default_rng(4), np.random.default_rng(4)
        NetWeights.random(mine).mutate(mine, 0.5, 0.1)
        for name, scale in (("w1", 1.0 / np.sqrt(L.N_IN)), ("w2", 1.0 / np.sqrt(L.ROOM)), ("w3", 1.0 / np.sqrt(L.ROOM)),
                            ("wc", 0.01), ("wm", 0.01), ("wh", 1.0 / np.sqrt(L.N_IN)), ("wv", 1.0 / np.sqrt(L.N_CRITIC))):
            before.normal(0.0, scale, L.SHAPES[name])  # a random brain's dice, as before
        for shape in L.SHAPES.values():  # its mutation's: each part's in the same order
            before.random(shape)
            before.normal(0.0, 0.1, shape)
        self.assertEqual(mine.random(), before.random())

    def test_a_stretch_replayed_in_order_gives_the_odds_recorded(self):
        learner = remembering()
        wander(learner, 0, 65)
        batch = learner.take_batch()
        steps, weights = batch["steps"], learner.current(0)
        p = tensors(weights)
        x = tf.constant(steps["obs"], tf.float32)
        read = L.remembered(p, x, tf.constant(steps["memory"], tf.float32))
        logits, mean, log_std, _ = L._heads(p, x, tf.constant(steps["attacks"], tf.float32),
                                            tf.constant(steps["calls"], tf.float32),
                                            tf.constant(weights.size[None], tf.float32), read)
        logp = L._log_prob(logits, mean, log_std, tf.constant(steps["choice"], tf.int32),
                           tf.constant(steps["move"], tf.float32)).numpy()
        np.testing.assert_allclose(logp, steps["logp"], atol=1e-4)

    def test_training_teaches_the_notebook(self):
        learner = remembering()
        before = learner.current(0)
        wander(learner, 0, 65)
        self.assertEqual(learner.update(), 1)
        after = learner.current(0)
        for name in ("gx", "gn", "wn"):
            self.assertFalse(np.array_equal(getattr(before, name), getattr(after, name)), name)


class TestTrainingApart(unittest.TestCase):
    def test_its_worker_trains_the_notebook_and_a_save_keeps_the_notebooks_written_here(self):
        from src.learner_process import LearnerApart
        from tests.test_learner_apart import wait_for
        learner = LearnerApart(2, 0, memory=CELLS)
        self.addCleanup(learner.close)
        learner.allocate(NetWeights.random(np.random.default_rng(0), memory=CELLS), LEARNING_RATE)
        before = learner.current(0).gx.copy()
        wander(learner, 0, 65)
        self.assertEqual(learner.update(), 1)
        self.assertTrue(wait_for(lambda: learner.update() >= 0 and not np.array_equal(learner.current(0).gx, before)))
        state = learner.state()
        np.testing.assert_array_equal(state["memory"][0], learner.notebook(0))
        self.assertTrue(state["memory"][0].any())


class TestBabiesAndNewcomers(unittest.TestCase):
    def test_a_baby_starts_with_an_empty_notebook_and_its_parents_gru(self):
        learner = remembering(room=1)
        wander(learner, 0, 10)
        self.assertTrue(learner.notebook(0).any())
        rules = {**starting_rules(), "memory_cells": float(CELLS)}
        baby = learner.baby(0, np.random.default_rng(1), LEARNING_RATE, "learned", [], None, rules, STUDY)
        self.assertFalse(learner.notebook(baby).any())
        for name in ("gx", "gn", "gb", "wn"):
            np.testing.assert_array_equal(getattr(learner.current(baby), name), getattr(learner.current(0), name))

    def test_a_babys_changed_weights_include_its_gru(self):
        learner = remembering(room=1)
        rules = {**starting_rules(), "memory_cells": float(CELLS), "gene.weights.share": 1.0}
        baby = learner.baby(0, np.random.default_rng(1), LEARNING_RATE, "learned", ["weights"], None, rules, STUDY)
        self.assertFalse(np.array_equal(learner.current(baby).gx, learner.current(0).gx))

    def test_a_newcomer_has_a_random_gru_and_an_empty_notebook(self):
        learner = Learner(2, 0, memory=CELLS)
        slot = learner.newcomer(np.random.default_rng(2), LEARNING_RATE, [32], 0.5, STUDY)
        self.assertTrue(learner.current(slot).gx.any())
        self.assertFalse(learner.notebook(slot).any())

    def test_a_new_neuron_hears_nothing_from_the_notebook(self):
        weights = NetWeights.random(np.random.default_rng(0), neurons=8, memory=CELLS).with_neuron(0, True)
        self.assertFalse(weights.wn[:, 8].any())


class TestSaves(unittest.TestCase):
    def test_a_save_keeps_the_gru_and_the_notebooks(self):
        from src.saves import load_world, save_world
        learner = Learner(ROOM_SLOTS, 0, memory=CELLS)
        world = make_world(learner=learner, species="learner", seed=1)
        world.rules["memory_cells"] = float(CELLS)
        populate(world, 4)
        wander(learner, world.creatures[0].slot, 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.npz"
            save_world(path, world, Dial(), {})
            loaded, _, _ = load_world(path, learner_seed=0)
        before, after = learner.state(), loaded.learner.state()
        self.assertIn("params.gx", before)
        self.assertTrue(before["memory"].any())
        for key in before:
            np.testing.assert_array_equal(before[key], after[key], err_msg=key)

    def test_a_world_of_before_loads_with_no_memory(self):
        from src.saves import LEARNER, load_world, save_world
        learner = Learner(ROOM_SLOTS, 0)
        world = make_world(learner=learner, species="learner", seed=1)
        populate(world, 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.npz"
            save_world(path, world, Dial(), {})
            with np.load(path) as data:
                arrays = {name: data[name] for name in data.files
                          if not any(name.startswith(f"{LEARNER}{kind}.{part}") for kind in ("params", "m", "v", "inborn")
                                     for part in ("gx", "gn", "gb", "wn")) and name != f"{LEARNER}memory"}
            np.savez_compressed(path, **arrays)
            loaded, _, _ = load_world(path, learner_seed=0)
        self.assertEqual(loaded.learner.notebook(world.creatures[0].slot).size, 0)
        self.assertEqual(loaded.rules["memory_cells"], 0.0)


class TestOnTheLivePage(unittest.TestCase):  # the owner, 2026-11-30: "add something about memory here?"
    def test_a_world_with_memory_shows_its_cells_and_how_much_its_notebooks_are_used(self):
        from src.evolve import world_now
        learner = Learner(8, 0, memory=CELLS)
        world = make_world(learner=learner, species="learner", seed=1)
        world.rules["memory_cells"] = float(CELLS)
        populate(world, 4)
        slots = [c.slot for c in world.creatures]
        for _ in range(3):
            learner.act(slots, np.full((len(slots), N_SENSES), 0.5), attacks_on=True, learning=False)
        memory = world_now(world)["memory"]
        self.assertEqual(memory["cells"], CELLS)
        low, average, high = memory["in_use"]
        self.assertTrue(0.0 < low <= average <= high <= 1.0)

    def test_a_world_without_memory_shows_none(self):
        from src.evolve import world_now
        world = make_world(learner=Learner(8, 0), species="learner", seed=1)
        populate(world, 4)
        self.assertEqual(world_now(world)["memory"], {"cells": 0, "in_use": None})

    def test_the_tiles_are_in_the_brain_group(self):
        page = (Path(__file__).resolve().parent.parent / "src" / "viewer.html").read_text(encoding="utf-8")
        brain = page.split('["Brain", [', 1)[1].split("]]],", 1)[0] + "]"
        self.assertIn('["memory", "Memory"]', brain)
        self.assertIn('["notebook", "Notebook in use"]', brain)
        self.assertIn("now.memory", page)

    def test_the_gene_charts_draw_genes_only(self):  # the memory tiles are not genes: no empty panel for them
        page = (Path(__file__).resolve().parent.parent / "src" / "viewer.html").read_text(encoding="utf-8")
        self.assertIn('const NOT_GENES = new Set(["memory", "notebook"]);', page)
        self.assertEqual(page.count('name === "Genes")'), 1)  # only GENE_GROUPS looks the group up
        for place in ("async function drawGeneCharts(", "function geneCategory(", "async function drawSpeciesHistory(",
                      "function speciesStats("):
            body = page.split(place, 1)[1].split("\n}\n", 1)[0]
            self.assertIn("GENE_GROUPS", body, place)


class TestTheKind(unittest.TestCase):
    def test_learning_animals_with_memory_start_with_a_notebook(self):
        from src import evolve
        from tests.helpers import small_world
        with small_world(), tempfile.TemporaryDirectory() as tmp:
            args = evolve.parse_args(["--species", "memory", "--seed", "1", "--steps", "10", "--out", tmp])
            world, _ = evolve._new_world(args, {})
        self.assertEqual(args.kind, "memory")
        self.assertEqual(world.rules["memory_cells"], float(CELLS))
        self.assertEqual(world.learner.notebook(world.creatures[0].slot).shape, (CELLS,))

    def test_a_running_world_keeps_its_memory(self):
        world = make_world()
        world.change_rules({"memory_cells": 32.0})
        self.assertEqual(world.rules["memory_cells"], 0.0)

    def test_the_kind_is_on_start_a_world(self):
        page = (Path(__file__).resolve().parent.parent / "src" / "viewer.html").read_text(encoding="utf-8")
        self.assertIn('<option value="memory">learning animals with memory</option>', page)
        self.assertIn('memory: "', page)  # its words in the legend
        self.assertIn('["memory", "with memory"]', page)  # the History's Animals filter


if __name__ == "__main__":
    unittest.main()
