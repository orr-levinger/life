"""Treetop fruit for large bodies, seeds for small ones (the owner, 2026-12-05: "make sure we have all the necessary
things" to help every type; the map: large → treetop fruit, small → seeds, "Yes")."""
import unittest
from dataclasses import replace

from src.food import Food
from src.senses import sense
from src.settings import START
from src.sphere import arc
from src.terrain import Obstacle, Terrain
from tests.helpers import add, at, cap, make_world, tree

GROWING = replace(START, max_food=0, food_per_step=0.0, max_critters=0, max_plankton=0, fruit_rate=1.0, max_fruit=8.0)


def kinds(world, kind):
    return [f for f in world.foods if f.kind == kind]


class TestTheyGrow(unittest.TestCase):
    def test_trees_drop_treetop_fruit_up_to_its_share(self):
        w = make_world(GROWING)
        w.terrain = Terrain([], [tree(10, 10, 1.5)], w.radius)
        for _ in range(60):
            w.spawn_food()
        self.assertEqual(len(kinds(w, "treetop")), 2)  # a quarter of fruit at most (8)
        w.helps["treetop"] = 2.0
        for _ in range(60):
            w.spawn_food()
        self.assertEqual(len(kinds(w, "treetop")), 4)  # × its help
        self.assertTrue(all(float(arc(f.p, at(10, 10), w.radius)) <= 1.5 for f in kinds(w, "treetop")))  # in the crown

    def test_rocks_grow_seeds_beside_them(self):
        w = make_world(GROWING)
        w.terrain = Terrain([Obstacle("rock", (cap(10, 10, 1.0),))], [], w.radius)
        for _ in range(60):
            w.spawn_food()
        seeds = kinds(w, "seeds")
        self.assertEqual(len(seeds), 2)
        for f in seeds:
            self.assertFalse(w.terrain.blocked(f.p, f.radius))  # beside the rock, not in it
            self.assertLess(float(arc(f.p, at(10, 10), w.radius)), 2.0)

    def test_they_are_plants_named_by_their_kind(self):
        self.assertEqual(Food(at(1, 1), -1, 5.0, treetop=True).kind, "treetop")
        self.assertEqual(Food(at(1, 1), -1, 5.0, seed=True).kind, "seeds")


class TestOnlyTheRightBodyReaches(unittest.TestCase):
    def world_with(self, size, high):
        """A creature of `size` with treetop fruit (high) or seeds right in front of it and grass further on."""
        w = make_world()
        me = add(w, 10, 10, size=size)
        w.foods.append(Food(at(10.5, 10), -1, 10.0, treetop=high, seed=not high))
        w.foods.append(Food(at(12, 10), -1, 10.0))
        return w, me

    def test_a_small_body_neither_sees_nor_eats_treetop_fruit(self):
        w, me = self.world_with(1.0, high=True)
        self.assertEqual(sense(me, w).food.kind, "grass")  # the treetop fruit is out of its reach and its notice
        me._eat(w.foods[0], w)
        self.assertEqual(me.last_action, "EAT_MISS")

    def test_a_large_body_sees_and_eats_it(self):
        w, me = self.world_with(7.0, high=True)
        self.assertEqual(sense(me, w).food.kind, "treetop")
        me.grass_gut = 0.5
        before = me.energy
        me._eat(w.foods[0], w)
        self.assertEqual(me.last_action, "EAT")
        self.assertGreater(me.energy, before)  # a plant: its grass gut takes it

    def test_seeds_the_other_way_round(self):
        w, me = self.world_with(1.0, high=False)
        self.assertEqual(sense(me, w).food.kind, "seeds")
        w, me = self.world_with(7.0, high=False)
        self.assertEqual(sense(me, w).food.kind, "grass")
        me._eat(w.foods[0], w)
        self.assertEqual(me.last_action, "EAT_MISS")


if __name__ == "__main__":
    unittest.main()
