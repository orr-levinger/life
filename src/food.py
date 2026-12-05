# src/food.py

from typing import Optional, Tuple
import math

import numpy as np


RADIUS_PER_ENERGY = 0.01  # a food's radius by the energy it was made with


class Food:
    """
    Represents a food item in the world that creatures can eat.

    Food can be either:
    1. Spawned by the environment (with infinite duration)
    2. Created from a creature's corpse (with duration proportional to the creature's size)

    Food has energy that decreases as creatures eat it. Each "bite" reduces
    energy by 1 and increases the creature's energy by 1.

    Food has a physical radius for collision detection in continuous space.
    Size is based on energy (size = energy).
    """

    def __init__(self, p: np.ndarray, remaining_duration: int, energy: float, fruit: bool = False,
                 meat: bool = False, algae: bool = False, critter: Optional[str] = None, treetop: bool = False,
                 seed: bool = False):
        """
        Initialize a new Food object.

        Args:
            p: where the food lies, a point on the planet (a unit vector)
            remaining_duration: Number of world steps this food persists before disappearing
                               -1 means it never expires (infinite lifespan)
            energy: How much energy this food contains (also determines size)
        """
        self.p = np.asarray(p, dtype=float)  # where it lies: a point on the planet (a unit vector)
        self.energy = energy
        self.fruit = fruit  # dropped by a tree (it looks different; a plant all the same)
        self.meat = meat  # a corpse: it feeds by the eater's diet, plants by the rest
        self.algae = algae  # grown by an algae bed, in the water (a plant all the same)
        self.treetop = treetop  # high in a tree's crown: only a large body reaches it (a plant; 2026-12-05)
        self.seed = seed  # in the cracks beside a rock: only a small body reaches it (a plant; 2026-12-05)
        self.critter = critter  # a small animal on the move ("land" or "water", src/critters.py); None once caught
        self.heading: Optional[np.ndarray] = None  # the way a small animal goes (flat to the ground)
        self.key: Optional[int] = None  # a small animal's own number: the page glides it by it
        self.full = energy  # the energy it was made with

        self.radius = RADIUS_PER_ENERGY * self.energy  # as made: it keeps this radius as it is eaten

        self.remaining_duration = remaining_duration

    @property
    def kind(self) -> str:
        """What it is, for a species' diet: a small animal on the move (crickets, plankton), a corpse (meat; a caught
        small animal too), fruit, algae, or grass."""
        return {"land": "crickets", "water": "plankton"}.get(self.critter or "") or (
            "meat" if self.meat else "fruit" if self.fruit else "algae" if self.algae else "treetop" if self.treetop
            else "seeds" if self.seed else "grass")

    @property
    def left(self) -> float:
        """The share of its energy left, against what it was made with."""
        return self.energy / self.full if self.full > 0 else 0.0

    def decay(self) -> None:
        """
        Reduce the remaining duration by 1 if it's positive.
        """
        if self.remaining_duration > 0:
            self.remaining_duration -= 1

    def is_expired(self) -> bool:
        """
        Check if this food has expired and should be removed.

        Returns:
            True if remaining_duration is 0, False otherwise
        """
        return self.remaining_duration == 0

    def is_overlapping(self, other_x: float, other_y: float, other_radius: float) -> bool:
        """
        Check if this food overlaps with another object (like a creature).

        Args:
            other_x: x-coordinate of the other object
            other_y: y-coordinate of the other object
            other_radius: radius of the other object

        Returns:
            True if the distance between centers is less than or equal to the sum of radii
        """
        # Calculate distance between centers
        dx = self.x - other_x
        dy = self.y - other_y
        distance = math.sqrt(dx*dx + dy*dy)

        # Check if distance is less than or equal to sum of radii
        return distance <= (self.radius + other_radius)

    def distance_to(self, other_x: float, other_y: float) -> float:
        """
        Calculate the distance from this food to another point.

        Args:
            other_x: x-coordinate of the other point
            other_y: y-coordinate of the other point

        Returns:
            Euclidean distance between this food and the point
        """
        dx = self.x - other_x
        dy = self.y - other_y
        return math.sqrt(dx*dx + dy*dy)

    def __repr__(self) -> str:
        """
        String representation of the Food object.
        """
        duration_str = "∞" if self.remaining_duration == -1 else str(self.remaining_duration)
        return f"<Food x={self.x:.2f} y={self.y:.2f} energy={self.energy:.2f} radius={self.radius:.2f} duration={duration_str}>"
