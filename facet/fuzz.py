"""Random programs, used to hunt for certificates that fail to check.

The point of this module is not to solve anything interesting.  It is to make
the claim "every answer comes with a proof, and the proof checks" a number a
reader can reproduce, on their machine, with one command:

    python run.py fuzz --count 500 --seed 7

Coefficients are small integers on purpose.  With exact arithmetic a large
coefficient is no harder than a small one, but small numbers keep the failures
readable when one turns up.
"""

from __future__ import annotations

import random
from typing import List

from .model import Model

SENSES = ("<=", ">=", "=")
LOWER = (None, 0, 0, 0, -2, 1)
UPPER = (None, None, None, 5, 4, 3)


def random_model(rng: random.Random, variables: int = 3, rows: int = 3) -> Model:
    """A linear program with no structure whatsoever -- which is the point."""
    model = Model("random", rng.choice(["min", "max"]))
    names: List[str] = []
    for index in range(variables):
        low = rng.choice(LOWER)
        high = rng.choice(UPPER)
        if low is not None and high is not None and low > high:
            high = low + rng.randint(1, 3)
        name = f"x{index}"
        model.var(name, low, high)
        names.append(name)

    for index in range(rows):
        coeffs = {}
        for name in names:
            if rng.random() < 0.7:
                coeffs[name] = rng.randint(-3, 3)
        if not coeffs:
            coeffs[rng.choice(names)] = 1
        model.row(f"r{index}", coeffs, rng.choice(SENSES), rng.randint(-3, 6))

    objective = {}
    for name in names:
        if rng.random() < 0.85:
            objective[name] = rng.randint(-4, 5)
    if not objective:
        objective[names[0]] = 1
    model.set_objective(objective, rng.choice([0, 0, 0, 3, -2]))
    return model


def random_integer_model(rng: random.Random, variables: int = 3, rows: int = 3) -> Model:
    """A small bounded integer program: the bounds keep branch and bound finite."""
    model = Model("random-mip", rng.choice(["min", "max"]))
    names: List[str] = []
    for index in range(variables):
        name = f"x{index}"
        model.var(name, 0, rng.randint(2, 6), integer=True)
        names.append(name)
    for index in range(rows):
        coeffs = {}
        for name in names:
            if rng.random() < 0.8:
                coeffs[name] = rng.randint(-3, 4)
        if not coeffs:
            coeffs[rng.choice(names)] = 1
        model.row(f"r{index}", coeffs, rng.choice(SENSES), rng.randint(-2, 12))
    objective = {}
    for name in names:
        if rng.random() < 0.9:
            objective[name] = rng.randint(-4, 6)
    if not objective:
        objective[names[0]] = 1
    model.set_objective(objective)
    return model


def build(rng: random.Random, integer: bool = False, variables: int = 3,
          rows: int = 3) -> Model:
    if integer:
        return random_integer_model(rng, variables, rows)
    return random_model(rng, variables, rows)


__all__ = ["build", "random_model", "random_integer_model"]
