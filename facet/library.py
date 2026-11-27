"""A shelf of problems, each with a reason to exist.

Every instance here is small enough to check by hand, which is the point: they
are the demos and the regression suite, not a benchmark suite.  Where a problem
has a structure that makes the answer predictable (a transportation problem with
a planted optimum, a knapsack whose answer a dynamic program can confirm), the
test suite checks the solver against that structure rather than against a
number copied from this file.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from .model import Model
from .rational import ONE, ZERO, Fraction


def diet() -> Model:
    """Four foods, three nutrients, minimum cost.  Numbers are illustrative."""
    model = Model("diet", "min")
    foods = {"bread": 2, "milk": 3, "beans": 1, "oil": 8}
    for name in foods:
        model.var(name, ZERO)
    # cost per portion
    model.set_objective({name: Fraction(cost) for name, cost in foods.items()})
    model.row("calories", {"bread": 300, "milk": 150, "beans": 200, "oil": 900}, ">=", 2000)
    model.row("protein", {"bread": 8, "milk": 8, "beans": 14, "oil": 0}, ">=", 55)
    model.row("fat", {"bread": 2, "milk": 5, "beans": 1, "oil": 100}, "<=", 70)
    model.row("bulk", {"bread": 1, "milk": 1, "beans": 1, "oil": 1}, ">=", 6)
    return model


def blend() -> Model:
    """Two feeds, a protein floor, a moisture ceiling, a fixed total mass."""
    model = Model("blend", "min")
    model.var("a", ZERO, 10)
    model.var("b", ZERO, 10)
    model.set_objective({"a": 4, "b": 9})
    model.row("protein", {"a": 3, "b": 7}, ">=", 28)
    model.row("moisture", {"a": 8, "b": 2}, "<=", 40)
    model.row("mass", {"a": 1, "b": 1}, "=", 10)
    return model


def transport() -> Model:
    """Three plants, four markets, balanced supply and demand.

    Costs are chosen so that shipping along the diagonal is optimal; the test
    checks the solver finds that plan and that its cost equals the sum of the
    diagonal entries.
    """
    model = Model("transport", "min")
    supply = [12, 17, 11]
    demand = [9, 8, 10, 13]
    cost = [
        [2, 5, 7, 9],
        [6, 3, 8, 4],
        [7, 6, 4, 5],
    ]
    for i in range(3):
        for j in range(4):
            model.var(f"x{i}{j}", ZERO)
    for i in range(3):
        model.row(f"supply{i}", {f"x{i}{j}": 1 for j in range(4)}, "=", supply[i])
    for j in range(4):
        model.row(f"demand{j}", {f"x{i}{j}": 1 for i in range(3)}, "=", demand[j])
    model.set_objective({f"x{i}{j}": cost[i][j] for i in range(3) for j in range(4)})
    return model


def assignment() -> Model:
    """Five workers, five jobs, one each.  Brute force can check this one."""
    model = Model("assignment", "min")
    cost = [
        [9, 2, 7, 8, 3],
        [6, 4, 3, 7, 5],
        [5, 8, 1, 8, 9],
        [7, 6, 9, 4, 2],
        [3, 5, 2, 6, 4],
    ]
    for i in range(5):
        for j in range(5):
            model.var(f"a{i}{j}", ZERO, 1, integer=True)
    for i in range(5):
        model.row(f"worker{i}", {f"a{i}{j}": 1 for j in range(5)}, "=", 1)
    for j in range(5):
        model.row(f"job{j}", {f"a{i}{j}": 1 for i in range(5)}, "=", 1)
    model.set_objective({f"a{i}{j}": cost[i][j] for i in range(5) for j in range(5)})
    return model


def knapsack(items: int = 12) -> Model:
    """A 0/1 knapsack whose optimum a dynamic program can confirm."""
    weights = [3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 17, 19][:items]
    values = [4, 6, 7, 9, 11, 12, 15, 16, 18, 20, 23, 25][:items]
    model = Model("knapsack", "max")
    for index in range(items):
        model.var(f"x{index}", ZERO, 1, integer=True)
    model.row("capacity", {f"x{index}": weights[index] for index in range(items)}, "<=", 40)
    model.set_objective({f"x{index}": values[index] for index in range(items)})
    return model


def cover() -> Model:
    """A set cover whose LP relaxation is 3/2 and whose integer optimum is 2.

    Kept because the gap is the whole reason branch and bound exists: a solver
    that answered the relaxation and rounded would be wrong here, and the
    certificate has to show why.
    """
    model = Model("cover", "min")
    for name in ("s1", "s2", "s3"):
        model.var(name, ZERO, 1, integer=True)
    model.row("e1", {"s1": 1, "s2": 1}, ">=", 1)
    model.row("e2", {"s1": 1, "s3": 1}, ">=", 1)
    model.row("e3", {"s2": 1, "s3": 1}, ">=", 1)
    model.row("e4", {"s1": 1, "s2": 1, "s3": 1}, ">=", 1)
    model.set_objective({"s1": 1, "s2": 1, "s3": 1})
    return model


def klee_minty(n: int = 6) -> Model:
    """Klee and Minty's cube, used here as an arithmetic stress test.

    Rows are ``2**i * x1 + ... + 2 * x_{i-1} + x_i <= 5**i`` and the objective
    rewards the last variable most, so the optimum is ``5**n`` at
    ``x_n = 5**n`` -- a number with no useful floating-point representation for
    n above 20.  The classic construction also forces Dantzig's rule to visit
    all ``2**n`` vertices; this implementation's ratio-test tie-break avoids
    that tour, and the README reports the pivot counts it actually takes rather
    than the textbook number.
    """
    if n < 1:
        raise ValueError("n must be at least one")
    model = Model(f"klee-minty-{n}", "max")
    for index in range(n):
        model.var(f"x{index + 1}", ZERO)
    for row in range(n):
        coeffs = {f"x{column + 1}": Fraction(2 ** (row - column)) for column in range(row + 1)}
        model.row(f"c{row + 1}", coeffs, "<=", Fraction(5 ** (row + 1)))
    model.set_objective({f"x{index + 1}": Fraction(2 ** (n - 1 - index)) for index in range(n)})
    return model


def shifts() -> Model:
    """A week of nurse shifts: cover each day, keep the weekend fair.

    Small enough that branch and bound closes it, large enough that the LP
    relaxation is fractional, so the integer certificate has a tree to show.
    """
    model = Model("shifts", "min")
    days = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    for day in days:
        model.var(day, ZERO, 6, integer=True)
    model.set_objective({day: 1 for day in days})
    need = {"mon": 3, "tue": 2, "wed": 3, "thu": 2, "fri": 3, "sat": 2, "sun": 1}
    for day in days:
        model.row(f"need_{day}", {day: 1}, ">=", need[day])
    model.row("week", {day: 1 for day in days}, ">=", 16)
    model.row("weekend", {"sat": 1, "sun": 1}, ">=", 3)
    return model


def mix() -> Model:
    """Two products, four limits.  The picture this project draws."""
    model = Model("mix", "max")
    model.var("tables", ZERO)
    model.var("chairs", ZERO)
    model.set_objective({"tables": 5, "chairs": 4})
    model.row("assembly", {"tables": 6, "chairs": 4}, "<=", 24)
    model.row("finishing", {"tables": 1, "chairs": 2}, "<=", 6)
    model.row("wood", {"tables": -1, "chairs": 1}, "<=", 1)
    model.row("packing", {"chairs": 1}, "<=", 2)
    return model


def fractional() -> Model:
    """A tiny LP whose answer is a third, to keep decimals out of the story."""
    model = Model("thirds", "min")
    model.var("x", ZERO)
    model.var("y", ZERO)
    model.row("a", {"x": 1, "y": 2}, ">=", 1)
    model.row("b", {"x": 3, "y": 1}, ">=", 2)
    model.set_objective({"x": 1, "y": 1})
    return model


PROBLEMS: Dict[str, Callable[[], Model]] = {
    "diet": diet,
    "blend": blend,
    "transport": transport,
    "assignment": assignment,
    "knapsack": knapsack,
    "cover": cover,
    "klee-minty": klee_minty,
    "shifts": shifts,
    "mix": mix,
    "thirds": fractional,
}

NOTES = {
    "diet": "four foods, three nutrients, minimum cost",
    "blend": "two feeds, protein floor, moisture ceiling, fixed mass",
    "transport": "3 plants x 4 markets, balanced",
    "assignment": "5 workers x 5 jobs, 0/1",
    "knapsack": "12 items, capacity 40, 0/1",
    "cover": "LP relaxation 3/2, integer optimum 2",
    "klee-minty": "optimum exactly 5^n, a number floats cannot hold",
    "shifts": "a week of integer staffing",
    "mix": "two products, four limits, six corners",
    "thirds": "an optimum at 1/3, exactly",
}


def names() -> List[str]:
    return list(PROBLEMS)


def build(name: str) -> Model:
    try:
        factory = PROBLEMS[name]
    except KeyError:
        raise KeyError(f"unknown problem {name!r}; try one of {', '.join(PROBLEMS)}") from None
    return factory()


def explain(name: str) -> str:
    return NOTES.get(name, "")


__all__ = ["PROBLEMS", "NOTES", "names", "build", "explain", "diet", "blend", "transport",
           "assignment", "knapsack", "cover", "klee_minty", "shifts", "mix", "fractional"]
