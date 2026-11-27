"""Vertex enumeration: a second opinion for two-variable programs.

Given a model in two variables, every vertex is the intersection of two of the
lines its constraints define.  Enumerating those intersections, keeping the
feasible ones and taking the best is a completely different algorithm from the
simplex -- no tableau, no basis, no pivoting -- so agreement between the two is
evidence rather than a tautology.

It is exponential and only implemented for two variables, which is exactly why
it is a test oracle and not the solver.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .model import Model
from .rational import ZERO, Fraction

Point = Dict[str, Fraction]


def lines(model: Model) -> List[Tuple[Fraction, Fraction, Fraction, str]]:
    """``(a, b, c)`` for ``a x + b y = c`` plus a label, from rows and bounds."""
    names = list(model.variables)
    if len(names) != 2:
        raise ValueError("vertex enumeration is implemented for two variables")
    first, second = names
    out: List[Tuple[Fraction, Fraction, Fraction, str]] = []
    for row in model.rows:
        a = row.coeffs.get(first, ZERO)
        b = row.coeffs.get(second, ZERO)
        if a == 0 and b == 0:
            continue
        out.append((a, b, row.rhs, row.name))
    for index, name in enumerate(names):
        var = model.variables[name]
        if var.lower is not None:
            out.append((Fraction(1) if index == 0 else ZERO,
                        ZERO if index == 0 else Fraction(1), var.lower, f"{name} >= lower"))
        if var.upper is not None:
            out.append((Fraction(1) if index == 0 else ZERO,
                        ZERO if index == 0 else Fraction(1), var.upper, f"{name} <= upper"))
    return out


def feasible(model: Model, point: Point) -> bool:
    for name, var in model.variables.items():
        value = point[name]
        if var.lower is not None and value < var.lower:
            return False
        if var.upper is not None and value > var.upper:
            return False
    for row in model.rows:
        left = sum((weight * point[name] for name, weight in row.coeffs.items()), ZERO)
        if row.sense == "<=" and left > row.rhs:
            return False
        if row.sense == ">=" and left < row.rhs:
            return False
        if row.sense == "=" and left != row.rhs:
            return False
    return True


def vertices(model: Model) -> List[Tuple[Point, Fraction]]:
    names = list(model.variables)
    edges = lines(model)
    found: List[Tuple[Point, Fraction]] = []
    seen = set()
    for i in range(len(edges)):
        for j in range(i + 1, len(edges)):
            a1, b1, c1, _ = edges[i]
            a2, b2, c2, _ = edges[j]
            determinant = a1 * b2 - a2 * b1
            if determinant == 0:
                continue
            x = (c1 * b2 - c2 * b1) / determinant
            y = (a1 * c2 - a2 * c1) / determinant
            point = {names[0]: x, names[1]: y}
            key = (x, y)
            if key in seen:
                continue
            seen.add(key)
            if feasible(model, point):
                found.append((point, model.value_of(point)))
    return found


def best(model: Model) -> Optional[Tuple[Point, Fraction]]:
    candidates = vertices(model)
    if not candidates:
        return None
    direction = model.direction()
    candidates.sort(key=lambda pair: (direction * pair[1], str(pair[0])))
    return candidates[0]


__all__ = ["lines", "vertices", "best", "feasible"]
