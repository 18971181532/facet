"""Certificates: the only thing this project asks anyone to believe.

A certificate is a JSON document with three parts: the model it is about, the
claim being made, and a witness.  Nothing else.  It contains no pointer into
the solver, no matrix the reader has to trust, and no field that says "trust
me".  Four kinds exist, and between them they cover every answer the solver can
give about a linear program:

``optimal``
    A primal point ``x`` and a multiplier ``y``, one per row, such that ``x``
    satisfies the model, ``y`` satisfies the sign conditions of its rows, the
    reduced costs agree with the bounds ``x`` sits on, and the two objective
    values coincide.  That is the KKT system for a linear program; a feasible
    primal point plus a feasible dual point with equal values is a proof of
    optimality, not evidence for it.

``infeasible``
    Multipliers ``y`` whose implied bound is strictly positive.  Farkas: if a
    non-negative combination of the constraints says ``0 >= 1``, no point can
    satisfy them all.

``unbounded``
    A feasible point ``x0`` and a direction ``d`` that stays inside every
    constraint forever and strictly improves the objective.

``integer-optimal``
    An incumbent and the branch-and-bound tree that produced it, with a dual
    bound at every node and a branching rule that provably partitions the
    integer points of the parent.  Every integer point lies in some leaf, every
    leaf is at least as bad as the incumbent, and the incumbent is attained.

All numbers are written as exact rationals (``"7"``, ``"-7/3"``).  There is no
rounding anywhere in this file, so a reader with a pencil can reproduce each
check digit for digit.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .model import Model
from .rational import ONE, ZERO, Rat, show

FORMAT = "facet-certificate"
VERSION = 1


def number(value: Fraction) -> str:
    return show(value)


def optional_number(value: Optional[Fraction]) -> Optional[str]:
    return None if value is None else show(value)


def model_to_json(model: Model) -> Dict[str, Any]:
    """The model, in the order it was written, with exact numbers."""
    return {
        "name": model.name,
        "sense": model.sense,
        "offset": show(model.offset),
        "objective": {name: show(weight) for name, weight in model.objective.items()},
        "variables": [
            {
                "name": var.name,
                "lower": optional_number(var.lower),
                "upper": optional_number(var.upper),
                "integer": var.integer,
            }
            for var in model.variables.values()
        ],
        "rows": [
            {
                "name": row.name,
                "sense": row.sense,
                "rhs": show(row.rhs),
                "coeffs": {name: show(weight) for name, weight in row.coeffs.items()},
            }
            for row in model.rows
        ],
    }


def point_to_json(point: Dict[str, Fraction]) -> Dict[str, str]:
    return {name: show(value) for name, value in point.items()}


def document(kind: str, model: Model, claim: Dict[str, Any],
             witness: Dict[str, Any], solver: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    doc: Dict[str, Any] = {
        "format": FORMAT,
        "version": VERSION,
        "kind": kind,
        "claim": claim,
        "model": model_to_json(model),
        "witness": witness,
    }
    if solver:
        doc["solver"] = solver
    return doc


def optimal(model: Model, x: Dict[str, Fraction], y: Dict[str, Fraction],
            objective: Fraction, solver: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return document("optimal", model, {"status": "optimal", "objective": show(objective)},
                    {"x": point_to_json(x), "y": point_to_json(y)}, solver)


def infeasible(model: Model, y: Dict[str, Fraction],
               solver: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return document("infeasible", model, {"status": "infeasible"},
                    {"y": point_to_json(y)}, solver)


def unbounded(model: Model, x0: Dict[str, Fraction], direction: Dict[str, Fraction],
              slope: Fraction, solver: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return document("unbounded", model, {"status": "unbounded", "slope": show(slope)},
                    {"x0": point_to_json(x0), "d": point_to_json(direction)}, solver)


def integer_optimal(model: Model, incumbent: Dict[str, Fraction], objective: Fraction,
                    tree: Dict[str, Any], nodes: int,
                    solver: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return document("integer-optimal", model,
                    {"status": "integer-optimal", "objective": show(objective), "nodes": nodes},
                    {"incumbent": point_to_json(incumbent), "tree": tree}, solver)


def integer_infeasible(model: Model, tree: Dict[str, Any], nodes: int,
                       solver: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return document("integer-infeasible", model, {"status": "integer-infeasible", "nodes": nodes},
                    {"tree": tree}, solver)


def feasible(model: Model, incumbent: Dict[str, Fraction], objective: Fraction,
             note: str, solver: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A point with no optimality proof.  Says so in the document, twice."""
    doc = document("feasible", model,
                   {"status": "feasible", "objective": show(objective), "proved_optimal": False},
                   {"incumbent": point_to_json(incumbent)}, solver)
    doc["note"] = note
    return doc


def kinds() -> Sequence[str]:
    return ("optimal", "infeasible", "unbounded", "integer-optimal",
            "integer-infeasible", "feasible")


def summarise(doc: Dict[str, Any]) -> str:
    kind = doc.get("kind", "?")
    claim = doc.get("claim", {})
    parts = [f"{kind}"]
    if "objective" in claim:
        parts.append(f"objective {claim['objective']}")
    if "nodes" in claim:
        parts.append(f"{claim['nodes']} nodes")
    if doc.get("note"):
        parts.append(doc["note"])
    return ", ".join(parts)


__all__ = [
    "FORMAT", "VERSION", "model_to_json", "point_to_json", "document", "optimal",
    "infeasible", "unbounded", "integer_optimal", "integer_infeasible", "feasible",
    "summarise", "kinds", "number", "optional_number",
]
