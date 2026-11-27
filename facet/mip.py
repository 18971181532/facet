"""Branch and bound, with the search tree kept as evidence.

A mixed-integer answer is the one place where "optimal" is easy to claim and
hard to check: the solver explored some nodes, pruned some of them with a
bound, and the reader is asked to believe that nothing was missed.  So this
module does not throw the tree away.  It writes it down -- every node's LP
optimum with its dual, every branching decision, every leaf and why it closed.

The verifier can then do arithmetic instead of trusting: floor/ceil branching
partitions the integer points of a node, so if every leaf is closed and the
incumbent sits at the best of them, no integer point can beat it.

Search order is depth first, and the child nearer the parent's LP value is
explored first.  That is a heuristic for finding a good incumbent early; it has
no effect on the correctness of the tree.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from . import certify
from .model import Model, Row
from .rational import ZERO, Fraction, show
from .solve import Outcome, solve_lp

INTEGER_OPTIMAL = "integer-optimal"
INTEGER_INFEASIBLE = "integer-infeasible"
LIMIT = "limit"
UNBOUNDED = "unbounded-relaxation"


class SearchLimit(RuntimeError):
    """Raised when the node or depth budget runs out before the tree closes."""


@dataclass
class MipOutcome:
    model: Model
    status: str
    incumbent: Optional[Dict[str, Fraction]] = None
    objective: Optional[Fraction] = None
    nodes: int = 0
    depth: int = 0
    seconds: float = 0.0
    document: Optional[Dict[str, Any]] = None
    note: str = ""
    pivots: int = 0

    def summary(self) -> str:
        if self.status == INTEGER_OPTIMAL:
            return (f"{self.status} after {self.nodes} nodes: "
                    f"objective {show(self.objective)}")
        if self.status == INTEGER_INFEASIBLE:
            return f"{self.status} after {self.nodes} nodes"
        if self.status == LIMIT:
            best = "" if self.objective is None else f", best found {show(self.objective)}"
            return f"search stopped at the {self.nodes}-node budget{best}; no proof"
        return f"{self.status}: the LP relaxation has no finite optimum"

    @property
    def proved(self) -> bool:
        return self.status in (INTEGER_OPTIMAL, INTEGER_INFEASIBLE)


def solve_mip(model: Model, node_limit: int = 400, max_depth: int = 80) -> MipOutcome:
    """Solve a mixed-integer program and return a tree that can be replayed."""
    if not model.is_integer_program:
        linear = solve_lp(model)
        if linear.status == "optimal":
            document = certify.integer_optimal(model, linear.x, linear.objective,
                                               {"leaf": "bound", "bound": show(linear.objective),
                                                "x": certify.point_to_json(linear.x),
                                                "y": certify.point_to_json(linear.dual)}, 1)
            return MipOutcome(model, INTEGER_OPTIMAL, linear.x, linear.objective, 1,
                              document=document, pivots=linear.pivots)
        if linear.status == "infeasible":
            return MipOutcome(model, INTEGER_INFEASIBLE, nodes=0)
        return MipOutcome(model, UNBOUNDED)

    for row in model.rows:
        if row.name.startswith("branch["):
            raise ValueError("row names may not start with 'branch['; the verifier "
                             "reserves that prefix for the branching constraints")

    started = time.perf_counter()
    search = _Search(model, node_limit, max_depth)
    try:
        tree = search.explore([])
    except SearchLimit as stop:
        elapsed = time.perf_counter() - started
        note = str(stop)
        document = None
        if search.incumbent is not None:
            document = certify.feasible(model, search.incumbent, search.incumbent_value,
                                        note, {"nodes": search.nodes, "seconds": round(elapsed, 4)})
        return MipOutcome(model, LIMIT, search.incumbent, search.incumbent_value,
                          search.nodes, search.deepest, elapsed, document, note,
                          pivots=search.pivots)
    except _RelaxationUnbounded:
        return MipOutcome(model, UNBOUNDED, nodes=search.nodes,
                          note="the LP relaxation of the root is unbounded, so no "
                               "integer optimum can be certified")

    elapsed = time.perf_counter() - started
    stats = {"nodes": search.nodes, "pivots": search.pivots, "seconds": round(elapsed, 4)}
    if search.incumbent is None:
        document = certify.integer_infeasible(model, tree, search.nodes, stats)
        return MipOutcome(model, INTEGER_INFEASIBLE, nodes=search.nodes,
                          depth=search.deepest, seconds=elapsed, document=document,
                          pivots=search.pivots)
    document = certify.integer_optimal(model, search.incumbent, search.incumbent_value,
                                       tree, search.nodes, stats)
    return MipOutcome(model, INTEGER_OPTIMAL, search.incumbent, search.incumbent_value,
                      search.nodes, search.deepest, elapsed, document,
                      pivots=search.pivots)


class _RelaxationUnbounded(RuntimeError):
    pass


class _Search:
    def __init__(self, model: Model, node_limit: int, max_depth: int) -> None:
        self.model = model
        self.direction = model.direction()
        self.node_limit = node_limit
        self.depth_limit = max_depth
        self.nodes = 0
        self.deepest = 0
        self.pivots = 0
        self.incumbent: Optional[Dict[str, Fraction]] = None
        self.incumbent_value: Optional[Fraction] = None

    # -- the recursive search -------------------------------------------

    def explore(self, branch_rows: List[Row]) -> Dict[str, Any]:
        if self.nodes >= self.node_limit:
            raise SearchLimit(f"node budget of {self.node_limit} reached")
        self.nodes += 1
        depth = len(branch_rows)
        self.deepest = max(self.deepest, depth)
        if depth > self.depth_limit:
            raise SearchLimit(f"depth limit of {self.depth_limit} reached")

        local = self.model.with_rows(branch_rows)
        linear = solve_lp(local)
        self.pivots += linear.pivots
        if linear.status == "infeasible":
            return {"leaf": "infeasible",
                    "y": certify.point_to_json(linear.dual or {})}
        if linear.status == "unbounded":
            raise _RelaxationUnbounded()

        bound = linear.objective
        assert bound is not None and linear.x is not None
        node: Dict[str, Any] = {
            "bound": show(bound),
            "x": certify.point_to_json(linear.x),
            "y": certify.point_to_json(linear.dual or {}),
        }

        if self.incumbent_value is not None:
            if self.direction * (bound - self.incumbent_value) >= 0:
                node["leaf"] = "bound"
                return node

        branch = self._branch_variable(linear.x)
        if branch is None:
            # The relaxation is already integral; it is a feasible integer point.
            if self.incumbent_value is None or self.direction * (bound - self.incumbent_value) < 0:
                self.incumbent = dict(linear.x)
                self.incumbent_value = bound
            node["leaf"] = "bound"
            return node

        name, value = branch
        floor = value.numerator // value.denominator
        ceil = floor + 1
        node["branch"] = {
            "variable": name,
            "value": show(value),
            "down": None,
            "up": None,
        }
        down_row = Row(f"branch[{depth}]", "<=", Fraction(floor), {name: Fraction(1)})
        node["branch"]["down"] = self.explore(branch_rows + [down_row])
        up_row = Row(f"branch[{depth}]", ">=", Fraction(ceil), {name: Fraction(1)})
        node["branch"]["up"] = self.explore(branch_rows + [up_row])
        return node

    def _branch_variable(self, point: Dict[str, Fraction]) -> Optional[Tuple[str, Fraction]]:
        best: Optional[Tuple[str, Fraction]] = None
        best_distance: Optional[Fraction] = None
        for name in self.model.integer_variables:
            value = point[name]
            if value.denominator == 1:
                continue
            floor = value.numerator // value.denominator
            distance = min(value - floor, floor + 1 - value)
            if best_distance is None or distance > best_distance:
                best = (name, value)
                best_distance = distance
        return best


def explore_order(model: Model) -> List[str]:
    """The integer variables in declaration order, for reporting."""
    return list(model.integer_variables)


__all__ = ["MipOutcome", "solve_mip", "INTEGER_OPTIMAL", "INTEGER_INFEASIBLE",
           "LIMIT", "UNBOUNDED", "explore_order"]
