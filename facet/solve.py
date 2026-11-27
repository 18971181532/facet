"""Model in, certificate out.  The linear half.

There is exactly one way through this file: build the standard form, run the
simplex, then translate the three possible outcomes back into the model's own
variables and write a witness for each.  Nothing is decided by a threshold and
nothing is "close enough"; the three statuses are the three things a linear
program can be.

The translation is where a solver usually starts lying.  A simplex finds a
point in a space of slacks, artificials and split free variables; reporting
that point as an answer requires undoing the reduction, and a sign slip there
produces a solution that satisfies the *solver's* problem and not the user's.
The defence is that the certificate is written in the user's variables, and the
verifier never sees the reduction at all.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from . import certify, simplex
from .model import Model
from .rational import ZERO, Fraction, show


@dataclass
class Outcome:
    """What happened, in the model's own terms."""

    model: Model
    status: str
    x: Optional[Dict[str, Fraction]] = None
    objective: Optional[Fraction] = None
    dual: Optional[Dict[str, Fraction]] = None
    start: Optional[Dict[str, Fraction]] = None
    direction: Optional[Dict[str, Fraction]] = None
    slope: Optional[Fraction] = None
    pivots: int = 0
    phase_one_pivots: int = 0
    degenerate_pivots: int = 0
    rule_switches: int = 0
    seconds: float = 0.0
    document: Dict[str, Any] = field(default_factory=dict)
    basis: Optional[List[int]] = None
    standard: Any = None
    standard_point: Optional[List[Fraction]] = None
    path: Optional[List[Dict[str, Fraction]]] = None

    @property
    def solved(self) -> bool:
        return self.status == "optimal"

    def summary(self) -> str:
        rows, columns = self.model.size()
        head = f"{self.status} after {self.pivots} pivots"
        if self.status == "optimal":
            return f"{head}: objective {show(self.objective)}"
        if self.status == "unbounded":
            return f"{head}: slope {show(self.slope)} per unit of t"
        return head


def solve_lp(model: Model, rule: str = "dantzig") -> Outcome:
    """Solve a linear program exactly and attach a checkable witness."""
    problems = model.check()
    if problems:
        raise ValueError("model is not well formed: " + "; ".join(problems))
    started = time.perf_counter()
    standard = model.to_standard()
    result = simplex.solve(standard.A, standard.b, standard.c,
                           basis_hint=standard.basis_hint, rule=rule)
    elapsed = time.perf_counter() - started
    stats = {
        "pivots": result.pivots,
        "phase_one_pivots": result.phase_one_pivots,
        "degenerate_pivots": result.degenerate_pivots,
        "rule_switches": result.rule_switches,
        "rows": standard.row_count,
        "columns": standard.column_count,
        "seconds": round(elapsed, 4),
    }

    if result.status == simplex.OPTIMAL:
        point = standard.to_model_point(result.point)
        objective = standard.direction * (result.value + standard.offset)
        dual = {name: standard.direction * value
                for name, value in standard.dual_to_model(result.dual).items()}
        document = certify.optimal(model, point, dual, objective, stats)
        return Outcome(model, "optimal", x=point, objective=objective, dual=dual,
                       pivots=result.pivots, phase_one_pivots=result.phase_one_pivots,
                       degenerate_pivots=result.degenerate_pivots,
                       rule_switches=result.rule_switches, seconds=elapsed,
                       document=document, basis=list(result.basis),
                       standard=standard, standard_point=list(result.point),
                       path=_path(standard, result.trace))

    if result.status == simplex.INFEASIBLE:
        # Feasibility has no sense: a Farkas multiplier is not a shadow price,
        # so it keeps the minimisation convention whatever the model asks for.
        dual = standard.dual_to_model(result.dual)
        document = certify.infeasible(model, dual, stats)
        return Outcome(model, "infeasible", dual=dual, pivots=result.pivots,
                       phase_one_pivots=result.phase_one_pivots, seconds=elapsed,
                       document=document)

    if result.status == simplex.UNBOUNDED:
        assert result.ray is not None
        start = standard.to_model_point(result.point)
        direction = standard.to_model_direction(result.ray)
        slope = sum((model.objective.get(name, ZERO) * step
                     for name, step in direction.items()), ZERO)
        document = certify.unbounded(model, start, direction, slope, stats)
        return Outcome(model, "unbounded", start=start, direction=direction,
                       slope=slope, pivots=result.pivots,
                       phase_one_pivots=result.phase_one_pivots, seconds=elapsed,
                       document=document)

    raise simplex.SimplexError(f"simplex returned an unknown status {result.status!r}")


def _path(standard, trace) -> Optional[List[Dict[str, Fraction]]]:
    """The vertices the simplex visited, in model variables, without repeats."""
    if not trace:
        return None
    out: List[Dict[str, Fraction]] = []
    for point in trace:
        mapped = standard.to_model_point(point)
        if out and all(mapped[name] == out[-1][name] for name in mapped):
            continue
        out.append(mapped)
    return out


def audit(outcome: Outcome):
    """Re-check the certificate this process just wrote.

    Used by the demos and by ``--check``: the solver should not be the only
    thing that believes its own output.
    """
    from .verify import verify as check_document

    return check_document(outcome.document)


__all__ = ["Outcome", "solve_lp", "audit"]
