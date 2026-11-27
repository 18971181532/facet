"""Sensitivity: what one more unit of a constraint is worth, and for how long.

The shadow price of a row is the rate at which the optimum moves when its
right-hand side moves.  That rate is only valid while the same set of basic
variables stays basic, and the endpoints of that interval are as exact as
everything else here: they come from a basis inverse computed over the
rationals, not from a numerical experiment.

Reporting an interval matters more than reporting the price.  "One more hour of
machine time is worth 2/3" is a sentence with an unstated expiry date; "worth
2/3, and that holds between 8 and 14 hours" is a sentence someone can act on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from .model import Model, StandardForm
from .rational import ONE, ZERO, Fraction
from .solve import Outcome


@dataclass
class Range:
    row: str
    rhs: Fraction
    shadow: Fraction
    low: Optional[Fraction]
    high: Optional[Fraction]

    @property
    def width(self) -> Optional[Fraction]:
        if self.low is None or self.high is None:
            return None
        return self.high - self.low


class SensitivityError(ValueError):
    pass


def inverse(matrix: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    """Gauss-Jordan over the rationals; small matrices, exact answers."""
    size = len(matrix)
    work = [list(row) + [ONE if i == j else ZERO for j in range(size)]
            for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = next((row for row in range(column, size) if work[row][column] != 0), None)
        if pivot is None:
            raise SensitivityError("the basis is singular; the solution is not a vertex")
        work[column], work[pivot] = work[pivot], work[column]
        scale = work[column][column]
        work[column] = [value / scale for value in work[column]]
        for row in range(size):
            if row == column:
                continue
            factor = work[row][column]
            if factor:
                work[row] = [a - factor * b for a, b in zip(work[row], work[column])]
    return [row[size:] for row in work]


def ranges(model: Model, outcome: Outcome) -> List[Range]:
    """The exact interval on each right-hand side where the price still holds."""
    if outcome.status != "optimal" or outcome.standard is None or not outcome.basis:
        raise SensitivityError("sensitivity needs an optimal basis from a linear solve")
    standard: StandardForm = outcome.standard
    basis = outcome.basis
    size = standard.row_count
    basic_columns = [[standard.A[row][basis[column]] for column in range(size)]
                     for row in range(size)]
    inverse_basis = inverse(basic_columns)
    # The basic values come from the solution, not from b: a degenerate row has
    # a basic variable sitting at zero and the ratio below has to see that.
    point = outcome.standard_point
    values = [point[basis[column]] for column in range(size)]

    out: List[Range] = []
    for row, source in enumerate(standard.row_source):
        if source is None:
            continue
        scale = standard.row_scale[row]
        low: Optional[Fraction] = None
        high: Optional[Fraction] = None
        for k in range(size):
            step = inverse_basis[k][row] * scale
            if step == 0:
                continue
            edge = -values[k] / step
            if step > 0:
                low = edge if low is None else max(low, edge)
            else:
                high = edge if high is None else min(high, edge)
        current = next(row.rhs for row in model.rows if row.name == source)
        out.append(Range(source, current,
                         (outcome.dual or {}).get(source, ZERO),
                         None if low is None else current + low,
                         None if high is None else current + high))
    return out


def table(entries: Sequence[Range]) -> str:
    if not entries:
        return "no rows\n"
    width = max(len(entry.row) for entry in entries)
    lines = [f"{'row'.ljust(width)}  {'right-hand side':>16}  {'shadow price':>13}  "
             f"{'valid between':>26}"]
    for entry in entries:
        span = f"[{_show(entry.low)}, {_show(entry.high)}]"
        lines.append(f"{entry.row.ljust(width)}  {_show(entry.rhs):>16}  "
                     f"{_show(entry.shadow):>13}  {span:>26}")
    return "\n".join(lines) + "\n"


def _show(value: Optional[Fraction]) -> str:
    from .rational import show

    return "-inf" if value is None else show(value)


__all__ = ["Range", "ranges", "inverse", "table", "SensitivityError"]
