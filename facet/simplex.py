"""A two-phase simplex over exact rationals, on the equality form alone.

This module knows nothing about a ``Model``: it takes ``A``, ``b``, ``c`` with
``A y = b, y >= 0, b >= 0`` and returns a status plus enough witnesses to write
a certificate.  Keeping it that ignorant is what makes the verifier meaningful:
the verifier re-derives everything from the model, so a mistake in this file
cannot hide behind a matching mistake there.

Three decisions are worth stating.

*The reduced-cost row is recomputed, not updated.*  After each pivot the
reduced costs are recalculated as ``c_j - c_B^T B^-1 A_j``.  That is the same
asymptotic cost as the pivot itself and removes the single most common source
of sign errors in hand-written tableaus.

*Dantzig's rule with a Bland fallback.*  Choosing the most negative reduced
cost is fast in practice and can cycle in theory; Bland's rule cannot cycle but
is slow.  So the fast rule runs, and if any basis repeats -- which exact
arithmetic makes detectable rather than merely likely -- the rule switches to
Bland for the rest of the solve.  Termination is then a theorem, not a hope.

*The artificial block is the inverse basis.*  The tableau starts as
``[A | I | b]``, so after any sequence of pivots the block under the initial
identity is exactly ``B^-1``.  Reading duals off it costs ``O(m^2)`` instead of
a separate elimination, and gives the multipliers directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from fractions import Fraction

from .rational import ONE, ZERO

OPTIMAL = "optimal"
INFEASIBLE = "infeasible"
UNBOUNDED = "unbounded"


class SimplexError(RuntimeError):
    """A broken invariant inside the solver.  Never a normal outcome."""


@dataclass
class SimplexResult:
    status: str
    point: List[Fraction]
    value: Fraction
    basis: List[int]
    dual: List[Fraction]
    ray: Optional[List[Fraction]] = None
    pivots: int = 0
    phase_one_pivots: int = 0
    degenerate_pivots: int = 0
    rule_switches: int = 0
    trace: Optional[List[List[Fraction]]] = None

    @property
    def is_optimal(self) -> bool:
        return self.status == OPTIMAL


def solve(A: Sequence[Sequence[Fraction]], b: Sequence[Fraction], c: Sequence[Fraction],
          basis_hint: Optional[Sequence[Optional[int]]] = None,
          rule: str = "dantzig", max_iterations: int = 200000) -> SimplexResult:
    """Solve ``min c.y  s.t.  A y = b, y >= 0``.

    ``basis_hint[i]`` names a column that is a unit vector in row ``i`` (a
    slack), which lets phase one start without an artificial there.
    """
    rows_in = [list(row) for row in A]
    m = len(rows_in)
    n = len(c)
    if any(len(row) != n for row in rows_in):
        raise SimplexError("A is not rectangular")
    if len(b) != m:
        raise SimplexError("b does not match the row count")
    if any(value < 0 for value in b):
        raise SimplexError("the standard form must have a non-negative right-hand side")

    if n == 0:
        zero = ZERO
        if any(value != 0 for value in b):
            return SimplexResult(INFEASIBLE, [], zero, [], [ZERO] * m)
        return SimplexResult(OPTIMAL, [], zero, [], [ZERO] * m)
    if m == 0:
        if all(value >= 0 for value in c):
            return SimplexResult(OPTIMAL, [ZERO] * n, ZERO, [], [])
        enter = next(index for index, value in enumerate(c) if value < 0)
        ray = [ZERO] * n
        ray[enter] = ONE
        return SimplexResult(UNBOUNDED, [ZERO] * n, ZERO, [], [], ray=ray)

    # [ A | I | b ] with one artificial per row.
    rows = [rows_in[i] + [ONE if i == j else ZERO for j in range(m)] + [b[i]] for i in range(m)]
    artificial = [n + i for i in range(m)]
    cost = [ZERO] * n + [ONE] * m

    basis: List[int] = []
    for i in range(m):
        hint = basis_hint[i] if basis_hint is not None else None
        if hint is not None and _is_unit_column(rows, i, hint):
            basis.append(hint)
        else:
            basis.append(artificial[i])

    total_columns = n + m
    state = _State(rows, basis, cost, total_columns, m)

    if any(index >= n for index in basis):
        phase_one_pivots = state.run(rule=rule, allowed=_all_columns(total_columns),
                                     max_iterations=max_iterations)
        value = state.value()
        if value > 0:
            dual = state.dual()
            return SimplexResult(INFEASIBLE, state.point(), value, list(basis), dual,
                                 pivots=state.pivots, phase_one_pivots=state.pivots)
        _drive_out_artificials(state, n)
    else:
        phase_one_pivots = 0

    # Phase two: the original objective, and artificials may not enter.
    state.cost = [c[index] if index < n else ZERO for index in range(total_columns)]
    state.trace = [state.point()]
    allowed = tuple(index for index in range(total_columns) if index < n)
    state.run(rule=rule, allowed=allowed, max_iterations=max_iterations)

    if state.unbounded_column is not None:
        ray = [ZERO] * total_columns
        ray[state.unbounded_column] = ONE
        for i in range(m):
            ray[basis[i]] = -state.rows[i][state.unbounded_column]
        return SimplexResult(UNBOUNDED, state.point(), state.value(), list(basis),
                             state.dual(), ray=ray[:n], pivots=state.pivots,
                             phase_one_pivots=phase_one_pivots,
                             degenerate_pivots=state.degenerate_pivots,
                             rule_switches=state.switches)

    point = state.point()
    state.trace.append(point)
    return SimplexResult(OPTIMAL, point[:n], state.cost_value(), list(basis),
                         state.dual(), trace=state.trace, pivots=state.pivots,
                         phase_one_pivots=phase_one_pivots,
                         degenerate_pivots=state.degenerate_pivots,
                         rule_switches=state.switches)


def _all_columns(count: int) -> Tuple[int, ...]:
    return tuple(range(count))


def _is_unit_column(rows: List[List[Fraction]], row_index: int, column: int) -> bool:
    if rows[row_index][column] != ONE:
        return False
    for index, row in enumerate(rows):
        if index != row_index and row[column] != 0:
            return False
    return True


def _drive_out_artificials(state: "_State", structural: int) -> None:
    """Pivot every zero-valued artificial out of the basis, if it can leave.

    An artificial that stays basic at zero sits on a row that is entirely zero
    over the real columns -- the row restates what the other rows already say.
    Leaving it in the basis is harmless: it is barred from entering in phase
    two and its row can never be selected by the ratio test.
    """
    for i in range(len(state.basis)):
        if state.basis[i] < structural:
            continue
        for column in range(structural):
            if state.rows[i][column] != 0:
                state.pivot(i, column)
                break


class _State:
    """The tableau plus the bookkeeping needed to read witnesses off it."""

    def __init__(self, rows: List[List[Fraction]], basis: List[int],
                 cost: List[Fraction], columns: int, row_count: int) -> None:
        self.rows = rows
        self.basis = basis
        self.cost = cost
        self.columns = columns
        self.row_count = row_count
        self.pivots = 0
        self.degenerate_pivots = 0
        self.switches = 0
        self.unbounded_column: Optional[int] = None
        self.trace: List[List[Fraction]] = []
        self._seen = {tuple(basis)}

    # -- reading the tableau --------------------------------------------

    def point(self) -> List[Fraction]:
        values = [ZERO] * self.columns
        for index, column in enumerate(self.basis):
            values[column] = self.rows[index][-1]
        return values

    def value(self) -> Fraction:
        total = ZERO
        for index, column in enumerate(self.basis):
            weight = self.cost[column]
            if weight:
                total += weight * self.rows[index][-1]
        return total

    def cost_value(self) -> Fraction:
        """The objective of the current basis, excluding any constant term."""
        return self.value()

    def reduced(self) -> List[Fraction]:
        out = list(self.cost)
        for index, column in enumerate(self.basis):
            weight = self.cost[column]
            if not weight:
                continue
            row = self.rows[index]
            for j in range(self.columns):
                out[j] -= weight * row[j]
        return out

    def dual(self) -> List[Fraction]:
        size = self.row_count
        out = [ZERO] * size
        for k, column in enumerate(self.basis):
            weight = self.cost[column]
            if not weight:
                continue
            row = self.rows[k]
            for i in range(size):
                out[i] += weight * row[self.columns - size + i]
        return out

    # -- the loop --------------------------------------------------------

    def run(self, rule: str, allowed: Tuple[int, ...], max_iterations: int) -> int:
        start = self.pivots
        current_rule = rule
        while True:
            if self.pivots - start > max_iterations:
                raise SimplexError("iteration limit reached; this should be unreachable")
            reduced = self.reduced()
            enter = self._choose(reduced, allowed, current_rule)
            if enter is None:
                self.unbounded_column = None
                return self.pivots - start
            row_index = self._ratio(enter)
            if row_index is None:
                self.unbounded_column = enter
                return self.pivots - start
            was_degenerate = self.rows[row_index][-1] == 0
            self.pivot(row_index, enter)
            if was_degenerate:
                self.degenerate_pivots += 1
            if current_rule != "bland":
                token = tuple(self.basis)
                if token in self._seen:
                    current_rule = "bland"
                    self.switches += 1
                else:
                    self._seen.add(token)

    def _choose(self, reduced: List[Fraction], allowed: Tuple[int, ...],
                rule: str) -> Optional[int]:
        best = None
        best_value = ZERO
        for column in allowed:
            value = reduced[column]
            if value >= 0:
                continue
            if rule == "bland":
                return column
            if best is None or value < best_value:
                best = column
                best_value = value
        return best

    def _ratio(self, enter: int) -> Optional[int]:
        best_row = None
        best_ratio = None
        best_basis = None
        for index, row in enumerate(self.rows):
            step = row[enter]
            if step <= 0:
                continue
            ratio = row[-1] / step
            if (best_ratio is None or ratio < best_ratio
                    or (ratio == best_ratio and self.basis[index] < best_basis)):
                best_row = index
                best_ratio = ratio
                best_basis = self.basis[index]
        return best_row

    def pivot(self, row_index: int, column: int) -> None:
        self.trace.append(self.point())
        pivot_value = self.rows[row_index][column]
        if pivot_value == 0:
            raise SimplexError("pivot on a zero entry")
        row = self.rows[row_index]
        inverse = ONE / pivot_value
        for j in range(self.columns + 1):
            row[j] *= inverse
        for index, other in enumerate(self.rows):
            if index == row_index:
                continue
            factor = other[column]
            if factor == 0:
                continue
            for j in range(self.columns + 1):
                other[j] -= factor * row[j]
        self.basis[row_index] = column
        self.pivots += 1


__all__ = ["solve", "SimplexResult", "SimplexError", "OPTIMAL", "INFEASIBLE", "UNBOUNDED"]
