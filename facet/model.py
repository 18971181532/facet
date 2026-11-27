"""The model: variables with bounds, rows with senses, one objective.

A model is the *only* thing a certificate is allowed to talk about.  Names,
not matrix indices, appear in the JSON a reader gets, because a reader should
be able to check a number with a pencil instead of an array offset.

Two conversions matter and they are both here:

* ``to_standard`` turns ``l <= x <= u`` and ``a.x {<=,>=,=} b`` into the
  equality form ``A y = b, y >= 0`` that the simplex needs, plus a table that
  maps every standard column back to the variable it came from.  That table is
  what lets a solution be reported in the original variables, so the answer a
  user sees never mentions a slack.
* ``Model.value_of`` evaluates the objective at a point in original variables,
  which is how the two sides of a duality check are compared.

The reduction is deliberately unambitious: shift each variable to its lower
bound, split a variable that is unbounded below into two non-negative ones,
turn each finite upper bound into an ordinary row, add one surplus or slack per
row.  Every step is reversible by hand, which is the point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .rational import ONE, ZERO, Rat, is_integer

SENSES = ("<=", ">=", "=")
FLIP = {"<=": ">=", ">=": "<=", "=": "="}


def _check_sense(sense: str) -> str:
    if sense not in SENSES:
        raise ValueError(f"unknown row sense {sense!r}; expected one of {', '.join(SENSES)}")
    return sense


@dataclass(frozen=True)
class Variable:
    """A decision variable and the interval it lives in.

    ``lower = None`` means minus infinity, ``upper = None`` means plus
    infinity.  A variable with both ``None`` is free.  ``integer`` is ignored
    by the linear solver and honoured by the branch-and-bound layer.
    """

    name: str
    lower: Optional[Fraction] = ZERO
    upper: Optional[Fraction] = None
    integer: bool = False

    @property
    def fixed(self) -> bool:
        return self.lower is not None and self.upper is not None and self.lower == self.upper

    def describe_bounds(self) -> str:
        low = "-inf" if self.lower is None else pretty(self.lower)
        high = "+inf" if self.upper is None else pretty(self.upper)
        return f"[{low}, {high}]"


@dataclass
class Row:
    """One linear constraint, stored sparsely by variable name."""

    name: str
    sense: str
    rhs: Fraction
    coeffs: Dict[str, Fraction] = field(default_factory=dict)

    def lhs_at(self, point: Dict[str, Fraction]) -> Fraction:
        total = ZERO
        for name, weight in self.coeffs.items():
            total += weight * point.get(name, ZERO)
        return total

    def slack_at(self, point: Dict[str, Fraction]) -> Fraction:
        """How much room is left, positive when the row holds strictly.

        For ``<=`` this is ``rhs - a.x``; for ``>=`` it is ``a.x - rhs``; for
        ``=`` it is the negative absolute violation, so zero still means "on
        the nose".
        """
        left = self.lhs_at(point)
        if self.sense == "<=":
            return self.rhs - left
        if self.sense == ">=":
            return left - self.rhs
        return -abs(left - self.rhs)

    def describe(self) -> str:
        return f"{self.name}: {self.sense} {pretty(self.rhs)}"

    def to_terms(self) -> str:
        pieces = []
        for name, weight in sorted(self.coeffs.items()):
            if weight == 0:
                continue
            magnitude = abs(weight)
            body = name if magnitude == 1 else f"{pretty(magnitude)} {name}"
            if not pieces:
                pieces.append(body if weight > 0 else f"- {body}")
            else:
                pieces.append(("+ " if weight > 0 else "- ") + body)
        if not pieces:
            pieces.append("0")
        return " ".join(pieces)


def pretty(value: Fraction) -> str:
    from .rational import show

    return show(value)


class Model:
    """A linear program, or a mixed-integer one when a variable says so."""

    def __init__(self, name: str = "", sense: str = "min") -> None:
        if sense not in ("min", "max"):
            raise ValueError("sense must be 'min' or 'max'")
        self.name = name
        self.sense = sense
        self.variables: Dict[str, Variable] = {}
        self.rows: List[Row] = []
        self.objective: Dict[str, Fraction] = {}
        self.offset: Fraction = ZERO

    # -- construction ----------------------------------------------------

    def var(self, name: str, lower: Optional[Fraction] = ZERO,
            upper: Optional[Fraction] = None, integer: bool = False) -> str:
        if name in self.variables:
            raise ValueError(f"variable {name!r} already exists")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"variable {name!r} has lower bound above its upper bound")
        self.variables[name] = Variable(name, lower, upper, integer)
        return name

    def row(self, name: str, coeffs: Dict[str, Fraction], sense: str, rhs: Fraction) -> str:
        _check_sense(sense)
        if any(existing.name == name for existing in self.rows):
            raise ValueError(f"row {name!r} already exists")
        unknown = [key for key in coeffs if key not in self.variables]
        if unknown:
            raise ValueError(f"row {name!r} names unknown variables: {', '.join(sorted(unknown))}")
        self.rows.append(Row(name, sense, Fraction(rhs),
                             {key: Fraction(value) for key, value in coeffs.items() if value}))
        return name

    def set_objective(self, coeffs: Dict[str, Fraction], offset: Fraction = ZERO) -> None:
        unknown = [key for key in coeffs if key not in self.variables]
        if unknown:
            raise ValueError(f"objective names unknown variables: {', '.join(sorted(unknown))}")
        self.objective = {key: Fraction(value) for key, value in coeffs.items() if value}
        self.offset = Fraction(offset)

    def copy(self) -> "Model":
        clone = Model(self.name, self.sense)
        clone.variables = dict(self.variables)
        clone.rows = [Row(row.name, row.sense, row.rhs, dict(row.coeffs)) for row in self.rows]
        clone.objective = dict(self.objective)
        clone.offset = self.offset
        return clone

    def with_rows(self, extra: Iterable[Row]) -> "Model":
        clone = self.copy()
        taken = {row.name for row in clone.rows}
        for row in extra:
            if row.name in taken:
                raise ValueError(f"row {row.name!r} already exists")
            taken.add(row.name)
            clone.rows.append(Row(row.name, row.sense, row.rhs, dict(row.coeffs)))
        return clone

    # -- inspection ------------------------------------------------------

    @property
    def integer_variables(self) -> List[str]:
        return [name for name, var in self.variables.items() if var.integer]

    @property
    def is_integer_program(self) -> bool:
        return any(var.integer for var in self.variables.values())

    @property
    def coefficients(self) -> List[Fraction]:
        return [self.objective.get(name, ZERO) for name in self.variables]

    def value_of(self, point: Dict[str, Fraction]) -> Fraction:
        total = self.offset
        for name, weight in self.objective.items():
            total += weight * point.get(name, ZERO)
        return total

    def direction(self) -> int:
        """+1 for a minimisation problem, -1 for a maximisation one."""
        return 1 if self.sense == "min" else -1

    def size(self) -> Tuple[int, int]:
        return len(self.rows), len(self.variables)

    def check(self) -> List[str]:
        """Everything structurally wrong with the model, worst first.

        Used before solving and again by the verifier, so a certificate can
        never be about a model that does not describe anything.
        """
        problems: List[str] = []
        if self.sense not in ("min", "max"):
            problems.append(f"objective sense {self.sense!r} is neither min nor max")
        for name, var in self.variables.items():
            if var.lower is not None and var.upper is not None and var.lower > var.upper:
                problems.append(f"variable {name}: lower bound exceeds upper bound")
        seen = set()
        for row in self.rows:
            if row.name in seen:
                problems.append(f"duplicate row name {row.name!r}")
            seen.add(row.name)
            if row.sense not in SENSES:
                problems.append(f"row {row.name}: unknown sense {row.sense!r}")
            for key in row.coeffs:
                if key not in self.variables:
                    problems.append(f"row {row.name}: unknown variable {key!r}")
        for key in self.objective:
            if key not in self.variables:
                problems.append(f"objective: unknown variable {key!r}")
        return problems

    def headline(self) -> str:
        rows, columns = self.size()
        kind = "MILP" if self.is_integer_program else "LP"
        return f"{kind} {self.name or '(unnamed)'}: {rows} rows, {columns} variables"

    # -- the reduction ---------------------------------------------------

    def to_standard(self) -> "StandardForm":
        problems = self.check()
        if problems:
            raise ValueError("model is not well formed: " + "; ".join(problems))

        columns: List[str] = []
        terms: Dict[str, List[Tuple[int, Fraction]]] = {}
        shifts: Dict[str, Fraction] = {}
        for name, var in self.variables.items():
            shift = var.lower if var.lower is not None else ZERO
            shifts[name] = shift
            if var.lower is None:
                plus = len(columns)
                columns.append(f"{name}+")
                minus = len(columns)
                columns.append(f"{name}-")
                terms[name] = [(plus, ONE), (minus, -ONE)]
            else:
                column = len(columns)
                columns.append(name)
                terms[name] = [(column, ONE)]
        structural = len(columns)

        pending: List[Tuple[Optional[str], str, Fraction, Dict[int, Fraction]]] = []
        for row in self.rows:
            rhs = row.rhs
            coeffs: Dict[int, Fraction] = {}
            for name, weight in row.coeffs.items():
                rhs -= weight * shifts[name]
                for column, sign in terms[name]:
                    coeffs[column] = coeffs.get(column, ZERO) + weight * sign
            pending.append((row.name, row.sense, rhs, coeffs))
        for name, var in self.variables.items():
            if var.upper is None:
                continue
            rhs = var.upper - shifts[name]
            pending.append((None, "<=", rhs, dict(terms[name])))

        row_count = len(pending)
        row_source: List[Optional[str]] = []
        row_scale: List[Fraction] = []
        rows: List[List[Fraction]] = []
        right: List[Fraction] = []
        slack_of: List[Optional[int]] = []
        scale_of: List[str] = []
        for source, sense, rhs, coeffs in pending:
            scale = ONE if rhs >= 0 else -ONE
            row_source.append(source)
            row_scale.append(scale)
            scale_of.append(sense if scale > 0 else FLIP[sense])
            right.append(rhs * scale)
            rows.append([ZERO] * structural)
            for column, value in coeffs.items():
                rows[-1][column] = value * scale
            slack_of.append(None)

        total_columns = structural
        for index, sense in enumerate(scale_of):
            if sense in ("<=", ">="):
                slack_of[index] = total_columns
                total_columns += 1
                for row in rows:
                    row.append(ZERO)
                rows[index][slack_of[index]] = ONE if sense == "<=" else -ONE

        basis_hint: List[Optional[int]] = [
            slack_of[i] if scale_of[i] == "<=" else None for i in range(row_count)
        ]

        direction = self.direction()
        coefficients = [ZERO] * total_columns
        offset = self.offset
        for name, var in self.variables.items():
            weight = self.objective.get(name, ZERO)
            if not weight:
                continue
            offset += weight * shifts[name]
            for column, sign in terms[name]:
                coefficients[column] += direction * weight * sign

        return StandardForm(
            model=self,
            columns=columns + [f"s{i}" for i in range(total_columns - structural)],
            terms=terms,
            shifts=shifts,
            A=rows,
            b=right,
            c=coefficients,
            offset=offset * direction,
            direction=direction,
            row_source=row_source,
            row_scale=row_scale,
            row_sense=scale_of,
            basis_hint=basis_hint,
            structural=structural,
        )


@dataclass
class StandardForm:
    """``min c.y  s.t.  A y = b, y >= 0`` plus the map back to the model."""

    model: Model
    columns: List[str]
    terms: Dict[str, List[Tuple[int, Fraction]]]
    shifts: Dict[str, Fraction]
    A: List[List[Fraction]]
    b: List[Fraction]
    c: List[Fraction]
    offset: Fraction
    direction: int
    row_source: List[Optional[str]]
    row_scale: List[Fraction]
    row_sense: List[str]
    basis_hint: List[Optional[int]]
    structural: int

    @property
    def row_count(self) -> int:
        return len(self.A)

    @property
    def column_count(self) -> int:
        return len(self.c)

    def to_model_point(self, standard_point: Sequence[Fraction]) -> Dict[str, Fraction]:
        point: Dict[str, Fraction] = {}
        for name, var in self.model.variables.items():
            total = self.shifts[name]
            for column, sign in self.terms[name]:
                total += sign * standard_point[column]
            point[name] = total
        return point

    def to_model_direction(self, standard_direction: Sequence[Fraction]) -> Dict[str, Fraction]:
        """A direction transforms without the shift: only the signs matter.

        Using ``to_model_point`` here would translate the ray by the variable's
        lower bound, which is the kind of bug that produces a confidently wrong
        answer -- the direction would still look plausible, and the objective
        would still improve along it, but the ray would leave the feasible set.
        """
        out: Dict[str, Fraction] = {}
        for name in self.model.variables:
            out[name] = sum((sign * standard_direction[column]
                             for column, sign in self.terms[name]), Fraction(0))
        return out

    def objective_from_standard(self, standard_value: Fraction) -> Fraction:
        """Turn the minimisation value back into the model's own sense."""
        return standard_value * self.direction

    def dual_to_model(self, standard_dual: Sequence[Fraction]) -> Dict[str, Fraction]:
        """Map row multipliers of the standard form onto the model's rows.

        A scaled row flips the sign of its multiplier; a row that exists only
        to carry an upper bound has no model row to land on and is dropped.
        What remains is exactly the multiplier a reader can apply to the
        original constraints, which is what the certificate stores.
        """
        out: Dict[str, Fraction] = {}
        for index, source in enumerate(self.row_source):
            if source is None:
                continue
            out[source] = out.get(source, ZERO) + standard_dual[index] * self.row_scale[index]
        return out

    def describe_reduction(self) -> List[str]:
        lines = []
        for index, source in enumerate(self.row_source):
            if source is None:
                lines.append(f"row {index}: upper-bound row, sense {self.row_sense[index]}")
            elif self.row_scale[index] < 0:
                lines.append(f"row {index}: {source} multiplied by -1 to keep the right side non-negative")
        return lines


def load(coefficients: Dict[str, Fraction], rows: Sequence[Tuple[str, Dict[str, Fraction], str, Fraction]],
         sense: str = "min") -> Model:
    """Small helper for tests and examples: build a model from literals."""
    model = Model(sense=sense)
    for name in coefficients:
        model.var(name)
    for name, coeffs, row_sense, rhs in rows:
        for key in coeffs:
            if key not in model.variables:
                model.var(key)
        model.row(name, coeffs, row_sense, rhs)
    model.set_objective(coefficients)
    return model


__all__ = ["Variable", "Row", "Model", "StandardForm", "load", "pretty", "SENSES", "FLIP"]
