"""The verifier.  It does not import the solver, and that is the whole point.

Everything below is written against the certificate's own JSON: it parses the
model, rebuilds the arithmetic, and re-derives each condition from the
definition of a linear program.  It shares two functions with the rest of the
package -- ``rational.parse`` and ``rational.show`` -- because turning ``"7/3"``
into a fraction is not where solver bugs live.  It shares nothing else: no
``Model``, no ``StandardForm``, no tableau.

The output is an audit trail, not a boolean.  A failing check says which
variable, which bound, and by how much, because "invalid certificate" is not a
useful thing to tell someone who is trying to check your work.

Four theorems are being relied on, and each is stated where it is used:

* weak duality -- for any feasible ``x`` and any sign-correct ``y``, the dual
  value is a lower bound on the primal objective (minimisation);
* strong duality -- when a feasible primal and a feasible dual have the same
  value, both are optimal;
* Farkas' lemma -- an unbounded improving direction of the *dual* of the
  zero-cost problem means the primal has no feasible point at all;
* branch-and-bound coverage -- floor/ceil branching partitions the integer
  points of a node, so a tree whose leaves are all closed leaves no integer
  point unaccounted for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .rational import ONE, ZERO, parse, show

MAX_DETAILS = 4


class CertificateError(ValueError):
    """The document is not a certificate at all (as opposed to a wrong one)."""


@dataclass
class Check:
    label: str
    ok: bool
    detail: str = ""


@dataclass
class Verdict:
    ok: bool
    kind: str
    checks: List[Check] = field(default_factory=list)
    message: str = ""

    def failed(self) -> List[Check]:
        return [check for check in self.checks if not check.ok]

    def report(self) -> str:
        lines = []
        for check in self.checks:
            mark = "ok  " if check.ok else "FAIL"
            line = f"  [{mark}] {check.label}"
            if check.detail:
                line += f"  --  {check.detail}"
            lines.append(line)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# An independent reading of the model
# ---------------------------------------------------------------------------


@dataclass
class Constraint:
    name: str
    sense: str
    rhs: Fraction
    coeffs: Dict[str, Fraction]


class Problem:
    """A second, deliberately simple representation of the same model."""

    def __init__(self, sense: str) -> None:
        if sense not in ("min", "max"):
            raise CertificateError(f"objective sense {sense!r} is not min or max")
        self.sense = sense
        self.offset = ZERO
        self.objective: Dict[str, Fraction] = {}
        self.order: List[str] = []
        self.lower: Dict[str, Optional[Fraction]] = {}
        self.upper: Dict[str, Optional[Fraction]] = {}
        self.integer: Set[str] = set()
        self.rows: List[Constraint] = []

    # -- construction ----------------------------------------------------

    def add_variable(self, name: str, lower: Optional[Fraction],
                     upper: Optional[Fraction], integer: bool) -> None:
        if name in self.lower:
            raise CertificateError(f"variable {name!r} is defined twice")
        if lower is not None and upper is not None and lower > upper:
            raise CertificateError(f"variable {name!r} has lower > upper")
        self.order.append(name)
        self.lower[name] = lower
        self.upper[name] = upper
        if integer:
            self.integer.add(name)

    def add_row(self, name: str, sense: str, rhs: Fraction,
                coeffs: Dict[str, Fraction]) -> None:
        if sense not in ("<=", ">=", "="):
            raise CertificateError(f"row {name!r} has sense {sense!r}")
        if any(row.name == name for row in self.rows):
            raise CertificateError(f"row {name!r} is defined twice")
        for key in coeffs:
            if key not in self.lower:
                raise CertificateError(f"row {name!r} mentions unknown variable {key!r}")
        self.rows.append(Constraint(name, sense, rhs, dict(coeffs)))

    def copy(self) -> "Problem":
        clone = Problem(self.sense)
        clone.offset = self.offset
        clone.objective = dict(self.objective)
        clone.order = list(self.order)
        clone.lower = dict(self.lower)
        clone.upper = dict(self.upper)
        clone.integer = set(self.integer)
        clone.rows = [Constraint(row.name, row.sense, row.rhs, dict(row.coeffs))
                      for row in self.rows]
        return clone

    # -- evaluation ------------------------------------------------------

    @property
    def direction(self) -> int:
        return 1 if self.sense == "min" else -1

    def value(self, point: Dict[str, Fraction]) -> Fraction:
        total = self.offset
        for name, weight in self.objective.items():
            total += weight * point.get(name, ZERO)
        return total

    def row_value(self, row: Constraint, point: Dict[str, Fraction]) -> Fraction:
        total = ZERO
        for name, weight in row.coeffs.items():
            total += weight * point.get(name, ZERO)
        return total


def read_problem(doc: Any) -> Problem:
    if not isinstance(doc, dict):
        raise CertificateError("the model must be an object")
    for key in ("sense", "variables", "rows", "objective"):
        if key not in doc:
            raise CertificateError(f"the model is missing {key!r}")
    problem = Problem(str(doc["sense"]))
    problem.offset = parse(doc.get("offset", "0"))
    for entry in doc["variables"]:
        if not isinstance(entry, dict) or "name" not in entry:
            raise CertificateError("every variable needs a name")
        name = str(entry["name"])
        problem.add_variable(name,
                             _optional(entry.get("lower")),
                             _optional(entry.get("upper")),
                             bool(entry.get("integer", False)))
    for entry in doc["rows"]:
        if not isinstance(entry, dict) or "name" not in entry:
            raise CertificateError("every row needs a name")
        coeffs = {str(key): parse(value) for key, value in (entry.get("coeffs") or {}).items()}
        problem.add_row(str(entry["name"]), str(entry.get("sense")), parse(entry.get("rhs", "0")),
                        coeffs)
    for name, weight in (doc["objective"] or {}).items():
        if str(name) not in problem.lower:
            raise CertificateError(f"objective mentions unknown variable {name!r}")
        problem.objective[str(name)] = parse(weight)
    return problem


def _optional(value: Any) -> Optional[Fraction]:
    return None if value is None else parse(value)


def canonical(doc: Dict[str, Any]) -> Any:
    """A form of the model document that ignores ordering but nothing else."""
    return (
        doc.get("sense"),
        str(parse(doc.get("offset", "0"))),
        tuple(sorted((str(k), str(parse(v))) for k, v in (doc.get("objective") or {}).items())),
        tuple(sorted((str(v["name"]), _text(v.get("lower")), _text(v.get("upper")),
                      bool(v.get("integer", False))) for v in doc.get("variables", []))),
        tuple(sorted((str(r["name"]), str(r.get("sense")), str(parse(r.get("rhs", "0"))),
                      tuple(sorted((str(k), str(parse(v))) for k, v in (r.get("coeffs") or {}).items())))
                     for r in doc.get("rows", []))),
    )


def _text(value: Any) -> Optional[str]:
    return None if value is None else str(parse(value))


# ---------------------------------------------------------------------------
# The conditions
# ---------------------------------------------------------------------------


def _join(items: List[str]) -> str:
    if not items:
        return ""
    head = items[:MAX_DETAILS]
    text = "; ".join(head)
    if len(items) > MAX_DETAILS:
        text += f"; and {len(items) - MAX_DETAILS} more"
    return text


def check_point(problem: Problem, point: Dict[str, Fraction]) -> Check:
    """Every variable present, inside its bounds, every row satisfied."""
    missing = [name for name in problem.order if name not in point]
    extra = [name for name in point if name not in problem.lower]
    if missing or extra:
        detail = []
        if missing:
            detail.append("missing " + ", ".join(missing[:MAX_DETAILS]))
        if extra:
            detail.append("unknown " + ", ".join(extra[:MAX_DETAILS]))
        return Check("the point names every variable once", False, "; ".join(detail))

    outside = []
    for name in problem.order:
        value = point[name]
        low = problem.lower[name]
        high = problem.upper[name]
        if low is not None and value < low:
            outside.append(f"{name} = {show(value)} is below its lower bound {show(low)}")
        if high is not None and value > high:
            outside.append(f"{name} = {show(value)} is above its upper bound {show(high)}")
    bounds_ok = not outside
    if not bounds_ok:
        return Check("every variable respects its bounds", False, _join(outside))

    broken = []
    for row in problem.rows:
        left = problem.row_value(row, point)
        if row.sense == "<=" and left > row.rhs:
            broken.append(f"{row.name}: {show(left)} > {show(row.rhs)}")
        elif row.sense == ">=" and left < row.rhs:
            broken.append(f"{row.name}: {show(left)} < {show(row.rhs)}")
        elif row.sense == "=" and left != row.rhs:
            broken.append(f"{row.name}: {show(left)} != {show(row.rhs)}")
    if broken:
        return Check("every row holds", False, _join(broken))
    return Check("the point is feasible", True,
                 f"{len(problem.rows)} rows, {len(problem.order)} bounds satisfied exactly")


def check_multipliers(problem: Problem, y: Dict[str, Fraction],
                      direction: int = 1) -> Check:
    missing = [row.name for row in problem.rows if row.name not in y]
    extra = [name for name in y if all(row.name != name for row in problem.rows)]
    if missing or extra:
        detail = []
        if missing:
            detail.append("missing " + ", ".join(missing[:MAX_DETAILS]))
        if extra:
            detail.append("unknown " + ", ".join(extra[:MAX_DETAILS]))
        return Check("the multipliers name every row once", False, "; ".join(detail))

    wrong = []
    for row in problem.rows:
        value = direction * y[row.name]
        if row.sense == "<=" and value > 0:
            wrong.append(f"{row.name} is a <= row but its multiplier is {show(value)} > 0")
        elif row.sense == ">=" and value < 0:
            wrong.append(f"{row.name} is a >= row but its multiplier is {show(value)} < 0")
    if wrong:
        return Check("multiplier signs match the row senses", False, _join(wrong))
    return Check("multiplier signs match the row senses", True,
                 "<= rows non-positive, >= rows non-negative, = rows free")


def gradient(problem: Problem, y: Dict[str, Fraction],
             weights: Optional[Dict[str, Fraction]] = None) -> Dict[str, Fraction]:
    """``sum_r y_r * a_rj`` for every variable, optionally with a cost vector."""
    out = {name: (weights or {}).get(name, ZERO) for name in problem.order}
    for row in problem.rows:
        weight = y[row.name]
        if not weight:
            continue
        for name, coefficient in row.coeffs.items():
            out[name] -= weight * coefficient
    return out


def check_reduced_costs(problem: Problem, point: Dict[str, Fraction],
                        reduced: Dict[str, Fraction], direction: int = 1,
                        label: str = "reduced costs agree with the active bounds") -> Check:
    """The sign of each reduced cost must match which bound the variable sits on.

    If a variable is strictly inside its interval, moving either way must be
    exactly break-even.  At its lower bound it must not pay to increase, at its
    upper bound not to decrease.  A variable that is free in a direction has no
    multiplier on that side, so the sign is forced.
    """
    wrong = []
    for name in problem.order:
        value = point[name]
        low = problem.lower[name]
        high = problem.upper[name]
        cost = direction * reduced[name]
        if low is None and high is None:
            if cost != 0:
                wrong.append(f"{name} is free but its reduced cost is {show(cost)}")
            continue
        if low is None:
            if value < high and cost != 0:
                wrong.append(f"{name} can rise but its reduced cost is {show(cost)}")
            elif value == high and cost > 0:
                wrong.append(f"{name} is at its upper bound but costs {show(cost)} to lower")
            continue
        if high is None:
            if value > low and cost != 0:
                wrong.append(f"{name} can fall but its reduced cost is {show(cost)}")
            elif value == low and cost < 0:
                wrong.append(f"{name} is at its lower bound but pays {show(-cost)} to rise")
            continue
        if low == high:
            continue
        if value == low and cost < 0:
            wrong.append(f"{name} is at its lower bound but pays {show(-cost)} to rise")
        elif value == high and cost > 0:
            wrong.append(f"{name} is at its upper bound but pays {show(cost)} to fall")
        elif value != low and value != high and cost != 0:
            wrong.append(f"{name} is strictly between its bounds but its reduced cost is {show(cost)}")
    if wrong:
        return Check(label, False, _join(wrong))
    return Check(label, True, "complementary slackness holds at every bound")


def dual_value(problem: Problem, y: Dict[str, Fraction],
               reduced: Dict[str, Fraction], direction: int = 1) -> Fraction:
    """The Lagrangian objective, at a point where every variable cancels.

    For a minimisation this is ``sum y_r b_r + sum max(r,0) l - sum max(-r,0) u``
    and by weak duality it is a lower bound on every feasible point.  A
    maximisation is the same statement with the sign of the objective flipped,
    which is what ``direction`` does; the multipliers themselves are already
    stored as shadow prices, so they do not change.
    """
    total = ZERO
    for row in problem.rows:
        total += y[row.name] * row.rhs
    for name in problem.order:
        cost = direction * reduced[name]
        low = problem.lower[name]
        high = problem.upper[name]
        if low is not None and cost > 0:
            total += direction * cost * low
        if high is not None and cost < 0:
            total += direction * cost * high
    return total


def _values_match(problem: Problem, claimed: Fraction, actual: Fraction) -> bool:
    return claimed == actual


# ---------------------------------------------------------------------------
# The six kinds
# ---------------------------------------------------------------------------


def verify_optimal(problem: Problem, witness: Dict[str, Any],
                   claim: Dict[str, Any]) -> List[Check]:
    checks: List[Check] = []
    point = _point(witness.get("x"), problem, "x")
    y = _point(witness.get("y"), problem, "y", rows=True)
    feasible = check_point(problem, point)
    checks.append(feasible)
    if not feasible.ok:
        return checks
    checks.append(check_multipliers(problem, y, direction=problem.direction))

    reduced = gradient(problem, y, problem.objective)
    checks.append(check_reduced_costs(problem, point, reduced, direction=problem.direction))

    primal = problem.value(point)
    dual = dual_value(problem, y, reduced, problem.direction) + problem.offset
    checks.append(Check(
        "primal and dual objectives coincide",
        _values_match(problem, primal, dual),
        f"primal {show(primal)}, dual {show(dual)}, gap {show(primal - dual)}"))

    claimed = parse(claim.get("objective", "0"))
    checks.append(Check("the claimed objective is the value at x", claimed == primal,
                        f"claimed {show(claimed)}, computed {show(primal)}"))
    return checks


def check_box_completion(problem: Problem, implied: Dict[str, Fraction]) -> Check:
    """Can the multipliers be completed by bound multipliers of the right sign?

    The sign of ``implied`` here is the negated gradient, because that is the
    convention the optimality check uses for reduced costs.  In those terms the
    bound multipliers are ``alpha = max(implied, 0)`` on the lower side and
    ``beta = max(-implied, 0)`` on the upper side.  A variable with no lower
    bound has no ``alpha`` to spend, so ``implied`` may not be positive; one
    with no upper bound has no ``beta``, so ``implied`` may not be negative.
    A free variable therefore forces ``implied = 0``.
    """
    wrong = []
    for name in problem.order:
        slope = implied[name]
        if problem.lower[name] is None and slope > 0:
            wrong.append(f"{name} has no lower bound but the multipliers need one of {show(slope)}")
        if problem.upper[name] is None and slope < 0:
            wrong.append(f"{name} has no upper bound but the multipliers need one of {show(-slope)}")
    if wrong:
        return Check("the multipliers can be completed by bound multipliers", False, _join(wrong))
    return Check("the multipliers can be completed by bound multipliers", True,
                 "every unspendable direction cancels exactly")


def verify_infeasible(problem: Problem, witness: Dict[str, Any]) -> List[Check]:
    checks: List[Check] = []
    y = _point(witness.get("y"), problem, "y", rows=True)
    checks.append(check_multipliers(problem, y))

    implied = gradient(problem, y)          # no cost vector: this is Farkas
    checks.append(check_box_completion(problem, implied))

    total = dual_value(problem, y, implied)
    checks.append(Check(
        "the implied bound is strictly positive",
        total > 0,
        f"0 >= {show(total)}" + ("" if total > 0 else " (not a contradiction)")))
    return checks


def verify_unbounded(problem: Problem, witness: Dict[str, Any],
                     claim: Dict[str, Any]) -> List[Check]:
    checks: List[Check] = []
    start = _point(witness.get("x0"), problem, "x0")
    direction = _point(witness.get("d"), problem, "d")
    feasible = check_point(problem, start)
    checks.append(feasible)
    if not feasible.ok:
        return checks

    if all(value == 0 for value in direction.values()):
        checks.append(Check("the direction is not zero", False, "every component is zero"))
        return checks
    checks.append(Check("the direction is not zero", True,
                        f"{sum(1 for v in direction.values() if v)} non-zero components"))

    bad_rows = []
    for row in problem.rows:
        slope = ZERO
        for name, weight in row.coeffs.items():
            slope += weight * direction[name]
        if row.sense == "<=" and slope > 0:
            bad_rows.append(f"{row.name} grows by {show(slope)} per unit of t")
        elif row.sense == ">=" and slope < 0:
            bad_rows.append(f"{row.name} falls by {show(-slope)} per unit of t")
        elif row.sense == "=" and slope != 0:
            bad_rows.append(f"{row.name} moves by {show(slope)} per unit of t")
    checks.append(Check("every row stays satisfied along the direction", not bad_rows,
                        _join(bad_rows) or f"{len(problem.rows)} rows hold for all t >= 0"))

    bad_bounds = []
    for name in problem.order:
        step = direction[name]
        if problem.lower[name] is not None and step < 0:
            bad_bounds.append(f"{name} would fall below its lower bound")
        if problem.upper[name] is not None and step > 0:
            bad_bounds.append(f"{name} would rise above its upper bound")
    checks.append(Check("every bound stays satisfied along the direction", not bad_bounds,
                        _join(bad_bounds) or "all bounds point the right way"))

    slope = ZERO
    for name, weight in problem.objective.items():
        slope += weight * direction[name]
    improving = problem.direction * slope < 0
    checks.append(Check("the objective improves along the direction", improving,
                        f"slope {show(slope)} per unit of t"))
    claimed = parse(claim.get("slope", "0"))
    checks.append(Check("the claimed slope is the computed slope", claimed == slope,
                        f"claimed {show(claimed)}, computed {show(slope)}"))
    return checks


def verify_integer_optimal(problem: Problem, witness: Dict[str, Any],
                           claim: Dict[str, Any]) -> List[Check]:
    checks: List[Check] = []
    incumbent = _point(witness.get("incumbent"), problem, "incumbent")
    feasible = check_point(problem, incumbent)
    checks.append(feasible)
    if not feasible.ok:
        return checks

    fractional = [name for name in problem.integer if incumbent[name].denominator != 1]
    checks.append(Check("the incumbent is integral on every integer variable", not fractional,
                        _join([f"{name} = {show(incumbent[name])}" for name in fractional])
                        or f"{len(problem.integer)} integer variables are whole numbers"))

    incumbent_value = problem.value(incumbent)
    claimed = parse(claim.get("objective", "0"))
    checks.append(Check("the claimed objective is the value at the incumbent",
                        claimed == incumbent_value,
                        f"claimed {show(claimed)}, computed {show(incumbent_value)}"))

    tree = witness.get("tree")
    if not isinstance(tree, dict):
        raise CertificateError("an integer certificate needs a tree")
    walker = _TreeWalker(problem, incumbent_value)
    walker.walk(tree, [], 0)
    checks.extend(walker.checks)
    checks.append(Check("every leaf is at least as bad as the incumbent",
                        walker.uncovered == 0,
                        f"{walker.leaves} leaves examined, {walker.uncovered} not covered"
                        if walker.uncovered else
                        f"{walker.leaves} leaves, all closed by bound or by infeasibility"))
    return checks


def verify_integer_infeasible(problem: Problem, witness: Dict[str, Any]) -> List[Check]:
    tree = witness.get("tree")
    if not isinstance(tree, dict):
        raise CertificateError("an integer certificate needs a tree")
    walker = _TreeWalker(problem, None)
    walker.walk(tree, [], 0)
    checks = list(walker.checks)
    checks.append(Check("no leaf is left open", walker.uncovered == 0,
                        f"{walker.leaves} leaves, every one proved infeasible"
                        if walker.uncovered == 0 else
                        f"{walker.uncovered} leaves are open"))
    return checks


class _TreeWalker:
    """Replays a branch-and-bound tree, one node at a time.

    Each node carries the LP it solved: a point and a multiplier vector over
    the model rows plus the branch rows above it.  The walker rebuilds those
    branch rows from the branch decisions themselves, so a tree that branches
    on the wrong side of the floor/ceil line is caught even if every node's
    LP certificate is internally perfect.
    """

    def __init__(self, problem: Problem, incumbent: Optional[Fraction]) -> None:
        self.problem = problem
        self.incumbent = incumbent
        self.checks: List[Check] = []
        self.leaves = 0
        self.uncovered = 0
        self.nodes = 0

    def walk(self, node: Dict[str, Any], path: List[Tuple[str, str, Fraction]],
             depth: int) -> None:
        self.nodes += 1
        if self.nodes > 200000:
            raise CertificateError("tree is deeper than any problem this tool can justify")
        local = self.problem.copy()
        for index, (name, sense, rhs) in enumerate(path):
            local.add_row(f"branch[{index}]", sense, rhs, {name: ONE})

        label = f"node {self.nodes} (depth {depth})"
        if "leaf" in node:
            self.leaves += 1
            if node["leaf"] == "infeasible":
                y = _point(node.get("y"), local, "y", rows=True)
                # Feasibility has no sense, so a Farkas multiplier keeps
                # the minimisation convention even inside a maximisation.
                sign = check_multipliers(local, y, 1)
                implied = gradient(local, y)
                total = dual_value(local, y, implied)
                ok = sign.ok and total > 0
                self.checks.append(Check(
                    f"{label}: infeasible",
                    ok,
                    f"implied bound {show(total)}" if ok else _why(sign, total)))
                if not ok:
                    self.uncovered += 1
                return
            # closed by bound: the node's own optimum is no better than the incumbent
            point = _point(node.get("x"), local, "x")
            y = _point(node.get("y"), local, "y", rows=True)
            value = self._node_value(local, point, y, node, label)
            if value is None:
                self.uncovered += 1
                return
            if self.incumbent is None:
                self.uncovered += 1
                self.checks.append(Check(f"{label}: closed by bound", False,
                                         "there is no incumbent to compare against"))
                return
            better = local.direction * (value - self.incumbent) >= 0
            self.checks.append(Check(
                f"{label}: closed by bound", better,
                f"bound {show(value)} against incumbent {show(self.incumbent)}" if better
                else f"bound {show(value)} is better than the incumbent {show(self.incumbent)}"))
            if not better:
                self.uncovered += 1
            return

        branch = node.get("branch")
        if not isinstance(branch, dict):
            raise CertificateError("an inner node needs a branch")
        point = _point(node.get("x"), local, "x")
        y = _point(node.get("y"), local, "y", rows=True)
        value = self._node_value(local, point, y, node, label)
        if value is None:
            self.uncovered += 1
            return

        name = str(branch.get("variable"))
        if name not in local.integer:
            self.uncovered += 1
            self.checks.append(Check(f"{label}: branches on an integer variable", False,
                                     f"{name!r} is not declared integer"))
            return
        split = parse(branch.get("value", "0"))
        agreed = point.get(name, ZERO) == split
        floor = split.numerator // split.denominator
        ceil = floor if split.denominator == 1 else floor + 1
        proper = split.denominator != 1 and floor < split < ceil
        self.checks.append(Check(
            f"{label}: branches at the node's own value", agreed and proper,
            f"{name} = {show(split)}, floor {floor}, ceil {ceil}" if agreed and proper
            else f"{name} = {show(point.get(name, ZERO))} in the LP but the branch says {show(split)}"))
        if not (agreed and proper):
            self.uncovered += 1

        down = {"name": name, "sense": "<=", "rhs": Fraction(floor)}
        up = {"name": name, "sense": ">=", "rhs": Fraction(ceil)}
        children = [("down", branch.get("down"), down), ("up", branch.get("up"), up)]
        for side, child, row in children:
            if not isinstance(child, dict):
                raise CertificateError(f"node is missing its {side} child")
            self.walk(child, path + [(row["name"], row["sense"], row["rhs"])], depth + 1)

    def _node_value(self, local: Problem, point: Dict[str, Fraction],
                    y: Dict[str, Fraction], node: Dict[str, Any],
                    label: str) -> Optional[Fraction]:
        feasible = check_point(local, point)
        if not feasible.ok:
            self.checks.append(Check(f"{label}: the node bound is valid", False,
                                     feasible.detail or feasible.label))
            return None
        signs = check_multipliers(local, y, local.direction)
        reduced = gradient(local, y, local.objective)
        stationarity = check_reduced_costs(local, point, reduced, direction=local.direction)
        primal = local.value(point)
        dual = dual_value(local, y, reduced, local.direction)
        bound = parse(node.get("bound", "0"))
        ok = (feasible.ok and signs.ok and stationarity.ok and primal == dual
              and dual == bound)
        detail = "node LP optimal at " + show(primal) if ok else _why(feasible, primal - dual)
        self.checks.append(Check(f"{label}: the node bound is valid", ok, detail))
        return dual if ok else None


def _why(check: Check, gap: Fraction) -> str:
    if not check.ok:
        return check.detail or check.label
    return f"duality gap {show(gap)}"


def _corner(problem: Problem) -> Dict[str, Fraction]:
    """A point on the corner of the box, used only to test sign conditions.

    For an infeasibility certificate the point is irrelevant -- only the sign
    pattern of the multipliers matters -- but the boundary check needs *some*
    point, and the corner where each variable sits at a finite bound is the one
    that makes every complementary-slackness condition readable.
    """
    point = {}
    for name in problem.order:
        low = problem.lower[name]
        high = problem.upper[name]
        point[name] = low if low is not None else (high if high is not None else ZERO)
    return point


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def verify(doc: Any, expected: Optional[Dict[str, Any]] = None) -> Verdict:
    """Check a certificate, optionally against the model it claims to be about."""
    if not isinstance(doc, dict):
        raise CertificateError("a certificate is a JSON object")
    if doc.get("format") != "facet-certificate":
        raise CertificateError(f"not a facet certificate: format={doc.get('format')!r}")
    if doc.get("version") != 1:
        raise CertificateError(f"unknown certificate version {doc.get('version')!r}")
    kind = str(doc.get("kind"))
    claim = doc.get("claim") or {}
    witness = doc.get("witness") or {}
    checks: List[Check] = []

    if expected is not None:
        same = canonical(expected) == canonical(doc.get("model") or {})
        checks.append(Check("the certificate is about this model", same,
                            "identical variables, rows, objective and senses" if same
                            else "the model in the certificate differs from the one supplied"))
        if not same:
            return Verdict(False, kind, checks, "certificate is for a different model")

    problem = read_problem(doc.get("model"))
    checks.append(Check("the model is well formed", True,
                        f"{len(problem.rows)} rows, {len(problem.order)} variables, "
                        f"{len(problem.integer)} integer"))

    if kind == "optimal":
        checks.extend(verify_optimal(problem, witness, claim))
    elif kind == "infeasible":
        checks.extend(verify_infeasible(problem, witness))
    elif kind == "unbounded":
        checks.extend(verify_unbounded(problem, witness, claim))
    elif kind == "integer-optimal":
        checks.extend(verify_integer_optimal(problem, witness, claim))
    elif kind == "integer-infeasible":
        checks.extend(verify_integer_infeasible(problem, witness))
    elif kind == "feasible":
        point = _point(witness.get("incumbent"), problem, "incumbent")
        checks.append(check_point(problem, point))
        fractional = [name for name in problem.integer if point[name].denominator != 1]
        checks.append(Check("the point is integral where it must be", not fractional,
                            _join([f"{name} = {show(point[name])}" for name in fractional])
                            or "all integer variables are whole"))
        checks.append(Check("no optimality is claimed", True,
                            "this document proves feasibility only"))
    else:
        raise CertificateError(f"unknown certificate kind {kind!r}")

    ok = all(check.ok for check in checks)
    message = "all checks passed" if ok else f"{len([c for c in checks if not c.ok])} check(s) failed"
    return Verdict(ok, kind, checks, message)


def _point(raw: Any, problem: Problem, label: str,
           rows: bool = False) -> Dict[str, Fraction]:
    if not isinstance(raw, dict):
        raise CertificateError(f"witness.{label} must be an object of exact numbers")
    return {str(name): parse(value) for name, value in raw.items()}


__all__ = ["Check", "Verdict", "Problem", "CertificateError", "verify", "read_problem",
           "canonical", "gradient", "dual_value"]
