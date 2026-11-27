"""A reader for the LP file format, restricted to what this solver can prove.

The subset is deliberate: one row per line, `<=`/`>=`/`=` only, no ranges, no
semi-continuous variables, no quadratic terms.  Everything in it maps onto a
constraint the certificate format can state, which is the point -- a parser that
accepts more than the verifier can check would be a hole, not a feature.

    \\ a comment
    Minimize
     cost: 3 x1 + 4 x2 + 5 x3
    Subject To
     protein: 2 x1 + 3 x2 + x3 >= 8
     budget:  x1 + x2 + 2 x3 <= 12
    Bounds
     0 <= x1 <= 10
     x2 free
    Generals
     x3
    End

Numbers may be integers, decimals, fractions or scientific notation, and are
read exactly: ``0.1`` becomes 1/10, not the nearest double.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .model import Model
from .rational import ZERO, Fraction, parse as parse_number

SECTIONS = {
    "minimize": "objective", "minimum": "objective", "min": "objective",
    "maximize": "objective", "maximum": "objective", "max": "objective",
    "subject to": "rows", "such that": "rows", "st": "rows", "s.t.": "rows",
    "bounds": "bounds", "bound": "bounds",
    "general": "generals", "generals": "generals", "gen": "generals",
    "binary": "binaries", "binaries": "binaries", "bin": "binaries",
    "end": "end",
}

TOKEN = re.compile(r"[+-]|[0-9]+(?:\.[0-9]+)?(?:/[0-9]+)?(?:[eE][+-]?[0-9]+)?"
                   r"|[A-Za-z_][A-Za-z0-9_.]*|\S")
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
NUMBER = re.compile(r"^[0-9]+(?:\.[0-9]+)?(?:/[0-9]+)?(?:[eE][+-]?[0-9]+)?$")
SENSES = {"<=": "<=", "=<": "<=", ">=": ">=", "=>": ">=", "=": "="}


class LpError(ValueError):
    """A problem with the file, reported with a line number."""


def read(path: str) -> Model:
    with open(path, "r", encoding="utf-8") as handle:
        return loads(handle.read(), name=path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1])


def loads(text: str, name: str = "") -> Model:
    sections: List[Tuple[str, int, str]] = []
    current = None
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("\\", 1)[0].strip()
        if not line:
            continue
        key = line.lower()
        if key in SECTIONS:
            current = SECTIONS[key]
            if current == "end":
                break
            continue
        if current is None:
            raise LpError(f"line {number}: text before the first section header")
        sections.append((current, number, line))

    objective_lines = [(n, t) for s, n, t in sections if s == "objective"]
    row_lines = [(n, t) for s, n, t in sections if s == "rows"]
    bound_lines = [(n, t) for s, n, t in sections if s == "bounds"]
    general_lines = [(n, t) for s, n, t in sections if s == "generals"]
    binary_lines = [(n, t) for s, n, t in sections if s == "binaries"]

    if len(objective_lines) != 1:
        raise LpError("exactly one objective line is required (write it on one line)")
    sense = "min" if _objective_sense(text) == "min" else "max"

    model = Model(name, sense)
    body = objective_lines[0][1]
    if ":" in body:
        body = body.split(":", 1)[1]
    coefficients, constant = _linear(body, objective_lines[0][0])

    declared: List[str] = []
    for name_seen in coefficients:
        if name_seen not in declared:
            declared.append(name_seen)
    row_specs = [(number, _split_row(text_line, number)) for number, text_line in row_lines]
    for number, (label, body_text, row_sense, rhs_text) in row_specs:
        coeffs, extra = _linear(body_text, number)
        if extra != 0:
            raise LpError(f"line {number}: a constant inside a row is not supported; "
                          f"move it to the right-hand side")
        for name_seen in coeffs:
            if name_seen not in declared:
                declared.append(name_seen)
    for source in (general_lines, binary_lines):
        for number, text_line in source:
            for token in text_line.replace(",", " ").split():
                if not NAME.match(token):
                    raise LpError(f"line {number}: {token!r} is not a variable name")
                if token not in declared:
                    declared.append(token)

    for name_seen in declared:
        model.var(name_seen, ZERO, None)

    for number, (label, body_text, row_sense, rhs_text) in row_specs:
        coeffs, _ = _linear(body_text, number)
        rhs = _single_number(rhs_text, number)
        model.row(label, coeffs, row_sense, rhs)

    for number, text_line in bound_lines:
        _apply_bound(model, text_line, number)
    for number, text_line in general_lines:
        for token in text_line.replace(",", " ").split():
            _mark_integer(model, token, number)
    for number, text_line in binary_lines:
        for token in text_line.replace(",", " ").split():
            _mark_integer(model, token, number)
            var = model.variables[token]
            model.variables[token] = type(var)(var.name, ZERO, Fraction(1), True)

    model.set_objective(coefficients, constant)
    return model


def _objective_sense(text: str) -> str:
    for raw in text.splitlines():
        line = raw.split("\\", 1)[0].strip().lower()
        if line in SECTIONS and SECTIONS[line] == "objective":
            return "min" if line.startswith("min") else "max"
    return "min"


def _split_row(line: str, number: int) -> Tuple[str, str, str, str]:
    label = f"r{number}"
    body = line
    if ":" in body:
        head, rest = body.split(":", 1)
        if NAME.match(head.strip()) or re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", head.strip()):
            label = head.strip()
            body = rest.strip()
        else:
            raise LpError(f"line {number}: {head!r} is not a usable row name")
    for token in ("<=", "=<", ">=", "=>", "="):
        if token in body:
            left, right = body.split(token, 1)
            if not left.strip() or not right.strip():
                raise LpError(f"line {number}: both sides of {token} are required")
            return label, left.strip(), SENSES[token], right.strip()
    raise LpError(f"line {number}: no sense (<, <=, =, >=, >) found in the row")


def _single_number(text: str, number: int) -> Fraction:
    body = text.strip()
    if NUMBER.match(body):
        return parse_number(body)
    pieces = [piece for piece in body.replace(" ", "").split("+") if piece]
    if len(pieces) != 1:
        raise LpError(f"line {number}: the right-hand side must be a single number, got {text!r}")
    try:
        return parse_number(pieces[0])
    except (ValueError, TypeError) as problem:
        raise LpError(f"line {number}: {problem}") from None


def _bound_names(line: str, number: int) -> List[str]:
    names = []
    for token in TOKEN.findall(line):
        if NAME.match(token) and token.lower() not in ("free", "inf", "infinity"):
            names.append(token)
    return names


def _apply_bound(model: Model, line: str, number: int) -> None:
    tokens = TOKEN.findall(line)
    lowered = line.lower().strip()
    if lowered.endswith("free"):
        name = tokens[0]
        if name not in model.variables:
            raise LpError(f"line {number}: unknown variable {name!r}")
        var = model.variables[name]
        model.variables[name] = type(var)(var.name, None, None, var.integer)
        return
    parts = re.split(r"(<=|>=|=|=<|=>)", line)
    if len(parts) == 1:
        raise LpError(f"line {number}: cannot read the bound {line!r}")
    if len(parts) == 3:
        left, operator, right = parts[0].strip(), parts[1], parts[2].strip()
        names = [token for token in TOKEN.findall(left + " " + right) if NAME.match(token)]
        if len(names) != 1:
            raise LpError(f"line {number}: a bound needs exactly one variable")
        name = names[0]
        if left and NAME.match(left.split()[0]) and left.split()[0] == name:
            value = _single_number(right, number)
            _set_side(model, name, operator, value, number)
        else:
            value = _single_number(left, number)
            _set_side(model, name, _mirror(operator), value, number)
        return
    if len(parts) == 5:
        low, first, name, second, high = (part.strip() for part in parts)
        if not NAME.match(name):
            raise LpError(f"line {number}: the middle of a two-sided bound must be a variable")
        # ``5 <= x`` constrains x from below, even though the operator reads
        # as a less-than: the variable is on the right, so the relation mirrors.
        _set_side(model, name, _mirror(first), _single_number(low, number), number)
        _set_side(model, name, second, _single_number(high, number), number)
        return
    raise LpError(f"line {number}: cannot read the bound {line!r}")


def _mirror(operator: str) -> str:
    return {"<=": ">=", ">=": "<=", "=<": ">=", "=>": "<=", "=": "="}[operator]


def _set_side(model: Model, name: str, operator: str, value: Fraction, number: int) -> None:
    if name not in model.variables:
        raise LpError(f"line {number}: unknown variable {name!r}")
    var = model.variables[name]
    low, high = var.lower, var.upper
    if operator in ("<=", "=<"):
        high = value
    elif operator in (">=", "=>"):
        low = value
    else:
        low = high = value
    if low is not None and high is not None and low > high:
        raise LpError(f"line {number}: bounds on {name!r} are inverted")
    model.variables[name] = type(var)(var.name, low, high, var.integer)


def _mark_integer(model: Model, name: str, number: int) -> None:
    if name not in model.variables:
        raise LpError(f"line {number}: unknown variable {name!r}")
    var = model.variables[name]
    model.variables[name] = type(var)(var.name, var.lower, var.upper, True)


def _linear(text: str, number: int) -> Tuple[Dict[str, Fraction], Fraction]:
    tokens = TOKEN.findall(text)
    coefficients: Dict[str, Fraction] = {}
    constant = ZERO
    sign = 1
    index = 0
    seen = False
    while index < len(tokens):
        token = tokens[index]
        if token in ("+", "-"):
            sign = 1 if token == "+" else -1
            index += 1
            continue
        weight: Optional[Fraction] = None
        if NUMBER.match(token):
            weight = parse_number(token)
            index += 1
        if index < len(tokens) and tokens[index] == "*":
            index += 1
        if index < len(tokens) and NAME.match(tokens[index]) and tokens[index].lower() not in ("free",):
            name = tokens[index]
            index += 1
            coefficients[name] = coefficients.get(name, ZERO) + sign * (weight if weight is not None else 1)
        elif weight is not None:
            constant += sign * weight
        else:
            raise LpError(f"line {number}: cannot read {token!r} in {text!r}")
        seen = True
        sign = 1
    if not seen:
        raise LpError(f"line {number}: the expression is empty")
    return {name: value for name, value in coefficients.items() if value}, constant


def dump(model: Model) -> str:
    """Write a model back out in the same subset, so round trips are checks."""
    lines = ["\\ written by facet", "Minimize" if model.sense == "min" else "Maximize"]
    terms = model.objective
    body = " ".join(_term(name, weight, first=(index == 0))
                    for index, (name, weight) in enumerate(terms.items()))
    if model.offset:
        body += f" + {model.offset}" if model.offset > 0 else f" - {abs(model.offset)}"
    lines.append(f" cost: {body or '0'}")
    lines.append("Subject To")
    for row in model.rows:
        body = " ".join(_term(name, weight, first=(index == 0))
                        for index, (name, weight) in enumerate(row.coeffs.items()))
        lines.append(f" {row.name}: {body or '0'} {row.sense} {row.rhs}")
    bounded = [var for var in model.variables.values()
               if var.lower != ZERO or var.upper is not None]
    if bounded:
        lines.append("Bounds")
        for var in bounded:
            if var.lower is None and var.upper is None:
                lines.append(f" {var.name} free")
            elif var.lower is None:
                lines.append(f" {var.name} <= {var.upper}")
            elif var.upper is None:
                lines.append(f" {var.name} >= {var.lower}")
            elif var.lower == var.upper:
                lines.append(f" {var.name} = {var.lower}")
            else:
                lines.append(f" {var.lower} <= {var.name} <= {var.upper}")
    integers = [var.name for var in model.variables.values() if var.integer]
    if integers:
        lines.append("Generals")
        lines.append(" " + " ".join(integers))
    lines.append("End")
    return "\n".join(lines) + "\n"


def _term(name: str, weight: Fraction, first: bool) -> str:
    magnitude = abs(weight)
    body = name if magnitude == 1 else f"{magnitude} {name}"
    if first:
        return body if weight > 0 else f"- {body}"
    return ("+ " if weight > 0 else "- ") + body


__all__ = ["read", "loads", "dump", "LpError", "SECTIONS"]
