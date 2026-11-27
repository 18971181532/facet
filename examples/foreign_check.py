#!/usr/bin/env python3
"""Check a facet certificate without importing facet.

This file is the point of the whole project.  It reads the JSON a solve wrote,
rebuilds the model from the numbers in that JSON, and confirms the claim with
nothing but ``json`` and ``fractions`` -- no solver, no tableau, no tolerance,
and no code from the package that produced the file.

Run it after writing a certificate:

    python run.py solve mix --cert mix.json
    python examples/foreign_check.py mix.json

The mathematics, in five lines.  Write the model as ``min c'x`` (a
maximisation becomes a minimisation of ``-c``).  Pick any multipliers ``y``,
one per row, and let ``r = c - A'y``.  Then

    c'x  =  y'(Ax) + r'x
         =  y'b - y'(b - Ax) + r'x

Every row with ``y_r`` of the correct sign makes ``y_r (b_r - a_r'x) <= 0`` at
a feasible point, so ``-y'(b - Ax) >= 0``, and every variable contributes at
least ``min(r_j low_j, r_j high_j)``.  So the right-hand side is a bound that
holds for *every* feasible point -- and if it equals the value at ``x``, the
bound is attained.  That is optimality, with no appeal to an algorithm.
"""

import json
import sys
from fractions import Fraction


def rat(text):
    """facet writes rationals as "7" or "-7/3"; never as a float."""
    return Fraction(text)


def refuse(message):
    """A refusal is a usage answer, not a verdict: exit 2 and say why."""
    print(message, file=sys.stderr)
    raise SystemExit(2)


def read_certificate(path):
    with open(path, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    if document.get("format") != "facet-certificate":
        refuse(f"{path} is not a facet certificate")
    if document.get("kind") != "optimal":
        refuse(f"{path} proves {document.get('kind')!r}; "
               "this checker only knows 'optimal'")
    return document


def check(document):
    model = document["model"]
    x = {name: rat(value) for name, value in document["witness"]["x"].items()}
    y = {name: rat(value) for name, value in document["witness"]["y"].items()}
    cost = {name: rat(value) for name, value in (model["objective"] or {}).items()}
    offset = rat(model.get("offset", "0"))
    direction = 1 if model["sense"] == "min" else -1

    variables = {entry["name"]: (None if entry["lower"] is None else rat(entry["lower"]),
                                 None if entry["upper"] is None else rat(entry["upper"]))
                 for entry in model["variables"]}
    rows = [(entry["name"], entry["sense"], rat(entry["rhs"]),
             {name: rat(value) for name, value in (entry["coeffs"] or {}).items()})
            for entry in model["rows"]]

    problems = []

    # 1. The point is in the region.
    for name, (low, high) in variables.items():
        if name not in x:
            problems.append(f"{name} is missing from the point")
        elif (low is not None and x[name] < low) or (high is not None and x[name] > high):
            problems.append(f"{name} = {x[name]} is outside [{low}, {high}]")
    for name, sense, rhs, coeffs in rows:
        left = sum((weight * x.get(key, Fraction(0)) for key, weight in coeffs.items()),
                   Fraction(0))
        if (sense == "<=" and left > rhs) or (sense == ">=" and left < rhs) \
                or (sense == "=" and left != rhs):
            problems.append(f"row {name}: {left} does not satisfy {sense} {rhs}")

    # 2. Each multiplier points the way its row allows.  direction * y is the
    #    standard dual sign, so <= rows need it non-positive and >= non-negative.
    for name, sense, _, _ in rows:
        weight = direction * y.get(name, Fraction(0))
        if (sense == "<=" and weight > 0) or (sense == ">=" and weight < 0):
            problems.append(f"row {name} is a {sense} row but carries {weight}")

    # 3. The bound identity closes.
    primal = offset + sum((cost.get(name, Fraction(0)) * value for name, value in x.items()),
                          Fraction(0))
    bound = direction * offset
    for name, _, rhs, _ in rows:
        bound += direction * y.get(name, Fraction(0)) * rhs
    for name, (low, high) in variables.items():
        reduced = cost.get(name, Fraction(0))
        for row_name, _, _, coeffs in rows:
            reduced -= y.get(row_name, Fraction(0)) * coeffs.get(name, Fraction(0))
        slope = direction * reduced
        if slope > 0:
            if low is None:
                problems.append(f"{name} would need a lower bound to price {slope}")
            else:
                bound += slope * low
        elif slope < 0:
            if high is None:
                problems.append(f"{name} would need an upper bound to price {-slope}")
            else:
                bound += slope * high
    if direction * primal != bound:
        problems.append(f"the bound {direction * primal} does not meet {bound}")

    # 4. The number the certificate claims is the number the point delivers.
    claimed = rat(document["claim"]["objective"])
    if claimed != primal:
        problems.append(f"the certificate claims {claimed} but the point evaluates to {primal}")

    return primal, problems


def main(argv):
    if len(argv) != 1:
        print("usage: foreign_check.py CERTIFICATE.json", file=sys.stderr)
        return 2
    document = read_certificate(argv[0])
    value, problems = check(document)
    if problems:
        print(f"REJECTED: objective {value}")
        for problem in problems:
            print("  - " + problem)
        return 1
    print(f"ACCEPTED: {value} is optimal, and no facet code was involved")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
