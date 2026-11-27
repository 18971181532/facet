#!/usr/bin/env python3
"""An integer program, and the search tree that proves it cannot be beaten.

The linear relaxation of this model lands on fractions, so the answer needs a
branch-and-bound search -- and the search is written into the certificate node
by node, which means a reader replays it instead of trusting it.

    python examples/plant.py
"""

import os
import sys
from fractions import Fraction

try:
    import facet                                          # installed
except ImportError:                                       # running from a checkout
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from facet import Model, solve_lp, solve_mip, verify
from facet.rational import show

model = Model("bakery", "max")
model.var("white", lower=0, integer=True)
model.var("rye", lower=0, integer=True)
model.row("oven", {"white": 6, "rye": 4}, "<=", 25)
model.row("baker", {"white": 1, "rye": 2}, "<=", 8)
model.set_objective({"white": 5, "rye": 4})

relaxed = solve_lp(model)
outcome = solve_mip(model)
incumbent = outcome.objective
print(f"linear relaxation   {show(relaxed.objective)} at "
      f"white {show(relaxed.x['white'])}, rye {show(relaxed.x['rye'])}"
      "  <- two and a quarter loaves")
print(f"{model.name}: {outcome.status} after {outcome.nodes} nodes")
print(f"  white {show(outcome.incumbent['white'])}, "
      f"rye {show(outcome.incumbent['rye'])}, profit {show(incumbent)}")
print()


def split(text):
    """The two halves of a floor/ceil split, straight from the branch value."""
    value = Fraction(text)
    low = value.numerator // value.denominator
    return low, low + 1


def whole(node):
    return all(Fraction(value).denominator == 1
               for name, value in node["x"].items() if model.variables[name].integer)


def walk(node, prefix="", side="root"):
    """Print the tree exactly as it sits in the certificate."""
    bound = node.get("bound", "-")
    point = ", ".join(f"{name} {show(Fraction(value))}"
                      for name, value in (node.get("x") or {}).items())
    here = f"{prefix}{side}"
    if "leaf" in node:
        if node["leaf"] == "infeasible":
            print(f"{here:<15} {'':<9} {'':<24} closed: no feasible point at all")
            return
        if whole(node):
            reason = "the relaxation is already whole"
        else:
            reason = f"bound {bound} cannot beat {show(incumbent)}"
        print(f"{here:<15} {bound:<9} {point:<24} closed: {reason}")
        return
    branch = node["branch"]
    low, high = split(branch["value"])
    print(f"{here:<15} {bound:<9} {point:<24} branch {branch['variable']} = {branch['value']}")
    walk(node["branch"]["down"], prefix + "   ", f"{branch['variable']} <= {low}")
    walk(node["branch"]["up"], prefix + "   ", f"{branch['variable']} >= {high}")


walk(outcome.document["witness"]["tree"])
print()
print(verify(outcome.document).report())
