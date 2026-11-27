#!/usr/bin/env python3
"""Build a model by hand, solve it, read the proof, then break the proof.

Nothing here is imported from the tests: this is the shortest path from "I
have a linear program" to "I have a file a stranger can check".  Run it with

    python examples/walkthrough.py
"""

import os
import sys

try:
    import facet                                          # installed
except ImportError:                                       # running from a checkout
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from facet import Model, solve_lp, verify
from facet.rational import show

# ---------------------------------------------------------------------------
# 1. The model.  A workshop with two products and two machines.
# ---------------------------------------------------------------------------

model = Model("workshop", "max")
model.var("benches", lower=0)
model.var("shelves", lower=0)
model.row("carpentry", {"benches": 2, "shelves": 2}, "<=", 10)
model.row("painting", {"benches": 3, "shelves": 1}, "<=", 12)
model.set_objective({"benches": 25, "shelves": 16})

rows, columns = model.size()
print(f"{model.name}: {rows} rows, {columns} variables, {model.sense}imise")

# ---------------------------------------------------------------------------
# 2. Solve it.  The answer comes with a certificate attached.
# ---------------------------------------------------------------------------

outcome = solve_lp(model)
print(f"status      {outcome.status}")
print(f"benches     {show(outcome.x['benches'])}")
print(f"shelves     {show(outcome.x['shelves'])}")
print(f"objective   {show(outcome.objective)}")
print(f"multipliers carpentry {show(outcome.dual['carpentry'])}, "
      f"painting {show(outcome.dual['painting'])}")
print(f"pivots      {outcome.pivots}")

# ---------------------------------------------------------------------------
# 3. Read the proof by hand.  Three lines, no code.
# ---------------------------------------------------------------------------

benches, shelves = outcome.x["benches"], outcome.x["shelves"]
print()
print("with a pencil:")
print(f"  carpentry  2*{show(benches)} + 2*{show(shelves)} = "
      f"{show(2 * benches + 2 * shelves)} <= 10")
print(f"  painting   3*{show(benches)} + 1*{show(shelves)} = "
      f"{show(3 * benches + shelves)} <= 12")
print(f"  profit     25*{show(benches)} + 16*{show(shelves)} = "
      f"{show(outcome.objective)}")
print(f"  the two multipliers price the two tight rows at "
      f"{show(outcome.dual['carpentry'])} and {show(outcome.dual['painting'])},")
print(f"  and 10*{show(outcome.dual['carpentry'])} + 12*{show(outcome.dual['painting'])}"
      f" = {show(10 * outcome.dual['carpentry'] + 12 * outcome.dual['painting'])},"
      " the same number from the other side.")

# ---------------------------------------------------------------------------
# 4. Ask the verifier, which never saw the solver.
# ---------------------------------------------------------------------------

verdict = verify(outcome.document)
print()
print(verdict.report())

# ---------------------------------------------------------------------------
# 5. Break it on purpose.  A proof that cannot fail is not a proof.
# ---------------------------------------------------------------------------

forged = dict(outcome.document)
forged["claim"] = dict(forged["claim"])
forged["claim"]["objective"] = show(outcome.objective + 1)
print()
print(f"objective raised by one: {verify(forged).message}")
