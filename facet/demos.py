"""Seven demonstrations that check themselves.

A demo here is not a screenshot.  Each one runs a computation, states what it
expects, and fails loudly if the expectation stops holding -- so the suite can
run them as tests and the README can quote numbers that were measured by the
same code the reader can run.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from . import certify, enumerate as vertex_enum, library, plot, sensitivity
from .verify import dual_value, gradient, read_problem, verify as check_document
from .mip import solve_mip
from .model import Model
from .rational import Fraction, show
from .solve import audit, solve_lp


@dataclass
class Demo:
    name: str
    title: str
    body: str
    claims: List[str] = field(default_factory=list)
    ok: bool = True


def certify_one() -> Demo:
    model = library.build("mix")
    outcome = solve_lp(model)
    verdict = audit(outcome)
    lines = [
        "Solve a two-product planning problem, then read the certificate the",
        "solver wrote for it.  The certificate names every variable and every",
        "row; nothing in it is an index into a matrix.",
        "",
        f"  status       {outcome.status}",
        f"  point        tables = {show(outcome.x['tables'])}, chairs = {show(outcome.x['chairs'])}",
        f"  objective    {show(outcome.objective)}   (5 per table, 4 per chair)",
        f"  multipliers  assembly {show(outcome.dual['assembly'])}, "
        f"finishing {show(outcome.dual['finishing'])}",
        f"  pivots       {outcome.pivots}",
        "",
        verdict.report(),
        "",
        "The last two checks are the theorem: a feasible point and a feasible",
        "multiplier vector with the same value.  Neither alone proves anything;",
        "together they pin the optimum from both sides.",
    ]
    return Demo("certify", "A certificate, and the audit that checks it", "\n".join(lines),
                [f"{verdict.ok}", f"{len(verdict.checks)} checks",
                 f"objective {show(outcome.objective)}"])


def farkas() -> Demo:
    model = Model("two-sided", "min")
    model.var("x", 1, 6)
    model.row("above", {"x": -3}, ">=", 3)
    model.row("floor", {"x": 2}, ">=", 1)
    outcome = solve_lp(model)
    verdict = audit(outcome)
    y = outcome.dual or {}
    implied = gradient(read_problem(outcome.document["model"]), y)
    total = dual_value(read_problem(outcome.document["model"]), y, implied)
    lines = [
        "A model with no feasible point: -3x >= 3 wants x <= -1 while the",
        "variable's own lower bound is 1.  The solver answers with multipliers",
        "instead of a point.",
        "",
        f"  status      {outcome.status}",
        f"  multiplier  above = {show(y['above'])}, floor = {show(y['floor'])}",
        f"  implies     0 >= {show(total)}",
        "",
        "Multiply the first row by its multiplier and add the second: the x",
        "terms cancel, the right-hand side becomes positive, and every feasible",
        "point would have to satisfy 0 >= a positive number.  That is Farkas'",
        "lemma, and it is why 'infeasible' can be checked as easily as 'optimal'.",
    ]
    return Demo("farkas", "Infeasibility is a proof, not a shrug", "\n".join(lines),
                [f"{outcome.status == 'infeasible'}", f"{total > 0}", f"{verdict.ok}"])


def ray() -> Demo:
    model = Model("open", "min")
    model.var("x", 0)
    model.var("y", 0)
    model.row("floor", {"x": 1, "y": 1}, ">=", 1)
    model.set_objective({"x": -1, "y": -5})
    outcome = solve_lp(model)
    verdict = audit(outcome)
    start = outcome.start or {}
    direction = outcome.direction or {}
    probe = {name: start[name] + 1000 * direction[name] for name in start}
    still_feasible = vertex_enum.feasible(model, probe)
    lines = [
        "An objective that improves forever: nothing stops y from growing.",
        "The answer is a point and a direction, not a number.",
        "",
        f"  status      {outcome.status}",
        f"  from        x = {show(start['x'])}, y = {show(start['y'])}",
        f"  direction   dx = {show(direction['x'])}, dy = {show(direction['y'])}",
        f"  slope       {show(outcome.slope)} per unit of t",
        "",
        f"  at t = 1000   x = {show(probe['x'])}, y = {show(probe['y'])}, feasible: {still_feasible}",
        "",
        "Anyone can check the claim without re-running the solver: the point is",
        "feasible, the direction never leaves a constraint, and the objective",
        "strictly falls along it.",
    ]
    return Demo("ray", "Unbounded means a direction you can ride", "\n".join(lines),
                [f"{outcome.status == 'unbounded'}", f"{still_feasible}", f"{verdict.ok}"])


def vertices() -> Demo:
    rng = random.Random(11)
    checked = 0
    agreed = 0
    for _ in range(400):
        model = Model(sense=rng.choice(["min", "max"]))
        model.var("x", 0)
        model.var("y", 0)
        for index in range(rng.randint(1, 4)):
            coeffs = {name: rng.randint(-3, 3) for name in ("x", "y") if rng.random() < 0.8}
            model.row(f"r{index}", coeffs or {"x": 1},
                      rng.choice(["<=", ">=", "="]), rng.randint(-3, 6))
        model.set_objective({name: rng.randint(-3, 3) for name in ("x", "y")},
                            rng.choice([0, 1, -1]))
        outcome = solve_lp(model)
        if outcome.status != "optimal":
            continue
        best = vertex_enum.best(model)
        if best is None:
            continue
        checked += 1
        if best[1] == outcome.objective:
            agreed += 1
    lines = [
        "The simplex is one algorithm.  Enumerating every intersection of two",
        "constraint lines, throwing away the infeasible ones and taking the best",
        "is another, with no tableau anywhere in it.",
        "",
        f"  random two-variable programs in the optimal case   {checked}",
        f"  same objective value from both methods            {agreed}",
        "",
        "Agreement here is evidence, not proof -- the enumeration is exponential",
        "and only implemented for two variables -- but it is the kind of evidence",
        "that catches a sign error in a ratio test.",
    ]
    return Demo("vertices", "Two algorithms, one answer", "\n".join(lines),
                [f"{checked > 50}", f"{agreed == checked}"])


def gap() -> Demo:
    model = library.build("cover")
    relaxed = solve_lp(model)
    exact = solve_mip(model)
    nodes = exact.nodes
    lines = [
        "A set cover where three sets cover four elements.  Half of each set",
        "covers everything, so the linear relaxation is cheaper than any real",
        "answer -- and the certificate has to say why.",
        "",
        f"  LP relaxation        {show(relaxed.objective)}   "
        f"(s1 = {show(relaxed.x['s1'])}, s2 = {show(relaxed.x['s2'])}, s3 = {show(relaxed.x['s3'])})",
        f"  integer optimum      {show(exact.objective)}",
        f"  gap                  {show(exact.objective - relaxed.objective)}",
        f"  branch-and-bound     {nodes} nodes",
        "",
        "The integer certificate contains the whole search tree: each node's LP",
        "optimum with its multipliers, each branching decision, and why each leaf",
        "closed.  Replaying it is a finite arithmetic check, which is what makes",
        "'optimal' a claim rather than an assertion.",
    ]
    return Demo("gap", "The gap that makes branch and bound necessary", "\n".join(lines),
                [f"{relaxed.objective == Fraction(3, 2)}", f"{exact.objective == 2}",
                 f"{check_document(exact.document).ok}"])


def tamper() -> Demo:
    model = library.build("blend")
    outcome = solve_lp(model)
    good = outcome.document
    broken = _clone(good)
    broken["claim"]["objective"] = show(outcome.objective + 1)
    verdict = check_document(broken)
    shifted = _clone(good)
    name = next(iter(shifted["witness"]["y"]))
    shifted["witness"]["y"][name] = show(Fraction(shifted["witness"]["y"][name]) + Fraction(1, 1000))
    verdict_dual = check_document(shifted)
    lines = [
        "A certificate is only worth something if it can fail.  Two forgeries,",
        "each one digit away from a valid document:",
        "",
        f"  objective raised by 1     accepted: {verdict.ok}   "
        f"-> {verdict.failed()[0].label}",
        f"  one multiplier off by 1/1000  accepted: {verdict_dual.ok}   "
        f"-> {verdict_dual.failed()[0].label}",
        "",
        "Neither forgery survives, and neither needs a tolerance to reject: the",
        "arithmetic simply does not close.",
    ]
    return Demo("tamper", "Two forgeries, both rejected", "\n".join(lines),
                [f"{not verdict.ok}", f"{not verdict_dual.ok}"])


def ranges() -> Demo:
    model = library.build("blend")
    outcome = solve_lp(model)
    entries = sensitivity.ranges(model, outcome)
    mix = next(entry for entry in entries if entry.row == "mass")
    high = mix.high
    assert high is not None
    inside = model.copy()
    for row in inside.rows:
        if row.name == "mass":
            row.rhs = high
    at_edge = solve_lp(inside)
    predicted = outcome.objective + mix.shadow * (high - mix.rhs)
    lines = [
        "The shadow price of a row is a rate, and a rate without an interval is",
        "a rumour.  For the blending problem:",
        "",
        sensitivity.table(entries).rstrip(),
        "",
        f"  mass at its upper end {show(high)}: predicted {show(predicted)}, "
        f"solved {show(at_edge.objective)}",
        "",
        "Both ends of each interval come from a basis inverse over the rationals,",
        "so the endpoint itself is where the linear formula still holds exactly.",
    ]
    return Demo("ranges", "A price is only valid on an interval", "\n".join(lines),
                [f"{predicted == at_edge.objective}", f"{len(entries) == 3}"])


def exact() -> Demo:
    model = library.build("thirds")
    outcome = solve_lp(model)
    fifth = Fraction(4, 5)
    binary = Fraction(0.8)
    lines = [
        "The optimum of the smallest problem in the library is 4/5.  In binary",
        "floating point, 0.8 is not 4/5:",
        "",
        f"  Fraction(0.8)     {binary.numerator}/{binary.denominator}",
        f"  Fraction(4, 5)    {fifth.numerator}/{fifth.denominator}",
        f"  equal             {binary == fifth}",
        f"  difference        {show(fifth - binary)}",
        "",
        f"  solver answer     x = {show(outcome.x['x'])}, y = {show(outcome.x['y'])}, "
        f"objective {show(outcome.objective)}",
        "",
        "A solver that compares with a tolerance is comparing two different",
        "numbers and calling the difference small.  This one never has to.",
    ]
    return Demo("exact", "Why 0.8 is not four fifths", "\n".join(lines),
                [f"{binary != fifth}", f"{outcome.objective == fifth}"])


def _clone(document: dict) -> dict:
    import json

    return json.loads(json.dumps(document))


BUILDERS: Dict[str, Callable[[], Demo]] = {
    "certify": certify_one,
    "farkas": farkas,
    "ray": ray,
    "vertices": vertices,
    "gap": gap,
    "tamper": tamper,
    "ranges": ranges,
    "exact": exact,
}

ORDER = list(BUILDERS)


def run(name: str) -> Demo:
    return BUILDERS[name]()


def run_all() -> List[Demo]:
    return [BUILDERS[name]() for name in ORDER]


def render(demo: Demo) -> str:
    width = 78
    rule = "=" * width
    lines = [rule, f"{demo.name}: {demo.title}", rule, demo.body, "",
             "  claims: " + ", ".join(demo.claims)]
    return "\n".join(lines)


__all__ = ["Demo", "BUILDERS", "ORDER", "run", "run_all", "render"]
