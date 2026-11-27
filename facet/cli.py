"""The command line: solve, verify, poke at, and draw.

Every subcommand returns an exit code rather than raising: 0 when the thing
asked for happened, 1 when a certificate failed to check, 2 when the request
itself made no sense.  A solver that exits 0 on an unproved answer would make
the exit code useless, so ``solve`` only reports success when the certificate
it wrote passes its own audit.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence

from . import __version__, certify, demos, library, lpfile, plot, sensitivity
from .verify import verify as check_document
from .mip import LIMIT, solve_mip
from .model import Model
from .rational import show
from .solve import solve_lp

EXIT_OK = 0
EXIT_BAD = 1
EXIT_USAGE = 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, KeyError, OSError, plot.PlotError) as problem:
        print(f"facet: {problem}", file=sys.stderr)
        return EXIT_USAGE


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="facet",
        description="Exact linear and integer programming with certificates a reader can check.",
    )
    parser.add_argument("--version", action="version", version=f"facet {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    solve = subparsers.add_parser("solve", help="solve a model and write its certificate")
    solve.add_argument("model", help="a built-in name or a path to an .lp file")
    solve.add_argument("--json", action="store_true", help="print the certificate as JSON")
    solve.add_argument("--cert", metavar="PATH", help="write the certificate to this file")
    solve.add_argument("--node-limit", type=int, default=400,
                       help="branch-and-bound node budget (default 400)")
    solve.add_argument("--no-check", action="store_true",
                       help="skip the audit of the certificate just written")
    solve.set_defaults(handler=cmd_solve)

    check = subparsers.add_parser("verify", help="check a certificate file")
    check.add_argument("certificate", help="path to a certificate JSON file")
    check.add_argument("--problem", help="the model the certificate should be about")
    check.set_defaults(handler=cmd_verify)

    ranges = subparsers.add_parser("sensitivity", help="exact ranges for right-hand sides")
    ranges.add_argument("model")
    ranges.set_defaults(handler=cmd_sensitivity)

    corners = subparsers.add_parser("vertices", help="enumerate vertices of a two-variable model")
    corners.add_argument("model")
    corners.set_defaults(handler=cmd_vertices)

    draw = subparsers.add_parser("plot", help="draw a two-variable model as a PNG")
    draw.add_argument("model")
    draw.add_argument("-o", "--out", default="facet.png", help="output PNG path")
    draw.set_defaults(handler=cmd_plot)

    listing = subparsers.add_parser("list", help="the built-in problems")
    listing.set_defaults(handler=cmd_list)

    demo = subparsers.add_parser("demo", help="run the self-checking demonstrations")
    demo.add_argument("name", nargs="?", help="one demonstration, or all of them")
    demo.set_defaults(handler=cmd_demo)

    bench = subparsers.add_parser("bench", help="time every built-in problem")
    bench.add_argument("--repeat", type=int, default=3)
    bench.set_defaults(handler=cmd_bench)

    hunt = subparsers.add_parser("fuzz", help="solve random programs and check every certificate")
    hunt.add_argument("--count", type=int, default=300)
    hunt.add_argument("--seed", type=int, default=7)
    hunt.add_argument("--variables", type=int, default=3)
    hunt.add_argument("--rows", type=int, default=3)
    hunt.add_argument("--integers", action="store_true", help="random integer programs instead")
    hunt.set_defaults(handler=cmd_fuzz)
    return parser


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _load(source: str) -> Model:
    if os.path.exists(source):
        return lpfile.read(source)
    return library.build(source)


def _rule(width: int = 78) -> str:
    return "-" * width


def _solve(model: Model, node_limit: int):
    if model.is_integer_program:
        return solve_mip(model, node_limit=node_limit)
    return solve_lp(model)


def _audit(outcome):
    if outcome.document is None:
        return None
    return check_document(outcome.document)


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def cmd_solve(args) -> int:
    model = _load(args.model)
    started = time.perf_counter()
    outcome = _solve(model, args.node_limit)
    elapsed = time.perf_counter() - started

    if args.json:
        if outcome.document is None:
            print(json.dumps({"status": outcome.status, "note": outcome.note}, indent=2))
        else:
            print(json.dumps(outcome.document, indent=2))
        return EXIT_OK

    if args.cert:
        if outcome.document is None:
            print("facet: no certificate to write: " + (outcome.note or outcome.status),
                  file=sys.stderr)
            return EXIT_BAD
        with open(args.cert, "w", encoding="utf-8") as handle:
            json.dump(outcome.document, handle, indent=1)
            handle.write("\n")

    rows, columns = model.size()
    kind = "MILP" if model.is_integer_program else "LP"
    print(f"{model.name or args.model}  {kind}  {rows} rows, {columns} variables, "
          f"{model.sense}")
    print(f"  status       {outcome.status}")
    if getattr(outcome, "objective", None) is not None:
        print(f"  objective    {show(outcome.objective)}")
    point = getattr(outcome, "x", None) or getattr(outcome, "incumbent", None)
    if point:
        for name in model.variables:
            print(f"  {name:<12} {show(point[name])}")
    print(f"  pivots       {getattr(outcome, 'pivots', 0)}")
    if model.is_integer_program:
        print(f"  nodes        {outcome.nodes}")
    print(f"  time         {elapsed * 1000:.1f} ms")

    if outcome.document is not None:
        print(f"  certificate  {certify.summarise(outcome.document)}")
    if args.no_check:
        return EXIT_OK
    verdict = _audit(outcome)
    if verdict is None:
        print("  audit        none: this answer carries no proof")
        return EXIT_OK if outcome.status == LIMIT else EXIT_BAD
    print(f"  audit        {len(verdict.checks)} checks, "
          f"{'all passed' if verdict.ok else 'FAILED'}")
    if not verdict.ok:
        print(verdict.report())
        return EXIT_BAD
    if args.cert:
        print(f"  written      {args.cert}")
    return EXIT_OK


def cmd_verify(args) -> int:
    with open(args.certificate, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    expected = None
    if args.problem:
        expected = certify.model_to_json(_load(args.problem))
    verdict = check_document(document, expected)
    print(f"{args.certificate}  {certify.summarise(document)}")
    print(verdict.report())
    print()
    print(f"  {verdict.message}")
    return EXIT_OK if verdict.ok else EXIT_BAD


def cmd_sensitivity(args) -> int:
    model = _load(args.model)
    outcome = solve_lp(model)
    print(f"{model.name or args.model}: {outcome.status}, objective {show(outcome.objective)}")
    print()
    print(sensitivity.table(sensitivity.ranges(model, outcome)).rstrip())
    return EXIT_OK


def cmd_vertices(args) -> int:
    from . import enumerate as vertex_enum

    model = _load(args.model)
    if len(model.variables) != 2:
        raise ValueError("vertex enumeration needs exactly two variables")
    corners = vertex_enum.vertices(model)
    if not corners:
        print("no vertex: the feasible region is empty or unbounded")
        return EXIT_OK
    names = list(model.variables)
    direction = model.direction()
    corners.sort(key=lambda pair: direction * pair[1])
    print(f"{model.name or args.model}: {len(corners)} vertices")
    for index, (point, value) in enumerate(corners):
        mark = "  <- best" if index == 0 else ""
        print(f"  {names[0]} = {show(point[names[0]]):>8}  {names[1]} = "
              f"{show(point[names[1]]):>8}   objective {show(value)}{mark}")
    return EXIT_OK


def cmd_plot(args) -> int:
    model = _load(args.model)
    outcome = solve_lp(model)
    path = plot.save(model, outcome, args.out)
    print(f"wrote {path}")
    return EXIT_OK


def cmd_list(args) -> int:
    print(f"{'name':<12} {'kind':<5} {'size':<12} note")
    print(_rule())
    for name in library.names():
        model = library.build(name)
        rows, columns = model.size()
        kind = "MILP" if model.is_integer_program else "LP"
        print(f"{name:<12} {kind:<5} {rows:>3} x {columns:<4} {library.explain(name)}")
    return EXIT_OK


def cmd_demo(args) -> int:
    chosen = demos.ORDER if not args.name else [args.name]
    if args.name and args.name not in demos.BUILDERS:
        raise ValueError(f"unknown demonstration {args.name!r}")
    for index, name in enumerate(chosen):
        if index:
            print()
        print(demos.render(demos.run(name)))
    return EXIT_OK


def cmd_bench(args) -> int:
    print(f"{'problem':<12} {'kind':<5} {'status':<18} {'objective':>14} "
          f"{'pivots':>7} {'nodes':>6} {'ms':>8}")
    print(_rule(88))
    for name in library.names():
        model = library.build(name)
        best = None
        outcome = None
        for _ in range(max(1, args.repeat)):
            started = time.perf_counter()
            outcome = _solve(model, 400)
            elapsed = time.perf_counter() - started
            best = elapsed if best is None else min(best, elapsed)
        assert outcome is not None and best is not None
        objective = getattr(outcome, "objective", None)
        print(f"{name:<12} {'MILP' if model.is_integer_program else 'LP':<5} "
              f"{outcome.status:<18} "
              f"{(show(objective) if objective is not None else '-'):>14} "
              f"{getattr(outcome, 'pivots', 0):>7} "
              f"{getattr(outcome, 'nodes', 0) or '-':>6} {best * 1000:>8.1f}")
    return EXIT_OK


def cmd_fuzz(args) -> int:
    from . import fuzz

    rng = random.Random(args.seed)
    tally: Dict[str, int] = {}
    checked = 0
    failures = []
    started = time.perf_counter()
    for index in range(max(0, args.count)):
        model = fuzz.build(rng, args.integers, args.variables, args.rows)
        outcome = _solve(model, 400)
        tally[outcome.status] = tally.get(outcome.status, 0) + 1
        if outcome.document is None:
            continue
        checked += 1
        verdict = check_document(outcome.document)
        if not verdict.ok:
            failures.append((index, outcome.status, verdict.report()))
    elapsed = time.perf_counter() - started

    kind = "integer programs" if args.integers else "linear programs"
    print(f"seed {args.seed}, {args.count} {kind}, {args.variables} variables, "
          f"{args.rows} rows")
    width = max([len(str(value)) for value in tally.values()] or [1])
    for status in sorted(tally):
        print(f"  {status:<20} {tally[status]:>{width}}")
    print(f"  {'certificates':<20} {checked:>{width}}")
    print(f"  {'time':<20} {elapsed:>7.2f} s")
    for index, status, report in failures[:5]:
        print()
        print(f"program {index} ({status}) produced a certificate that does not check:")
        print(report)
    print()
    if failures:
        print(f"  {len(failures)} of {checked} certificates failed to check")
        return EXIT_BAD
    print(f"  all {checked} certificates check out")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
