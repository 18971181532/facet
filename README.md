# facet

[![tests](https://github.com/18971181532/facet/actions/workflows/tests.yml/badge.svg)](https://github.com/18971181532/facet/actions/workflows/tests.yml)

**An answer is not a proof.** `facet` solves linear and integer programs in pure
Python with exact rational arithmetic, and every answer it gives arrives with a
JSON certificate that a *separate* module checks from the definitions — no
solver, no simplex, no tolerance, nothing taken on trust.

![The feasible region of a two-variable program, the constraints that bound it, the objective contours, and the two pivots the simplex actually took](docs/figure.png)

```
$ python run.py solve mix
mix  LP  4 rows, 2 variables, max
  status       optimal
  objective    21
  tables       3
  chairs       3/2
  pivots       2
  time         0.3 ms
  certificate  optimal, objective 21
  audit        6 checks, all passed
```

That last line is the whole idea: the solver does not merely claim 21. It writes
a document, hands the document to a checker that has never seen the solver, and
the checker recomputes every condition from the model on its own.

## The problem this solves

Every floating-point LP solver in the world will tell you an answer is optimal
when it is optimal to within `1e-9`, `sum |b|`, or some other number you did not
choose and cannot audit. That is fine for engineering and useless for a receipt:
you cannot distinguish a correct answer from one that is the tiniest bit wrong,
and a third party cannot check your answer at all without re-running your
software.

So `facet` never asks you to take "optimal" on faith. It says:

> Here is a point `x`, a multiplier `y_r` for every row, and a value. Multiply
> row `r` by `y_r`, add the rows up, and subtract that from the objective. Every
> variable whose value sits strictly inside its bounds cancels, because `y` was
> chosen to make its coefficient zero; every variable that survives does so at a
> bound, and its term is signed so that the whole expression can only be `21`.
> Check it with a pencil.

That is a proof, and it fits in a JSON file.

## What comes back

| kind | the witness | what it proves |
|---|---|---|
| `optimal` | point `x`, multipliers `y`, claimed value | no feasible point is better |
| `infeasible` | multipliers `y` (Farkas) | no feasible point exists at all |
| `unbounded` | feasible point `x0`, ray `d`, slope | the objective improves forever |
| `integer-optimal` | incumbent plus the whole branch-and-bound tree | no *integer* point is better |
| `integer-infeasible` | the whole tree | no integer point exists |
| `feasible` | a point | only that *this* point is feasible — nothing more |

The last row matters. A heuristic that stopped early produces `feasible`, and
`facet` says so instead of pretending.

A real certificate, unabridged except for the middle of the model:

```json
{
 "format": "facet-certificate",
 "version": 1,
 "kind": "optimal",
 "claim": {"status": "optimal", "objective": "21"},
 "model": {
  "name": "mix", "sense": "max", "offset": "0",
  "objective": {"tables": "5", "chairs": "4"},
  "variables": [
   {"name": "tables", "lower": "0", "upper": null, "integer": false},
   {"name": "chairs", "lower": "0", "upper": null, "integer": false}
  ],
  "rows": [
   {"name": "assembly", "sense": "<=", "rhs": "24",
    "coeffs": {"tables": "6", "chairs": "4"}},
   ...
  ]
 },
 "witness": {
  "x": {"tables": "3", "chairs": "3/2"},
  "y": {"assembly": "3/4", "finishing": "1/2", "wood": "0", "packing": "0"}
 },
 "solver": {"pivots": 2, "phase_one_pivots": 0, "rows": 4, "columns": 6, "seconds": 0.0002}
}
```

Every number is a string holding an exact rational: `"3/2"`, not `1.5`. The
document names variables and rows, not matrix offsets, because a reader should be
able to check a number with a pencil rather than count columns.

## What the verifier actually checks

`facet/verify.py` imports `parse` and `show` from `facet/rational.py` — two pure
functions that turn `"7/3"` into a `Fraction` and back — and nothing else from
this project. It has its own model representation, its own row type, its own
gradient routine. For an `optimal` certificate it runs six checks:

```
$ python run.py verify cert.json
cert.json  optimal, objective 21
  [ok  ] the model is well formed  --  4 rows, 2 variables, 0 integer
  [ok  ] the point is feasible  --  4 rows, 2 bounds satisfied exactly
  [ok  ] multiplier signs match the row senses  --  <= rows non-positive, >= rows non-negative, = rows free
  [ok  ] reduced costs agree with the active bounds  --  complementary slackness holds at every bound
  [ok  ] primal and dual objectives coincide  --  primal 21, dual 21, gap 0
  [ok  ] the claimed objective is the value at x  --  claimed 21, computed 21

  all checks passed
```

The last two are the theorem. A feasible point and a feasible multiplier vector
with the same value pin the optimum from both sides: weak duality says no
feasible point beats the dual bound, and this point attains it.

For an integer answer the checks grow with the search tree rather than with the
model: a bound for every node, a verdict for every leaf, and a decision for every
branch:

```
$ python run.py solve cover
cover  MILP  4 rows, 3 variables, min
  status       integer-optimal
  objective    2
  s1           0
  s2           1
  s3           1
  pivots       25
  nodes        3
  certificate  integer-optimal, objective 2, 3 nodes
  audit        11 checks, all passed
```

The tree is data, not a log line. `examples/plant.py` prints one straight out of
the certificate:

```
linear relaxation   91/4 at white 9/4, rye 23/8  <- two and a quarter loaves
bakery: integer-optimal after 3 nodes
  white 2, rye 3, profit 22

root            91/4      white 9/4, rye 23/8      branch white = 9/4
   white <= 2   22        white 2, rye 3           closed: the relaxation is already whole
   white >= 3   22        white 3, rye 7/4         closed: bound 22 cannot beat 22
```

## Why exact arithmetic

```python
>>> from fractions import Fraction
>>> Fraction(0.8) == Fraction(4, 5)
False
>>> Fraction(0.8) - Fraction(4, 5)
Fraction(-1, 22517998136852480)
```

0.8 is not four fifths in binary. A solver that compares with a tolerance is
comparing two different numbers and calling the difference small; a solver that
compares with `==` has to be right. `facet` uses `Fraction` all the way down, so
`sum y_r b_r` and `c·x` are either equal or they are not, and the verifier can
demand equality without inventing a threshold.

The cost is speed, and this is where the project is honest about it: the 12-item
knapsack takes 129 nodes and 1,809 pivots, and 0.56 seconds. A float solver
does it in microseconds and cannot prove anything to you.

Exactness also buys something floats cannot. `klee-minty` with `n = 6` has
optimum `5^6 = 15625`; at `n = 10` it is `9,765,625`, and at `n = 23` it passes
`2^53`, where no double can hold an integer any more. The library stops at 6,
because the arithmetic is not the interesting part of this project — the
certificate is.

## Quick start

Python 3.10 or newer. No dependencies, no build step, no `pip install`:

```
$ python run.py list
name         kind  size         note
------------------------------------------------------------------------
diet         LP      4 x 4    four foods, three nutrients, minimum cost
blend        LP      3 x 2    two feeds, protein floor, moisture ceiling, fixed mass
transport    LP     7 x 12   3 plants x 4 markets, balanced
assignment   MILP   10 x 25   5 workers x 5 jobs, 0/1
knapsack     MILP    1 x 12   12 items, capacity 40, 0/1
cover        MILP    4 x 3    LP relaxation 3/2, integer optimum 2
klee-minty   LP      6 x 6    optimum exactly 5^n, a number floats cannot hold
shifts       MILP    9 x 7    a week of integer staffing
mix          LP      4 x 2    two products, four limits, six corners
thirds       LP      2 x 2    an optimum at 1/3, exactly
```

Solve something, keep the receipt, check the receipt:

```
$ python run.py solve blend --cert blend.json
$ python run.py verify blend.json
$ python examples/foreign_check.py blend.json
ACCEPTED: 220/3 is optimal, and no facet code was involved
```

`foreign_check.py` is 140 lines of `json` and `fractions`. It rebuilds the model
from the certificate, checks feasibility, checks the sign of every multiplier,
and confirms that the bound identity closes. It is the answer to "why should I
believe your JSON": you don't have to believe it, you can run this instead.

## The command line

| command | what it does |
|---|---|
| `solve NAME [--cert P] [--json] [--no-check]` | solve a built-in or an `.lp` file, write the certificate, audit it |
| `verify P [--problem NAME]` | check a certificate, optionally against the model you expected |
| `sensitivity NAME` | exact right-hand-side ranges for every row |
| `vertices NAME` | enumerate the corners of a two-variable model |
| `plot NAME [-o P]` | draw a two-variable model as a PNG |
| `list` | the built-in problems |
| `demo [NAME]` | the eight self-checking demonstrations |
| `bench [--repeat N]` | time every built-in problem |
| `fuzz [--count N] [--seed S] [--integers]` | solve random programs, check every certificate |

Exit codes are part of the interface: `0` the thing you asked for happened and
the proof checks, `1` a certificate was checked and failed, `2` the request
itself made no sense. `solve` only exits `0` when the certificate it just wrote
passes its own audit, so `facet solve ... && something-else` means what it says.

## Evidence

The claims in this README are numbers produced by the code in this repository,
and every one of them can be regenerated with the command that is shown.

### Every certificate checks

```
$ python run.py fuzz --count 2000 --seed 2026
seed 2026, 2000 linear programs, 3 variables, 3 rows
  infeasible           1028
  optimal               725
  unbounded             247
  certificates         2000
  time                    0.52 s

  all 2000 certificates check out
```

Wider models, and integer programs:

```
$ python run.py fuzz --count 500 --seed 99 --variables 5 --rows 6
seed 99, 500 linear programs, 5 variables, 6 rows
  infeasible            372
  optimal               109
  unbounded              19
  certificates          500

  all 500 certificates check out

$ python run.py fuzz --count 200 --seed 3 --integers
seed 3, 200 integer programs, 3 variables, 3 rows
  integer-infeasible    147
  integer-optimal        53
  certificates          200

  all 200 certificates check out
```

Random programs are generated with free variables, one-sided bounds, equalities,
nonzero objective offsets and both senses, so the fuzz covers the awkward paths
rather than the easy ones. This is also how most of the bugs listed at the end of
this file were caught.

### A stranger can check it

`examples/foreign_check.py` shares no code with the package. Run against the six
linear programs in the library:

```
diet         optimal    10       problems=0
blend        optimal    220/3    problems=0
transport    optimal    141      problems=0
klee-minty   optimal    15625    problems=0
mix          optimal    21       problems=0
thirds       optimal    4/5      problems=0
```

It also rejects forgeries, which is the only reason accepting means anything:

```
$ python examples/foreign_check.py forged.json
REJECTED: objective 21
  - the certificate claims 22 but the point evaluates to 21
```

### Two algorithms agree

For two-variable models there is a completely different way to get the answer:
intersect every pair of constraint lines, keep the feasible intersections, take
the best. No tableau, no basis, no pivoting. A demo runs both over 400 random
programs and compares the objective values — and the vertex list itself is a
fixture in the tests:

```
$ python run.py vertices mix
mix: 6 vertices
  tables =        3  chairs =      3/2   objective 21  <- best
  tables =        4  chairs =        0   objective 20
  tables =        2  chairs =        2   objective 18
  tables =        1  chairs =        2   objective 13
  tables =        0  chairs =        1   objective 4
  tables =        0  chairs =        0   objective 0
```

### Shadow prices come with intervals

A rate without a range is a rumour. From the basis inverse, over the rationals,
so the endpoints are exactly where the linear formula still holds:

```
$ python run.py sensitivity blend
blend: optimal, objective 220/3

row        right-hand side   shadow price               valid between
protein                 28              0               [-inf, 170/3]
moisture                40           -5/6                    [20, 80]
mass                    10           32/3              [164/25, 25/2]
```

`protein` costs nothing until it reaches `170/3`; `moisture` is worth `-5/6` per
unit and stays worth that between 20 and 80. The demo re-solves the model at the
upper endpoint and compares against the linear prediction: they agree exactly.

### The library

```
$ python run.py bench --repeat 1
problem      kind  status                  objective  pivots  nodes       ms
------------------------------------------------------------------------
diet         LP    optimal                        10       6      -      0.6
blend        LP    optimal                     220/3       3      -      0.3
transport    LP    optimal                       141      15      -      2.0
assignment   MILP  integer-optimal                15      32      1     22.4
knapsack     MILP  integer-optimal                55    1809    129    558.2
cover        MILP  integer-optimal                 2      25      3      2.7
klee-minty   LP    optimal                     15625       6      -      0.7
shifts       MILP  integer-optimal                16       9      1      2.4
mix          LP    optimal                        21       2      -      0.2
thirds       LP    optimal                       4/5       2      -      0.1
```

The millisecond column is one machine on one run. The pivot and node counts are
exact, and reproducible on yours.

## The picture

`plot.py` writes the PNG itself — zlib and struct, no imaging library. The
polygon is the feasible region, obtained by clipping a box with every
half-plane; the tan lines are objective contours; the brown line is the sequence
of basic feasible solutions the simplex visited, from `(0,0)` to `(4,0)` to
`(3, 3/2)`, with a dot at each pivot. The drawing is not decoration: it is
computed from the same `Model` the solver used, so if the two disagreed the
picture would be the thing that is wrong.

## How it is built

![module layers: rational at the bottom, then model, simplex, solve and mip, then certify, and verify beside it](docs/architecture.svg)

| module | lines | what lives there |
|---|---:|---|
| `rational.py` | 190 | `Fraction` helpers, `parse`/`show` for exact text, no floats anywhere |
| `model.py` | 432 | `Variable`, `Row`, `Model`, and the reduction to standard form and back |
| `simplex.py` | 321 | two-phase simplex on the equality form; Dantzig's rule, Bland's on repeat |
| `solve.py` | 147 | model → standard form → simplex → the four certificate kinds |
| `mip.py` | 215 | depth-first branch and bound, recording every node it solves |
| `certify.py` | 167 | the JSON document: constructors and a one-line summary |
| `verify.py` | 754 | the independent checker, plus the tree replay |
| `sensitivity.py` | 122 | exact right-hand-side ranges from the basis inverse |
| `lpfile.py` | 328 | reader and writer for the `.lp` subset |
| `enumerate.py` | 98 | vertex enumeration, the second opinion |
| `plot.py` | 335 | half-plane clipping and a PNG encoder |
| `library.py` | 233 | the ten built-in problems, each with a note on why it is there |
| `fuzz.py` | 91 | random models for the certificate hunt |
| `demos.py` | 299 | eight demonstrations that fail loudly if their claim stops holding |
| `cli.py` | 325 | the command line and its exit codes |

4,083 lines of package, 1,832 of tests, 302 of examples.

## Install

From a checkout, nothing:

```
git clone https://github.com/18971181532/facet
cd facet
python run.py solve mix
```

As a package, if you want the `facet` command on your path:

```
python -m pip install .
facet solve mix
```

## Tests

```
$ python run_tests.py
Ran 237 tests in 21.3s

OK
```

Pure `unittest`, no pytest, no fixtures to install. The suite runs on Linux,
macOS and Windows across Python 3.10 to 3.13 in CI, then builds a wheel, installs
it into a clean virtual environment, and runs the examples against the installed
copy rather than the checkout.

What the tests are actually for:

- `test_verify.py` mutates valid certificates — a moved point, a point outside
  its bounds, a multiplier off by a thousandth, a flipped multiplier sign, a
  raised objective, a wrong unbounded direction, a branch on a whole number, a
  leaf that claims a better bound — and demands that each one be rejected with a
  specific message rather than just a `False`.
- `test_simplex.py` covers the phase-one/phase-two boundary, degenerate pivots,
  the Bland fallback reaching the same answer, a redundant row, an artificial
  variable left in the basis, and the empty-matrix cases.
- `test_mip.py` checks the answer against a dynamic program and against brute
  force, then checks the node budget, the late incumbent, and the document that
  arrives when the budget runs out — which claims feasibility and nothing more.
- `test_examples.py` runs the three examples as subprocesses, because an example
  that does not run is worse than no example.

## Repository layout

```
facet/
├── facet/                  the package (see the module table above)
├── tests/                  unittest suite, one file per module
├── examples/
│   ├── walkthrough.py      build a model, solve it, read the proof, break it
│   ├── plant.py            an integer program and its search tree
│   └── foreign_check.py    a checker that imports nothing from facet
├── problems/blend.lp       the LP file format, by example
├── docs/                   the two figures in this README
├── run.py                  the CLI from a checkout
├── run_tests.py            the whole suite
├── run_demos.py            the eight demonstrations
└── pyproject.toml          packaging; the wheel has zero dependencies
```

## Bugs this project found

Written down because they are the reason the design works. Every one of these
was found by a check that had been written for a different purpose.

- **Incremental reduced costs.** Updating them in place after each pivot is the
  textbook shortcut and it is where the signs go wrong. Recomputing
  `c_j - c_Bᵀ B⁻¹ A_j` from scratch every iteration removed a whole class of
  wrong answers at the cost of a factor nobody can measure.
- **Shadow prices versus reduced costs.** The stored multipliers are shadow
  prices, so a maximisation model needs the sign flipped once — in the reduced
  costs, in the sign check, and nowhere else. Mixing the two conventions made
  correct answers fail their own audit on `max` models.
- **Feasibility has no sense.** A Farkas multiplier keeps the minimisation
  convention even inside a maximisation model, because infeasibility is not an
  optimisation. Applying the sense flip there inverted the sign of the implied
  bound and turned a valid contradiction into an invalid one.
- **A ray is not a point.** Both are linear combinations of columns, so it is
  tempting to reuse the point transform — but the point transform adds the lower
  bound shift, and a ray that has been shifted no longer starts at the origin.
  It still looks reasonable, which is what makes it dangerous.
- **The box-completion test had its inequalities backwards**, so it accepted
  multipliers that needed a bound the variable did not have. Six random
  unbounded models later, it did not.
- **`verify` short-circuited.** When a point was infeasible the checker used to
  carry on and report a duality-gap failure, which is true but unhelpful. Now it
  stops at the first decisive check and says so — and the tests assert the
  message, not just the verdict.

## Limits and non-goals

- **Dense, not sparse.** The tableau is a list of lists and every entry is a
  `Fraction`, so a pivot costs rows × columns exact arithmetic and the whole
  method costs the cube of that. This is built for models you want to be sure
  about, not for models you want to be done with.
- **Bound, branch, repeat.** There are no cutting planes, no presolve, no
  heuristics, no warm starts. `mip.py` is depth-first with a node budget and it
  says `limit` when the budget runs out, with no certificate, because it has
  none.
- **Rationals are slow.** Every pivot does exact arithmetic on numerators that
  grow. This is a tool for models where being right matters more than being
  fast, and for checking the answers of tools that are fast.
- **A subset of the LP format.** `<=`, `>=`, `=`, bounds, free variables, and
  nothing else: no ranges, no semi-continuous variables, no quadratic terms, no
  integer sections beyond marking a variable integer. Unsupported input is an
  error, not a guess.
- **Two variables for pictures, two for enumeration.** Plotting and vertex
  enumeration both refuse more, loudly.
- **The verifier checks the certificate, not the solver.** It catches a solver
  that lies: a point outside the region, a multiplier of the wrong sign, a tree
  with an open leaf. It cannot catch a misunderstanding shared by both sides —
  if the model were misread the same way twice, the document and the check would
  be wrong together. That is what the fuzz, the foreign checker and the vertex
  enumeration are for: three more ways to be wrong, three more chances to
  notice.

## References

- G. B. Dantzig, *Linear Programming and Extensions*, Princeton, 1963.
- R. G. Bland, "New finite pivoting rules for the simplex method",
  *Mathematics of Operations Research* 2(2), 1977.
- V. Klee and G. J. Minty, "How good is the simplex algorithm?", 1972.
- J. Farkas, "Theorie der einfachen Ungleichungen", *Journal für die reine und
  angewandte Mathematik* 124, 1902.
- A. Schrijver, *Theory of Linear and Integer Programming*, Wiley, 1986.
- T. Achterberg, "Constraint Integer Programming", PhD thesis, TU Berlin, 2007
  — for what a modern branch-and-bound actually does that this one does not.

## License

MIT. See [LICENSE](LICENSE).
