"""facet -- exact linear and integer programming, with certificates.

The short version: every answer this package gives comes with a JSON document
that a separate module can check without trusting the solver.  Optimal points
come with dual multipliers, infeasible models come with Farkas multipliers,
unbounded ones come with a ray, and integer answers come with the search tree.

    >>> from facet import Model, solve_lp
    >>> m = Model("toy", "max")
    >>> _ = m.var("x", 0, 4)
    >>> m.set_objective({"x": 3})
    >>> solve_lp(m).objective
    Fraction(12, 1)

Nothing here imports a third-party package; the arithmetic is ``Fraction`` all
the way down.
"""

__version__ = "1.0.0"

from .model import Model, Row, Variable
from .mip import solve_mip
from .solve import solve_lp
from .verify import verify

__all__ = ["Model", "Row", "Variable", "solve_lp", "solve_mip", "verify", "__version__"]
