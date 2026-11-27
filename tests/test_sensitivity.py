import unittest
from fractions import Fraction

from facet import library, sensitivity
from facet.model import Model
from facet.solve import solve_lp


class InverseTests(unittest.TestCase):
    def test_a_two_by_two(self):
        result = sensitivity.inverse([[Fraction(4), Fraction(7)],
                                     [Fraction(2), Fraction(6)]])
        self.assertEqual(result, [[Fraction(3, 5), Fraction(-7, 10)],
                                  [Fraction(-1, 5), Fraction(2, 5)]])

    def test_the_identity(self):
        matrix = [[Fraction(1), Fraction(2), Fraction(3)],
                  [Fraction(0), Fraction(1), Fraction(4)],
                  [Fraction(5), Fraction(6), Fraction(0)]]
        product = sensitivity.inverse(matrix)
        for i in range(3):
            for j in range(3):
                total = sum(matrix[i][k] * product[k][j] for k in range(3))
                self.assertEqual(total, Fraction(1) if i == j else Fraction(0))

    def test_a_singular_matrix_is_refused(self):
        with self.assertRaises(sensitivity.SensitivityError):
            sensitivity.inverse([[Fraction(1), Fraction(2)],
                                 [Fraction(2), Fraction(4)]])


class RangeTests(unittest.TestCase):
    def setUp(self):
        self.model = library.build("blend")
        self.outcome = solve_lp(self.model)
        self.entries = {entry.row: entry for entry in sensitivity.ranges(self.model, self.outcome)}

    def test_every_row_is_listed(self):
        self.assertEqual(set(self.entries), {"protein", "moisture", "mass"})

    def test_prices_are_the_duals(self):
        for name, entry in self.entries.items():
            self.assertEqual(entry.shadow, self.outcome.dual[name])

    def test_bounds_bracket_the_current_value(self):
        for entry in self.entries.values():
            if entry.low is not None:
                self.assertLessEqual(entry.low, entry.rhs)
            if entry.high is not None:
                self.assertGreaterEqual(entry.high, entry.rhs)

    def test_the_formula_holds_at_both_endpoints(self):
        for name, entry in self.entries.items():
            for target in (entry.low, entry.high):
                if target is None:
                    continue
                clone = self.model.copy()
                for row in clone.rows:
                    if row.name == name:
                        row.rhs = target
                moved = solve_lp(clone)
                predicted = self.outcome.objective + entry.shadow * (target - entry.rhs)
                self.assertEqual(predicted, moved.objective, name)

    def test_the_formula_fails_beyond_the_high_end(self):
        entry = self.entries["mass"]
        beyond = entry.high + 1
        clone = self.model.copy()
        for row in clone.rows:
            if row.name == "mass":
                row.rhs = beyond
        moved = solve_lp(clone)
        predicted = self.outcome.objective + entry.shadow * (beyond - entry.rhs)
        self.assertNotEqual(predicted, moved.objective)

    def test_a_wider_row_never_hurts_a_minimisation(self):
        clone = self.model.copy()
        for row in clone.rows:
            if row.name == "protein":
                row.rhs = self.entries["protein"].rhs + 3
        self.assertLessEqual(solve_lp(clone).objective, self.outcome.objective)

    def test_sensitivity_needs_an_optimal_basis(self):
        model = Model()
        model.var("x", 0)
        model.set_objective({"x": 1})
        outcome = solve_lp(model)
        outcome.basis = []
        with self.assertRaises(sensitivity.SensitivityError):
            sensitivity.ranges(model, outcome)


if __name__ == "__main__":
    unittest.main()
