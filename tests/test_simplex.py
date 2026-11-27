import unittest
from fractions import Fraction

from facet import simplex


def solve(A, b, c, hint=None, rule="dantzig"):
    return simplex.solve([[Fraction(v) for v in row] for row in A],
                         [Fraction(v) for v in b], [Fraction(v) for v in c],
                         basis_hint=hint, rule=rule)


class BasicTests(unittest.TestCase):
    def test_a_triangle(self):
        # min -3x - 2y, x + y <= 8, 2x + y <= 10
        result = solve([[1, 1, 1, 0], [2, 1, 0, 1]], [8, 10], [-3, -2, 0, 0], hint=[2, 3])
        self.assertEqual(result.status, simplex.OPTIMAL)
        self.assertEqual(result.value, Fraction(-18))
        self.assertEqual(result.point[0], Fraction(2))
        self.assertEqual(result.point[1], Fraction(6))

    def test_duals_of_an_optimal_basis(self):
        result = solve([[1, 1, 1, 0], [2, 1, 0, 1]], [8, 10], [-3, -2, 0, 0], hint=[2, 3])
        self.assertEqual(result.dual, [Fraction(-1), Fraction(-1)])

    def test_infeasible_by_equality(self):
        # x + y = 0 and x + y = 1 cannot both hold.
        result = solve([[1, 1], [1, 1]], [0, 1], [1, 1])
        self.assertEqual(result.status, simplex.INFEASIBLE)
        self.assertGreater(result.value, 0)

    def test_unbounded(self):
        # x + y - s = 1 with s >= 0 is x + y >= 1; nothing bounds y from above.
        result = solve([[1, 1, -1]], [1], [-1, -5, 0])
        self.assertEqual(result.status, simplex.UNBOUNDED)
        self.assertIsNotNone(result.ray)
        self.assertEqual(result.ray[1], Fraction(1))
        self.assertEqual(result.ray[0], Fraction(0))

    def test_no_rows(self):
        result = solve([], [], [-1, 2])
        self.assertEqual(result.status, simplex.UNBOUNDED)
        self.assertEqual(result.ray, [Fraction(1), Fraction(0)])

    def test_no_rows_and_no_improvement(self):
        result = solve([], [], [1, 2])
        self.assertEqual(result.status, simplex.OPTIMAL)
        self.assertEqual(result.value, Fraction(0))

    def test_no_columns_feasible(self):
        result = solve([[]], [0], [])
        self.assertEqual(result.status, simplex.OPTIMAL)

    def test_no_columns_infeasible(self):
        result = solve([[]], [3], [])
        self.assertEqual(result.status, simplex.INFEASIBLE)

    def test_negative_right_hand_side_is_refused(self):
        with self.assertRaises(simplex.SimplexError):
            solve([[1, 1]], [-1], [1, 0], hint=[1])

    def test_non_rectangular_matrix_is_refused(self):
        with self.assertRaises(simplex.SimplexError):
            simplex.solve([[Fraction(1), Fraction(2)], [Fraction(3)]], [Fraction(1)] * 2,
                          [Fraction(1)] * 2)


class PivotAccountingTests(unittest.TestCase):
    def test_pivots_are_counted(self):
        result = solve([[1, 1, 1, 0], [2, 1, 0, 1]], [8, 10], [-3, -2, 0, 0], hint=[2, 3])
        self.assertEqual(result.pivots, 2)

    def test_phase_one_pivots_are_separate(self):
        result = solve([[1, 1]], [2], [1, 2])
        self.assertEqual(result.status, simplex.OPTIMAL)
        self.assertGreaterEqual(result.phase_one_pivots, 1)
        self.assertEqual(result.phase_one_pivots + 0, result.pivots)

    def test_degenerate_pivots_are_a_subset_of_all_pivots(self):
        result = solve([[1, 1, 1, 0], [1, 1, 0, 1]], [1, 1], [-1, -1, 0, 0], hint=[2, 3])
        self.assertEqual(result.status, simplex.OPTIMAL)
        self.assertLessEqual(result.degenerate_pivots, result.pivots)

    def test_a_redundant_row_is_handled(self):
        result = solve([[1, 1, 1, 0], [2, 2, 0, 1]], [2, 4], [-1, -1, 0, 0], hint=[2, 3])
        self.assertEqual(result.status, simplex.OPTIMAL)
        self.assertEqual(result.value, Fraction(-2))

    def test_bland_rule_reaches_the_same_answer(self):
        dantzig = solve([[1, 1, 1, 0], [2, 1, 0, 1]], [8, 10], [-3, -2, 0, 0], hint=[2, 3])
        bland = solve([[1, 1, 1, 0], [2, 1, 0, 1]], [8, 10], [-3, -2, 0, 0], hint=[2, 3],
                      rule="bland")
        self.assertEqual(dantzig.value, bland.value)

    def test_a_basis_with_an_artificial_left_behind_still_solves(self):
        # Two identical rows: the second artificial can never leave the basis.
        result = solve([[1, 1, 1], [1, 1, 1]], [2, 2], [-1, 0, 0])
        self.assertEqual(result.status, simplex.OPTIMAL)
        self.assertEqual(result.value, Fraction(-2))


if __name__ == "__main__":
    unittest.main()
