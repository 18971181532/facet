import unittest
from fractions import Fraction

from facet import lpfile
from facet.model import Model


SAMPLE = """
\\ a comment
Maximize
 profit: 3 x + 2 y - 1
Subject To
 machine: 2 x + y <= 10
 labour: x + 3 y <= 15
 balance: x - y = 0
Bounds
 0 <= x <= 6
 y >= 1
End
"""


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.model = lpfile.loads(SAMPLE, "sample")

    def test_sense(self):
        self.assertEqual(self.model.sense, "max")

    def test_rows(self):
        self.assertEqual([row.name for row in self.model.rows],
                         ["machine", "labour", "balance"])
        self.assertEqual(self.model.rows[0].sense, "<=")
        self.assertEqual(self.model.rows[2].sense, "=")

    def test_bounds(self):
        self.assertEqual(self.model.variables["x"].lower, Fraction(0))
        self.assertEqual(self.model.variables["x"].upper, Fraction(6))
        self.assertEqual(self.model.variables["y"].lower, Fraction(1))
        self.assertIsNone(self.model.variables["y"].upper)

    def test_objective_and_offset(self):
        self.assertEqual(self.model.objective, {"x": Fraction(3), "y": Fraction(2)})
        self.assertEqual(self.model.offset, Fraction(-1))

    def test_variable_order_follows_first_appearance(self):
        self.assertEqual(list(self.model.variables), ["x", "y"])

    def test_it_solves(self):
        from facet.solve import solve_lp

        self.assertEqual(solve_lp(self.model).status, "optimal")


class SyntaxTests(unittest.TestCase):
    def test_decimal_and_fraction_coefficients_are_exact(self):
        model = lpfile.loads("Minimize\n c: 0.1 x + 1/3 y\nSubject To\n r: x + y >= 1\n")
        self.assertEqual(model.objective["x"], Fraction(1, 10))
        self.assertEqual(model.objective["y"], Fraction(1, 3))

    def test_scientific_notation(self):
        model = lpfile.loads("Minimize\n c: 1e-3 x\nSubject To\n r: x >= 1\n")
        self.assertEqual(model.objective["x"], Fraction(1, 1000))

    def test_a_bare_variable_has_coefficient_one(self):
        model = lpfile.loads("Minimize\n c: x + y\nSubject To\n r: x - y >= 1\n")
        self.assertEqual(model.objective, {"x": Fraction(1), "y": Fraction(1)})

    def test_free_variables(self):
        model = lpfile.loads("Minimize\n c: x\nSubject To\n r: x >= 1\nBounds\n x free\n")
        self.assertIsNone(model.variables["x"].lower)
        self.assertIsNone(model.variables["x"].upper)

    def test_a_fixed_variable(self):
        model = lpfile.loads("Minimize\n c: x\nSubject To\n r: x >= 1\nBounds\n x = 4\n")
        self.assertEqual(model.variables["x"].lower, Fraction(4))
        self.assertEqual(model.variables["x"].upper, Fraction(4))

    def test_one_sided_upper_bound(self):
        model = lpfile.loads("Minimize\n c: x\nSubject To\n r: x >= 1\nBounds\n x <= 4\n")
        self.assertEqual(model.variables["x"].upper, Fraction(4))

    def test_binaries(self):
        model = lpfile.loads("Maximize\n c: x\nSubject To\n r: x <= 1\nBinaries\n x\n")
        self.assertTrue(model.variables["x"].integer)
        self.assertEqual(model.variables["x"].upper, Fraction(1))

    def test_generals(self):
        model = lpfile.loads("Minimize\n c: x\nSubject To\n r: x >= 1\nGenerals\n x\n")
        self.assertTrue(model.variables["x"].integer)

    def test_section_aliases(self):
        for header in ("Min", "Minimum", "MINIMIZE"):
            model = lpfile.loads(f"{header}\n c: x\nSubject To\n r: x >= 1\n")
            self.assertEqual(model.sense, "min")
        for header in ("Max", "Maximum", "MAXIMIZE"):
            model = lpfile.loads(f"{header}\n c: x\nSubject To\n r: x <= 1\n")
            self.assertEqual(model.sense, "max")

    def test_without_end(self):
        model = lpfile.loads("Minimize\n c: x\nSubject To\n r: x >= 1\n")
        self.assertEqual(len(model.rows), 1)


class ErrorTests(unittest.TestCase):
    def test_text_before_a_header(self):
        with self.assertRaises(lpfile.LpError):
            lpfile.loads("x + y <= 3\nMinimize\n c: x\n")

    def test_a_row_without_a_sense(self):
        with self.assertRaises(lpfile.LpError):
            lpfile.loads("Minimize\n c: x\nSubject To\n r: x + y\n")

    def test_a_row_with_a_constant(self):
        with self.assertRaises(lpfile.LpError):
            lpfile.loads("Minimize\n c: x\nSubject To\n r: x + 3 <= 4\n")

    def test_an_inverted_bound(self):
        with self.assertRaises(lpfile.LpError):
            lpfile.loads("Minimize\n c: x\nSubject To\n r: x >= 1\nBounds\n 5 <= x <= 1\n")

    def test_an_unknown_variable_in_a_bound(self):
        with self.assertRaises(lpfile.LpError):
            lpfile.loads("Minimize\n c: x\nSubject To\n r: x >= 1\nBounds\n z >= 1\n")

    def test_a_missing_objective(self):
        with self.assertRaises(lpfile.LpError):
            lpfile.loads("Minimize\nSubject To\n r: x >= 1\n")

    def test_a_missing_right_hand_side(self):
        with self.assertRaises(lpfile.LpError):
            lpfile.loads("Minimize\n c: x\nSubject To\n r: x <=\n")


class DumpTests(unittest.TestCase):
    def test_round_trip_of_a_built_model(self):
        from facet import library

        model = library.build("blend")
        text = lpfile.dump(model)
        again = lpfile.loads(text)
        self.assertEqual(lpfile.dump(again), text)

    def test_the_dump_is_readable(self):
        from facet import library

        text = lpfile.dump(library.build("mix"))
        self.assertIn("Maximize", text)
        self.assertIn("Subject To", text)
        self.assertTrue(text.rstrip().endswith("End"))

    def test_a_free_variable_survives(self):
        model = Model()
        model.var("x", None, None)
        model.row("r", {"x": 1}, ">=", 1)
        model.set_objective({"x": 1})
        again = lpfile.loads(lpfile.dump(model))
        self.assertIsNone(again.variables["x"].lower)


if __name__ == "__main__":
    unittest.main()
