import unittest
from fractions import Fraction

from facet.model import Model, Row


def simple():
    model = Model("simple", "min")
    model.var("x", 0, 10)
    model.var("y", 0)
    model.row("c1", {"x": 1, "y": 1}, "<=", 8)
    model.row("c2", {"x": 2, "y": 1}, "<=", 10)
    model.set_objective({"x": -3, "y": -2})
    return model


class ConstructionTests(unittest.TestCase):
    def test_variables_are_ordered(self):
        self.assertEqual(list(simple().variables), ["x", "y"])

    def test_duplicate_variable_is_refused(self):
        model = simple()
        with self.assertRaises(ValueError):
            model.var("x")

    def test_inverted_bounds_are_refused(self):
        model = Model()
        with self.assertRaises(ValueError):
            model.var("x", 5, 1)

    def test_unknown_variable_in_a_row(self):
        model = simple()
        with self.assertRaises(ValueError):
            model.row("bad", {"z": 1}, "<=", 1)

    def test_unknown_variable_in_the_objective(self):
        model = simple()
        with self.assertRaises(ValueError):
            model.set_objective({"z": 1})

    def test_duplicate_row_name(self):
        model = simple()
        with self.assertRaises(ValueError):
            model.row("c1", {"x": 1}, "<=", 1)

    def test_unknown_sense(self):
        model = simple()
        with self.assertRaises(ValueError):
            model.row("c3", {"x": 1}, "≤", 1)

    def test_zero_coefficients_are_dropped(self):
        model = Model()
        model.var("x", 0)
        model.row("r", {"x": Fraction(0)}, "<=", 1)
        self.assertEqual(model.rows[0].coeffs, {})


class CheckTests(unittest.TestCase):
    def test_a_good_model_has_no_problems(self):
        self.assertEqual(simple().check(), [])

    def test_unknown_sense_is_reported(self):
        model = simple()
        model.rows[0].sense = "!"
        self.assertTrue(any("sense" in problem for problem in model.check()))

    def test_duplicate_row_is_reported(self):
        model = simple()
        model.rows.append(Row("c1", "<=", Fraction(1), {"x": Fraction(1)}))
        self.assertTrue(any("duplicate" in problem for problem in model.check()))

    def test_inverted_bounds_are_reported(self):
        model = simple()
        model.variables["x"] = type(model.variables["x"])("x", Fraction(9), Fraction(2), False)
        self.assertTrue(any("lower bound" in problem for problem in model.check()))

    def test_unknown_variable_in_a_coefficient_is_reported(self):
        model = simple()
        model.rows[0].coeffs["z"] = Fraction(1)
        self.assertTrue(any("unknown variable" in problem for problem in model.check()))

    def test_headline(self):
        self.assertIn("2 variables", simple().headline())
        self.assertTrue(simple().headline().startswith("LP"))


class StandardFormTests(unittest.TestCase):
    def test_slacks_are_added_for_inequalities(self):
        form = simple().to_standard()
        self.assertEqual(form.row_count, 3)          # 2 rows + 1 upper bound
        self.assertEqual(form.column_count, 5)       # 2 variables + 3 slacks

    def test_shifts_follow_the_lower_bound(self):
        model = Model()
        model.var("x", 4)
        form = model.to_standard()
        self.assertEqual(form.shifts["x"], Fraction(4))

    def test_free_variables_get_two_columns(self):
        model = Model()
        model.var("x", None, None)
        form = model.to_standard()
        self.assertEqual(len(form.terms["x"]), 2)
        self.assertEqual([sign for _, sign in form.terms["x"]], [Fraction(1), Fraction(-1)])

    def test_a_free_variable_round_trips(self):
        model = Model()
        model.var("x", None, None)
        form = model.to_standard()
        point = form.to_model_point([Fraction(3), Fraction(1)])
        self.assertEqual(point["x"], Fraction(2))

    def test_a_direction_ignores_the_shift(self):
        model = Model()
        model.var("x", 5)
        form = model.to_standard()
        self.assertEqual(form.to_model_direction([Fraction(2)])["x"], Fraction(2))

    def test_max_is_a_negated_objective(self):
        model = Model(sense="max")
        model.var("x", 0)
        model.set_objective({"x": 3})
        form = model.to_standard()
        self.assertEqual(form.c[0], Fraction(-3))
        self.assertEqual(form.direction, -1)

    def test_the_offset_moves_with_the_shift(self):
        model = Model()
        model.var("x", 2)
        model.set_objective({"x": 3}, Fraction(7))
        form = model.to_standard()
        self.assertEqual(form.offset, Fraction(13))

    def test_negative_right_hand_sides_are_flipped(self):
        model = Model()
        model.var("x", 0)
        model.row("r", {"x": 1}, "<=", -2)
        form = model.to_standard()
        self.assertEqual(form.b[0], Fraction(2))
        self.assertEqual(form.row_scale[0], Fraction(-1))
        self.assertEqual(form.row_sense[0], ">=")

    def test_dual_keeps_the_row_sign(self):
        form = simple().to_standard()
        mapped = form.dual_to_model([Fraction(-1), Fraction(-2), Fraction(0), Fraction(0)])
        self.assertEqual(mapped, {"c1": Fraction(-1), "c2": Fraction(-2)})

    def test_dual_ignores_bound_rows(self):
        form = simple().to_standard()
        mapped = form.dual_to_model([Fraction(0), Fraction(0), Fraction(5), Fraction(7)])
        self.assertEqual(mapped, {"c1": Fraction(0), "c2": Fraction(0)})


class RowTests(unittest.TestCase):
    def test_slack_of_a_less_than_row(self):
        row = Row("r", "<=", Fraction(5), {"x": Fraction(2)})
        self.assertEqual(row.slack_at({"x": Fraction(2)}), Fraction(1))

    def test_slack_of_a_greater_than_row(self):
        row = Row("r", ">=", Fraction(5), {"x": Fraction(2)})
        self.assertEqual(row.slack_at({"x": Fraction(3)}), Fraction(1))

    def test_equality_slack_is_negative_violation(self):
        row = Row("r", "=", Fraction(5), {"x": Fraction(2)})
        self.assertEqual(row.slack_at({"x": Fraction(3)}), Fraction(-1))
        self.assertEqual(row.slack_at({"x": Fraction(5, 2)}), Fraction(0))

    def test_terms_are_readable(self):
        row = Row("r", "<=", Fraction(4), {"x": Fraction(2), "y": Fraction(-1)})
        self.assertEqual(row.to_terms(), "2 x - y")


if __name__ == "__main__":
    unittest.main()
